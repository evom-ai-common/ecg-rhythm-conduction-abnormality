import logging
import os
import random
import sys

import numpy as np
import torch
import torch.optim as optim
from omegaconf import DictConfig, OmegaConf
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm

from data import get_dataloaders, print_dataset_stats, print_label_stats
from models import get_model
from utils import create_infinite_loader, run_validation, setup_logger, train_step


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and torch RNGs for reproducible weight init and shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_config() -> DictConfig:
    """Load config.yaml and apply `key=value` CLI overrides (e.g. training.lr=3e-4).

    Uses OmegaConf.update per override so list indices work too
    (e.g. data.datasets.0.csv_path=...).
    """
    config = OmegaConf.load(os.path.join(os.path.dirname(__file__), "config.yaml"))
    OmegaConf.set_struct(config, False)
    for arg in sys.argv[1:]:
        if "=" not in arg:
            raise ValueError(f"Invalid override (expected key=value): {arg}")
        key, _, raw = arg.partition("=")
        value = OmegaConf.from_dotlist([f"v={raw}"]).v  # parse with type inference
        OmegaConf.update(config, key, value)
    return config


def main() -> float:
    config = load_config()

    exp_dir = os.path.join("outputs", config.experiment.name)
    os.makedirs(exp_dir, exist_ok=True)
    setup_logger(os.path.join(exp_dir, "train.log"))
    OmegaConf.save(config, os.path.join(exp_dir, "config.yaml"))

    seed = config.get("seed", 42)
    set_seed(seed)
    logging.info(f"[Seed] {seed}")

    device = config.system.device
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
        logging.warning("CUDA not available, using CPU")
    config.system.device = device

    train_loader, val_loader = get_dataloaders(config)
    if len(train_loader) == 0:
        raise ValueError(
            f"Training set yields 0 batches (drop_last=True with batch_size="
            f"{config.training.batch_size} and {len(train_loader.dataset)} train samples). "
            f"Lower training.batch_size or add data."
        )
    labels = list(config.data_merged.labels)

    logging.info(f"[Data] train {len(train_loader.dataset)} | val {len(val_loader.dataset)}")
    logging.info(f"[Data] classes: {len(labels)}")
    print_dataset_stats(config)
    print_label_stats(train_loader.dataset, "train")
    print_label_stats(val_loader.dataset, "val")

    model = get_model(config, num_classes=len(labels)).to(device)
    logging.info(f"Model: {config.model.arch} | params: {sum(p.numel() for p in model.parameters()):,}")

    if config.finetune.from_checkpoint:
        model.load_backbone(os.path.expanduser(config.finetune.from_checkpoint))

    optimizer = optim.AdamW(model.parameters(), lr=config.training.lr,
                            weight_decay=config.training.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.training.max_iterations, eta_min=1e-7)

    max_iterations = config.training.max_iterations
    val_interval = config.training.val_interval
    patience = config.training.patience
    iters_per_epoch = len(train_loader)

    best_auc = 0.0
    saved = False
    stalled = 0
    running_loss = 0.0
    train_iter = create_infinite_loader(train_loader)

    logging.info(f"[Training] max_iterations {max_iterations} | val_interval {val_interval} | "
                 f"patience {patience}")

    pbar = tqdm(range(1, max_iterations + 1), desc="Training")
    for iteration in pbar:
        running_loss += train_step(next(train_iter), model, optimizer, config)
        scheduler.step()
        current_lr = optimizer.param_groups[0]["lr"]
        pbar.set_postfix({"lr": f"{current_lr:.2e}"})

        if iteration % val_interval == 0:
            avg_train_loss = running_loss / val_interval
            running_loss = 0.0
            val = run_validation(val_loader, model, config)

            logging.info(
                f"[Iter {iteration:06d} | Epoch {iteration / iters_per_epoch:.2f}] "
                f"LR {current_lr:.2e} | TrainLoss {avg_train_loss:.4f} | "
                f"ValLoss {val['loss']:.4f} | ValAUC {val['macro_auc']:.4f} | "
                f"ValPRC {val['macro_prc']:.4f}"
            )
            for i, label in enumerate(labels):
                auc = val['per_auc'][i]
                auc_s = f"{auc:.4f}" if not np.isnan(auc) else "NaN"
                logging.info(f"    {i:2d} {label:<30} | AUC {auc_s}")

            if not np.isnan(val['macro_auc']) and val['macro_auc'] > best_auc:
                best_auc = val['macro_auc']
                saved = True
                stalled = 0
                torch.save(model.state_dict(), os.path.join(exp_dir, "best.pt"))
                logging.info(f"  New best model: macro AUC {best_auc:.4f}")
            else:
                stalled += 1
                logging.info(f"  No improvement for {stalled} validation(s)")
                if stalled >= patience:
                    logging.info(f"Early stopping after {patience} stalled validations")
                    break

    if not saved:
        # No validation round improved on the initial best (e.g. all-degenerate val AUC);
        # still write a checkpoint so evaluate.py has something to load.
        torch.save(model.state_dict(), os.path.join(exp_dir, "best.pt"))
        logging.warning("No best model was selected during training; saved final weights to best.pt")

    logging.info(f"Training finished. Best val macro AUC: {best_auc:.4f}")
    return best_auc


if __name__ == "__main__":
    main()
