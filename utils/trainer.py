from typing import Dict, Iterator, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import compute_metrics


def create_infinite_loader(loader: DataLoader) -> Iterator:
    while True:
        for batch in loader:
            yield batch


def masked_bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Multi-label BCE that ignores entries where target == -1 (unknown)."""
    valid = (targets != -1).float()
    safe_targets = targets.clamp(min=0)
    per_element = F.binary_cross_entropy_with_logits(logits, safe_targets, reduction='none')
    return (per_element * valid).sum() / valid.sum().clamp(min=1.0)


def train_step(batch: Tuple, model, optimizer, config: DictConfig) -> float:
    model.train()
    sig, labels = batch
    sig = sig.to(config.system.device)
    targets = labels['labels'].to(config.system.device)

    optimizer.zero_grad()
    loss = masked_bce(model(sig), targets)
    loss.backward()
    if config.training.grad_clip > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip)
    optimizer.step()
    return loss.item()


@torch.no_grad()
def run_validation(loader: DataLoader, model, config: DictConfig) -> Dict:
    model.eval()
    total_loss, num_samples = 0.0, 0
    all_preds, all_targets = [], []

    for sig, labels in tqdm(loader, leave=False, desc="Validation"):
        sig = sig.to(config.system.device)
        targets = labels['labels'].to(config.system.device)
        logits = model(sig)

        bs = sig.size(0)
        num_samples += bs
        total_loss += masked_bce(logits, targets).item() * bs
        all_preds.append(logits.sigmoid().cpu().numpy())
        all_targets.append(targets.cpu().numpy())

    macro_auc, macro_prc, per_auc, per_prc = compute_metrics(
        np.vstack(all_targets), np.vstack(all_preds))
    return {
        'loss': total_loss / num_samples,
        'macro_auc': macro_auc,
        'macro_prc': macro_prc,
        'per_auc': per_auc,
        'per_prc': per_prc,
    }
