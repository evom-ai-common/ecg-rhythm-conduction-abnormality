import json

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf

from data.dataset import ECGDataset, get_dataloaders
from models import get_model
from utils.metrics import compute_metrics, sensitivity_specificity, youden_thresholds
from utils.trainer import masked_bce


def _config():
    return OmegaConf.create({
        "model": {"arch": "resnet34"},
        "data_merged": {"labels": ["a", "b", "c"]},
    })


def test_model_output_shape():
    out = get_model(_config(), num_classes=3)(torch.randn(4, 12, 320))
    assert out.shape == (4, 3)


def test_resnet18_and_34_build():
    for arch in ("resnet18", "resnet34"):
        config = _config()
        config.model.arch = arch
        out = get_model(config, num_classes=5)(torch.randn(2, 12, 320))
        assert out.shape == (2, 5)


def test_model_handles_variable_length():
    # Backbone ends in adaptive pooling, so input length is not fixed.
    model = get_model(_config(), num_classes=3)
    assert model(torch.randn(2, 12, 256)).shape == (2, 3)
    assert model(torch.randn(2, 12, 512)).shape == (2, 3)


def test_dataset_reads_and_zscores(tmp_path):
    config = _config()
    sig = (np.random.randn(12, 320) * 3 + 5).astype(np.float32)  # non-zero mean/std
    np.save(tmp_path / "s.npy", sig)

    meta_df = pd.DataFrame([{
        "dataset_root_path": str(tmp_path),
        "signal_sub_path": "s.npy",
        "a": 1, "b": 0, "c": -1,
    }])
    x, labels = ECGDataset(meta_df, config)[0]

    # Read as-is (no resampling/cropping), z-scored per lead.
    assert x.shape == (12, 320)
    assert torch.allclose(x.mean(dim=1), torch.zeros(12), atol=1e-4)
    assert torch.allclose(x.std(dim=1, unbiased=False), torch.ones(12), atol=1e-2)
    assert labels["labels"].tolist() == [1.0, 0.0, -1.0]


def test_get_dataloaders_splits_on_split_column(tmp_path):
    labels = ["a", "b", "c"]
    root = tmp_path / "signals"
    root.mkdir()
    rows = []
    for i, split in enumerate(["train", "train", "train", "val", "test"]):
        np.save(root / f"{i}.npy", np.random.randn(12, 320).astype(np.float32))
        rows.append({"signal_sub_path": f"{i}.npy", "split": split,
                     "a": 1, "b": 0, "c": -1})
    csv_path = tmp_path / "curated_cases.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    meta_path = tmp_path / "metadata.json"
    meta_path.write_text(json.dumps({"name": "d", "root_path": str(root), "labels": labels}))

    config = OmegaConf.create({
        "model": {"arch": "resnet34"},
        "training": {"batch_size": 2},
        "system": {"num_workers": 0, "pin_memory": False},
        "data": {"datasets": [{"csv_path": str(csv_path), "metadata_path": str(meta_path)}]},
    })
    train_loader, val_loader = get_dataloaders(config)

    # 3 train rows, 1 val row; the "test" row is excluded from both.
    assert len(train_loader.dataset) == 3
    assert len(val_loader.dataset) == 1


def test_masked_bce_ignores_unknown():
    logits = torch.zeros(2, 3)
    assert masked_bce(logits, torch.full((2, 3), -1.0)).item() == 0.0

    # Known entries produce the standard BCE at logit 0 (prob 0.5 -> ln2).
    targets = torch.tensor([[1.0, 0.0, -1.0], [0.0, 1.0, -1.0]])
    assert abs(masked_bce(logits, targets).item() - np.log(2)) < 1e-5


def test_compute_metrics_excludes_unknown():
    y_true = np.array([[1, -1], [0, -1], [1, -1], [0, -1]], dtype=float)
    y_pred = np.array([[0.9, 0.5], [0.1, 0.5], [0.8, 0.5], [0.2, 0.5]])
    macro_auc, _, per_auc, _ = compute_metrics(y_true, y_pred)
    assert abs(per_auc[0] - 1.0) < 1e-9   # class 0 perfectly separable
    assert np.isnan(per_auc[1])           # class 1 all-unknown
    assert abs(macro_auc - 1.0) < 1e-9


def test_youden_thresholds_and_sensitivity_specificity():
    # Class 0: best cutoff 0.6 (one missed positive); the unknown row must not count.
    # Class 1: only negatives, so everything is undefined.
    y_true = np.array([[1, 0], [1, 0], [1, 0], [0, 0], [0, 0], [-1, 0]], dtype=float)
    y_pred = np.array([[0.9, 0.5], [0.6, 0.5], [0.1, 0.5], [0.4, 0.5], [0.3, 0.5], [0.95, 0.5]])
    thresholds = youden_thresholds(y_true, y_pred)
    sens, spec = sensitivity_specificity(y_true, y_pred, thresholds)
    assert thresholds[0] == 0.6
    assert abs(sens[0] - 2 / 3) < 1e-9 and spec[0] == 1.0
    assert np.isnan([thresholds[1], sens[1], spec[1]]).all()


def test_backward_pass_updates_params():
    model = get_model(_config(), num_classes=3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    x = torch.randn(4, 12, 320)
    targets = torch.tensor([[1.0, 0, -1], [0, 1, 1], [1, 0, 0], [0, 0, 1]])

    before = model.fc.bias.clone()
    optimizer.zero_grad()
    masked_bce(model(x), targets).backward()
    optimizer.step()
    assert not torch.allclose(before, model.fc.bias)
