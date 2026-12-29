import json
import logging
import os
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig
from torch.utils.data import DataLoader, Dataset


class ECGDataset(Dataset):
    """Preprocessed 12-lead ECG signals with multi-label targets.

    Signals are expected to be already preprocessed and stored as .npy arrays of shape
    (12, T). The loader only z-scores each lead. Labels are 0/1, or -1 for
    "unknown" (excluded from loss and metrics).
    """

    def __init__(self, meta_df: pd.DataFrame, config: DictConfig):
        self.all_labels = list(config.data_merged.labels)
        self.paths = [
            os.path.join(row['dataset_root_path'], row['signal_sub_path'])
            for _, row in meta_df.iterrows()
        ]
        self.labels = meta_df[self.all_labels].values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict]:
        sig = np.load(self.paths[idx]).astype(np.float32)  # (12, T)
        sig = (sig - sig.mean(1, keepdims=True)) / (sig.std(1, keepdims=True) + 1e-6)
        labels = {
            'labels': torch.tensor(self.labels[idx], dtype=torch.float32),
            'filename': self.paths[idx],
        }
        return torch.tensor(sig, dtype=torch.float32), labels


def _load_dataset_df(csv_path: str, metadata_path: str) -> Tuple[pd.DataFrame, List[str]]:
    """Read one dataset's CSV, attach its root path, and return (df, labels)."""
    meta_df = pd.read_csv(os.path.expanduser(csv_path))
    with open(os.path.expanduser(metadata_path)) as f:
        meta = json.load(f)
    meta_df['dataset_root_path'] = meta["root_path"]
    meta_df['dataset_name'] = meta.get("name", "dataset")
    return meta_df, meta.get("labels", [])


def load_metadata(config: DictConfig) -> List[str]:
    """Return the shared label list; all datasets must declare the same labels."""
    labels = None
    for dataset_config in config.data.datasets:
        with open(os.path.expanduser(dataset_config.metadata_path)) as f:
            current = json.load(f).get("labels", [])
        if labels is None:
            labels = current
        elif labels != current:
            raise ValueError(
                f"Label mismatch: expected {labels}, got {current} "
                f"from {dataset_config.metadata_path}"
            )
    return labels


def _make_loader(ds: Dataset, config: DictConfig, shuffle: bool, drop_last: bool = False) -> DataLoader:
    return DataLoader(
        ds,
        batch_size=config.training.batch_size,
        shuffle=shuffle,
        num_workers=config.system.num_workers,
        pin_memory=config.system.pin_memory,
        drop_last=drop_last,
    )


def get_dataloaders(config: DictConfig) -> Tuple[DataLoader, DataLoader]:
    """Build train/val loaders from each dataset's `split` column.

    Rows with split == "train" are used for training and split == "val" for validation;
    any other value (e.g. "test") is excluded from both.
    """
    labels = load_metadata(config)

    train_dfs, val_dfs, stats = [], [], []
    for dataset_config in config.data.datasets:
        meta_df, _ = _load_dataset_df(dataset_config.csv_path, dataset_config.metadata_path)
        if "split" not in meta_df.columns:
            raise ValueError(
                f"{dataset_config.csv_path} has no 'split' column "
                f"(expected values 'train'/'val')."
            )
        known = {"train", "val"}
        unknown = set(meta_df["split"].unique()) - known
        if unknown:
            logging.warning(f"[Data] ignoring rows with split not in {sorted(known)}: {sorted(unknown)}")
        train_dfs.append(meta_df[meta_df["split"] == "train"].reset_index(drop=True))
        val_dfs.append(meta_df[meta_df["split"] == "val"].reset_index(drop=True))
        stats.append({
            'name': meta_df['dataset_name'].iloc[0],
            'train_size': len(train_dfs[-1]),
            'val_size': len(val_dfs[-1]),
            'total_size': len(meta_df),
        })

    config.data_merged = {'labels': labels, 'dataset_stats': stats}

    train_ds = ECGDataset(pd.concat(train_dfs, ignore_index=True), config)
    val_ds = ECGDataset(pd.concat(val_dfs, ignore_index=True), config)
    return _make_loader(train_ds, config, shuffle=True, drop_last=True), _make_loader(val_ds, config, shuffle=False)


def get_eval_loader(config: DictConfig, csv_path: str, metadata_path: str) -> Tuple[DataLoader, List[str]]:
    """Build a loader over every row of an external dataset (no train/val split).

    Used for external validation. The dataset's labels must match the training labels
    (config.data_merged.labels); missing labels can be set to -1 to be excluded from metrics.
    """
    train_labels = list(config.data_merged.labels)
    meta_df, ext_labels = _load_dataset_df(csv_path, metadata_path)
    if ext_labels != train_labels:
        raise ValueError(
            f"External dataset labels do not match the model's labels.\n"
            f"  model:    {train_labels}\n  external: {ext_labels}"
        )
    ds = ECGDataset(meta_df, config)
    return _make_loader(ds, config, shuffle=False), train_labels


def print_label_stats(dataset: ECGDataset, split_name: str) -> None:
    labels = dataset.all_labels
    n = len(dataset)
    logging.info(f"[{split_name}] Label distribution ({n} samples):")
    for i, label in enumerate(labels):
        pos = int((dataset.labels[:, i] == 1).sum())
        unc = int((dataset.labels[:, i] == -1).sum())
        pct = 100.0 * pos / n if n > 0 else 0.0
        suffix = f" | uncertain {unc}" if unc > 0 else ""
        logging.info(f"  {i:2d} {label:<30} | pos {pos:4d} ({pct:5.1f}%){suffix}")


def print_dataset_stats(config: DictConfig) -> None:
    logging.info("[Dataset Statistics]")
    for s in config.data_merged.dataset_stats:
        logging.info(
            f"  {s['name']}: train {s['train_size']} | val {s['val_size']} | total {s['total_size']}"
        )
