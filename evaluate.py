import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm

from data import get_dataloaders, get_eval_loader, load_metadata
from models import get_model
from utils.metrics import compute_metrics, sensitivity_specificity, youden_thresholds


def load_experiment(exp_path: str) -> Tuple[DictConfig, str]:
    exp_path = Path(exp_path)
    config_path = exp_path / "config.yaml"
    checkpoint_path = exp_path / "best.pt"
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    return OmegaConf.load(config_path), str(checkpoint_path)


@torch.no_grad()
def predict(model, loader, device: str) -> Dict:
    model.eval()
    preds, targets, filenames = [], [], []
    for sig, labels in tqdm(loader, desc="Evaluating"):
        preds.append(torch.sigmoid(model(sig.to(device))).cpu().numpy())
        targets.append(labels['labels'].numpy())
        filenames.extend(labels['filename'])
    return {'preds': np.vstack(preds), 'targets': np.vstack(targets), 'filenames': filenames}


def _json_safe(obj):
    """Recursively replace NaN floats with None so the output is valid JSON."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, float) and np.isnan(obj):
        return None
    return obj


def load_thresholds(path: str, class_names: List[str]) -> List[float]:
    """Read a thresholds.json written by a validation run; null becomes NaN."""
    with open(path) as f:
        thresholds = json.load(f)
    if list(thresholds) != class_names:
        raise ValueError(f"Threshold labels {list(thresholds)} do not match the model's {class_names}")
    return [np.nan if t is None else t for t in thresholds.values()]


def save_results(preds: np.ndarray, targets: np.ndarray, filenames: List[str],
                 class_names: List[str], output_dir: str,
                 thresholds: Optional[List[float]]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    macro_auc, macro_prc, per_auc, per_prc = compute_metrics(targets, preds)

    metrics = {
        'macro_auc': macro_auc,
        'macro_prc': macro_prc,
        'per_class_auc': dict(zip(class_names, per_auc)),
        'per_class_prc': dict(zip(class_names, per_prc)),
        'class_names': class_names,
    }
    if thresholds is not None:
        sens, spec = sensitivity_specificity(targets, preds, thresholds)
        metrics.update({
            'macro_sensitivity': float(np.nanmean(sens)),
            'macro_specificity': float(np.nanmean(spec)),
            'per_class_sensitivity': dict(zip(class_names, sens)),
            'per_class_specificity': dict(zip(class_names, spec)),
            'thresholds': dict(zip(class_names, thresholds)),
        })
    with open(os.path.join(output_dir, 'metrics.json'), 'w') as f:
        json.dump(_json_safe(metrics), f, indent=2, allow_nan=False)

    np.save(os.path.join(output_dir, 'predictions.npy'), preds)
    np.save(os.path.join(output_dir, 'targets.npy'), targets)

    csv_data = {'filename': [os.path.basename(f) for f in filenames]}
    for i, name in enumerate(class_names):
        csv_data[f'gt_{name}'] = targets[:, i]
        csv_data[f'pred_{name}'] = preds[:, i]
    pd.DataFrame(csv_data).to_csv(os.path.join(output_dir, 'predictions_gt.csv'), index=False)

    print(f"\nMacro AUROC: {macro_auc:.4f} | Macro AUPRC: {macro_prc:.4f}")
    for name, auc, prc in zip(class_names, per_auc, per_prc):
        auc_s = f"{auc:.4f}" if not np.isnan(auc) else "  n/a"
        prc_s = f"{prc:.4f}" if not np.isnan(prc) else "  n/a"
        print(f"  {name:<30} AUROC={auc_s} AUPRC={prc_s}")
    if thresholds is not None:
        print(f"\nMacro sensitivity: {metrics['macro_sensitivity']:.4f} | "
              f"Macro specificity: {metrics['macro_specificity']:.4f}")
        for name, thr, se, sp in zip(class_names, thresholds, sens, spec):
            se_s = f"{se:.4f}" if not np.isnan(se) else "  n/a"
            sp_s = f"{sp:.4f}" if not np.isnan(sp) else "  n/a"
            print(f"  {name:<30} threshold={thr:.4f} sensitivity={se_s} specificity={sp_s}")
    print(f"\nResults saved to: {output_dir}")


def main(exp_paths: List[str], csv: str, metadata: str, thresholds_path: str) -> None:
    config, _ = load_experiment(exp_paths[0])
    device = config.system.device if torch.cuda.is_available() else "cpu"

    # Populate config.data_merged.labels (the model's output classes).
    config.data_merged = {'labels': load_metadata(config)}

    if csv and metadata:
        # External validation: evaluate every row of the given dataset.
        loader, class_names = get_eval_loader(config, csv, metadata)
        tag = f"external_{Path(csv).resolve().parent.name}"
    else:
        _, loader = get_dataloaders(config)
        class_names = list(config.data_merged.labels)
        tag = "val"

    ensemble = []
    targets = filenames = None
    for i, exp_path in enumerate(exp_paths):
        cur_config, checkpoint_path = load_experiment(exp_path)
        model = get_model(cur_config, len(class_names)).to(device)
        model.load_state_dict(torch.load(checkpoint_path, map_location=device))
        print(f"\nModel {i + 1}/{len(exp_paths)}: {exp_path}")
        result = predict(model, loader, device)
        ensemble.append(result['preds'])
        if targets is None:
            targets, filenames = result['targets'], result['filenames']

    mean_preds = np.mean(ensemble, axis=0)
    kind = "ensemble" if len(exp_paths) > 1 else "single"
    output_dir = os.path.join(exp_paths[0], f"evaluation_{tag}_{kind}")
    if thresholds_path:
        thresholds = load_thresholds(thresholds_path, class_names)
    elif tag == "val":
        thresholds = youden_thresholds(targets, mean_preds)
        os.makedirs(output_dir, exist_ok=True)
        with open(os.path.join(output_dir, 'thresholds.json'), 'w') as f:
            json.dump(_json_safe(dict(zip(class_names, thresholds))), f, indent=2, allow_nan=False)
    else:
        thresholds = None
    save_results(mean_preds, targets, filenames, class_names, output_dir, thresholds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate the ECG rhythm and conduction model")
    parser.add_argument("exp_path", nargs='+', help="Experiment dir(s); multiple = ensemble")
    parser.add_argument("--csv", help="External dataset curated_cases.csv (all rows evaluated)")
    parser.add_argument("--metadata", help="External dataset metadata.json (labels must match)")
    parser.add_argument("--thresholds", help="thresholds.json from a validation run (external dataset only)")
    args = parser.parse_args()
    if bool(args.csv) != bool(args.metadata):
        parser.error("--csv and --metadata must be given together")
    if args.thresholds and not args.csv:
        parser.error("--thresholds requires --csv and --metadata")
    main(args.exp_path, args.csv, args.metadata, args.thresholds)
