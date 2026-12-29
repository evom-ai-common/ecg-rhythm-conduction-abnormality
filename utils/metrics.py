from typing import List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[float, float, List[float], List[float]]:
    """Macro and per-class AUROC / AUPRC.

    y_true: [N, K] with values 0, 1, or -1 (unknown). Entries with -1 are excluded
    per class. Classes with no valid samples or only one class present yield NaN and are
    ignored in the macro average.
    """
    per_auc, per_prc = [], []
    for i in range(y_true.shape[1]):
        mask = y_true[:, i] != -1
        yt, yp = y_true[mask, i], y_pred[mask, i]
        if len(yt) == 0 or yt.sum() in (0, len(yt)):
            per_auc.append(np.nan)
            per_prc.append(np.nan)
        else:
            per_auc.append(roc_auc_score(yt, yp))
            per_prc.append(average_precision_score(yt, yp))
    return float(np.nanmean(per_auc)), float(np.nanmean(per_prc)), per_auc, per_prc


def youden_thresholds(y_true: np.ndarray, y_pred: np.ndarray) -> List[float]:
    """Per-class threshold maximizing sensitivity + specificity - 1 (NaN if undefined)."""
    thresholds = []
    for i in range(y_true.shape[1]):
        mask = y_true[:, i] != -1
        yt, yp = y_true[mask, i], y_pred[mask, i]
        if len(yt) == 0 or yt.sum() in (0, len(yt)):
            thresholds.append(np.nan)
        else:
            fpr, tpr, cutoffs = roc_curve(yt, yp)
            # Skip the first point: its cutoff is inf (nothing predicted positive).
            thresholds.append(float(cutoffs[1:][np.argmax((tpr - fpr)[1:])]))
    return thresholds


def sensitivity_specificity(y_true: np.ndarray, y_pred: np.ndarray,
                            thresholds: List[float]) -> Tuple[List[float], List[float]]:
    """Per-class sensitivity and specificity, calling `y_pred >= threshold` positive.

    Uses the same exclusions as compute_metrics; classes with a NaN threshold are also NaN.
    """
    sens, spec = [], []
    for i, threshold in enumerate(thresholds):
        mask = y_true[:, i] != -1
        yt, called = y_true[mask, i], y_pred[mask, i] >= threshold
        if np.isnan(threshold) or len(yt) == 0 or yt.sum() in (0, len(yt)):
            sens.append(np.nan)
            spec.append(np.nan)
        else:
            sens.append(float(called[yt == 1].mean()))
            spec.append(float((~called[yt == 0]).mean()))
    return sens, spec
