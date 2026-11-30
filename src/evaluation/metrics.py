"""
Discrimination, calibration, and locked operating-point metrics for binary AMI prediction.
"""

from __future__ import annotations

from typing import Dict, Optional
import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    roc_auc_score,
    roc_curve,
)


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(y_true.size)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def threshold_confusion_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    y_t = y_true.astype(np.int64)

    tp = int(((y_pred == 1) & (y_t == 1)).sum())
    tn = int(((y_pred == 0) & (y_t == 0)).sum())
    fp = int(((y_pred == 1) & (y_t == 0)).sum())
    fn = int(((y_pred == 0) & (y_t == 1)).sum())

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": round(float(sens), 6),
        "specificity": round(float(spec), 6),
        "ppv": round(float(ppv), 6),
        "npv": round(float(npv), 6),
        "f1": round(float(f1), 6),
    }


def select_validation_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    """
    Select operating thresholds STRICTLY on the validation split:
      - `youden_j`: maximizes sensitivity + specificity - 1
      - `spec_90`: lowest threshold achieving specificity >= 0.90
    """
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    specificity = 1.0 - fpr
    j_scores = tpr + specificity - 1.0
    best_j_idx = int(np.argmax(j_scores))
    thr_youden = float(np.clip(thresholds[best_j_idx], 0.0, 1.0))

    spec90_mask = specificity >= 0.90
    if np.any(spec90_mask):
        # Among points with specificity >= 0.90, maximize sensitivity (TPR)
        cand_idx = np.flatnonzero(spec90_mask)
        best_s90_idx = int(cand_idx[np.argmax(tpr[cand_idx])])
        thr_spec90 = float(np.clip(thresholds[best_s90_idx], 0.0, 1.0))
    else:
        thr_spec90 = 0.5

    return {
        "default_0_5": 0.5,
        "val_youden_j": thr_youden,
        "val_spec_90": thr_spec90,
    }


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    locked_thresholds: Optional[Dict[str, float]] = None,
) -> Dict[str, object]:
    y_true = np.asarray(y_true, dtype=np.float64)
    y_prob = np.asarray(y_prob, dtype=np.float64)

    n_total = int(y_true.size)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())

    auroc = float(roc_auc_score(y_true, y_prob)) if (n_pos > 0 and n_neg > 0) else float("nan")
    auprc = float(average_precision_score(y_true, y_prob)) if (n_pos > 0 and n_neg > 0) else float("nan")
    brier = float(brier_score_loss(y_true, y_prob))
    ece = compute_ece(y_true, y_prob, n_bins=10)

    thresholds = locked_thresholds or {"default_0_5": 0.5}
    operating_points = {
        name: threshold_confusion_metrics(y_true, y_prob, thr)
        for name, thr in thresholds.items()
    }

    return {
        "n_total": n_total,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "prevalence": round(n_pos / n_total, 6) if n_total > 0 else 0.0,
        "auroc": round(auroc, 6),
        "auprc": round(auprc, 6),
        "brier_score": round(brier, 6),
        "ece_10bin": round(ece, 6),
        "operating_points": operating_points,
    }
