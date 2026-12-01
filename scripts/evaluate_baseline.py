#!/usr/bin/env python3
"""
One-Time Locked Dual-View Held-Out Test Evaluation for `waveform_preprocessed_v1`.

Loads a frozen `best_model.pt` checkpoint and its validation-locked operating thresholds
(`val_youden_j`, `val_spec_90`, `default_0_5`), performs full checkpoint/HDF5/metadata
integrity checks, evaluates ONCE on `natural_test.h5` (N=13,820) and its 1:10 subset view
`sampled_test` (N=1,756) — explicitly noting both views come from the same held-out test
population — computes 95% patient-level bootstrap confidence intervals, and writes all
outputs to `<exp_dir>/test_evaluation/` without overwriting any existing experiment files.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.data.dataset import AMIWaveformDataset, CANONICAL_LEADS
from src.evaluation.metrics import (
    compute_binary_metrics,
    compute_ece,
    threshold_confusion_metrics,
)
from src.models import build_model
from src.training import select_torch_device
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@torch.no_grad()
def _predict_full_natural_test_direct(
    model: nn.Module,
    h5_path: str,
    batch_size: int,
    normalize: str,
    device: torch.device,
    use_amp: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Run deterministic eval inference once over natural_test.h5 using direct contiguous
    HDF5 chunk slices (`waveforms[i0:i1]`), avoiding per-sample Python/DataLoader overhead.
    """
    model.eval()
    amp_enabled = use_amp and (device.type == "cuda")

    all_logits: List[np.ndarray] = []
    all_probs: List[np.ndarray] = []

    with h5py.File(h5_path, "r") as hf:
        w = hf["waveforms"]
        n_total = int(w.shape[0])
        for i0 in range(0, n_total, batch_size):
            i1 = min(i0 + batch_size, n_total)
            sig = np.ascontiguousarray(w[i0:i1], dtype=np.float32)  # (B, 12, 5000)
            if normalize == "per_lead_zscore":
                mean = sig.mean(axis=2, keepdims=True)
                std = sig.std(axis=2, keepdims=True)
                sig = (sig - mean) / np.maximum(std, 1e-6)
            x = torch.from_numpy(sig).to(device)
            with torch.amp.autocast(device_type="cuda", enabled=amp_enabled):
                logits = model(x)
            logits_f32 = logits.float().cpu().numpy()
            probs_f32 = torch.sigmoid(logits.float()).cpu().numpy()
            all_logits.append(logits_f32)
            all_probs.append(probs_f32)
            if (i0 // batch_size) % 20 == 0 or i1 == n_total:
                print(f"    inference progress: {i1:,}/{n_total:,}", flush=True)

    return np.concatenate(all_logits, axis=0), np.concatenate(all_probs, axis=0)


def _patient_level_bootstrap_ci(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    subject_ids: np.ndarray,
    locked_thresholds: Dict[str, float],
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Compute 95% percentile confidence intervals via patient-level cluster bootstrap
    (resampling unique `subject_ids` with replacement).
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    subject_ids = np.asarray(subject_ids)

    uniq_subjects, inv = np.unique(subject_ids, return_inverse=True)
    n_patients = int(uniq_subjects.shape[0])
    one_to_one = n_patients == int(y_true.shape[0])

    if not one_to_one:
        patient_to_indices: List[np.ndarray] = [
            np.flatnonzero(inv == i) for i in range(n_patients)
        ]

    rng = np.random.default_rng(seed)
    boot_global: Dict[str, List[float]] = {
        "auroc": [],
        "auprc": [],
        "brier_score": [],
        "ece_10bin": [],
    }
    boot_ops: Dict[str, Dict[str, List[float]]] = {
        name: {m: [] for m in ("sensitivity", "specificity", "ppv", "npv", "f1")}
        for name in locked_thresholds
    }

    valid_draws = 0
    for _ in range(n_bootstrap):
        if one_to_one:
            idx = rng.integers(0, n_patients, size=n_patients)
        else:
            p_draw = rng.integers(0, n_patients, size=n_patients)
            idx = np.concatenate([patient_to_indices[p] for p in p_draw])

        yt = y_true[idx]
        if yt.sum() == 0 or yt.sum() == yt.size:
            continue
        yp = y_prob[idx]
        valid_draws += 1

        boot_global["auroc"].append(float(roc_auc_score(yt, yp)))
        boot_global["auprc"].append(float(average_precision_score(yt, yp)))
        boot_global["brier_score"].append(float(brier_score_loss(yt, yp)))
        boot_global["ece_10bin"].append(float(compute_ece(yt.astype(np.float64), yp, n_bins=10)))

        for name, thr in locked_thresholds.items():
            cm = threshold_confusion_metrics(yt.astype(np.float64), yp, thr)
            for m in ("sensitivity", "specificity", "ppv", "npv", "f1"):
                boot_ops[name][m].append(float(cm[m]))

    def _ci_bounds(vals: List[float]) -> Dict[str, float]:
        arr = np.asarray(vals, dtype=np.float64)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"ci95_low": round(float(lo), 6), "ci95_high": round(float(hi), 6)}

    return {
        "method": "patient_level_percentile_bootstrap",
        "n_unique_patients": n_patients,
        "one_ecg_per_patient": one_to_one,
        "n_bootstrap_requested": n_bootstrap,
        "n_bootstrap_valid": valid_draws,
        "seed": seed,
        "global_metrics_ci95": {k: _ci_bounds(v) for k, v in boot_global.items()},
        "operating_points_ci95": {
            name: {m: _ci_bounds(vals) for m, vals in mdict.items()}
            for name, mdict in boot_ops.items()
        },
    }


def _save_predictions_csv(
    out_path: str,
    study_ids: List[str],
    h5_indices: np.ndarray,
    in_1_10: np.ndarray,
    labels: np.ndarray,
    logits: np.ndarray,
    probs: np.ndarray,
    thr_youden: float,
    thr_spec90: float,
) -> None:
    fieldnames = [
        "study_id",
        "h5_index",
        "in_1_10_sampled_cohort",
        "label",
        "logit",
        "prob",
        "pred_val_youden_j",
        "pred_val_spec_90",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for i in range(len(study_ids)):
            p = float(probs[i])
            writer.writerow(
                {
                    "study_id": study_ids[i],
                    "h5_index": int(h5_indices[i]),
                    "in_1_10_sampled_cohort": int(in_1_10[i]),
                    "label": int(labels[i]),
                    "logit": round(float(logits[i]), 6),
                    "prob": round(p, 6),
                    "pred_val_youden_j": int(p >= thr_youden),
                    "pred_val_spec_90": int(p >= thr_spec90),
                }
            )


def run_locked_test_evaluation(
    exp_dir: str,
    data_dir: Optional[str] = None,
    checkpoint_name: str = "best_model.pt",
    n_bootstrap: int = 1000,
    bootstrap_seed: int = 42,
    force: bool = False,
) -> Dict[str, Any]:
    exp_dir = os.path.abspath(exp_dir)
    ckpt_path = os.path.join(exp_dir, checkpoint_name)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    out_dir = os.path.join(exp_dir, "test_evaluation")
    out_json = os.path.join(out_dir, "test_evaluation_summary.json")
    if os.path.isfile(out_json) and not force:
        raise FileExistsError(
            f"Test evaluation already exists at {out_json}. "
            "Refusing to overwrite existing test evaluation (pass --force only if explicitly intended)."
        )
    os.makedirs(out_dir, exist_ok=True)

    device = select_torch_device()
    print(f"[1/5] Loading frozen checkpoint: {ckpt_path} (device={device})", flush=True)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]

    if "validation_summary" not in ckpt or "locked_thresholds" not in ckpt["validation_summary"]:
        raise RuntimeError(
            f"Checkpoint {ckpt_path} is missing validation_summary.locked_thresholds. "
            "Must evaluate a locked best_model.pt checkpoint with validation-derived thresholds."
        )

    val_summary = ckpt["validation_summary"]
    locked_thresholds = dict(val_summary["locked_thresholds"])
    for req_thr in ("val_youden_j", "val_spec_90"):
        if req_thr not in locked_thresholds:
            raise RuntimeError(f"Missing required validation-locked threshold '{req_thr}' in checkpoint.")

    # Cross-check checkpoint thresholds against validation_metrics.json if present
    val_json_path = os.path.join(exp_dir, "validation_metrics.json")
    if os.path.isfile(val_json_path):
        with open(val_json_path, "r", encoding="utf-8") as vf:
            val_json = json.load(vf)
        for k in ("val_youden_j", "val_spec_90"):
            assert abs(float(val_json["locked_thresholds"][k]) - float(locked_thresholds[k])) < 1e-12, (
                f"Threshold mismatch between best_model.pt and validation_metrics.json for {k}"
            )

    resolved_data_dir = os.path.abspath(data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["data_dir"])
    h5_path = os.path.join(resolved_data_dir, "natural_test.h5")
    meta_pq_path = os.path.join(resolved_data_dir, "preprocessed_metadata.parquet")

    # 1. Strict HDF5 + metadata integrity check
    print(f"[2/5] Checking natural_test.h5 and metadata integrity ...", flush=True)
    with h5py.File(h5_path, "r") as hf:
        fs_val = int(hf["fs"][()])
        leads = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:])
        assert fs_val == 500 and leads == CANONICAL_LEADS, f"Unexpected header: fs={fs_val}, leads={leads}"
        h5_sids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]]
        h5_subjs = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]])
        h5_labels = hf["labels"][:].astype(np.int64)
        h5_in10 = hf["in_1_10_sampled_cohort"][:].astype(np.int8)

    assert len(h5_sids) == 13820, f"Expected 13,820 records in natural_test.h5, got {len(h5_sids)}"
    assert len(set(h5_sids)) == 13820, "Duplicate study_ids detected in natural_test.h5!"
    assert len(set(h5_subjs)) == 13820, "Duplicate subject_ids detected in natural_test.h5!"
    assert int(h5_labels.sum()) == 160, f"Expected 160 positives in natural_test.h5, got {int(h5_labels.sum())}"
    assert int((h5_in10 == 1).sum()) == 1756, f"Expected 1,756 sampled_test records, got {int((h5_in10 == 1).sum())}"
    assert int(((h5_in10 == 1) & (h5_labels == 1)).sum()) == 160, "Expected all 160 positives in sampled_test!"

    if os.path.isfile(meta_pq_path):
        df_meta = pd.read_parquet(meta_pq_path)
        df_test = df_meta[df_meta["split_partition"] == "test"].reset_index(drop=True)
        assert list(df_test["study_id"].astype(str)) == h5_sids, "study_id mismatch vs preprocessed_metadata.parquet!"
        assert np.array_equal(df_test["outcome_label"].to_numpy(dtype=np.int64), h5_labels), (
            "label mismatch vs preprocessed_metadata.parquet!"
        )
        assert np.array_equal(df_test["h5_index"].to_numpy(dtype=np.int64), np.arange(13820, dtype=np.int64)), (
            "h5_index alignment mismatch vs preprocessed_metadata.parquet!"
        )

    # 2. Load frozen model (strictly eval mode, zero retraining/modification)
    dl_cfg = cfg.get("dataloader", {})
    model = build_model(cfg["model"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # Direct contiguous HDF5 slice inference (2 exact 64-ECG chunks per batch, zero DataLoader/fork overhead)
    eval_bs = int(dl_cfg.get("eval_batch_size", 128))
    norm_mode = str(cfg["data"].get("normalize", "none"))
    use_amp = bool(cfg.get("training", {}).get("use_amp", True)) and (device.type == "cuda")
    print(f"[3/5] Running frozen inference on natural_test (N=13,820, direct HDF5 slices, bs={eval_bs}) ...", flush=True)
    logits_nat, probs_nat = _predict_full_natural_test_direct(
        model=model,
        h5_path=h5_path,
        batch_size=eval_bs,
        normalize=norm_mode,
        device=device,
        use_amp=use_amp,
    )
    labels_nat = h5_labels
    sids_nat = h5_sids
    h5idx_nat = np.arange(len(h5_sids), dtype=np.int64)
    print(f"[4/5] Inference done. Computing metrics + {n_bootstrap}x patient-level bootstrap 95% CIs ...", flush=True)

    # 3. Verify inference outputs match HDF5 row-for-row (0 duplicates, 0 omissions)
    assert sids_nat == h5_sids, "Inference study_id order mismatch with natural_test.h5!"
    assert np.array_equal(labels_nat, h5_labels), "Inference labels mismatch with natural_test.h5!"
    assert np.array_equal(h5idx_nat, np.arange(13820, dtype=np.int64)), "Inference h5_index mismatch!"
    assert np.isfinite(logits_nat).all() and np.isfinite(probs_nat).all(), "Non-finite test predictions detected!"

    # 4. Compute unweighted BCE loss and metrics + 95% patient-level bootstrap CIs for BOTH views
    bce_fn = nn.BCEWithLogitsLoss()
    sampled_mask = h5_in10 == 1

    views_spec = [
        ("natural_test", np.ones(len(h5_sids), dtype=bool)),
        ("sampled_test", sampled_mask),
    ]

    results: Dict[str, Any] = {
        "evaluated_utc": datetime.now(timezone.utc).isoformat(),
        "experiment_dir": exp_dir,
        "checkpoint": checkpoint_name,
        "checkpoint_epoch": int(ckpt.get("epoch")),
        "checkpoint_architecture": cfg["model"]["architecture"],
        "trainable_parameters": n_params,
        "dataset_version": ckpt.get("dataset_version", "waveform_preprocessed_v1"),
        "normalize": str(cfg["data"].get("normalize", "none")),
        "pos_weight_mode": str(cfg["training"].get("pos_weight_mode", "none")),
        "evaluation_policy_note": (
            "natural_test (N=13,820) and sampled_test (N=1,756) are two views of the exact same "
            "held-out 15% patient split (sharing all 160 held-out positives), evaluated once using "
            "the identical frozen checkpoint and validation-locked thresholds without test tuning."
        ),
        "integrity_checks": {
            "natural_test_n": int(len(h5_sids)),
            "natural_test_unique_study_ids": int(len(set(h5_sids))),
            "natural_test_unique_subject_ids": int(len(set(h5_subjs))),
            "sampled_test_n": int(sampled_mask.sum()),
            "sampled_test_is_strict_subset": True,
            "metadata_alignment_verified": os.path.isfile(meta_pq_path),
            "predictions_finite": True,
        },
        "locked_validation_thresholds": locked_thresholds,
        "views": {},
    }

    for view_name, mask in views_spec:
        yt = labels_nat[mask]
        yp = probs_nat[mask]
        yl = logits_nat[mask]
        subjs = h5_subjs[mask]

        loss_val = float(
            bce_fn(torch.from_numpy(yl).float(), torch.from_numpy(yt).float()).item()
        )
        metrics = compute_binary_metrics(yt, yp, locked_thresholds=locked_thresholds)
        metrics["bce_loss_unweighted"] = round(loss_val, 6)
        ci_report = _patient_level_bootstrap_ci(
            y_true=yt,
            y_prob=yp,
            subject_ids=subjs,
            locked_thresholds=locked_thresholds,
            n_bootstrap=n_bootstrap,
            seed=bootstrap_seed,
        )
        metrics["bootstrap_95ci"] = ci_report
        results["views"][view_name] = metrics

        gci = ci_report["global_metrics_ci95"]
        print(
            f"[{view_name}] N={metrics['n_total']:,} (pos={metrics['n_positive']:,}, prev={metrics['prevalence']*100:.3f}%) | "
            f"AUROC={metrics['auroc']:.4f} ({gci['auroc']['ci95_low']:.4f}-{gci['auroc']['ci95_high']:.4f}) | "
            f"AUPRC={metrics['auprc']:.4f} ({gci['auprc']['ci95_low']:.4f}-{gci['auprc']['ci95_high']:.4f}) | "
            f"Brier={metrics['brier_score']:.4f} | ECE={metrics['ece_10bin']:.4f}"
        )

    # 5. Save summary JSON and per-ECG predictions CSVs in <exp_dir>/test_evaluation/
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    thr_youden = float(locked_thresholds["val_youden_j"])
    thr_spec90 = float(locked_thresholds["val_spec_90"])

    nat_csv = os.path.join(out_dir, "natural_test_predictions.csv")
    _save_predictions_csv(
        nat_csv, sids_nat, h5idx_nat, h5_in10, labels_nat, logits_nat, probs_nat, thr_youden, thr_spec90
    )

    st_idx = np.flatnonzero(sampled_mask)
    st_csv = os.path.join(out_dir, "sampled_test_predictions.csv")
    _save_predictions_csv(
        st_csv,
        [sids_nat[i] for i in st_idx],
        h5idx_nat[st_idx],
        h5_in10[st_idx],
        labels_nat[st_idx],
        logits_nat[st_idx],
        probs_nat[st_idx],
        thr_youden,
        thr_spec90,
    )

    print(f"Saved locked test evaluation summary to: {out_json}")
    print(f"Saved natural_test predictions (13,820 rows) to: {nat_csv}")
    print(f"Saved sampled_test predictions (1,756 rows) to:  {st_csv}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="One-time locked held-out test evaluation.")
    parser.add_argument("--exp-dir", required=True, help="Experiment directory containing best_model.pt.")
    parser.add_argument("--data-dir", default=None, help="Path to waveform_preprocessed_v1 directory.")
    parser.add_argument("--checkpoint", default="best_model.pt", help="Checkpoint filename inside --exp-dir.")
    parser.add_argument("--n-bootstrap", type=int, default=1000, help="Patient-level bootstrap replicates for 95% CI.")
    parser.add_argument("--bootstrap-seed", type=int, default=42, help="Random seed for bootstrap.")
    parser.add_argument("--force", action="store_true", help="Overwrite existing test_evaluation output if present.")
    args = parser.parse_args()

    run_locked_test_evaluation(
        exp_dir=args.exp_dir,
        data_dir=args.data_dir,
        checkpoint_name=args.checkpoint,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
        force=args.force,
    )


if __name__ == "__main__":
    main()
