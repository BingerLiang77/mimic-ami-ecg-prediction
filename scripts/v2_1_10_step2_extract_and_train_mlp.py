#!/usr/bin/env python3
"""
Step 2 & 3: Extract Frozen ECGFounder Embeddings & Train MLP Head on v2 C5 Cohort B 1:10 (hist 0/1/2/>=3)
- Strictly ZERO Test access.
- Matches v2_c5_cohort_b_ecgfounder_frozen_mlp/config.yaml hyperparameters 1:1 for apples-to-apples comparison.
- Evaluates on:
  1. Primary: 1:10 matched Validation set (N=3,311, 301 pos, 9.09% prev)
  2. Apples-to-apples paired comparison on frozen 1:5 Cohort B Val (N=1,799, 301 pos, 16.73% prev)
     against v2_c5_cohort_b_ecgfounder_frozen_mlp/best_val_predictions.npz.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
import random
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = "/Users/bingerliang/antigravity_projects/mimic-ami-ecg-github"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wfdb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

from models.ecgfounder.ecgfounder_checkpoint import (
    EXPECTED_12LEAD_CHECKPOINT_SHA256,
    load_ecgfounder_pretrained_backbone,
)
from models.ecgfounder.ecgfounder_model import ECGFounderAMIMLPModel, ECGFounderMLPHead
from models.ecgfounder.ecgfounder_preprocessing import ECGFounderPreprocessor

BASE_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening"
WFDB_ROOT = "/Users/bingerliang/antigravity_projects/mimic_data/mimic-iv-ecg"
PRETRAINED_CKPT = os.path.join(BASE_DIR, "ecgfounder_upstream/checkpoints/12_lead_ECGFounder.pth")
OUT_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp")
EMB_DIR = os.path.join(OUT_DIR, "embeddings")
os.makedirs(EMB_DIR, exist_ok=True)

REF_1_5_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_ecgfounder_frozen_mlp")
FROZEN_1_5_CSV = os.path.join(BASE_DIR, "v2_cohort_c5_90d/cohort_B_age_sex_count_1_5_train_val.csv")

CONFIG: Dict[str, Any] = {
    "experiment_name": "v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp",
    "seed": 42,
    "in_dim": 1024,
    "hidden_dim": 256,
    "dropout": 0.3,
    "loss": "BCEWithLogitsLoss",
    "pos_weight": 1.0,
    "optimizer": "AdamW",
    "lr": 3e-4,
    "weight_decay": 1e-4,
    "scheduler": "3ep_constant_then_cosine",
    "constant_epochs": 3,
    "eta_min": 3e-6,
    "batch_size": 64,
    "eval_batch_size": 128,
    "grad_clip_norm": 1.0,
    "max_epochs": 30,
    "early_stopping_patience": 7,
    "primary_selection_metric": "val_auprc",
    "encoder_frozen": True,
    "index_ecg_only": True,
    "run_test_after_training": False,
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "mps") and hasattr(torch.mps, "manual_seed"):
        try:
            torch.mps.manual_seed(seed)
        except Exception:
            pass


def interpolate_short_nans(wf_12x5000: np.ndarray) -> np.ndarray:
    if not np.isnan(wf_12x5000).any():
        return wf_12x5000
    out = wf_12x5000.copy()
    x_idx = np.arange(out.shape[1], dtype=np.float64)
    for c in range(out.shape[0]):
        row = out[c]
        nans = np.isnan(row)
        if not nans.any():
            continue
        valid = ~nans
        out[c, nans] = 0.0 if not valid.any() else np.interp(x_idx[nans], x_idx[valid], row[valid]).astype(np.float32)
    return out


_WORKER_PREPROC: ECGFounderPreprocessor | None = None


def _init_worker() -> None:
    global _WORKER_PREPROC
    warnings.filterwarnings("ignore", category=DeprecationWarning)
    _WORKER_PREPROC = ECGFounderPreprocessor()


def _decode_batch(rel_paths: List[str]) -> np.ndarray:
    assert _WORKER_PREPROC is not None
    out = np.empty((len(rel_paths), 12, 5000), dtype=np.float32)
    for i, rp in enumerate(rel_paths):
        rec = wfdb.rdrecord(os.path.join(WFDB_ROOT, rp), physical=True)
        sig = interpolate_short_nans(np.asarray(rec.p_signal, dtype=np.float32).T)
        out[i] = _WORKER_PREPROC(sig, source_fs=int(rec.fs), source_leads=rec.sig_name)
    return out


def select_device() -> Tuple[torch.device, Dict[str, Any]]:
    if torch.cuda.is_available():
        dev = torch.device("cuda:0")
        name = torch.cuda.get_device_name(0)
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        dev = torch.device("mps")
        name = "Apple Silicon MPS"
    else:
        dev = torch.device("cpu")
        name = "CPU"
    return dev, {"torch_version": torch.__version__, "device": str(dev), "gpu_name": name}


def extract_embeddings_for_df(
    name: str,
    df: pd.DataFrame,
    model: ECGFounderAMIMLPModel,
    device: torch.device,
    pool: ProcessPoolExecutor,
    workers: int = 8,
    chunk_size: int = 2048,
    infer_bs: int = 128,
) -> Tuple[np.ndarray, float, str]:
    out_npz = os.path.join(EMB_DIR, f"{name}_embeddings.npz")
    rel_paths = df["wfdb_rel_path"].astype(str).tolist()
    n_total = len(rel_paths)
    t0 = time.perf_counter()
    embs = np.empty((n_total, 1024), dtype=np.float32)
    for c0 in range(0, n_total, chunk_size):
        c1 = min(c0 + chunk_size, n_total)
        sub_paths = rel_paths[c0:c1]
        sub_batches = [sub_paths[i::workers] for i in range(workers)]
        non_empty = [b for b in sub_batches if b]
        parts = list(pool.map(_decode_batch, non_empty))
        wf_chunk = np.empty((len(sub_paths), 12, 5000), dtype=np.float32)
        for bi, part in enumerate(parts):
            wf_chunk[bi::workers] = part
        with torch.inference_mode():
            for i0 in range(0, len(sub_paths), infer_bs):
                i1 = min(i0 + infer_bs, len(sub_paths))
                xb = torch.from_numpy(wf_chunk[i0:i1]).to(device)
                eb = model.backbone(xb).float().cpu().numpy()
                assert np.isfinite(eb).all()
                embs[c0 + i0 : c0 + i1] = eb
        print(f"  [{name}] {c1:,}/{n_total:,} ({c1 / max(time.perf_counter()-t0, 1e-6):.0f} ECG/s)", flush=True)
    np.savez(
        out_npz,
        embeddings=embs,
        labels=df["label"].to_numpy(dtype=np.int64),
        subject_ids=df["subject_id"].astype(str).to_numpy(dtype=object),
        study_ids=df["index_study_id"].astype(str).to_numpy(dtype=object),
    )
    elapsed = round(time.perf_counter() - t0, 2)
    sha = sha256_file(out_npz)
    print(f"[{name} DONE] shape={embs.shape} elapsed={elapsed}s sha={sha[:16]}...", flush=True)
    return embs, elapsed, sha


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 15) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi) if i == n_bins - 1 else (y_prob >= lo) & (y_prob < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, Any]:
    y_pred = (y_prob >= threshold).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "threshold": float(threshold),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (sens + spec)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def select_val_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> Dict[str, float]:
    fpr, tpr, roc_th = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    th_youden = float(roc_th[int(np.argmax(tpr - fpr))])
    spec_ok = np.where(spec >= 0.90)[0]
    th_spec90 = float(roc_th[int(spec_ok[np.argmax(tpr[spec_ok])])]) if len(spec_ok) > 0 else 0.5
    prec, rec, pr_th = precision_recall_curve(y_true, y_prob)
    denom = prec[:-1] + rec[:-1]
    f1_arr = np.where(denom > 0, 2.0 * prec[:-1] * rec[:-1] / denom, 0.0)
    th_f1 = float(pr_th[int(np.argmax(f1_arr))])
    return {"default_0_5": 0.5, "val_youden_j": th_youden, "val_spec_90": th_spec90, "val_max_f1": th_f1}


def bootstrap_ci(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, List[float]]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aurocs = np.empty(n_boot)
    auprcs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([pos_idx[rng.integers(0, len(pos_idx), len(pos_idx))], neg_idx[rng.integers(0, len(neg_idx), len(neg_idx))]])
        aurocs[b] = roc_auc_score(y_true[idx], y_prob[idx])
        auprcs[b] = average_precision_score(y_true[idx], y_prob[idx])
    return {
        "auroc_95ci": [float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))],
        "auprc_95ci": [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))],
    }


def paired_bootstrap_delta(
    y_true: np.ndarray,
    prob_new: np.ndarray,
    prob_ref: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    d_auroc = np.empty(n_boot)
    d_auprc = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([pos_idx[rng.integers(0, len(pos_idx), len(pos_idx))], neg_idx[rng.integers(0, len(neg_idx), len(neg_idx))]])
        yt = y_true[idx]
        d_auroc[b] = roc_auc_score(yt, prob_new[idx]) - roc_auc_score(yt, prob_ref[idx])
        d_auprc[b] = average_precision_score(yt, prob_new[idx]) - average_precision_score(yt, prob_ref[idx])
    return {
        "delta_auroc": float(roc_auc_score(y_true, prob_new) - roc_auc_score(y_true, prob_ref)),
        "delta_auroc_95ci": [float(np.percentile(d_auroc, 2.5)), float(np.percentile(d_auroc, 97.5))],
        "delta_auroc_p_gt_0": float((d_auroc > 0).mean()),
        "delta_auprc": float(average_precision_score(y_true, prob_new) - average_precision_score(y_true, prob_ref)),
        "delta_auprc_95ci": [float(np.percentile(d_auprc, 2.5)), float(np.percentile(d_auprc, 97.5))],
        "delta_auprc_p_gt_0": float((d_auprc > 0).mean()),
    }


def build_lr(ep0: int) -> float:
    if ep0 < CONFIG["constant_epochs"]:
        return CONFIG["lr"]
    t = ep0 - CONFIG["constant_epochs"]
    t_max = CONFIG["max_epochs"] - CONFIG["constant_epochs"]
    return CONFIG["eta_min"] + 0.5 * (CONFIG["lr"] - CONFIG["eta_min"]) * (1.0 + math.cos(math.pi * t / t_max))


@torch.inference_mode()
def predict_array(model: nn.Module, X: np.ndarray, y: np.ndarray, criterion: nn.Module, device: torch.device) -> Tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    ds = TensorDataset(torch.from_numpy(np.array(X, dtype=np.float32, copy=True, order="C")), torch.from_numpy(y.astype(np.float32)))
    loader = DataLoader(ds, batch_size=CONFIG["eval_batch_size"], shuffle=False)
    tot_loss, tot_n = 0.0, 0
    logits_all = []
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        lg = model(xb).squeeze(-1)
        tot_loss += float(criterion(lg, yb).item()) * xb.shape[0]
        tot_n += xb.shape[0]
        logits_all.append(lg.cpu().numpy())
    logits = np.concatenate(logits_all).astype(np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    return tot_loss / tot_n, probs, logits


def main() -> None:
    t_all = time.perf_counter()
    set_all_seeds(CONFIG["seed"])
    device, dev_info = select_device()
    print(f"[DEVICE] {json.dumps(dev_info)}", flush=True)

    # 1. Load 1:10 cohort + frozen 1:5 Cohort B Val for apples-to-apples comparison
    full_1_10 = pd.read_csv(os.path.join(OUT_DIR, "cohort_b_1_10_hist0123p_train_val.csv"))
    tr_df = full_1_10[full_1_10["split"] == "train"].reset_index(drop=True)
    va_df = full_1_10[full_1_10["split"] == "val"].reset_index(drop=True)

    cb_1_5 = pd.read_csv(FROZEN_1_5_CSV)
    va_1_5_df = cb_1_5[cb_1_5["split"] == "val"].reset_index(drop=True)
    va_1_5_df["wfdb_rel_path"] = [
        f"files/p{str(int(s))[:4]}/p{int(s)}/s{int(st)}/{int(st)}"
        for s, st in zip(va_1_5_df["subject_id"], va_1_5_df["index_study_id"])
    ]

    # Strict zero patient overlap check
    assert len(set(tr_df["subject_id"]) & set(va_df["subject_id"])) == 0
    assert len(set(tr_df["subject_id"]) & set(va_1_5_df["subject_id"])) == 0

    # 2. Extract frozen ECGFounder 1024-d embeddings
    backbone_wrapper = ECGFounderAMIMLPModel(mode="frozen_backbone", mlp_hidden_dim=256, mlp_dropout=0.3)
    load_rep = load_ecgfounder_pretrained_backbone(backbone_wrapper, PRETRAINED_CKPT, verify_sha256=True, device=device)
    backbone_wrapper.eval()
    print(f"[BACKBONE] Bit-verified 12_lead_ECGFounder.pth ({load_rep['backbone_tensors_loaded']} tensors)", flush=True)

    with ProcessPoolExecutor(max_workers=8, initializer=_init_worker) as pool:
        X_tr, t_tr, sha_tr = extract_embeddings_for_df("train_1_10", tr_df, backbone_wrapper, device, pool)
        X_va, t_va, sha_va = extract_embeddings_for_df("val_1_10", va_df, backbone_wrapper, device, pool)
        X_va_1_5, t_va15, sha_va15 = extract_embeddings_for_df("val_1_5_ref", va_1_5_df, backbone_wrapper, device, pool)

    y_tr = tr_df["label"].to_numpy(dtype=np.int64)
    y_va = va_df["label"].to_numpy(dtype=np.int64)
    y_va_1_5 = va_1_5_df["label"].to_numpy(dtype=np.int64)

    # 3. Train MLP head (exact match to 1:5 Frozen ECGFounder + MLP config)
    set_all_seeds(CONFIG["seed"])
    head = ECGFounderMLPHead(in_dim=1024, hidden_dim=256, dropout=0.3).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([CONFIG["pos_weight"]], device=device))
    optimizer = torch.optim.AdamW(head.parameters(), lr=CONFIG["lr"], weight_decay=CONFIG["weight_decay"])

    g = torch.Generator().manual_seed(CONFIG["seed"])
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(np.array(X_tr, dtype=np.float32, copy=True, order="C")), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=CONFIG["batch_size"],
        shuffle=True,
        generator=g,
    )

    best_auprc = -1.0
    best_auroc = -1.0
    best_ep = -1
    best_state = None
    best_val_prob = None
    best_val_logit = None
    best_val_loss = None
    no_improve = 0
    history = []

    t_train0 = time.perf_counter()
    for ep0 in range(CONFIG["max_epochs"]):
        ep = ep0 + 1
        ep_t0 = time.perf_counter()
        lr = build_lr(ep0)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        head.train()
        tr_loss_sum, tr_n = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            lg = head(xb).squeeze(-1)
            loss = criterion(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), CONFIG["grad_clip_norm"])
            optimizer.step()
            tr_loss_sum += float(loss.item()) * xb.shape[0]
            tr_n += xb.shape[0]
        tr_loss = tr_loss_sum / tr_n

        va_loss, va_prob, va_logit = predict_array(head, X_va, y_va, criterion, device)
        va_auprc = float(average_precision_score(y_va, va_prob))
        va_auroc = float(roc_auc_score(y_va, va_prob))
        va_brier = float(brier_score_loss(y_va, va_prob))
        va_ece = compute_ece(y_va, va_prob, 15)

        improved = va_auprc > best_auprc
        if improved:
            best_auprc = va_auprc
            best_auroc = va_auroc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}
            best_val_prob = va_prob
            best_val_logit = va_logit
            best_val_loss = va_loss
            no_improve = 0
        else:
            no_improve += 1

        history.append(
            {
                "epoch": ep,
                "lr": lr,
                "train_loss": tr_loss,
                "val_loss": va_loss,
                "val_auprc": va_auprc,
                "val_auroc": va_auroc,
                "val_brier": va_brier,
                "val_ece": va_ece,
                "epoch_time_sec": round(time.perf_counter() - ep_t0, 3),
                "is_best": improved,
            }
        )
        print(
            f"[Ep {ep:02d}/30] lr={lr:.2e} tr_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
            f"val_auprc={va_auprc:.4f} val_auroc={va_auroc:.4f}{' *BEST*' if improved else ''}",
            flush=True,
        )
        if no_improve >= CONFIG["early_stopping_patience"]:
            print(f"[EARLY STOP] Stopped at Ep {ep}.", flush=True)
            break

    train_sec = round(time.perf_counter() - t_train0, 2)
    assert best_state is not None and best_val_prob is not None and best_val_logit is not None

    log_df = pd.DataFrame(history)
    log_df.to_csv(os.path.join(OUT_DIR, "training_log.csv"), index=False)

    # Save best_model.pt
    val_ths = select_val_thresholds(y_va, best_val_prob)
    torch.save(
        {
            "config": CONFIG,
            "best_epoch": int(best_ep),
            "stopped_epoch": int(len(history)),
            "best_val_1_10_auprc": float(best_auprc),
            "best_val_1_10_auroc": float(best_auroc),
            "val_1_10_thresholds": val_ths,
            "backbone_sha256": EXPECTED_12LEAD_CHECKPOINT_SHA256,
            "head_state_dict": best_state,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        os.path.join(OUT_DIR, "best_model.pt"),
    )

    np.savez_compressed(
        os.path.join(OUT_DIR, "best_val_1_10_predictions.npz"),
        study_id=va_df["index_study_id"].astype(str).to_numpy(),
        subject_id=va_df["subject_id"].astype(str).to_numpy(),
        y_true=y_va,
        y_prob=best_val_prob.astype(np.float32),
        y_logit=best_val_logit.astype(np.float32),
    )

    ci_1_10 = bootstrap_ci(y_va, best_val_prob, n_boot=2000, seed=42)
    val_1_10_metrics = {
        "split": "val_1_10_hist0123p",
        "best_epoch": int(best_ep),
        "n_ecgs": int(len(y_va)),
        "n_pos": int(y_va.sum()),
        "n_neg": int((y_va == 0).sum()),
        "prevalence": float(y_va.mean()),
        "loss": float(best_val_loss),
        "auroc": float(best_auroc),
        "auroc_95ci": ci_1_10["auroc_95ci"],
        "auprc": float(best_auprc),
        "auprc_95ci": ci_1_10["auprc_95ci"],
        "auprc_lift_over_prevalence": float(best_auprc / y_va.mean()),
        "brier": float(brier_score_loss(y_va, best_val_prob)),
        "ece_15bins": compute_ece(y_va, best_val_prob, 15),
        "operating_points": {k: metrics_at_threshold(y_va, best_val_prob, th) for k, th in val_ths.items()},
    }
    with open(os.path.join(OUT_DIR, "validation_metrics_1_10.json"), "w") as f:
        json.dump(val_1_10_metrics, f, indent=2)

    # 4. Apples-to-apples comparison on frozen 1:5 Cohort B Val (N=1,799)
    head.load_state_dict(best_state)
    loss_1_5, prob_1_5, logit_1_5 = predict_array(head, X_va_1_5, y_va_1_5, criterion, device)

    # Load reference 1:5 Frozen ECGFounder + MLP predictions on exact same 1,799 Val ECGs
    ref_npz = np.load(os.path.join(REF_1_5_DIR, "best_val_predictions.npz"), allow_pickle=True)
    ref_keys = list(ref_npz.keys())
    ref_prob = np.asarray(ref_npz["y_prob"] if "y_prob" in ref_keys else ref_npz["probs"], dtype=np.float64)
    ref_y = np.asarray(ref_npz["y_true"] if "y_true" in ref_keys else ref_npz["labels"], dtype=np.int64)

    # Align by study_id if present, else verify identical order
    if "study_id" in ref_keys or "index_study_id" in ref_keys:
        rk = "study_id" if "study_id" in ref_keys else "index_study_id"
        ref_sids = np.asarray(ref_npz[rk], dtype=str)
        cur_sids = va_1_5_df["index_study_id"].astype(str).to_numpy()
        if not np.array_equal(ref_sids, cur_sids):
            rmap = dict(zip(ref_sids, ref_prob))
            ref_prob = np.array([rmap[s] for s in cur_sids], dtype=np.float64)
    else:
        assert np.array_equal(ref_y, y_va_1_5)

    paired = paired_bootstrap_delta(y_va_1_5, prob_1_5, ref_prob, n_boot=2000, seed=42)
    ci_new_1_5 = bootstrap_ci(y_va_1_5, prob_1_5, n_boot=2000, seed=42)
    comp_1_5 = {
        "evaluation_set": "frozen_cohort_B_1_5_val (N=1,799, 301 pos, 16.73% prev)",
        "new_1_10_trained_model": {
            "auroc": float(roc_auc_score(y_va_1_5, prob_1_5)),
            "auroc_95ci": ci_new_1_5["auroc_95ci"],
            "auprc": float(average_precision_score(y_va_1_5, prob_1_5)),
            "auprc_95ci": ci_new_1_5["auprc_95ci"],
            "brier": float(brier_score_loss(y_va_1_5, prob_1_5)),
            "ece_15bins": compute_ece(y_va_1_5, prob_1_5, 15),
        },
        "ref_1_5_trained_model": {
            "auroc": float(roc_auc_score(y_va_1_5, ref_prob)),
            "auprc": float(average_precision_score(y_va_1_5, ref_prob)),
            "brier": float(brier_score_loss(y_va_1_5, ref_prob)),
            "ece_15bins": compute_ece(y_va_1_5, ref_prob, 15),
        },
        "paired_bootstrap_new_minus_ref_2000": paired,
    }
    with open(os.path.join(OUT_DIR, "comparison_on_frozen_1_5_val.json"), "w") as f:
        json.dump(comp_1_5, f, indent=2)

    # Plot training curves
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), dpi=150)
    axes[0].plot(log_df["epoch"], log_df["train_loss"], marker="o", ms=4, label="Train Loss (1:10)")
    axes[0].plot(log_df["epoch"], log_df["val_loss"], marker="s", ms=4, label="Val Loss (1:10)")
    axes[0].axvline(best_ep, color="crimson", ls="--", alpha=0.7)
    axes[0].set_title("Loss"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].plot(log_df["epoch"], log_df["val_auprc"], marker="o", ms=4, color="darkorange")
    axes[1].axvline(best_ep, color="crimson", ls="--", alpha=0.7, label=f"Best Ep {best_ep}")
    axes[1].set_title("Val 1:10 AUPRC"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    axes[2].plot(log_df["epoch"], log_df["val_auroc"], marker="o", ms=4, color="steelblue")
    axes[2].axvline(best_ep, color="crimson", ls="--", alpha=0.7, label=f"Best Ep {best_ep}")
    axes[2].set_title("Val 1:10 AUROC"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    fig.suptitle("v2 C5 Cohort B 1:10 (hist 0/1/2/>=3) — Frozen ECGFounder + MLP", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "training_curves.png"), bbox_inches="tight")
    plt.close(fig)

    runtime_diag = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "device_info": dev_info,
        "extract_sec": {"train_1_10": t_tr, "val_1_10": t_va, "val_1_5_ref": t_va15},
        "mlp_training_sec": train_sec,
        "total_sec": round(time.perf_counter() - t_all, 2),
        "best_epoch": int(best_ep),
        "stopped_epoch": int(len(history)),
    }
    with open(os.path.join(OUT_DIR, "runtime_diagnostics.json"), "w") as f:
        json.dump(runtime_diag, f, indent=2)

    print("\n=== PRIMARY VAL 1:10 (N=3,311, prev=9.09%) ===")
    print(json.dumps(val_1_10_metrics, indent=2))
    print("\n=== APPLES-TO-APPLES ON FROZEN 1:5 VAL (N=1,799, prev=16.73%) ===")
    print(json.dumps(comp_1_5, indent=2))


if __name__ == "__main__":
    main()
