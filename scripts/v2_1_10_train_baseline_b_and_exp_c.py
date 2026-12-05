#!/usr/bin/env python3
"""
Train v2 Cohort B 1:10 — Baseline B (Index + Count) and Experiment C (M6 Temporal Top-5
Index-Query 8-Head Cross-Attention + Count) on Frozen ECGFounder 1024-d Embeddings.

- Strictly uses config.yaml without modifying hyperparameters.
- Reuses Baseline A (best_model.pt Ep 10 / best_val_1_10_predictions.npz) without retraining.
- Runs 2,000-replicate patient-level paired bootstrap comparisons on identical Validation set (N=3,311).
- Strictly ZERO Test access.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

CUR_DIR = os.path.dirname(os.path.abspath(__file__))
if CUR_DIR not in sys.path:
    sys.path.insert(0, CUR_DIR)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, TensorDataset

from cross_attention_models import (  # noqa: E402
    BaselineBIndexCountHead,
    ExperimentCM6CrossAttentionHead,
    count_parameters,
)
from dataset import HistoryCountStandardizer  # noqa: E402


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


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, th: float) -> Dict[str, Any]:
    y_pred = (y_prob >= th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "threshold": float(th),
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (sens + spec)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def full_val_metrics(y_true: np.ndarray, y_prob: np.ndarray, n_boot: int = 2000, seed: int = 42) -> Dict[str, Any]:
    fpr, tpr, roc_th = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    th_youden = float(roc_th[int(np.argmax(tpr - fpr))])
    spec_ok = np.where(spec >= 0.90)[0]
    th_spec90 = float(roc_th[int(spec_ok[np.argmax(tpr[spec_ok])])]) if len(spec_ok) > 0 else 0.5
    prec, rec, pr_th = precision_recall_curve(y_true, y_prob)
    denom = prec[:-1] + rec[:-1]
    th_f1 = float(pr_th[int(np.argmax(np.where(denom > 0, 2.0 * prec[:-1] * rec[:-1] / denom, 0.0)))])

    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    aurocs = np.empty(n_boot)
    auprcs = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([
            pos_idx[rng.integers(0, len(pos_idx), len(pos_idx))],
            neg_idx[rng.integers(0, len(neg_idx), len(neg_idx))],
        ])
        aurocs[b] = roc_auc_score(y_true[idx], y_prob[idx])
        auprcs[b] = average_precision_score(y_true[idx], y_prob[idx])

    auroc = float(roc_auc_score(y_true, y_prob))
    auprc = float(average_precision_score(y_true, y_prob))
    prev = float(y_true.mean())
    return {
        "n_ecgs": int(len(y_true)),
        "n_pos": int(y_true.sum()),
        "n_neg": int((y_true == 0).sum()),
        "prevalence": prev,
        "auroc": auroc,
        "auroc_95ci": [float(np.percentile(aurocs, 2.5)), float(np.percentile(aurocs, 97.5))],
        "auprc": auprc,
        "auprc_95ci": [float(np.percentile(auprcs, 2.5)), float(np.percentile(auprcs, 97.5))],
        "auprc_lift_over_prevalence": float(auprc / prev),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "ece_15bins": compute_ece(y_true, y_prob, 15),
        "operating_points": {
            "val_youden_j": metrics_at_threshold(y_true, y_prob, th_youden),
            "val_spec_90": metrics_at_threshold(y_true, y_prob, th_spec90),
            "val_max_f1": metrics_at_threshold(y_true, y_prob, th_f1),
            "default_0_5": metrics_at_threshold(y_true, y_prob, 0.5),
        },
    }


def paired_bootstrap_compare(
    y_true: np.ndarray,
    prob_a: np.ndarray,
    prob_b: np.ndarray,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Patient-level stratified paired bootstrap: returns (prob_a - prob_b)."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    d_auroc = np.empty(n_boot)
    d_auprc = np.empty(n_boot)
    for b in range(n_boot):
        idx = np.concatenate([
            pos_idx[rng.integers(0, len(pos_idx), len(pos_idx))],
            neg_idx[rng.integers(0, len(neg_idx), len(neg_idx))],
        ])
        yt = y_true[idx]
        d_auroc[b] = roc_auc_score(yt, prob_a[idx]) - roc_auc_score(yt, prob_b[idx])
        d_auprc[b] = average_precision_score(yt, prob_a[idx]) - average_precision_score(yt, prob_b[idx])
    return {
        "n_boot": n_boot,
        "delta_auroc": float(roc_auc_score(y_true, prob_a) - roc_auc_score(y_true, prob_b)),
        "delta_auroc_95ci": [float(np.percentile(d_auroc, 2.5)), float(np.percentile(d_auroc, 97.5))],
        "delta_auroc_p_gt_0": float((d_auroc > 0).mean()),
        "delta_auprc": float(average_precision_score(y_true, prob_a) - average_precision_score(y_true, prob_b)),
        "delta_auprc_95ci": [float(np.percentile(d_auprc, 2.5)), float(np.percentile(d_auprc, 97.5))],
        "delta_auprc_p_gt_0": float((d_auprc > 0).mean()),
    }


def build_lr(ep0: int, tr_cfg: Dict[str, Any]) -> float:
    base_lr = float(tr_cfg["learning_rate"])
    eta_min = float(tr_cfg["eta_min"])
    const_ep = int(tr_cfg["constant_epochs"])
    max_ep = int(tr_cfg["max_epochs"])
    if ep0 < const_ep:
        return base_lr
    t = ep0 - const_ep
    t_max = max_ep - const_ep
    return eta_min + 0.5 * (base_lr - eta_min) * (1.0 + math.cos(math.pi * t / t_max))


def load_assembled_split(
    split: str,
    pat_df: pd.DataFrame,
    index_npz_path: str,
    hist_npz_path: str,
    stdz: HistoryCountStandardizer,
) -> Dict[str, np.ndarray]:
    sub_pat = pat_df[pat_df["split"] == split].reset_index(drop=True)
    idx_npz = np.load(index_npz_path, allow_pickle=True)
    X_idx = np.array(idx_npz["embeddings"], dtype=np.float32, copy=True, order="C")
    y = np.array(idx_npz["labels"], dtype=np.int64, copy=True)
    sids = np.array(idx_npz["study_ids"], dtype=str, copy=True)
    subjs = np.array(idx_npz["subject_ids"], dtype=str, copy=True)

    assert np.array_equal(sids, sub_pat["index_study_id"].astype(str).to_numpy())
    assert np.array_equal(subjs, sub_pat["subject_id"].astype(str).to_numpy())
    assert np.array_equal(y, sub_pat["label"].to_numpy(dtype=np.int64))
    assert np.isfinite(X_idx).all()

    h_npz = np.load(hist_npz_path, allow_pickle=True)
    h_embs = np.array(h_npz["embeddings"], dtype=np.float32, copy=True)
    h_idx_sids = np.array(h_npz["index_study_ids"], dtype=str, copy=True)
    h_days = np.array(h_npz["days_before_index"], dtype=np.float32, copy=True)
    h_ranks = np.array(h_npz["history_ranks"], dtype=np.int64, copy=True)
    assert np.isfinite(h_embs).all() and ((h_days > 0.0) & (h_days <= 365.0)).all()

    # Map index_study_id -> row index in sub_pat
    sid_to_row = {s: i for i, s in enumerate(sids.tolist())}
    n_pat = len(sub_pat)
    hist_tensor = np.zeros((n_pat, 5, 1024), dtype=np.float32)
    days_tensor = np.zeros((n_pat, 5), dtype=np.float32)
    mask_tensor = np.zeros((n_pat, 5), dtype=np.bool_)

    assigned_cnt = np.zeros(n_pat, dtype=np.int64)
    for i in range(len(h_embs)):
        pi = sid_to_row[h_idx_sids[i]]
        rk = int(h_ranks[i]) - 1  # 0..4
        assert 0 <= rk < 5 and not mask_tensor[pi, rk]
        hist_tensor[pi, rk] = h_embs[i]
        days_tensor[pi, rk] = h_days[i]
        mask_tensor[pi, rk] = True
        assigned_cnt[pi] += 1

    sel_cnt = sub_pat["selected_history_count"].to_numpy(dtype=np.int64)
    orig_cnt = sub_pat["original_historical_count"].to_numpy(dtype=np.int64)
    assert np.array_equal(assigned_cnt, sel_cnt), f"{split}: assembled history count mismatch!"
    assert int(mask_tensor.sum()) == len(h_embs), f"{split}: unmapped historical embeddings!"

    count_z = np.array([stdz.transform_scalar(c) for c in orig_cnt], dtype=np.float32)
    return {
        "X_idx": X_idx,
        "X_hist": hist_tensor,
        "hist_days": days_tensor,
        "hist_mask": mask_tensor,
        "count_z": count_z,
        "y": y,
        "study_ids": sids,
        "subject_ids": subjs,
        "selected_history_count": sel_cnt,
        "original_historical_count": orig_cnt,
    }


def train_model(
    name: str,
    model: nn.Module,
    tr_data: Dict[str, np.ndarray],
    va_data: Dict[str, np.ndarray],
    tr_cfg: Dict[str, Any],
    device: torch.device,
    is_cross_attn: bool,
) -> Dict[str, Any]:
    set_all_seeds(int(tr_cfg["seed"]))
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([float(tr_cfg["pos_weight"])], device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tr_cfg["learning_rate"]),
        weight_decay=float(tr_cfg["weight_decay"]),
    )

    if is_cross_attn:
        tr_ds = TensorDataset(
            torch.from_numpy(tr_data["X_idx"]),
            torch.from_numpy(tr_data["X_hist"]),
            torch.from_numpy(tr_data["hist_days"]),
            torch.from_numpy(tr_data["hist_mask"]),
            torch.from_numpy(tr_data["count_z"]),
            torch.from_numpy(tr_data["y"].astype(np.float32)),
        )
        va_ds = TensorDataset(
            torch.from_numpy(va_data["X_idx"]),
            torch.from_numpy(va_data["X_hist"]),
            torch.from_numpy(va_data["hist_days"]),
            torch.from_numpy(va_data["hist_mask"]),
            torch.from_numpy(va_data["count_z"]),
            torch.from_numpy(va_data["y"].astype(np.float32)),
        )
    else:
        tr_ds = TensorDataset(
            torch.from_numpy(tr_data["X_idx"]),
            torch.from_numpy(tr_data["count_z"]),
            torch.from_numpy(tr_data["y"].astype(np.float32)),
        )
        va_ds = TensorDataset(
            torch.from_numpy(va_data["X_idx"]),
            torch.from_numpy(va_data["count_z"]),
            torch.from_numpy(va_data["y"].astype(np.float32)),
        )

    g = torch.Generator().manual_seed(int(tr_cfg["seed"]))
    tr_loader = DataLoader(tr_ds, batch_size=int(tr_cfg["batch_size"]), shuffle=True, generator=g)
    va_loader = DataLoader(va_ds, batch_size=int(tr_cfg["eval_batch_size"]), shuffle=False)

    best_auprc = -1.0
    best_auroc = -1.0
    best_ep = -1
    best_state = None
    best_val_prob = None
    best_val_logit = None
    best_val_loss = None
    best_tr_loss = None
    no_improve = 0
    history: List[Dict[str, Any]] = []

    t0 = time.perf_counter()
    max_epochs = int(tr_cfg["max_epochs"])
    patience = int(tr_cfg["early_stopping_patience"])

    for ep0 in range(max_epochs):
        ep = ep0 + 1
        ep_t0 = time.perf_counter()
        lr = build_lr(ep0, tr_cfg)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for batch in tr_loader:
            optimizer.zero_grad(set_to_none=True)
            if is_cross_attn:
                zi, zh, hd, hm, cz, yb = [x.to(device) for x in batch]
                lg = model(zi, zh, hd, hm, cz)
            else:
                zi, cz, yb = [x.to(device) for x in batch]
                lg = model(zi, cz)
            loss = criterion(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tr_cfg["max_grad_norm"]))
            optimizer.step()
            bs = yb.shape[0]
            tr_loss_sum += float(loss.item()) * bs
            tr_n += bs
        tr_loss = tr_loss_sum / tr_n

        model.eval()
        va_loss_sum, va_n = 0.0, 0
        va_logits_list = []
        with torch.inference_mode():
            for batch in va_loader:
                if is_cross_attn:
                    zi, zh, hd, hm, cz, yb = [x.to(device) for x in batch]
                    lg = model(zi, zh, hd, hm, cz)
                else:
                    zi, cz, yb = [x.to(device) for x in batch]
                    lg = model(zi, cz)
                bs = yb.shape[0]
                va_loss_sum += float(criterion(lg, yb).item()) * bs
                va_n += bs
                va_logits_list.append(lg.cpu().numpy())

        va_loss = va_loss_sum / va_n
        va_logits = np.concatenate(va_logits_list).astype(np.float64)
        va_probs = 1.0 / (1.0 + np.exp(-np.clip(va_logits, -50.0, 50.0)))
        va_y = va_data["y"]
        va_auprc = float(average_precision_score(va_y, va_probs))
        va_auroc = float(roc_auc_score(va_y, va_probs))
        va_brier = float(brier_score_loss(va_y, va_probs))
        va_ece = compute_ece(va_y, va_probs, 15)

        improved = va_auprc > best_auprc
        if improved:
            best_auprc = va_auprc
            best_auroc = va_auroc
            best_ep = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_prob = va_probs
            best_val_logit = va_logits
            best_val_loss = va_loss
            best_tr_loss = tr_loss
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
            f"[{name} Ep {ep:02d}/{max_epochs}] lr={lr:.2e} tr_loss={tr_loss:.4f} val_loss={va_loss:.4f} "
            f"val_auprc={va_auprc:.4f} val_auroc={va_auroc:.4f}{' *BEST*' if improved else ''}",
            flush=True,
        )
        if no_improve >= patience:
            print(f"[{name} EARLY STOP] No val_auprc improvement for {patience} epochs. Stopped at Ep {ep}.", flush=True)
            break

    elapsed = round(time.perf_counter() - t0, 2)
    assert best_state is not None and best_val_prob is not None and best_val_logit is not None
    return {
        "best_epoch": int(best_ep),
        "stopped_epoch": int(len(history)),
        "best_train_loss": float(best_tr_loss),
        "best_val_loss": float(best_val_loss),
        "best_val_auprc": float(best_auprc),
        "best_val_auroc": float(best_auroc),
        "train_elapsed_sec": elapsed,
        "state_dict": best_state,
        "val_prob": best_val_prob,
        "val_logit": best_val_logit,
        "history": history,
    }


def main() -> None:
    t_all = time.perf_counter()
    with open(os.path.join(CUR_DIR, "config.yaml"), "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device} (torch {torch.__version__})", flush=True)

    # 1. Verify historical embeddings cache provenance & SHA-256
    emb_dir = os.path.join(CUR_DIR, "embeddings")
    with open(os.path.join(emb_dir, "history_embeddings_metadata.json"), "r") as f:
        h_meta = json.load(f)
    assert h_meta["checkpoint_sha256"] == cfg["encoder"]["expected_sha256"]
    assert h_meta["total_historical_ecgs"] == 53760
    for sp in ("train", "val"):
        assert sha256_file(h_meta["splits"][sp]["npz_path"]) == h_meta["splits"][sp]["sha256"]
    print("[CACHE] Verified historical embeddings SHA-256 & provenance.", flush=True)

    # 2. Load manifests & fit Train-only HistoryCountStandardizer
    pat_df = pd.read_parquet(cfg["data"]["m6_patient_manifest"])
    assert set(pat_df["split"].unique()) == {"train", "val"}
    tr_counts = pat_df.loc[pat_df["split"] == "train", "original_historical_count"].to_numpy()
    stdz = HistoryCountStandardizer.fit_from_train_counts(tr_counts)
    print(f"[COUNT STDZ] {json.dumps(stdz.to_dict())}", flush=True)

    tr_data = load_assembled_split(
        "train",
        pat_df,
        cfg["data"]["cached_index_train_embeddings"],
        h_meta["splits"]["train"]["npz_path"],
        stdz,
    )
    va_data = load_assembled_split(
        "val",
        pat_df,
        cfg["data"]["cached_index_val_embeddings"],
        h_meta["splits"]["val"]["npz_path"],
        stdz,
    )
    assert len(set(tr_data["subject_ids"].tolist()) & set(va_data["subject_ids"].tolist())) == 0
    print(f"[DATA] Train={len(tr_data['y']):,d}, Val={len(va_data['y']):,d} (zero patient overlap verified)", flush=True)

    # 3. Load existing Baseline A predictions without retraining
    base_a_pred_path = os.path.join(cfg["experiment"]["branch_dir"], "best_val_1_10_predictions.npz")
    base_a_npz = np.load(base_a_pred_path, allow_pickle=True)
    assert np.array_equal(np.asarray(base_a_npz["study_id"], dtype=str), va_data["study_ids"])
    assert np.array_equal(np.asarray(base_a_npz["subject_id"], dtype=str), va_data["subject_ids"])
    assert np.array_equal(np.asarray(base_a_npz["y_true"], dtype=np.int64), va_data["y"])
    prob_a = np.asarray(base_a_npz["y_prob"], dtype=np.float64)
    metrics_a = full_val_metrics(va_data["y"], prob_a, n_boot=2000, seed=42)
    print(f"[Baseline A REUSED] Val AUROC={metrics_a['auroc']:.4f}, Val AUPRC={metrics_a['auprc']:.4f}", flush=True)

    # 4. Train Baseline B (Index + Count)
    tr_cfg = cfg["training"]
    b_cfg = cfg["models"]["baseline_b_index_plus_count"]
    model_b = BaselineBIndexCountHead(
        embed_dim=int(b_cfg["embed_dim"]),
        hidden_dim=int(b_cfg["mlp_hidden_dim"]),
        dropout=float(b_cfg["mlp_dropout"]),
    )
    res_b = train_model("Baseline_B", model_b, tr_data, va_data, tr_cfg, device, is_cross_attn=False)
    pd.DataFrame(res_b["history"]).to_csv(os.path.join(CUR_DIR, "baseline_b_training_log.csv"), index=False)
    torch.save(
        {
            "model_name": "baseline_b_index_plus_count",
            "config": cfg,
            "count_standardizer": stdz.to_dict(),
            "best_epoch": res_b["best_epoch"],
            "stopped_epoch": res_b["stopped_epoch"],
            "best_val_auprc": res_b["best_val_auprc"],
            "best_val_auroc": res_b["best_val_auroc"],
            "backbone_sha256": cfg["encoder"]["expected_sha256"],
            "state_dict": res_b["state_dict"],
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        os.path.join(CUR_DIR, "baseline_b_best_model.pt"),
    )
    np.savez_compressed(
        os.path.join(CUR_DIR, "baseline_b_val_predictions.npz"),
        study_id=va_data["study_ids"],
        subject_id=va_data["subject_ids"],
        y_true=va_data["y"],
        y_prob=res_b["val_prob"].astype(np.float32),
        y_logit=res_b["val_logit"].astype(np.float32),
    )
    metrics_b = full_val_metrics(va_data["y"], res_b["val_prob"], n_boot=2000, seed=42)
    metrics_b.update(
        {
            "best_epoch": res_b["best_epoch"],
            "stopped_epoch": res_b["stopped_epoch"],
            "best_train_loss": res_b["best_train_loss"],
            "best_val_loss": res_b["best_val_loss"],
            "train_elapsed_sec": res_b["train_elapsed_sec"],
            "trainable_params": count_parameters(model_b)[1],
        }
    )

    # 5. Train Experiment C (M6 Temporal Top-5 8-Head Cross-Attention + Count)
    c_cfg = cfg["models"]["experiment_c_cross_attention_plus_count"]
    model_c = ExperimentCM6CrossAttentionHead(
        embed_dim=int(c_cfg["embed_dim"]),
        time_hidden_dim=int(c_cfg["time_hidden_dim"]),
        attn_num_heads=int(c_cfg["attn_num_heads"]),
        attn_dropout=float(c_cfg["attn_dropout"]),
        classifier_hidden_dim=int(c_cfg["mlp_hidden_dim"]),
        classifier_dropout=float(c_cfg["mlp_dropout"]),
        use_history_count=bool(c_cfg["use_history_count"]),
    )
    res_c = train_model("Experiment_C", model_c, tr_data, va_data, tr_cfg, device, is_cross_attn=True)
    pd.DataFrame(res_c["history"]).to_csv(os.path.join(CUR_DIR, "experiment_c_training_log.csv"), index=False)
    torch.save(
        {
            "model_name": "experiment_c_m6_cross_attention_plus_count",
            "config": cfg,
            "count_standardizer": stdz.to_dict(),
            "best_epoch": res_c["best_epoch"],
            "stopped_epoch": res_c["stopped_epoch"],
            "best_val_auprc": res_c["best_val_auprc"],
            "best_val_auroc": res_c["best_val_auroc"],
            "backbone_sha256": cfg["encoder"]["expected_sha256"],
            "state_dict": res_c["state_dict"],
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        },
        os.path.join(CUR_DIR, "experiment_c_best_model.pt"),
    )
    np.savez_compressed(
        os.path.join(CUR_DIR, "experiment_c_val_predictions.npz"),
        study_id=va_data["study_ids"],
        subject_id=va_data["subject_ids"],
        y_true=va_data["y"],
        y_prob=res_c["val_prob"].astype(np.float32),
        y_logit=res_c["val_logit"].astype(np.float32),
    )
    metrics_c = full_val_metrics(va_data["y"], res_c["val_prob"], n_boot=2000, seed=42)
    metrics_c.update(
        {
            "best_epoch": res_c["best_epoch"],
            "stopped_epoch": res_c["stopped_epoch"],
            "best_train_loss": res_c["best_train_loss"],
            "best_val_loss": res_c["best_val_loss"],
            "train_elapsed_sec": res_c["train_elapsed_sec"],
            "trainable_params": count_parameters(model_c)[1],
        }
    )

    # 6. Patient-level paired bootstrap comparisons (2,000 replicates, identical N=3,311 Val set)
    y_va = va_data["y"]
    prob_b = res_b["val_prob"]
    prob_c = res_c["val_prob"]
    paired = {
        "evaluation_cohort": "v2_c5_cohort_b_1_10_val (N=3,311 unique patients, 301 pos, 9.09% prev)",
        "experiment_c_minus_baseline_a": paired_bootstrap_compare(y_va, prob_c, prob_a, n_boot=2000, seed=42),
        "experiment_c_minus_baseline_b": paired_bootstrap_compare(y_va, prob_c, prob_b, n_boot=2000, seed=42),
        "baseline_b_minus_baseline_a": paired_bootstrap_compare(y_va, prob_b, prob_a, n_boot=2000, seed=42),
    }

    # Stratified diagnostic breakdown by selected_history_count
    sel_k = va_data["selected_history_count"]
    strata_diag = {}
    for lbl, mask in [
        ("H0", sel_k == 0),
        ("H1_2", (sel_k >= 1) & (sel_k <= 2)),
        ("H3_4", (sel_k >= 3) & (sel_k <= 4)),
        ("H5", sel_k == 5),
        ("H_ge_1", sel_k >= 1),
    ]:
        yt = y_va[mask]
        strata_diag[lbl] = {
            "n_patients": int(mask.sum()),
            "n_pos": int(yt.sum()),
            "prevalence": round(float(yt.mean()), 4),
            "baseline_a_auroc": round(float(roc_auc_score(yt, prob_a[mask])), 4),
            "baseline_b_auroc": round(float(roc_auc_score(yt, prob_b[mask])), 4),
            "experiment_c_auroc": round(float(roc_auc_score(yt, prob_c[mask])), 4),
            "baseline_a_auprc": round(float(average_precision_score(yt, prob_a[mask])), 4),
            "baseline_b_auprc": round(float(average_precision_score(yt, prob_b[mask])), 4),
            "experiment_c_auprc": round(float(average_precision_score(yt, prob_c[mask])), 4),
        }

    val_summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "test_accessed": False,
        "count_standardizer": stdz.to_dict(),
        "baseline_a_reused_ep10": metrics_a,
        "baseline_b_index_plus_count": metrics_b,
        "experiment_c_m6_cross_attention_plus_count": metrics_c,
        "history_count_stratified_val": strata_diag,
        "total_script_sec": round(time.perf_counter() - t_all, 2),
    }
    with open(os.path.join(CUR_DIR, "validation_metrics_all.json"), "w") as f:
        json.dump(val_summary, f, indent=2)
    with open(os.path.join(CUR_DIR, "paired_bootstrap_comparisons.json"), "w") as f:
        json.dump(paired, f, indent=2)

    # Plot training curves for B and C
    df_b = pd.DataFrame(res_b["history"])
    df_c = pd.DataFrame(res_c["history"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)
    axes[0].plot(df_b["epoch"], df_b["val_loss"], "o-", ms=4, label="Baseline B Val Loss")
    axes[0].plot(df_c["epoch"], df_c["val_loss"], "s-", ms=4, label="Exp C (Cross-Attn) Val Loss")
    axes[0].set_title("Validation Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].plot(df_b["epoch"], df_b["val_auprc"], "o-", ms=4, label=f"Baseline B (best {res_b['best_val_auprc']:.4f} @Ep{res_b['best_epoch']})")
    axes[1].plot(df_c["epoch"], df_c["val_auprc"], "s-", ms=4, label=f"Exp C (best {res_c['best_val_auprc']:.4f} @Ep{res_c['best_epoch']})")
    axes[1].axhline(metrics_a["auprc"], color="gray", ls="--", lw=1.2, label=f"Baseline A ({metrics_a['auprc']:.4f})")
    axes[1].set_title("Validation AUPRC (Selection)"); axes[1].set_xlabel("Epoch"); axes[1].legend(fontsize=7.5); axes[1].grid(alpha=0.3)

    axes[2].plot(df_b["epoch"], df_b["val_auroc"], "o-", ms=4, label=f"Baseline B (Ep{res_b['best_epoch']}: {res_b['best_val_auroc']:.4f})")
    axes[2].plot(df_c["epoch"], df_c["val_auroc"], "s-", ms=4, label=f"Exp C (Ep{res_c['best_epoch']}: {res_c['best_val_auroc']:.4f})")
    axes[2].axhline(metrics_a["auroc"], color="gray", ls="--", lw=1.2, label=f"Baseline A ({metrics_a['auroc']:.4f})")
    axes[2].set_title("Validation AUROC"); axes[2].set_xlabel("Epoch"); axes[2].legend(fontsize=7.5); axes[2].grid(alpha=0.3)

    fig.suptitle("v2 Cohort B 1:10 — Baseline B vs Experiment C (M6 Top-5 8-Head Cross-Attention)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(CUR_DIR, "training_curves_b_and_c.png"), bbox_inches="tight")
    plt.close(fig)

    print("\n=== PAIRED BOOTSTRAP (2,000 REPLICATES, VAL N=3,311) ===")
    print(json.dumps(paired, indent=2))
    print("\n=== STRATIFIED BY HISTORY COUNT ===")
    print(json.dumps(strata_diag, indent=2))


if __name__ == "__main__":
    main()
