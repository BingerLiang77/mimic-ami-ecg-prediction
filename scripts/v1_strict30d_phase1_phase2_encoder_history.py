#!/usr/bin/env python3
"""
v1 Strict 30d Supplementary Branch — Phase 1 (Encoder Comparison: ResNet18 vs Frozen ECGFounder)
& Phase 2 (History Strategy Comparison: H1 Original v1 Top-3 vs H2 M6 Temporal Top-5).

- Strictly Train (8,163) & Matched Validation (1,746, 158 pos, 9.05% prev). ZERO Test access.
- Reuses verified ResNet18 reference predictions (Baseline #2, Exp #8A, Exp #9C-A, Exp #9C-B).
- Uses unified protocol: BCEWithLogitsLoss(pos_weight=1.0), AdamW(lr=3e-4, wd=1e-4),
  Ep 1-3 constant + Ep 4-30 cosine (eta_min=3e-6), batch=64, grad_clip=1.0, patience=7, val_auprc selection, seed=42.
"""

from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict

BASE_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening"
BRANCH_DIR = os.path.join(BASE_DIR, "v1_supplementary_ecgfounder_branch")
PREFLIGHT_DIR = os.path.join(BRANCH_DIR, "preflight")
EMB_DIR = os.path.join(BRANCH_DIR, "embeddings")
P1_DIR = os.path.join(BRANCH_DIR, "phase1_encoder")
P2_DIR = os.path.join(BRANCH_DIR, "phase2_history")
os.makedirs(P1_DIR, exist_ok=True)
os.makedirs(P2_DIR, exist_ok=True)

CA_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/cross_attention_m6")
PROG_DIR = os.path.join(CA_DIR, "progressive_dimensionality")
for p in (CA_DIR, PROG_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from cross_attention_models import (  # noqa: E402
    BaselineAIndexOnlyHead,
    BaselineBIndexCountHead,
    ExperimentCM6CrossAttentionHead,
    count_parameters,
)
from dataset import HistoryCountStandardizer  # noqa: E402
from train_baseline_b_and_exp_c import (  # noqa: E402
    build_lr,
    compute_ece,
    full_val_metrics,
    paired_bootstrap_compare,
    set_all_seeds,
    train_model,
)

TR_CFG: Dict[str, Any] = {
    "loss": "BCEWithLogitsLoss",
    "pos_weight": 1.0,
    "optimizer": "AdamW",
    "learning_rate": 3e-4,
    "weight_decay": 1e-4,
    "constant_epochs": 3,
    "eta_min": 3e-6,
    "batch_size": 64,
    "eval_batch_size": 128,
    "max_grad_norm": 1.0,
    "max_epochs": 30,
    "early_stopping_patience": 7,
    "primary_selection_metric": "val_auprc",
    "seed": 42,
}


def assemble_v1_split(
    split: str,
    idx_df: pd.DataFrame,
    hist_df: pd.DataFrame,
    emb_map: Dict[str, np.ndarray],
    stdz: HistoryCountStandardizer,
    max_k: int,
    rank_col: str,
) -> Dict[str, np.ndarray]:
    sub = idx_df[idx_df["split"] == split].reset_index(drop=True)
    n_pat = len(sub)
    sids = sub["index_study_id"].astype(str).to_numpy()
    subjs = sub["subject_id"].astype(str).to_numpy()
    y = sub["label"].to_numpy(dtype=np.int64)
    orig_cnt = sub["original_qc_historical_count"].to_numpy(dtype=np.int64)

    X_idx = np.stack([emb_map[s] for s in sids], axis=0).astype(np.float32)
    X_hist = np.zeros((n_pat, max_k, 1024), dtype=np.float32)
    hist_days = np.zeros((n_pat, max_k), dtype=np.float32)
    hist_mask = np.zeros((n_pat, max_k), dtype=np.bool_)

    sid_to_row = {s: i for i, s in enumerate(sids.tolist())}
    h_sp = hist_df[hist_df["split"] == split]
    for row in h_sp.itertuples(index=False):
        ist = str(row.index_study_id)
        if ist not in sid_to_row:
            continue
        pi = sid_to_row[ist]
        rk = int(getattr(row, rank_col)) - 1
        assert 0 <= rk < max_k and not hist_mask[pi, rk]
        X_hist[pi, rk] = emb_map[str(row.historical_study_id)]
        hist_days[pi, rk] = float(row.days_before_index)
        hist_mask[pi, rk] = True

    count_z = np.array([stdz.transform_scalar(c) for c in orig_cnt], dtype=np.float32)
    return {
        "X_idx": X_idx,
        "X_hist": X_hist,
        "hist_days": hist_days,
        "hist_mask": hist_mask,
        "count_z": count_z,
        "y": y,
        "study_ids": sids,
        "subject_ids": subjs,
        "selected_history_count": hist_mask.sum(axis=1).astype(np.int64),
        "original_historical_count": orig_cnt,
    }


def train_index_only(model: nn.Module, tr_data: Dict[str, np.ndarray], va_data: Dict[str, np.ndarray], device: torch.device) -> Dict[str, Any]:
    set_all_seeds(TR_CFG["seed"])
    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([1.0], device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=TR_CFG["learning_rate"], weight_decay=TR_CFG["weight_decay"])
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(tr_data["X_idx"]), torch.from_numpy(tr_data["y"].astype(np.float32))),
        batch_size=TR_CFG["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(TR_CFG["seed"]),
    )
    va_loader = DataLoader(
        TensorDataset(torch.from_numpy(va_data["X_idx"]), torch.from_numpy(va_data["y"].astype(np.float32))),
        batch_size=TR_CFG["eval_batch_size"],
        shuffle=False,
    )
    best_auprc, best_auroc, best_ep = -1.0, -1.0, -1
    best_state, best_prob, best_logit, best_vl, best_tl = None, None, None, None, None
    no_imp = 0
    hist = []
    for ep0 in range(TR_CFG["max_epochs"]):
        ep = ep0 + 1
        lr = build_lr(ep0, TR_CFG)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        model.train()
        tl_s, tn = 0.0, 0
        for xb, yb in tr_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            lg = model(xb)
            loss = criterion(lg, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TR_CFG["max_grad_norm"])
            optimizer.step()
            tl_s += float(loss.item()) * len(yb); tn += len(yb)
        tr_loss = tl_s / tn

        model.eval()
        vl_s, vn, lgs = 0.0, 0, []
        with torch.inference_mode():
            for xb, yb in va_loader:
                xb, yb = xb.to(device), yb.to(device)
                lg = model(xb)
                vl_s += float(criterion(lg, yb).item()) * len(yb); vn += len(yb)
                lgs.append(lg.cpu().numpy())
        va_loss = vl_s / vn
        logits = np.concatenate(lgs).astype(np.float64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
        auprc = float(average_precision_score(va_data["y"], probs))
        auroc = float(roc_auc_score(va_data["y"], probs))
        imp = auprc > best_auprc
        if imp:
            best_auprc, best_auroc, best_ep = auprc, auroc, ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_prob, best_logit, best_vl, best_tl = probs, logits, va_loss, tr_loss
            no_imp = 0
        else:
            no_imp += 1
        hist.append({"epoch": ep, "lr": lr, "train_loss": tr_loss, "val_loss": va_loss, "val_auprc": auprc, "val_auroc": auroc, "is_best": imp})
        print(f"[F1_IndexOnly Ep {ep:02d}/30] tr={tr_loss:.4f} va={va_loss:.4f} auprc={auprc:.4f} auroc={auroc:.4f}{' *BEST*' if imp else ''}", flush=True)
        if no_imp >= TR_CFG["early_stopping_patience"]:
            break
    return {
        "best_epoch": best_ep, "stopped_epoch": len(hist), "best_train_loss": best_tl, "best_val_loss": best_vl,
        "best_val_auprc": best_auprc, "best_val_auroc": best_auroc, "state_dict": best_state,
        "val_prob": best_prob, "val_logit": best_logit, "history": hist,
    }


def subgroup_metrics(y: np.ndarray, prob: np.ndarray, orig_cnt: np.ndarray) -> Dict[str, Any]:
    out = {}
    for lbl, mask in [
        ("H0", orig_cnt == 0),
        ("H1_2", (orig_cnt >= 1) & (orig_cnt <= 2)),
        ("H3_4", (orig_cnt >= 3) & (orig_cnt <= 4)),
        ("H5_plus", orig_cnt >= 5),
        ("H_ge_1", orig_cnt >= 1),
    ]:
        yt = y[mask]
        out[lbl] = {
            "n": int(mask.sum()), "pos": int(yt.sum()),
            "auroc": round(float(roc_auc_score(yt, prob[mask])), 4),
            "auprc": round(float(average_precision_score(yt, prob[mask])), 4),
        }
    return out


def main() -> None:
    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device}", flush=True)

    idx_df = pd.read_parquet(os.path.join(PREFLIGHT_DIR, "v1_tv_index_manifest.parquet"))
    h1_df = pd.read_parquet(os.path.join(PREFLIGHT_DIR, "v1_h1_top3_history_manifest.parquet"))
    h2_df = pd.read_parquet(os.path.join(PREFLIGHT_DIR, "v1_h2_m6_top5_history_manifest.parquet"))

    npz = np.load(os.path.join(EMB_DIR, "v1_tv_and_history_embeddings.npz"), allow_pickle=True)
    sids_all = np.asarray(npz["study_ids"], dtype=str)
    embs_all = np.array(npz["embeddings"], dtype=np.float32, copy=True)
    emb_map = {s: embs_all[i] for i, s in enumerate(sids_all.tolist())}

    # Train-only count standardizer
    tr_counts = idx_df.loc[idx_df["split"] == "train", "original_qc_historical_count"].to_numpy()
    stdz = HistoryCountStandardizer.fit_from_train_counts(tr_counts)

    # Assemble H1 (max_k=3) and H2 (max_k=5)
    tr_h1 = assemble_v1_split("train", idx_df, h1_df, emb_map, stdz, max_k=3, rank_col="old_to_new_rank")
    va_h1 = assemble_v1_split("val", idx_df, h1_df, emb_map, stdz, max_k=3, rank_col="old_to_new_rank")
    tr_h2 = assemble_v1_split("train", idx_df, h2_df, emb_map, stdz, max_k=5, rank_col="history_rank")
    va_h2 = assemble_v1_split("val", idx_df, h2_df, emb_map, stdz, max_k=5, rank_col="history_rank")
    y_va = va_h1["y"]
    orig_va_cnt = va_h1["original_historical_count"]

    # Load frozen ResNet18 reference predictions (exact N=1,746 Val alignment)
    d8 = pd.read_csv(os.path.join(BASE_DIR, "diagnostics/exp8a_vs_baseline2_val_diagnostics/validation_predictions_paired.csv"))
    d9c = pd.read_csv(os.path.join(BASE_DIR, "diagnostics/exp9c_count_matched_waveform_ablation/exp9c_validation_predictions_paired.csv"))
    assert np.array_equal(d8["study_id"].astype(str).to_numpy(), va_h1["study_ids"])
    d9c_map_b = dict(zip(d9c["study_id"].astype(str), d9c["model_b_prob"].to_numpy(dtype=np.float64)))
    d9c_map_a = dict(zip(d9c["study_id"].astype(str), d9c["model_a_prob"].to_numpy(dtype=np.float64)))
    ref_probs = {
        "resnet_baseline2": d8["baseline2_prob"].to_numpy(dtype=np.float64),
        "resnet_exp8a": d8["exp8a_prob"].to_numpy(dtype=np.float64),
        "resnet_exp9ca": np.array([d9c_map_a[s] for s in va_h1["study_ids"]]),
        "resnet_exp9cb": np.array([d9c_map_b[s] for s in va_h1["study_ids"]]),
    }

    # --- PHASE 1: F1 (Index-only), F2 (Index + Count), F3 (H1 Top-3 Cross-Attn + Count) ---
    m_f1 = BaselineAIndexOnlyHead(1024, 256, 0.3)
    res_f1 = train_index_only(m_f1, tr_h1, va_h1, device)

    m_f2 = BaselineBIndexCountHead(1024, 256, 0.3)
    res_f2 = train_model("F2_IndexCount", m_f2, tr_h1, va_h1, TR_CFG, device, is_cross_attn=False)

    m_f3 = ExperimentCM6CrossAttentionHead(1024, 128, 8, 0.1, 256, 0.3, use_history_count=True)
    res_f3 = train_model("F3_H1_Top3_1024d", m_f3, tr_h1, va_h1, TR_CFG, device, is_cross_attn=True)

    # --- PHASE 2: H2 (M6 Temporal Top-5 Cross-Attn + Count, identical 1024-d, 8 heads) ---
    m_h2 = ExperimentCM6CrossAttentionHead(1024, 128, 8, 0.1, 256, 0.3, use_history_count=True)
    res_h2 = train_model("H2_M6_Top5_1024d", m_h2, tr_h2, va_h2, TR_CFG, device, is_cross_attn=True)

    # Save checkpoints, logs, predictions
    model_runs = [
        ("f1_index_only", P1_DIR, m_f1, res_f1),
        ("f2_index_count", P1_DIR, m_f2, res_f2),
        ("f3_h1_top3_1024d", P1_DIR, m_f3, res_f3),
        ("h2_m6_top5_1024d", P2_DIR, m_h2, res_h2),
    ]
    all_metrics: Dict[str, Any] = {}
    all_probs: Dict[str, np.ndarray] = dict(ref_probs)

    for rname, rdir in [("resnet_baseline2", None), ("resnet_exp8a", None), ("resnet_exp9ca", None), ("resnet_exp9cb", None)]:
        mm = full_val_metrics(y_va, ref_probs[rname], n_boot=2000, seed=42)
        mm["subgroups"] = subgroup_metrics(y_va, ref_probs[rname], orig_va_cnt)
        all_metrics[rname] = mm

    for name, outd, mod, res in model_runs:
        pd.DataFrame(res["history"]).to_csv(os.path.join(outd, f"{name}_training_log.csv"), index=False)
        torch.save(
            {
                "model_name": name,
                "count_standardizer": stdz.to_dict(),
                "best_epoch": res["best_epoch"],
                "stopped_epoch": res["stopped_epoch"],
                "best_val_auprc": res["best_val_auprc"],
                "best_val_auroc": res["best_val_auroc"],
                "state_dict": res["state_dict"],
            },
            os.path.join(outd, f"{name}_best_model.pt"),
        )
        np.savez_compressed(
            os.path.join(outd, f"{name}_val_predictions.npz"),
            study_id=va_h1["study_ids"],
            subject_id=va_h1["subject_ids"],
            y_true=y_va,
            y_prob=res["val_prob"].astype(np.float32),
            y_logit=res["val_logit"].astype(np.float32),
        )
        mm = full_val_metrics(y_va, res["val_prob"], n_boot=2000, seed=42)
        mm.update(
            {
                "trainable_params": count_parameters(mod)[1],
                "best_epoch": res["best_epoch"],
                "stopped_epoch": res["stopped_epoch"],
                "best_train_loss": res["best_train_loss"],
                "best_val_loss": res["best_val_loss"],
                "train_val_loss_gap": round(res["best_val_loss"] - res["best_train_loss"], 4),
                "subgroups": subgroup_metrics(y_va, res["val_prob"], orig_va_cnt),
            }
        )
        all_metrics[name] = mm
        all_probs[name] = res["val_prob"]

    # Paired bootstrap comparisons
    pairs = [
        ("f1_index_only", "resnet_baseline2"),
        ("f2_index_count", "resnet_exp9ca"),
        ("f2_index_count", "f1_index_only"),
        ("f3_h1_top3_1024d", "resnet_exp8a"),
        ("f3_h1_top3_1024d", "resnet_exp9cb"),
        ("f3_h1_top3_1024d", "f2_index_count"),
        ("h2_m6_top5_1024d", "f3_h1_top3_1024d"),
        ("h2_m6_top5_1024d", "f2_index_count"),
        ("h2_m6_top5_1024d", "resnet_exp8a"),
    ]
    paired = {f"{a}_minus_{b}": paired_bootstrap_compare(y_va, all_probs[a], all_probs[b], n_boot=2000, seed=42) for a, b in pairs}

    # Temporal coverage H1 vs H2
    h1_days_all = h1_df["days_before_index"].to_numpy()
    h2_days_all = h2_df["days_before_index"].to_numpy()
    temp_cov = {
        "h1_top3": {
            "total_ecgs": int(len(h1_days_all)),
            "median_days": round(float(np.median(h1_days_all)), 2),
            "p75_days": round(float(np.percentile(h1_days_all, 75)), 2),
            "p90_days": round(float(np.percentile(h1_days_all, 90)), 2),
        },
        "h2_m6_top5": {
            "total_ecgs": int(len(h2_days_all)),
            "median_days": round(float(np.median(h2_days_all)), 2),
            "p75_days": round(float(np.percentile(h2_days_all, 75)), 2),
            "p90_days": round(float(np.percentile(h2_days_all, 90)), 2),
        },
    }

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_accessed": False,
        "count_standardizer": stdz.to_dict(),
        "temporal_coverage_h1_vs_h2": temp_cov,
        "models": all_metrics,
        "paired_bootstrap": paired,
    }
    with open(os.path.join(P2_DIR, "phase1_and_phase2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n=== PHASE 1 & 2 VALIDATION SUMMARY (N=1,746, 158 Pos, 9.05% Prev) ===")
    for k in ["resnet_baseline2", "resnet_exp8a", "resnet_exp9ca", "resnet_exp9cb", "f1_index_only", "f2_index_count", "f3_h1_top3_1024d", "h2_m6_top5_1024d"]:
        m = all_metrics[k]
        print(
            f"{k:20s} | AUROC={m['auroc']:.4f} {tuple(round(x,4) for x in m['auroc_95ci'])} | "
            f"AUPRC={m['auprc']:.4f} {tuple(round(x,4) for x in m['auprc_95ci'])} | "
            f"Brier={m['brier']:.4f} ECE={m['ece_15bins']:.4f}"
        )
    print("\n=== PAIRED BOOTSTRAP (2,000 REPLICATES) ===")
    for k, v in paired.items():
        print(
            f"{k:36s} | dAUROC={v['delta_auroc']:+.4f} [{v['delta_auroc_95ci'][0]:+.4f}, {v['delta_auroc_95ci'][1]:+.4f}] P>0={v['delta_auroc_p_gt_0']:.3f} | "
            f"dAUPRC={v['delta_auprc']:+.4f} [{v['delta_auprc_95ci'][0]:+.4f}, {v['delta_auprc_95ci'][1]:+.4f}] P>0={v['delta_auprc_p_gt_0']:.3f}"
        )


if __name__ == "__main__":
    main()
