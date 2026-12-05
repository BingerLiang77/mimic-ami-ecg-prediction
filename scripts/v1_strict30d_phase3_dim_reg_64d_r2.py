#!/usr/bin/env python3
"""
v1 Strict 30d Supplementary Branch — Phase 3:
  3A: Progressive Low-Dimensional Cross-Attention at locked Frozen ECGFounder + H2 (M6 Temporal Top-5):
      1024-d (reused H2 ref) -> 256-d -> 128-d -> 64-d (all 8 heads).
  3B: Controlled Regularization Sweep at the best Phase 3A dimensionality (selected by Val AUPRC +
      parsimony/uncertainty):
      - R0: baseline (attn_dropout=0.1, weight_decay=1e-4) [reused from 3A]
      - R1: attn_dropout=0.2, weight_decay=1e-4
      - R2: attn_dropout=0.3, weight_decay=1e-4
      - R3: attn_dropout=0.1, weight_decay=1e-3  (pure WD change vs R0)
      - R4: attn_dropout=0.2, weight_decay=1e-3  (combined)

Strictly Train (8,163) & Matched Validation (1,746). ZERO Test access.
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
P3_DIR = os.path.join(BRANCH_DIR, "phase3_dim_reg")
os.makedirs(P3_DIR, exist_ok=True)

CA_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/cross_attention_m6")
PROG_DIR = os.path.join(CA_DIR, "progressive_dimensionality")
for p in (BRANCH_DIR, CA_DIR, PROG_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch

from dataset import HistoryCountStandardizer  # noqa: E402
from progressive_models import ProjectedM6CrossAttentionHead, run_architecture_sanity_check  # noqa: E402
from run_phase1_and_phase2 import TR_CFG, assemble_v1_split, subgroup_metrics  # noqa: E402
from train_baseline_b_and_exp_c import full_val_metrics, paired_bootstrap_compare, train_model  # noqa: E402


def main() -> None:
    t_all = time.perf_counter()
    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device}", flush=True)

    idx_df = pd.read_parquet(os.path.join(PREFLIGHT_DIR, "v1_tv_index_manifest.parquet"))
    h2_df = pd.read_parquet(os.path.join(PREFLIGHT_DIR, "v1_h2_m6_top5_history_manifest.parquet"))
    npz = np.load(os.path.join(EMB_DIR, "v1_tv_and_history_embeddings.npz"), allow_pickle=True)
    embs_all = np.array(npz["embeddings"], dtype=np.float32, copy=True)
    sids_all = np.asarray(npz["study_ids"], dtype=str)
    emb_map = {s: embs_all[i] for i, s in enumerate(sids_all.tolist())}

    tr_counts = idx_df.loc[idx_df["split"] == "train", "original_qc_historical_count"].to_numpy()
    stdz = HistoryCountStandardizer.fit_from_train_counts(tr_counts)

    tr_h2 = assemble_v1_split("train", idx_df, h2_df, emb_map, stdz, max_k=5, rank_col="history_rank")
    va_h2 = assemble_v1_split("val", idx_df, h2_df, emb_map, stdz, max_k=5, rank_col="history_rank")
    y_va = va_h2["y"]
    orig_va_cnt = va_h2["original_historical_count"]

    # Load reference predictions (F1, F2, H2 1024-d)
    ref_probs: Dict[str, np.ndarray] = {}
    for k, p in [
        ("f1_index_only", os.path.join(P1_DIR, "f1_index_only_val_predictions.npz")),
        ("f2_index_count", os.path.join(P1_DIR, "f2_index_count_val_predictions.npz")),
        ("h2_1024d", os.path.join(P2_DIR, "h2_m6_top5_1024d_val_predictions.npz")),
    ]:
        d = np.load(p, allow_pickle=True)
        assert np.array_equal(np.asarray(d["study_id"], dtype=str), va_h2["study_ids"])
        ref_probs[k] = np.asarray(d["y_prob"], dtype=np.float64)

    # --- Phase 3A: 256-d, 128-d, 64-d (all 8 heads, attn_dropout=0.1, wd=1e-4) ---
    p3a_results: Dict[str, Any] = {}
    p3a_probs: Dict[str, np.ndarray] = {"h2_1024d": ref_probs["h2_1024d"]}

    for name, pdim in [("d_256d", 256), ("d_128d", 128), ("d_64d", 64)]:
        sanity = run_architecture_sanity_check(proj_dim=pdim, attn_num_heads=8, attn_dropout=0.1)
        print(f"\n[3A {name}] {json.dumps(sanity)}", flush=True)
        mod = ProjectedM6CrossAttentionHead(1024, pdim, 128, 8, 0.1, 256, 0.3)
        res = train_model(f"3A_{name}", mod, tr_h2, va_h2, TR_CFG, device, is_cross_attn=True)
        pd.DataFrame(res["history"]).to_csv(os.path.join(P3_DIR, f"{name}_training_log.csv"), index=False)
        torch.save(
            {
                "model_name": name, "proj_dim": pdim, "attn_num_heads": 8, "attn_dropout": 0.1, "weight_decay": 1e-4,
                "count_standardizer": stdz.to_dict(), "best_epoch": res["best_epoch"], "stopped_epoch": res["stopped_epoch"],
                "best_val_auprc": res["best_val_auprc"], "best_val_auroc": res["best_val_auroc"], "state_dict": res["state_dict"],
            },
            os.path.join(P3_DIR, f"{name}_best_model.pt"),
        )
        np.savez_compressed(
            os.path.join(P3_DIR, f"{name}_val_predictions.npz"),
            study_id=va_h2["study_ids"], subject_id=va_h2["subject_ids"], y_true=y_va,
            y_prob=res["val_prob"].astype(np.float32), y_logit=res["val_logit"].astype(np.float32),
        )
        mm = full_val_metrics(y_va, res["val_prob"], n_boot=2000, seed=42)
        mm.update(
            {
                "proj_dim": pdim, "trainable_params": sanity["trainable_params"],
                "best_epoch": res["best_epoch"], "stopped_epoch": res["stopped_epoch"],
                "best_train_loss": res["best_train_loss"], "best_val_loss": res["best_val_loss"],
                "train_val_loss_gap": round(res["best_val_loss"] - res["best_train_loss"], 4),
                "subgroups": subgroup_metrics(y_va, res["val_prob"], orig_va_cnt),
            }
        )
        p3a_results[name] = mm
        p3a_probs[name] = res["val_prob"]

    p3a_paired = {}
    for name in ("d_256d", "d_128d", "d_64d"):
        for rk in ("h2_1024d", "f2_index_count", "f1_index_only"):
            p3a_paired[f"{name}_minus_{rk}"] = paired_bootstrap_compare(y_va, p3a_probs[name], ref_probs[rk], n_boot=2000, seed=42)

    # Select best 3A dimension by primary Val AUPRC (with tie-breaking toward smaller dim if within 0.002)
    ranked_3a = sorted([("d_256d", 256), ("d_128d", 128), ("d_64d", 64)], key=lambda z: p3a_results[z[0]]["auprc"], reverse=True)
    best_3a_name, best_3a_dim = ranked_3a[0]
    best_3a_auprc = p3a_results[best_3a_name]["auprc"]
    # Parsimony check: if a smaller dimension is within 0.002 AUPRC and has >= AUROC, prefer smaller
    for cand_name, cand_dim in ranked_3a[1:]:
        if cand_dim < best_3a_dim and (best_3a_auprc - p3a_results[cand_name]["auprc"]) <= 0.002 and p3a_results[cand_name]["auroc"] >= p3a_results[best_3a_name]["auroc"]:
            best_3a_name, best_3a_dim = cand_name, cand_dim
    print(f"\n[PHASE 3A SELECTED] {best_3a_name} ({best_3a_dim}-d, AUPRC={p3a_results[best_3a_name]['auprc']:.4f}, AUROC={p3a_results[best_3a_name]['auroc']:.4f})", flush=True)

    # --- Phase 3B: Controlled Regularization Sweep at best_3a_dim ---
    r0_prob = p3a_probs[best_3a_name]
    p3b_results: Dict[str, Any] = {"r0_baseline": p3a_results[best_3a_name]}
    p3b_probs: Dict[str, np.ndarray] = {"r0_baseline": r0_prob}

    for rname, adrop, wd in [
        ("r1_drop02_wd1e4", 0.2, 1e-4),
        ("r2_drop03_wd1e4", 0.3, 1e-4),
        ("r3_drop01_wd1e3", 0.1, 1e-3),
        ("r4_drop02_wd1e3", 0.2, 1e-3),
    ]:
        print(f"\n[3B {rname}] dim={best_3a_dim}, attn_dropout={adrop}, wd={wd}", flush=True)
        cfg_r = dict(TR_CFG)
        cfg_r["weight_decay"] = float(wd)
        mod = ProjectedM6CrossAttentionHead(1024, best_3a_dim, 128, 8, adrop, 256, 0.3)
        res = train_model(f"3B_{rname}", mod, tr_h2, va_h2, cfg_r, device, is_cross_attn=True)
        pd.DataFrame(res["history"]).to_csv(os.path.join(P3_DIR, f"{rname}_training_log.csv"), index=False)
        torch.save(
            {
                "model_name": rname, "proj_dim": best_3a_dim, "attn_num_heads": 8, "attn_dropout": adrop, "weight_decay": wd,
                "count_standardizer": stdz.to_dict(), "best_epoch": res["best_epoch"], "stopped_epoch": res["stopped_epoch"],
                "best_val_auprc": res["best_val_auprc"], "best_val_auroc": res["best_val_auroc"], "state_dict": res["state_dict"],
            },
            os.path.join(P3_DIR, f"{rname}_best_model.pt"),
        )
        np.savez_compressed(
            os.path.join(P3_DIR, f"{rname}_val_predictions.npz"),
            study_id=va_h2["study_ids"], subject_id=va_h2["subject_ids"], y_true=y_va,
            y_prob=res["val_prob"].astype(np.float32), y_logit=res["val_logit"].astype(np.float32),
        )
        mm = full_val_metrics(y_va, res["val_prob"], n_boot=2000, seed=42)
        mm.update(
            {
                "proj_dim": best_3a_dim, "attn_dropout": adrop, "weight_decay": wd,
                "trainable_params": p3a_results[best_3a_name]["trainable_params"],
                "best_epoch": res["best_epoch"], "stopped_epoch": res["stopped_epoch"],
                "best_train_loss": res["best_train_loss"], "best_val_loss": res["best_val_loss"],
                "train_val_loss_gap": round(res["best_val_loss"] - res["best_train_loss"], 4),
                "subgroups": subgroup_metrics(y_va, res["val_prob"], orig_va_cnt),
            }
        )
        p3b_results[rname] = mm
        p3b_probs[rname] = res["val_prob"]

    p3b_paired = {}
    for rname in ("r1_drop02_wd1e4", "r2_drop03_wd1e4", "r3_drop01_wd1e3", "r4_drop02_wd1e3"):
        p3b_paired[f"{rname}_minus_r0"] = paired_bootstrap_compare(y_va, p3b_probs[rname], r0_prob, n_boot=2000, seed=42)
        for rk in ("f2_index_count", "f1_index_only", "h2_1024d"):
            p3b_paired[f"{rname}_minus_{rk}"] = paired_bootstrap_compare(y_va, p3b_probs[rname], ref_probs[rk], n_boot=2000, seed=42)

    out = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "test_accessed": False,
        "phase3a_selected_name": best_3a_name,
        "phase3a_selected_dim": best_3a_dim,
        "phase3a_models": p3a_results,
        "phase3a_paired_bootstrap": p3a_paired,
        "phase3b_models": p3b_results,
        "phase3b_paired_bootstrap": p3b_paired,
    }
    with open(os.path.join(P3_DIR, "phase3_summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PHASE 3A SUMMARY ===")
    for k in ("d_256d", "d_128d", "d_64d"):
        m = p3a_results[k]
        print(f"{k:10s} | params={m['trainable_params']:7,d} | Ep {m['best_epoch']:2d}/{m['stopped_epoch']:2d} | AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | Brier={m['brier']:.4f} ECE={m['ece_15bins']:.4f}")
    print("\n=== PHASE 3B SUMMARY ===")
    for k in ("r0_baseline", "r1_drop02_wd1e4", "r2_drop03_wd1e4", "r3_drop01_wd1e3", "r4_drop02_wd1e3"):
        m = p3b_results[k]
        print(f"{k:18s} | Ep {m['best_epoch']:2d}/{m['stopped_epoch']:2d} | gap={m['train_val_loss_gap']:+.4f} | AUROC={m['auroc']:.4f} | AUPRC={m['auprc']:.4f} | Brier={m['brier']:.4f} ECE={m['ece_15bins']:.4f}")


if __name__ == "__main__":
    main()
