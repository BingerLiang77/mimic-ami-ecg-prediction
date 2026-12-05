#!/usr/bin/env python3
"""
Phase 1 — Progressive Cross-Attention Dimensionality Reduction Study
  D1: 512-d, 8 heads (64/head)
  D2: 256-d, 8 heads (32/head)
  D3: 128-d, 8 heads (16/head)

Strictly reuses Experiment C's frozen 1:10 embeddings, M6 Top-5 history, Train-only count
standardization, and exact training protocol. Zero Test access.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict

PROG_DIR = os.path.dirname(os.path.abspath(__file__))
CA_DIR = os.path.dirname(PROG_DIR)
for p in (PROG_DIR, CA_DIR):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score

from dataset import HistoryCountStandardizer  # noqa: E402
from progressive_models import ProjectedM6CrossAttentionHead, run_architecture_sanity_check  # noqa: E402
from train_baseline_b_and_exp_c import (  # noqa: E402
    full_val_metrics,
    load_assembled_split,
    paired_bootstrap_compare,
    sha256_file,
    train_model,
)


def compute_subgroups(y_va: np.ndarray, prob: np.ndarray, sel_k: np.ndarray) -> Dict[str, Any]:
    out = {}
    for lbl, mask in [
        ("H0", sel_k == 0),
        ("H1_2", (sel_k >= 1) & (sel_k <= 2)),
        ("H3_4", (sel_k >= 3) & (sel_k <= 4)),
        ("H5", sel_k == 5),
        ("H_ge_1", sel_k >= 1),
    ]:
        yt = y_va[mask]
        out[lbl] = {
            "n_patients": int(mask.sum()),
            "n_pos": int(yt.sum()),
            "prevalence": round(float(yt.mean()), 4),
            "auroc": round(float(roc_auc_score(yt, prob[mask])), 4),
            "auprc": round(float(average_precision_score(yt, prob[mask])), 4),
        }
    return out


def plot_single_curve(df_log: pd.DataFrame, title: str, best_ep: int, out_path: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.0), dpi=150)
    axes[0].plot(df_log["epoch"], df_log["train_loss"], "o-", ms=4, label="Train Loss")
    axes[0].plot(df_log["epoch"], df_log["val_loss"], "s-", ms=4, label="Val Loss")
    axes[0].axvline(best_ep, color="crimson", ls="--", alpha=0.7)
    axes[0].set_title("Loss"); axes[0].set_xlabel("Epoch"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)

    axes[1].plot(df_log["epoch"], df_log["val_auprc"], "o-", ms=4, color="darkorange")
    axes[1].axvline(best_ep, color="crimson", ls="--", alpha=0.7, label=f"Best Ep {best_ep}")
    axes[1].set_title("Val AUPRC"); axes[1].set_xlabel("Epoch"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)

    axes[2].plot(df_log["epoch"], df_log["val_auroc"], "o-", ms=4, color="steelblue")
    axes[2].axvline(best_ep, color="crimson", ls="--", alpha=0.7, label=f"Best Ep {best_ep}")
    axes[2].set_title("Val AUROC"); axes[2].set_xlabel("Epoch"); axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t_all = time.perf_counter()
    with open(os.path.join(CA_DIR, "config.yaml"), "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device} (torch {torch.__version__})", flush=True)

    # 1. Verify cached embeddings SHA-256 & provenance
    with open(os.path.join(CA_DIR, "embeddings/history_embeddings_metadata.json"), "r") as f:
        h_meta = json.load(f)
    assert h_meta["checkpoint_sha256"] == cfg["encoder"]["expected_sha256"]
    assert h_meta["total_historical_ecgs"] == 53760
    for sp in ("train", "val"):
        assert sha256_file(h_meta["splits"][sp]["npz_path"]) == h_meta["splits"][sp]["sha256"]

    pat_df = pd.read_parquet(cfg["data"]["m6_patient_manifest"])
    assert set(pat_df["split"].unique()) == {"train", "val"}
    tr_counts = pat_df.loc[pat_df["split"] == "train", "original_historical_count"].to_numpy()
    stdz = HistoryCountStandardizer.fit_from_train_counts(tr_counts)

    tr_data = load_assembled_split("train", pat_df, cfg["data"]["cached_index_train_embeddings"], h_meta["splits"]["train"]["npz_path"], stdz)
    va_data = load_assembled_split("val", pat_df, cfg["data"]["cached_index_val_embeddings"], h_meta["splits"]["val"]["npz_path"], stdz)
    assert len(set(tr_data["subject_ids"].tolist()) & set(va_data["subject_ids"].tolist())) == 0

    # Load frozen reference predictions (Baseline A, Baseline B, Experiment C) & verify exact ID/label match
    ref_probs: Dict[str, np.ndarray] = {}
    for rname, rpath in [
        ("baseline_a", os.path.join(cfg["experiment"]["branch_dir"], "best_val_1_10_predictions.npz")),
        ("baseline_b", os.path.join(CA_DIR, "baseline_b_val_predictions.npz")),
        ("experiment_c", os.path.join(CA_DIR, "experiment_c_val_predictions.npz")),
    ]:
        npz = np.load(rpath, allow_pickle=True)
        assert np.array_equal(np.asarray(npz["study_id"], dtype=str), va_data["study_ids"])
        assert np.array_equal(np.asarray(npz["subject_id"], dtype=str), va_data["subject_ids"])
        assert np.array_equal(np.asarray(npz["y_true"], dtype=np.int64), va_data["y"])
        ref_probs[rname] = np.asarray(npz["y_prob"], dtype=np.float64)
    print("[INTEGRITY] Verified exact Val ID/label alignment with Baseline A, B, and Experiment C.", flush=True)

    # 2. Run D1 (512-d), D2 (256-d), D3 (128-d) sequentially with identical Experiment C protocol
    tr_cfg = cfg["training"]
    c_cfg = cfg["models"]["experiment_c_cross_attention_plus_count"]
    attn_dropout = float(c_cfg["attn_dropout"])  # Verified 0.1
    assert attn_dropout == 0.1

    d_specs = [
        ("d1_512d", 512),
        ("d2_256d", 256),
        ("d3_128d", 128),
    ]
    d_results: Dict[str, Any] = {}
    d_probs: Dict[str, np.ndarray] = {}
    d_logs: Dict[str, pd.DataFrame] = {}

    for dname, pdim in d_specs:
        ddir = os.path.join(PROG_DIR, dname)
        os.makedirs(ddir, exist_ok=True)
        sanity = run_architecture_sanity_check(proj_dim=pdim, attn_num_heads=8, attn_dropout=attn_dropout)
        print(f"\n[{dname.upper()} SANITY] {json.dumps(sanity)}", flush=True)

        model = ProjectedM6CrossAttentionHead(
            in_embed_dim=1024,
            proj_dim=pdim,
            time_hidden_dim=int(c_cfg["time_hidden_dim"]),
            attn_num_heads=8,
            attn_dropout=attn_dropout,
            classifier_hidden_dim=int(c_cfg["mlp_hidden_dim"]),
            classifier_dropout=float(c_cfg["mlp_dropout"]),
        )
        res = train_model(dname.upper(), model, tr_data, va_data, tr_cfg, device, is_cross_attn=True)
        df_log = pd.DataFrame(res["history"])
        df_log.to_csv(os.path.join(ddir, "training_log.csv"), index=False)
        d_logs[dname] = df_log

        d_cfg = {
            "experiment": dname,
            "proj_dim": pdim,
            "attn_num_heads": 8,
            "dim_per_head": pdim // 8,
            "attn_dropout": attn_dropout,
            "classifier_hidden_dim": int(c_cfg["mlp_hidden_dim"]),
            "classifier_dropout": float(c_cfg["mlp_dropout"]),
            "training": tr_cfg,
            "count_standardizer": stdz.to_dict(),
            "backbone_sha256": cfg["encoder"]["expected_sha256"],
        }
        with open(os.path.join(ddir, "config.yaml"), "w") as f:
            yaml.safe_dump(d_cfg, f, sort_keys=False)

        torch.save(
            {
                "model_name": dname,
                "config": d_cfg,
                "best_epoch": res["best_epoch"],
                "stopped_epoch": res["stopped_epoch"],
                "best_val_auprc": res["best_val_auprc"],
                "best_val_auroc": res["best_val_auroc"],
                "state_dict": res["state_dict"],
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            os.path.join(ddir, "best_model.pt"),
        )
        np.savez_compressed(
            os.path.join(ddir, "val_predictions.npz"),
            study_id=va_data["study_ids"],
            subject_id=va_data["subject_ids"],
            y_true=va_data["y"],
            y_prob=res["val_prob"].astype(np.float32),
            y_logit=res["val_logit"].astype(np.float32),
        )
        plot_single_curve(df_log, f"Phase 1 — {dname.upper()} (8 heads, {pdim // 8}/head)", res["best_epoch"], os.path.join(ddir, "training_curves.png"))

        m = full_val_metrics(va_data["y"], res["val_prob"], n_boot=2000, seed=42)
        m.update(
            {
                "proj_dim": pdim,
                "attn_num_heads": 8,
                "dim_per_head": pdim // 8,
                "trainable_params": sanity["trainable_params"],
                "best_epoch": res["best_epoch"],
                "stopped_epoch": res["stopped_epoch"],
                "best_train_loss": res["best_train_loss"],
                "best_val_loss": res["best_val_loss"],
                "train_val_loss_gap": round(res["best_val_loss"] - res["best_train_loss"], 4),
                "train_elapsed_sec": res["train_elapsed_sec"],
                "sanity_check": sanity,
                "subgroups": compute_subgroups(va_data["y"], res["val_prob"], va_data["selected_history_count"]),
            }
        )
        with open(os.path.join(ddir, "validation_metrics.json"), "w") as f:
            json.dump(m, f, indent=2)

        d_results[dname] = m
        d_probs[dname] = res["val_prob"]

    # 3. Consolidated Phase 1 Paired Bootstrap Comparisons (2,000 replicates)
    comp_dir = os.path.join(PROG_DIR, "phase1_comparison")
    os.makedirs(comp_dir, exist_ok=True)
    y_va = va_data["y"]
    paired: Dict[str, Any] = {}
    for dname in ("d1_512d", "d2_256d", "d3_128d"):
        for rname in ("baseline_a", "baseline_b", "experiment_c"):
            paired[f"{dname}_minus_{rname}"] = paired_bootstrap_compare(y_va, d_probs[dname], ref_probs[rname], n_boot=2000, seed=42)
    for a, b in [("d1_512d", "d2_256d"), ("d1_512d", "d3_128d"), ("d2_256d", "d3_128d")]:
        paired[f"{a}_minus_{b}"] = paired_bootstrap_compare(y_va, d_probs[a], d_probs[b], n_boot=2000, seed=42)

    with open(os.path.join(comp_dir, "phase1_paired_bootstrap.json"), "w") as f:
        json.dump(paired, f, indent=2)

    # Consolidated summary JSON
    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "device": str(device),
        "test_accessed": False,
        "models": d_results,
        "paired_bootstrap": paired,
    }
    with open(os.path.join(comp_dir, "phase1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Combined Phase 1 training curve comparison plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)
    for dname, col in [("d1_512d", "#1f77b4"), ("d2_256d", "#2ca02c"), ("d3_128d", "#d62728")]:
        dl = d_logs[dname]
        be = d_results[dname]["best_epoch"]
        axes[0].plot(dl["epoch"], dl["val_loss"], "o-", ms=3.5, color=col, label=f"{dname} (Ep{be})")
        axes[1].plot(dl["epoch"], dl["val_auprc"], "o-", ms=3.5, color=col, label=f"{dname}: {d_results[dname]['auprc']:.4f}")
        axes[2].plot(dl["epoch"], dl["val_auroc"], "o-", ms=3.5, color=col, label=f"{dname}: {d_results[dname]['auroc']:.4f}")
    axes[1].axhline(0.1978, color="gray", ls="--", lw=1.1, label="Baseline B (0.1978)")
    axes[1].axhline(0.1860, color="black", ls=":", lw=1.1, label="Exp C 1024d (0.1860)")
    axes[2].axhline(0.6733, color="black", ls=":", lw=1.1, label="Exp C 1024d (0.6733)")
    axes[2].axhline(0.6570, color="gray", ls="--", lw=1.1, label="Baseline B (0.6570)")
    axes[0].set_title("Val Loss"); axes[1].set_title("Val AUPRC"); axes[2].set_title("Val AUROC")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    fig.suptitle("Phase 1 — Progressive Dimensionality Reduction (D1 512d / D2 256d / D3 128d)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(comp_dir, "phase1_comparison_curves.png"), bbox_inches="tight")
    plt.close(fig)

    # Print concise table for Phase 1 model selection
    print("\n=== PHASE 1 CONSOLIDATED RESULTS ===")
    for dname in ("d1_512d", "d2_256d", "d3_128d"):
        m = d_results[dname]
        s90 = m["operating_points"]["val_spec_90"]
        mf1 = m["operating_points"]["val_max_f1"]
        print(
            f"{dname:8s} | params={m['trainable_params']:9,d} | Ep {m['best_epoch']:2d}/{m['stopped_epoch']:2d} | "
            f"tr/va={m['best_train_loss']:.4f}/{m['best_val_loss']:.4f} (gap {m['train_val_loss_gap']:+.4f}) | "
            f"AUROC={m['auroc']:.4f} {tuple(round(x,4) for x in m['auroc_95ci'])} | "
            f"AUPRC={m['auprc']:.4f} {tuple(round(x,4) for x in m['auprc_95ci'])} | "
            f"Brier={m['brier']:.4f} ECE={m['ece_15bins']:.4f} | "
            f"Spec90={s90['sensitivity']:.3f}/{s90['ppv']:.3f} | MaxF1={mf1['f1']:.4f}"
        )
    print("\n=== PHASE 1 PAIRED BOOTSTRAP ===")
    for k, v in paired.items():
        print(
            f"{k:30s} | dAUROC={v['delta_auroc']:+.4f} [{v['delta_auroc_95ci'][0]:+.4f}, {v['delta_auroc_95ci'][1]:+.4f}] P>0={v['delta_auroc_p_gt_0']:.3f} | "
            f"dAUPRC={v['delta_auprc']:+.4f} [{v['delta_auprc_95ci'][0]:+.4f}, {v['delta_auprc_95ci'][1]:+.4f}] P>0={v['delta_auprc_p_gt_0']:.3f}"
        )


if __name__ == "__main__":
    main()
