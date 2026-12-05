#!/usr/bin/env python3
"""
Phase 2 — Controlled Regularization Study at Frozen Phase 1 Selected Dimension: D3 (128-d, 8 heads).

- R0: Reuses Phase 1 D3 (128-d) directly without retraining (attn_dropout=0.1, weight_decay=1e-4).
- R1: attn_dropout=0.2, weight_decay=1e-4
- R2: attn_dropout=0.3, weight_decay=1e-4
- R3: attn_dropout=0.2, weight_decay=1e-3

Fusion dropout fixed at 0.3; all other hyperparameters, cohort, embeddings, seed=42 unchanged.
Zero Test access.
"""

from __future__ import annotations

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

from dataset import HistoryCountStandardizer  # noqa: E402
from progressive_models import ProjectedM6CrossAttentionHead, run_architecture_sanity_check  # noqa: E402
from run_phase1_dimensionality import compute_subgroups, plot_single_curve  # noqa: E402
from train_baseline_b_and_exp_c import (  # noqa: E402
    full_val_metrics,
    load_assembled_split,
    paired_bootstrap_compare,
    sha256_file,
    train_model,
)

SELECTED_DIM = 128
SELECTED_NAME = "d3_128d"


def main() -> None:
    t_all = time.perf_counter()
    with open(os.path.join(CA_DIR, "config.yaml"), "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device} | Phase 2 locked dimension: {SELECTED_NAME} ({SELECTED_DIM}-d, 8 heads)", flush=True)

    # Verify cached embeddings & load exact Train/Val data
    with open(os.path.join(CA_DIR, "embeddings/history_embeddings_metadata.json"), "r") as f:
        h_meta = json.load(f)
    assert h_meta["checkpoint_sha256"] == cfg["encoder"]["expected_sha256"]
    for sp in ("train", "val"):
        assert sha256_file(h_meta["splits"][sp]["npz_path"]) == h_meta["splits"][sp]["sha256"]

    pat_df = pd.read_parquet(cfg["data"]["m6_patient_manifest"])
    tr_counts = pat_df.loc[pat_df["split"] == "train", "original_historical_count"].to_numpy()
    stdz = HistoryCountStandardizer.fit_from_train_counts(tr_counts)

    tr_data = load_assembled_split("train", pat_df, cfg["data"]["cached_index_train_embeddings"], h_meta["splits"]["train"]["npz_path"], stdz)
    va_data = load_assembled_split("val", pat_df, cfg["data"]["cached_index_val_embeddings"], h_meta["splits"]["val"]["npz_path"], stdz)

    # Load R0 (D3 128-d) directly without retraining
    r0_dir = os.path.join(PROG_DIR, SELECTED_NAME)
    with open(os.path.join(r0_dir, "validation_metrics.json"), "r") as f:
        r0_metrics = json.load(f)
    r0_npz = np.load(os.path.join(r0_dir, "val_predictions.npz"), allow_pickle=True)
    assert np.array_equal(np.asarray(r0_npz["study_id"], dtype=str), va_data["study_ids"])
    assert np.array_equal(np.asarray(r0_npz["y_true"], dtype=np.int64), va_data["y"])
    r0_prob = np.asarray(r0_npz["y_prob"], dtype=np.float64)
    r0_log = pd.read_csv(os.path.join(r0_dir, "training_log.csv"))

    # Load Baseline A, B, Exp C for reference comparisons
    ref_probs: Dict[str, np.ndarray] = {}
    for rname, rpath in [
        ("baseline_a", os.path.join(cfg["experiment"]["branch_dir"], "best_val_1_10_predictions.npz")),
        ("baseline_b", os.path.join(CA_DIR, "baseline_b_val_predictions.npz")),
        ("experiment_c", os.path.join(CA_DIR, "experiment_c_val_predictions.npz")),
    ]:
        npz = np.load(rpath, allow_pickle=True)
        ref_probs[rname] = np.asarray(npz["y_prob"], dtype=np.float64)

    reg_root = os.path.join(PROG_DIR, "regularization")
    os.makedirs(reg_root, exist_ok=True)

    c_cfg = cfg["models"]["experiment_c_cross_attention_plus_count"]
    r_specs = [
        ("r1_drop02_wd1e4", 0.2, 1e-4),
        ("r2_drop03_wd1e4", 0.3, 1e-4),
        ("r3_drop02_wd1e3", 0.2, 1e-3),
    ]

    r_results: Dict[str, Any] = {"r0_drop01_wd1e4_reused_d3": r0_metrics}
    r_probs: Dict[str, np.ndarray] = {"r0_drop01_wd1e4_reused_d3": r0_prob}
    r_logs: Dict[str, pd.DataFrame] = {"r0_drop01_wd1e4_reused_d3": r0_log}

    for rname, adrop, wd in r_specs:
        rdir = os.path.join(reg_root, rname)
        os.makedirs(rdir, exist_ok=True)
        sanity = run_architecture_sanity_check(proj_dim=SELECTED_DIM, attn_num_heads=8, attn_dropout=adrop)
        print(f"\n[{rname.upper()}] attn_dropout={adrop}, weight_decay={wd}", flush=True)

        tr_cfg = dict(cfg["training"])
        tr_cfg["weight_decay"] = float(wd)

        model = ProjectedM6CrossAttentionHead(
            in_embed_dim=1024,
            proj_dim=SELECTED_DIM,
            time_hidden_dim=int(c_cfg["time_hidden_dim"]),
            attn_num_heads=8,
            attn_dropout=float(adrop),
            classifier_hidden_dim=int(c_cfg["mlp_hidden_dim"]),
            classifier_dropout=float(c_cfg["mlp_dropout"]),  # fixed at 0.3
        )
        res = train_model(rname.upper(), model, tr_data, va_data, tr_cfg, device, is_cross_attn=True)
        df_log = pd.DataFrame(res["history"])
        df_log.to_csv(os.path.join(rdir, "training_log.csv"), index=False)
        r_logs[rname] = df_log

        rcfg = {
            "experiment": rname,
            "proj_dim": SELECTED_DIM,
            "attn_num_heads": 8,
            "attn_dropout": float(adrop),
            "classifier_dropout": float(c_cfg["mlp_dropout"]),
            "weight_decay": float(wd),
            "training": tr_cfg,
            "count_standardizer": stdz.to_dict(),
            "backbone_sha256": cfg["encoder"]["expected_sha256"],
        }
        with open(os.path.join(rdir, "config.yaml"), "w") as f:
            yaml.safe_dump(rcfg, f, sort_keys=False)

        torch.save(
            {
                "model_name": rname,
                "config": rcfg,
                "best_epoch": res["best_epoch"],
                "stopped_epoch": res["stopped_epoch"],
                "best_val_auprc": res["best_val_auprc"],
                "best_val_auroc": res["best_val_auroc"],
                "state_dict": res["state_dict"],
                "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            },
            os.path.join(rdir, "best_model.pt"),
        )
        np.savez_compressed(
            os.path.join(rdir, "val_predictions.npz"),
            study_id=va_data["study_ids"],
            subject_id=va_data["subject_ids"],
            y_true=va_data["y"],
            y_prob=res["val_prob"].astype(np.float32),
            y_logit=res["val_logit"].astype(np.float32),
        )
        plot_single_curve(df_log, f"Phase 2 — {rname.upper()} (D3 128-d, drop={adrop}, wd={wd})", res["best_epoch"], os.path.join(rdir, "training_curves.png"))

        m = full_val_metrics(va_data["y"], res["val_prob"], n_boot=2000, seed=42)
        m.update(
            {
                "proj_dim": SELECTED_DIM,
                "attn_num_heads": 8,
                "attn_dropout": float(adrop),
                "weight_decay": float(wd),
                "trainable_params": sanity["trainable_params"],
                "best_epoch": res["best_epoch"],
                "stopped_epoch": res["stopped_epoch"],
                "best_train_loss": res["best_train_loss"],
                "best_val_loss": res["best_val_loss"],
                "train_val_loss_gap": round(res["best_val_loss"] - res["best_train_loss"], 4),
                "train_elapsed_sec": res["train_elapsed_sec"],
                "subgroups": compute_subgroups(va_data["y"], res["val_prob"], va_data["selected_history_count"]),
            }
        )
        with open(os.path.join(rdir, "validation_metrics.json"), "w") as f:
            json.dump(m, f, indent=2)

        r_results[rname] = m
        r_probs[rname] = res["val_prob"]

    # Paired bootstrap vs R0 (and R3 vs R1, plus each vs Baseline A/B/Exp C)
    y_va = va_data["y"]
    paired: Dict[str, Any] = {}
    for rname in ("r1_drop02_wd1e4", "r2_drop03_wd1e4", "r3_drop02_wd1e3"):
        paired[f"{rname}_minus_r0"] = paired_bootstrap_compare(y_va, r_probs[rname], r0_prob, n_boot=2000, seed=42)
        for bname in ("baseline_a", "baseline_b", "experiment_c"):
            paired[f"{rname}_minus_{bname}"] = paired_bootstrap_compare(y_va, r_probs[rname], ref_probs[bname], n_boot=2000, seed=42)
    paired["r3_drop02_wd1e3_minus_r1_drop02_wd1e4"] = paired_bootstrap_compare(
        y_va, r_probs["r3_drop02_wd1e3"], r_probs["r1_drop02_wd1e4"], n_boot=2000, seed=42
    )

    with open(os.path.join(reg_root, "phase2_paired_bootstrap.json"), "w") as f:
        json.dump(paired, f, indent=2)

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.perf_counter() - t_all, 2),
        "selected_dimension": SELECTED_DIM,
        "selected_phase1_model": SELECTED_NAME,
        "verified_exp_c_attn_dropout": 0.1,
        "test_accessed": False,
        "models": r_results,
        "paired_bootstrap": paired,
    }
    with open(os.path.join(reg_root, "phase2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    # Combined Phase 2 curves
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4), dpi=150)
    styles = [
        ("r0_drop01_wd1e4_reused_d3", "R0 (0.1 / 1e-4)", "#1f77b4"),
        ("r1_drop02_wd1e4", "R1 (0.2 / 1e-4)", "#2ca02c"),
        ("r2_drop03_wd1e4", "R2 (0.3 / 1e-4)", "#ff7f0e"),
        ("r3_drop02_wd1e3", "R3 (0.2 / 1e-3)", "#d62728"),
    ]
    for rk, lbl, col in styles:
        dl = r_logs[rk]
        m = r_results[rk]
        axes[0].plot(dl["epoch"], dl["val_loss"], "o-", ms=3.5, color=col, label=f"{lbl} (Ep{m['best_epoch']})")
        axes[1].plot(dl["epoch"], dl["val_auprc"], "o-", ms=3.5, color=col, label=f"{lbl}: {m['auprc']:.4f}")
        axes[2].plot(dl["epoch"], dl["val_auroc"], "o-", ms=3.5, color=col, label=f"{lbl}: {m['auroc']:.4f}")
    axes[0].set_title("Val Loss"); axes[1].set_title("Val AUPRC"); axes[2].set_title("Val AUROC")
    for ax in axes:
        ax.set_xlabel("Epoch"); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    fig.suptitle("Phase 2 — Regularization Study at D3 (128-d, 8 heads)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(reg_root, "phase2_comparison_curves.png"), bbox_inches="tight")
    plt.close(fig)

    print("\n=== PHASE 2 CONSOLIDATED RESULTS (D3 128-d) ===")
    for rk, lbl, _ in styles:
        m = r_results[rk]
        s90 = m["operating_points"]["val_spec_90"]
        mf1 = m["operating_points"]["val_max_f1"]
        print(
            f"{lbl:16s} | Ep {m['best_epoch']:2d}/{m['stopped_epoch']:2d} | "
            f"tr/va={m['best_train_loss']:.4f}/{m['best_val_loss']:.4f} (gap {m['train_val_loss_gap']:+.4f}) | "
            f"AUROC={m['auroc']:.4f} {tuple(round(x,4) for x in m['auroc_95ci'])} | "
            f"AUPRC={m['auprc']:.4f} {tuple(round(x,4) for x in m['auprc_95ci'])} | "
            f"Brier={m['brier']:.4f} ECE={m['ece_15bins']:.4f} | "
            f"Spec90={s90['sensitivity']:.3f}/{s90['ppv']:.3f} | MaxF1={mf1['f1']:.4f}"
        )
    print("\n=== PHASE 2 PAIRED BOOTSTRAP VS R0 ===")
    for k in ("r1_drop02_wd1e4_minus_r0", "r2_drop03_wd1e4_minus_r0", "r3_drop02_wd1e3_minus_r0", "r3_drop02_wd1e3_minus_r1_drop02_wd1e4"):
        v = paired[k]
        print(
            f"{k:40s} | dAUROC={v['delta_auroc']:+.4f} [{v['delta_auroc_95ci'][0]:+.4f}, {v['delta_auroc_95ci'][1]:+.4f}] P>0={v['delta_auroc_p_gt_0']:.3f} | "
            f"dAUPRC={v['delta_auprc']:+.4f} [{v['delta_auprc_95ci'][0]:+.4f}, {v['delta_auprc_95ci'][1]:+.4f}] P>0={v['delta_auprc_p_gt_0']:.3f}"
        )


if __name__ == "__main__":
    main()
