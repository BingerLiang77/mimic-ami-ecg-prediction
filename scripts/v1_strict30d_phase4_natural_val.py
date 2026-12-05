#!/usr/bin/env python3
"""
v1 Strict 30d Supplementary Branch — Phase 4: Final Freeze & Complete Natural-Prevalence Validation Evaluation.

Evaluates frozen selected best Cross-Attention model:
  - Selected Candidate: 64-d, 8 heads, H2 M6 Temporal Top-5, attn_dropout=0.3, wd=1e-4 (r2_drop03_wd1e4, Ep 2)
Alongside frozen controls on the EXACT SAME complete natural-prevalence v1 Validation pool (~13,815 QC-clean, 158 pos):
  - F1: Matching Frozen ECGFounder Index-only (Ep 8)
  - F2: Matching Frozen ECGFounder Index + History Count (Ep 10)
  - H2 (1024-d): Uncompressed Reference Cross-Attention (Ep 2)
  - D64-R0: Regularization Reference (64-d, attn_dropout=0.1, wd=1e-4, Ep 2)

Strictly Validation-only. Held-out Test is NEVER accessed, loaded, or evaluated.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from typing import Any, Dict, List

warnings.filterwarnings("ignore", category=DeprecationWarning)

BASE_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening"
BRANCH_DIR = os.path.join(BASE_DIR, "v1_supplementary_ecgfounder_branch")
PREFLIGHT_DIR = os.path.join(BRANCH_DIR, "preflight")
EMB_DIR = os.path.join(BRANCH_DIR, "embeddings")
P1_DIR = os.path.join(BRANCH_DIR, "phase1_encoder")
P2_DIR = os.path.join(BRANCH_DIR, "phase2_history")
P3_DIR = os.path.join(BRANCH_DIR, "phase3_dim_reg")
P4_DIR = os.path.join(BRANCH_DIR, "phase4_natural_val")
os.makedirs(P4_DIR, exist_ok=True)

M6_SRC_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_m6_temporally_distributed_top5")
CA_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/cross_attention_m6")
PROG_DIR = os.path.join(CA_DIR, "progressive_dimensionality")
REPO_ROOT = "/Users/bingerliang/antigravity_projects/mimic-ami-ecg-github"
for p in (BRANCH_DIR, M6_SRC_DIR, CA_DIR, PROG_DIR, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wfdb
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from build_and_audit_m6 import select_m6_for_patient  # noqa: E402
from cross_attention_models import (  # noqa: E402
    BaselineAIndexOnlyHead,
    BaselineBIndexCountHead,
    ECGFounderSharedFrozenEncoder,
    ExperimentCM6CrossAttentionHead,
)
from dataset import HistoryCountStandardizer, interpolate_short_nans  # noqa: E402
from models.ecgfounder.ecgfounder_checkpoint import EXPECTED_12LEAD_CHECKPOINT_SHA256  # noqa: E402
from models.ecgfounder.ecgfounder_preprocessing import ECGFounderPreprocessor  # noqa: E402
from progressive_models import ProjectedM6CrossAttentionHead  # noqa: E402
from run_phase1_and_phase2 import subgroup_metrics  # noqa: E402
from train_baseline_b_and_exp_c import compute_ece, paired_bootstrap_compare  # noqa: E402

WFDB_ROOT = "/Users/bingerliang/antigravity_projects/mimic_data/mimic-iv-ecg"
RECORD_LIST_CSV = os.path.join(WFDB_ROOT, "record_list.csv")
PRETRAINED_CKPT = os.path.join(BASE_DIR, "ecgfounder_upstream/checkpoints/12_lead_ECGFounder.pth")
QC_DIR = os.path.join(BASE_DIR, "v2_experiments/expanded_ecg_candidate_cohort_90d")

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


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, th: float, src: str) -> Dict[str, Any]:
    yp = (y_prob >= th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "threshold": float(th), "source": src,
        "sensitivity": float(sens), "specificity": float(spec),
        "ppv": float(ppv), "npv": float(npv), "f1": float(f1),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def find_spec_th(y_true: np.ndarray, y_prob: np.ndarray, min_spec: float) -> float:
    fpr, tpr, ths = roc_curve(y_true, y_prob)
    ok = np.where((1.0 - fpr) >= min_spec)[0]
    return float(ths[int(ok[np.argmax(tpr[ok])])]) if len(ok) > 0 else 0.5


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device}", flush=True)

    # 1. Build complete natural-prevalence v1 Validation pool (strictly NO Test)
    psa = pd.read_csv(os.path.join(BASE_DIR, "sampled_cohort_1_10/patient_split_assignments.csv"), usecols=["subject_id", "split_partition"])
    tr_subjs = set(psa.loc[psa["split_partition"] == "train", "subject_id"].astype(np.int64))
    va_subjs = set(psa.loc[psa["split_partition"] == "validation", "subject_id"].astype(np.int64))
    te_subjs = set(psa.loc[psa["split_partition"] == "test", "subject_id"].astype(np.int64))
    assert len(va_subjs & tr_subjs) == 0 and len(va_subjs & te_subjs) == 0

    pos_all = pd.read_csv(os.path.join(BASE_DIR, "sampled_cohort_1_10/positive_cohort_primary.csv"), usecols=["subject_id", "index_study_id", "index_ecg_time"])
    neg_all = pd.read_csv(os.path.join(BASE_DIR, "frozen_negative_candidate_cohort/negative_candidate_pool.csv"), usecols=["subject_id", "index_study_id", "index_ecg_time"])
    val_pos = pos_all[pos_all["subject_id"].astype(np.int64).isin(va_subjs)].copy()
    val_pos["label"] = 1
    val_neg = neg_all[neg_all["subject_id"].astype(np.int64).isin(va_subjs)].copy()
    val_neg["label"] = 0
    val_nat_raw = pd.concat([val_pos, val_neg], ignore_index=True)
    val_nat_raw["subject_id"] = val_nat_raw["subject_id"].astype(np.int64)
    val_nat_raw["index_study_id"] = val_nat_raw["index_study_id"].astype(np.int64)

    # Apply exact technical QC (preprocessing_compatible == True)
    qc_all = pd.concat(
        [
            pd.read_parquet(os.path.join(QC_DIR, "expanded_ecg_candidates_90d.parquet"), columns=["study_id", "preprocessing_compatible"]),
            pd.read_parquet(os.path.join(QC_DIR, "excluded_records_90d.parquet"), columns=["study_id", "preprocessing_compatible"]),
        ],
        ignore_index=True,
    )
    qc_ok_set = set(qc_all.loc[qc_all["preprocessing_compatible"] == True, "study_id"].astype(np.int64))  # noqa: E712
    val_nat = val_nat_raw[val_nat_raw["index_study_id"].isin(qc_ok_set)].reset_index(drop=True)

    # Verify all 158 matched Val positives and all 1,588 matched Val negatives are present
    matched_idx = pd.read_parquet(os.path.join(PREFLIGHT_DIR, "v1_tv_index_manifest.parquet"))
    matched_va = matched_idx[matched_idx["split"] == "val"].reset_index(drop=True)
    assert set(matched_va.loc[matched_va["label"] == 1, "index_study_id"].astype(np.int64)) == set(val_nat.loc[val_nat["label"] == 1, "index_study_id"])
    assert set(matched_va["index_study_id"].astype(np.int64)).issubset(set(val_nat["index_study_id"]))
    assert val_nat["subject_id"].nunique() == len(val_nat) and val_nat["index_study_id"].nunique() == len(val_nat)
    assert len(set(val_nat["subject_id"]) & tr_subjs) == 0 and len(set(val_nat["subject_id"]) & te_subjs) == 0
    print(
        f"[NATURAL VAL VERIFIED] N={len(val_nat):,d} (pos={int(val_nat['label'].sum())}, neg={int((val_nat['label']==0).sum())}, "
        f"prev={val_nat['label'].mean()*100:.3f}%, qc_excluded={len(val_nat_raw)-len(val_nat)})",
        flush=True,
    )

    # 2. Run M6 Temporal Top-5 selection across all natural Val patients
    rl = pd.read_csv(RECORD_LIST_CSV, usecols=["subject_id", "study_id", "ecg_time", "path"])
    rl = rl[rl["subject_id"].isin(va_subjs) & rl["study_id"].isin(qc_ok_set)].copy()
    rl["ecg_dt"] = pd.to_datetime(rl["ecg_time"])
    ecgs_by_subj: Dict[int, List[Dict[str, Any]]] = {}
    for row in rl.itertuples(index=False):
        ecgs_by_subj.setdefault(int(row.subject_id), []).append(
            {
                "historical_study_id": int(row.study_id),
                "historical_dt": row.ecg_dt,
                "wfdb_rel_path": str(row.path),
            }
        )

    val_nat["index_dt"] = pd.to_datetime(val_nat["index_ecg_time"])
    val_nat["wfdb_rel_path"] = [
        f"files/p{str(int(s))[:4]}/p{int(s)}/s{int(st)}/{int(st)}"
        for s, st in zip(val_nat["subject_id"], val_nat["index_study_id"])
    ]
    orig_counts = np.zeros(len(val_nat), dtype=np.int64)
    sel_counts = np.zeros(len(val_nat), dtype=np.int64)
    all_sel_rows: List[Dict[str, Any]] = []

    for pi, crow in enumerate(val_nat.itertuples(index=False)):
        sid = int(crow.subject_id)
        idx_stid = int(crow.index_study_id)
        idx_dt = crow.index_dt
        cands = []
        for rec in ecgs_by_subj.get(sid, []):
            if rec["historical_study_id"] == idx_stid:
                continue
            ds = (idx_dt - rec["historical_dt"]).total_seconds()
            if ds <= 0.0:
                continue
            days = ds / 86400.0
            if days > 365.0:
                continue
            cands.append(
                {
                    "patient_row_idx": pi,
                    "historical_study_id": str(rec["historical_study_id"]),
                    "wfdb_rel_path": rec["wfdb_rel_path"],
                    "days_before_index": float(days),
                }
            )
        selected = select_m6_for_patient(cands)
        orig_counts[pi] = len(cands)
        sel_counts[pi] = len(selected)
        all_sel_rows.extend(selected)

    # 3. Reuse cached embeddings from v1_tv_and_history_embeddings.npz; extract ONLY missing ECGs
    cached = np.load(os.path.join(EMB_DIR, "v1_tv_and_history_embeddings.npz"), allow_pickle=True)
    c_embs = np.array(cached["embeddings"], dtype=np.float32, copy=True)
    c_sids = np.asarray(cached["study_ids"], dtype=str)
    emb_map: Dict[str, np.ndarray] = {s: c_embs[i] for i, s in enumerate(c_sids.tolist())}

    needed: Dict[str, str] = {}
    for st, rp in zip(val_nat["index_study_id"].astype(str), val_nat["wfdb_rel_path"].astype(str)):
        if st not in emb_map:
            needed[st] = rp
    for r in all_sel_rows:
        st = r["historical_study_id"]
        if st not in emb_map:
            needed[st] = r["wfdb_rel_path"]

    print(f"[EMBEDDINGS] Reusing cached embeddings; extracting {len(needed):,d} additional natural-Val ECGs...", flush=True)
    if len(needed) > 0:
        assert sha256_file(PRETRAINED_CKPT) == EXPECTED_12LEAD_CHECKPOINT_SHA256
        encoder = ECGFounderSharedFrozenEncoder(PRETRAINED_CKPT, device=device, verify_sha256=True)
        n_sids = sorted(needed.keys())
        n_paths = [needed[s] for s in n_sids]
        n_embs = np.empty((len(n_sids), 1024), dtype=np.float32)
        t_ex = time.perf_counter()
        workers, chunk_size, infer_bs = 8, 2048, 128
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
            for c0 in range(0, len(n_sids), chunk_size):
                c1 = min(c0 + chunk_size, len(n_sids))
                sub = n_paths[c0:c1]
                batches = [sub[i::workers] for i in range(workers)]
                parts = list(pool.map(_decode_batch, [b for b in batches if b]))
                wf_chunk = np.empty((len(sub), 12, 5000), dtype=np.float32)
                for bi, part in enumerate(parts):
                    wf_chunk[bi::workers] = part
                with torch.inference_mode():
                    for i0 in range(0, len(sub), infer_bs):
                        i1 = min(i0 + infer_bs, len(sub))
                        xb = torch.from_numpy(wf_chunk[i0:i1]).to(device)
                        eb = encoder(xb).float().cpu().numpy()
                        assert np.isfinite(eb).all()
                        n_embs[c0 + i0 : c0 + i1] = eb
                print(f"  [nat_val_emb] {c1:,}/{len(n_sids):,} ({c1 / max(time.perf_counter()-t_ex, 1e-6):.0f} ECG/s)", flush=True)
        np.savez(os.path.join(P4_DIR, "additional_natural_val_embeddings.npz"), study_ids=np.array(n_sids, dtype=object), embeddings=n_embs)
        for i, s in enumerate(n_sids):
            emb_map[s] = n_embs[i]

    # Assemble tensors for natural Val
    n_nat = len(val_nat)
    X_idx = np.stack([emb_map[str(s)] for s in val_nat["index_study_id"].tolist()], axis=0).astype(np.float32)
    X_hist = np.zeros((n_nat, 5, 1024), dtype=np.float32)
    hist_days = np.zeros((n_nat, 5), dtype=np.float32)
    hist_mask = np.zeros((n_nat, 5), dtype=np.bool_)
    for r in all_sel_rows:
        pi = int(r["patient_row_idx"])
        rk = int(r["history_rank"]) - 1
        X_hist[pi, rk] = emb_map[r["historical_study_id"]]
        hist_days[pi, rk] = float(r["days_before_index"])
        hist_mask[pi, rk] = True

    # Load frozen checkpoints & exact Train-only standardizer
    ck_r2 = torch.load(os.path.join(P3_DIR, "r2_drop03_wd1e4_best_model.pt"), map_location="cpu", weights_only=False)
    ck_r0 = torch.load(os.path.join(P3_DIR, "d_64d_best_model.pt"), map_location="cpu", weights_only=False)
    ck_h2 = torch.load(os.path.join(P2_DIR, "h2_m6_top5_1024d_best_model.pt"), map_location="cpu", weights_only=False)
    ck_f2 = torch.load(os.path.join(P1_DIR, "f2_index_count_best_model.pt"), map_location="cpu", weights_only=False)
    ck_f1 = torch.load(os.path.join(P1_DIR, "f1_index_only_best_model.pt"), map_location="cpu", weights_only=False)

    sd_cfg = ck_r2["count_standardizer"]
    stdz = HistoryCountStandardizer(mean=sd_cfg["train_log1p_mean"], std=sd_cfg["train_log1p_std"])
    count_z = np.array([stdz.transform_scalar(c) for c in orig_counts], dtype=np.float32)

    def _infer(mod: torch.nn.Module, mode: str) -> np.ndarray:
        mod = mod.to(device).eval()
        out = np.empty(n_nat, dtype=np.float64)
        bs = 256
        with torch.inference_mode():
            for i0 in range(0, n_nat, bs):
                i1 = min(i0 + bs, n_nat)
                xi = torch.from_numpy(X_idx[i0:i1]).to(device)
                if mode == "idx":
                    lg = mod(xi)
                elif mode == "cnt":
                    lg = mod(xi, torch.from_numpy(count_z[i0:i1]).to(device))
                else:
                    lg = mod(
                        xi,
                        torch.from_numpy(X_hist[i0:i1]).to(device),
                        torch.from_numpy(hist_days[i0:i1]).to(device),
                        torch.from_numpy(hist_mask[i0:i1]).to(device),
                        torch.from_numpy(count_z[i0:i1]).to(device),
                    )
                out[i0:i1] = lg.float().cpu().numpy()
        return 1.0 / (1.0 + np.exp(-np.clip(out, -50.0, 50.0)))

    m_r2 = ProjectedM6CrossAttentionHead(1024, 64, 128, 8, 0.3, 256, 0.3); m_r2.load_state_dict(ck_r2["state_dict"])
    m_r0 = ProjectedM6CrossAttentionHead(1024, 64, 128, 8, 0.1, 256, 0.3); m_r0.load_state_dict(ck_r0["state_dict"])
    m_h2 = ExperimentCM6CrossAttentionHead(1024, 128, 8, 0.1, 256, 0.3, True); m_h2.load_state_dict(ck_h2["state_dict"])
    m_f2 = BaselineBIndexCountHead(1024, 256, 0.3); m_f2.load_state_dict(ck_f2["state_dict"])
    m_f1 = BaselineAIndexOnlyHead(1024, 256, 0.3); m_f1.load_state_dict(ck_f1["state_dict"])

    probs = {
        "selected_64d_r2": _infer(m_r2, "ca"),
        "ref_64d_r0": _infer(m_r0, "ca"),
        "ref_1024d_h2": _infer(m_h2, "ca"),
        "ctrl_f2_index_count": _infer(m_f2, "cnt"),
        "ctrl_f1_index_only": _infer(m_f1, "idx"),
    }

    # Verify exact reproduction on matched 1,746 Val for selected_64d_r2
    sid_to_i = {str(s): i for i, s in enumerate(val_nat["index_study_id"].tolist())}
    r2_ref = np.load(os.path.join(P3_DIR, "r2_drop03_wd1e4_val_predictions.npz"), allow_pickle=True)
    repro = np.array([probs["selected_64d_r2"][sid_to_i[str(s)]] for s in r2_ref["study_id"]])
    md = float(np.abs(repro - r2_ref["y_prob"]).max())
    assert md < 1e-4, f"Repro mismatch: {md}"
    print(f"[REPRO CHECK selected_64d_r2] Matched 1,746 Val max_abs_diff = {md:.2e} (PASS)", flush=True)

    # Save predictions
    pred_df = pd.DataFrame(
        {
            "subject_id": val_nat["subject_id"].astype(str),
            "index_study_id": val_nat["index_study_id"].astype(str),
            "label": val_nat["label"].to_numpy(dtype=np.int64),
            "original_qc_historical_count": orig_counts,
            "selected_history_count": sel_counts,
            **{f"prob_{k}": v.astype(np.float32) for k, v in probs.items()},
        }
    )
    pred_df.to_parquet(os.path.join(P4_DIR, "natural_validation_predictions.parquet"), index=False)

    # Load frozen matched-Val operating thresholds for selected_64d_r2 from phase3_summary.json
    with open(os.path.join(P3_DIR, "phase3_summary.json")) as f:
        p3s = json.load(f)
    r2_matched_ops = p3s["phase3b_models"]["r2_drop03_wd1e4"]["operating_points"]

    y_nat = val_nat["label"].to_numpy(dtype=np.int64)
    prev = float(y_nat.mean())

    # 2,000-replicate bootstrap for each model + paired comparisons
    rng = np.random.default_rng(42)
    pos_idx = np.where(y_nat == 1)[0]
    neg_idx = np.where(y_nat == 0)[0]
    model_metrics: Dict[str, Any] = {}
    for k, p in probs.items():
        aucs, prs = np.empty(2000), np.empty(2000)
        r_loc = np.random.default_rng(42)
        for b in range(2000):
            idx = np.concatenate([pos_idx[r_loc.integers(0, len(pos_idx), len(pos_idx))], neg_idx[r_loc.integers(0, len(neg_idx), len(neg_idx))]])
            aucs[b] = roc_auc_score(y_nat[idx], p[idx])
            prs[b] = average_precision_score(y_nat[idx], p[idx])
        auroc = float(roc_auc_score(y_nat, p))
        auprc = float(average_precision_score(y_nat, p))
        mm = {
            "auroc": auroc, "auroc_95ci": [float(np.percentile(aucs, 2.5)), float(np.percentile(aucs, 97.5))],
            "auprc": auprc, "auprc_95ci": [float(np.percentile(prs, 2.5)), float(np.percentile(prs, 97.5))],
            "auprc_lift_over_prevalence": float(auprc / prev),
            "brier": float(brier_score_loss(y_nat, p)),
            "ece_15bins": compute_ece(y_nat, p, 15),
            "subgroups": subgroup_metrics(y_nat, p, orig_counts),
        }
        if k == "selected_64d_r2":
            mm["frozen_matched_val_thresholds"] = {
                f"frozen_{tk}": metrics_at_threshold(y_nat, p, float(r2_matched_ops[tk]["threshold"]), f"frozen_from_matched_val ({tk})")
                for tk in ("val_youden_j", "val_spec_90", "val_max_f1", "default_0_5")
            }
            mm["exploratory_natural_val_thresholds"] = {
                "exploratory_spec_90": metrics_at_threshold(y_nat, p, find_spec_th(y_nat, p, 0.90), "exploratory_selected_on_natural_val (Spec>=90%)"),
                "exploratory_spec_95": metrics_at_threshold(y_nat, p, find_spec_th(y_nat, p, 0.95), "exploratory_selected_on_natural_val (Spec>=95%)"),
            }
        model_metrics[k] = mm

    paired = {
        f"selected_64d_r2_minus_{ref}": paired_bootstrap_compare(y_nat, probs["selected_64d_r2"], probs[ref], n_boot=2000, seed=42)
        for ref in ("ctrl_f1_index_only", "ctrl_f2_index_count", "ref_1024d_h2", "ref_64d_r0")
    }

    # Plot ROC, PR, Calibration curves
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=150)
    styles = [
        ("selected_64d_r2", "Selected 64d-R2 (M6 Top-5)", "#d62728", 2.2),
        ("ref_64d_r0", "Ref 64d-R0 (drop=0.1)", "#ff7f0e", 1.5),
        ("ref_1024d_h2", "Ref 1024d-H2", "#9467bd", 1.5),
        ("ctrl_f2_index_count", "Control F2 (Index+Count)", "#2ca02c", 1.7),
        ("ctrl_f1_index_only", "Control F1 (Index-only)", "#1f77b4", 1.7),
    ]
    for k, lbl, col, lw in styles:
        p = probs[k]; m = model_metrics[k]
        fpr, tpr, _ = roc_curve(y_nat, p)
        axes[0].plot(fpr, tpr, lw=lw, color=col, label=f"{lbl}: {m['auroc']:.4f}")
        prec, rec, _ = precision_recall_curve(y_nat, p)
        axes[1].plot(rec, prec, lw=lw, color=col, label=f"{lbl}: {m['auprc']:.4f} ({m['auprc_lift_over_prevalence']:.2f}x)")
        bins = np.linspace(0, 1, 16)
        bx, by = [], []
        for i in range(15):
            mk = (p >= bins[i]) & (p <= bins[i + 1]) if i == 14 else (p >= bins[i]) & (p < bins[i + 1])
            if mk.sum() >= 5:
                bx.append(float(p[mk].mean())); by.append(float(y_nat[mk].mean()))
        axes[2].plot(bx, by, "o-", lw=lw * 0.85, ms=3.5, color=col, label=f"{lbl}: ECE={m['ece_15bins']:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title(f"v1 Natural Val ROC (N={n_nat:,d}, Prev={prev*100:.2f}%)"); axes[0].set_xlabel("1 - Spec"); axes[0].set_ylabel("Sens")
    axes[1].axhline(prev, color="gray", ls="--", lw=1.1, label=f"Prev ({prev*100:.2f}%)")
    axes[1].set_title("v1 Natural Val PR Curve"); axes[1].set_xlabel("Recall"); axes[1].set_ylabel("PPV"); axes[1].set_ylim([0, 0.35])
    axes[2].plot([0, 0.6], [0, 0.6], "k--", lw=1, alpha=0.5)
    axes[2].set_title("Calibration Plot (Validation-Only)"); axes[2].set_xlabel("Mean Pred Prob"); axes[2].set_ylabel("Obs Pos Rate"); axes[2].set_xlim([0, 0.6]); axes[2].set_ylim([0, 0.6])
    for ax in axes:
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)
    fig.suptitle("v1 Strict 30d — Natural-Prevalence Validation (Validation-Only, Test Untouched)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(P4_DIR, "natural_validation_curves.png"), bbox_inches="tight")
    plt.close(fig)

    out = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_only": True,
        "test_accessed": False,
        "cohort": {"n_total": int(n_nat), "n_pos": int(y_nat.sum()), "n_neg": int((y_nat == 0).sum()), "prevalence": prev, "n_selected_history": int(len(all_sel_rows))},
        "models": model_metrics,
        "paired_bootstrap": paired,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(P4_DIR, "natural_validation_summary.json"), "w") as f:
        json.dump(out, f, indent=2)

    print("\n=== PHASE 4 NATURAL-PREVALENCE VALIDATION (VALIDATION-ONLY) ===")
    for k, _, _, _ in styles:
        m = model_metrics[k]
        print(f"{k:22s} | AUROC={m['auroc']:.4f} {tuple(round(x,4) for x in m['auroc_95ci'])} | AUPRC={m['auprc']:.4f} {tuple(round(x,4) for x in m['auprc_95ci'])} ({m['auprc_lift_over_prevalence']:.2f}x) | Brier={m['brier']:.4f} ECE={m['ece_15bins']:.4f}")
    print("\n=== PHASE 4 PAIRED BOOTSTRAP (2,000 REPLICATES) ===")
    for k, v in paired.items():
        print(f"{k:42s} | dAUROC={v['delta_auroc']:+.4f} [{v['delta_auroc_95ci'][0]:+.4f},{v['delta_auroc_95ci'][1]:+.4f}] P>0={v['delta_auroc_p_gt_0']:.3f} | dAUPRC={v['delta_auprc']:+.4f} [{v['delta_auprc_95ci'][0]:+.4f},{v['delta_auprc_95ci'][1]:+.4f}] P>0={v['delta_auprc_p_gt_0']:.3f}")


if __name__ == "__main__":
    main()
