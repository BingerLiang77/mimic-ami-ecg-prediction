#!/usr/bin/env python3
"""
Natural-Prevalence Validation Evaluation — Frozen R0 (D3 128-d) vs Frozen R3 (D3 128-d, drop=0.2, wd=1e-3).

- Validation-only (N=13,489: 301 pos + 13,188 neg, prev=2.23%). Strictly ZERO Held-out Test access.
- Reuses cached 1024-d index embeddings (val_natural_pool_embeddings.npz) and cached matched-Val
  M6 historical embeddings (val_m6_history_embeddings.npz); extracts ONLY additional historical ECGs
  for the 10,178 newly included Validation negatives using frozen 12_lead_ECGFounder.pth.
- Does NOT retrain, fine-tune, recalibrate, or modify R0 or R3 checkpoints.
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

REG_DIR = os.path.dirname(os.path.abspath(__file__))
PROG_DIR = os.path.dirname(REG_DIR)
CA_DIR = os.path.dirname(PROG_DIR)
BRANCH_DIR = os.path.dirname(CA_DIR)
BASE_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening"
M6_SRC_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_m6_temporally_distributed_top5")
REPO_ROOT = "/Users/bingerliang/antigravity_projects/mimic-ami-ecg-github"

for p in (PROG_DIR, CA_DIR, M6_SRC_DIR, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wfdb
import yaml
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from build_and_audit_m6 import select_m6_for_patient  # noqa: E402
from cross_attention_models import ECGFounderSharedFrozenEncoder  # noqa: E402
from dataset import HistoryCountStandardizer, interpolate_short_nans  # noqa: E402
from models.ecgfounder.ecgfounder_preprocessing import ECGFounderPreprocessor  # noqa: E402
from progressive_models import ProjectedM6CrossAttentionHead  # noqa: E402

V2_DIR = os.path.join(BASE_DIR, "v2_cohort_c5_90d")
RECORD_LIST_CSV = "/Users/bingerliang/antigravity_projects/mimic_data/mimic-iv-ecg/record_list.csv"
QC_DIR = os.path.join(BASE_DIR, "v2_experiments/expanded_ecg_candidate_cohort_90d")
WFDB_ROOT = "/Users/bingerliang/antigravity_projects/mimic_data/mimic-iv-ecg"
OUT_DIR = os.path.join(REG_DIR, "natural_val_eval")
os.makedirs(OUT_DIR, exist_ok=True)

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


def metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, th: float, label_note: str) -> Dict[str, Any]:
    y_pred = (y_prob >= th).astype(np.int64)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    f1 = (2 * tp) / (2 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
    return {
        "threshold": float(th),
        "threshold_source": label_note,
        "sensitivity": float(sens),
        "specificity": float(spec),
        "ppv": float(ppv),
        "npv": float(npv),
        "f1": float(f1),
        "balanced_accuracy": float(0.5 * (sens + spec)),
        "predicted_positive_count": int(tp + fp),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
    }


def find_exploratory_spec_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_spec: float) -> float:
    fpr, tpr, roc_th = roc_curve(y_true, y_prob)
    spec = 1.0 - fpr
    ok = np.where(spec >= min_spec)[0]
    return float(roc_th[int(ok[np.argmax(tpr[ok])])]) if len(ok) > 0 else 0.5


def main() -> None:
    t0_all = time.perf_counter()
    with open(os.path.join(CA_DIR, "config.yaml"), "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device} (torch {torch.__version__})", flush=True)

    # 1. Verify natural-prevalence Validation cohort (strictly no Test access)
    pos_df = pd.read_csv(os.path.join(V2_DIR, "v2_c5_positive_cohort_manifest.csv"))
    neg_df = pd.read_csv(os.path.join(V2_DIR, "v2_c5_negative_pool_manifest.csv"))

    val_pos = pos_df[pos_df["split"] == "val"].copy()
    val_neg = neg_df[neg_df["split"] == "val"].copy()
    val_nat = pd.concat([val_pos, val_neg], ignore_index=True)

    assert len(val_nat) == 13489, f"Expected 13,489, got {len(val_nat)}"
    assert len(val_pos) == 301 and len(val_neg) == 13188
    assert val_nat["subject_id"].nunique() == 13489
    assert val_nat["index_study_id"].nunique() == 13489

    # Check disjointness with Train & Test patient IDs (from split column only; NEVER reads Test manifest/labels/waveforms)
    tr_subjs = set(pos_df.loc[pos_df["split"] == "train", "subject_id"]) | set(neg_df.loc[neg_df["split"] == "train", "subject_id"])
    te_subjs = set(pos_df.loc[pos_df["split"] == "test", "subject_id"]) | set(neg_df.loc[neg_df["split"] == "test", "subject_id"])
    va_subjs = set(val_nat["subject_id"])
    assert len(va_subjs & tr_subjs) == 0 and len(va_subjs & te_subjs) == 0

    # Verify all 301 positives and all 3,010 matched negatives are exact subset of val_nat
    matched_pat = pd.read_parquet(cfg["data"]["m6_patient_manifest"])
    matched_val = matched_pat[matched_pat["split"] == "val"].reset_index(drop=True)
    matched_pos_sids = set(matched_val.loc[matched_val["label"] == 1, "subject_id"].astype(str))
    matched_neg_sids = set(matched_val.loc[matched_val["label"] == 0, "subject_id"].astype(str))
    assert set(val_pos["subject_id"].astype(str)) == matched_pos_sids
    assert matched_neg_sids.issubset(set(val_neg["subject_id"].astype(str)))
    val_nat["in_matched_1_10_val"] = val_nat["subject_id"].astype(str).isin(matched_pos_sids | matched_neg_sids)
    print(
        f"[COHORT VERIFIED] N={len(val_nat):,d} (pos={len(val_pos)}, neg={len(val_neg)}, prev={val_nat['label'].mean()*100:.2f}%, "
        f"matched={int(val_nat['in_matched_1_10_val'].sum()):,d}, additional_neg={int((~val_nat['in_matched_1_10_val']).sum()):,d})",
        flush=True,
    )

    # 2. Load cached 1024-d index embeddings for all 13,489 natural-Val ECGs & verify 1:1 alignment
    nat_idx_npz = np.load(os.path.join(BRANCH_DIR, "embeddings/val_natural_pool_embeddings.npz"), allow_pickle=True)
    X_idx = np.array(nat_idx_npz["embeddings"], dtype=np.float32, copy=True, order="C")
    assert np.array_equal(np.asarray(nat_idx_npz["study_ids"], dtype=str), val_nat["index_study_id"].astype(str).to_numpy())
    assert np.array_equal(np.asarray(nat_idx_npz["subject_ids"], dtype=str), val_nat["subject_id"].astype(str).to_numpy())
    assert np.array_equal(np.asarray(nat_idx_npz["labels"], dtype=np.int64), val_nat["label"].to_numpy(dtype=np.int64))
    assert X_idx.shape == (13489, 1024) and np.isfinite(X_idx).all()
    print("[INDEX EMBEDDINGS] Reused & verified cached val_natural_pool_embeddings.npz (13,489 x 1024).", flush=True)

    # 3. Run exact M6 Temporal Top-5 selection for all 13,489 Validation patients
    rl = pd.read_csv(RECORD_LIST_CSV, usecols=["subject_id", "study_id", "ecg_time", "path"])
    rl = rl[rl["subject_id"].isin(va_subjs)].copy()
    qc_all = pd.concat(
        [
            pd.read_parquet(os.path.join(QC_DIR, "expanded_ecg_candidates_90d.parquet"), columns=["study_id", "preprocessing_compatible"]),
            pd.read_parquet(os.path.join(QC_DIR, "excluded_records_90d.parquet"), columns=["study_id", "preprocessing_compatible"]),
        ],
        ignore_index=True,
    )
    rl = rl.merge(qc_all, on="study_id", how="left")
    rl_qc = rl[rl["preprocessing_compatible"] == True].copy()  # noqa: E712
    rl_qc["ecg_dt"] = pd.to_datetime(rl_qc["ecg_time"])

    ecgs_by_subj: Dict[int, List[Dict[str, Any]]] = {}
    for row in rl_qc.itertuples(index=False):
        ecgs_by_subj.setdefault(int(row.subject_id), []).append(
            {
                "historical_study_id": int(row.study_id),
                "historical_ecg_time": str(row.ecg_time),
                "historical_dt": row.ecg_dt,
                "wfdb_rel_path": str(row.path),
            }
        )

    val_nat["index_dt"] = pd.to_datetime(val_nat["index_ecg_time"])
    orig_counts = np.zeros(len(val_nat), dtype=np.int64)
    sel_counts = np.zeros(len(val_nat), dtype=np.int64)
    all_selected_rows: List[Dict[str, Any]] = []

    for pi, crow in enumerate(val_nat.itertuples(index=False)):
        sid = int(crow.subject_id)
        idx_stid = int(crow.index_study_id)
        idx_dt = crow.index_dt
        cands = []
        for rec in ecgs_by_subj.get(sid, []):
            if rec["historical_study_id"] == idx_stid:
                continue
            delta_sec = (idx_dt - rec["historical_dt"]).total_seconds()
            if delta_sec <= 0.0:
                continue
            days = delta_sec / 86400.0
            if days > 365.0:
                continue
            cands.append(
                {
                    "patient_row_idx": pi,
                    "subject_id": str(sid),
                    "index_study_id": str(idx_stid),
                    "historical_study_id": str(rec["historical_study_id"]),
                    "wfdb_rel_path": rec["wfdb_rel_path"],
                    "days_before_index": float(days),
                }
            )
        selected = select_m6_for_patient(cands)
        orig_counts[pi] = len(cands)
        sel_counts[pi] = len(selected)
        all_selected_rows.extend(selected)

    print(
        f"[M6 SELECTION] Total selected historical ECGs across 13,489 natural Val patients: {len(all_selected_rows):,d} "
        f"(H0={int((sel_counts==0).sum()):,d}, H>=1={int((sel_counts>0).sum()):,d})",
        flush=True,
    )

    # 4. Reuse cached matched-Val historical embeddings; extract ONLY missing additional historical ECGs
    cached_vh = np.load(os.path.join(CA_DIR, "embeddings/val_m6_history_embeddings.npz"), allow_pickle=True)
    cached_h_embs = np.array(cached_vh["embeddings"], dtype=np.float32, copy=True)
    cached_h_sids = np.asarray(cached_vh["historical_study_ids"], dtype=str)
    cached_map = {s: i for i, s in enumerate(cached_h_sids.tolist())}

    to_extract_rows = [r for r in all_selected_rows if r["historical_study_id"] not in cached_map]
    n_reused = len(all_selected_rows) - len(to_extract_rows)
    print(f"[HIST CACHE] Reusing {n_reused:,d} cached matched-Val historical embeddings; extracting {len(to_extract_rows):,d} additional ECGs...", flush=True)

    extra_cache_path = os.path.join(OUT_DIR, "additional_val_history_embeddings.npz")
    extra_map: Dict[str, np.ndarray] = {}
    if len(to_extract_rows) > 0:
        if os.path.exists(extra_cache_path):
            ex_npz = np.load(extra_cache_path, allow_pickle=True)
            ex_sids = np.asarray(ex_npz["historical_study_ids"], dtype=str)
            ex_embs = np.array(ex_npz["embeddings"], dtype=np.float32, copy=True)
            if set(ex_sids.tolist()) >= set(r["historical_study_id"] for r in to_extract_rows):
                extra_map = {s: ex_embs[i] for i, s in enumerate(ex_sids.tolist())}
                print(f"[HIST CACHE] Loaded {len(extra_map):,d} additional embeddings from existing cache.", flush=True)

        if not extra_map:
            ckpt_path = cfg["encoder"]["checkpoint_path"]
            assert sha256_file(ckpt_path) == cfg["encoder"]["expected_sha256"]
            encoder = ECGFounderSharedFrozenEncoder(ckpt_path, device=device, verify_sha256=True)
            rel_paths = [r["wfdb_rel_path"] for r in to_extract_rows]
            h_ids = [r["historical_study_id"] for r in to_extract_rows]
            n_ex = len(rel_paths)
            ex_embs = np.empty((n_ex, 1024), dtype=np.float32)
            t_ex = time.perf_counter()
            workers, chunk_size, infer_bs = 8, 2048, 128
            with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
                for c0 in range(0, n_ex, chunk_size):
                    c1 = min(c0 + chunk_size, n_ex)
                    sub = rel_paths[c0:c1]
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
                            ex_embs[c0 + i0 : c0 + i1] = eb
                    print(f"  [extra_hist] {c1:,}/{n_ex:,} ({c1 / max(time.perf_counter()-t_ex, 1e-6):.0f} ECG/s)", flush=True)
            np.savez(
                extra_cache_path,
                embeddings=ex_embs,
                historical_study_ids=np.array(h_ids, dtype=object),
            )
            extra_map = {h_ids[i]: ex_embs[i] for i in range(n_ex)}
            print(f"[EXTRA HIST DONE] Extracted {n_ex:,d} additional historical ECGs in {time.perf_counter()-t_ex:.2f}s", flush=True)

    # Assemble (13489, 5, 1024) historical tensor
    n_nat = len(val_nat)
    X_hist = np.zeros((n_nat, 5, 1024), dtype=np.float32)
    hist_days = np.zeros((n_nat, 5), dtype=np.float32)
    hist_mask = np.zeros((n_nat, 5), dtype=np.bool_)
    for r in all_selected_rows:
        pi = int(r["patient_row_idx"])
        rk = int(r["history_rank"]) - 1
        hsid = r["historical_study_id"]
        emb = cached_h_embs[cached_map[hsid]] if hsid in cached_map else extra_map[hsid]
        X_hist[pi, rk] = emb
        hist_days[pi, rk] = float(r["days_before_index"])
        hist_mask[pi, rk] = True
    assert int(hist_mask.sum()) == len(all_selected_rows)

    # 5. Load frozen R0 & R3 checkpoints (exact Train-only count standardizer from checkpoints)
    r0_ckpt_path = os.path.join(PROG_DIR, "d3_128d/best_model.pt")
    r3_ckpt_path = os.path.join(REG_DIR, "r3_drop02_wd1e3/best_model.pt")
    r0_ckpt = torch.load(r0_ckpt_path, map_location="cpu", weights_only=False)
    r3_ckpt = torch.load(r3_ckpt_path, map_location="cpu", weights_only=False)

    stdz_d = r0_ckpt["config"]["count_standardizer"]
    assert stdz_d == r3_ckpt["config"]["count_standardizer"]
    stdz = HistoryCountStandardizer(mean=stdz_d["train_log1p_mean"], std=stdz_d["train_log1p_std"])
    count_z = np.array([stdz.transform_scalar(c) for c in orig_counts], dtype=np.float32)

    def _run_inference(ckpt_dict: Dict[str, Any], attn_drop: float) -> tuple[np.ndarray, np.ndarray]:
        m = ProjectedM6CrossAttentionHead(
            in_embed_dim=1024,
            proj_dim=128,
            time_hidden_dim=128,
            attn_num_heads=8,
            attn_dropout=attn_drop,
            classifier_hidden_dim=256,
            classifier_dropout=0.3,
        ).to(device)
        m.load_state_dict(ckpt_dict["state_dict"], strict=True)
        m.eval()
        logits_out = np.empty(n_nat, dtype=np.float64)
        bs = 256
        with torch.inference_mode():
            for i0 in range(0, n_nat, bs):
                i1 = min(i0 + bs, n_nat)
                lg = m(
                    torch.from_numpy(X_idx[i0:i1]).to(device),
                    torch.from_numpy(X_hist[i0:i1]).to(device),
                    torch.from_numpy(hist_days[i0:i1]).to(device),
                    torch.from_numpy(hist_mask[i0:i1]).to(device),
                    torch.from_numpy(count_z[i0:i1]).to(device),
                )
                logits_out[i0:i1] = lg.float().cpu().numpy()
        probs_out = 1.0 / (1.0 + np.exp(-np.clip(logits_out, -50.0, 50.0)))
        return logits_out, probs_out

    r0_logit, r0_prob = _run_inference(r0_ckpt, 0.1)
    r3_logit, r3_prob = _run_inference(r3_ckpt, 0.2)

    # Sanity-check exact reproduction on the 3,311 matched Validation patients
    nat_sid_to_idx = {str(s): i for i, s in enumerate(val_nat["index_study_id"].tolist())}
    for tag, pred_path, nat_p in [
        ("R0", os.path.join(PROG_DIR, "d3_128d/val_predictions.npz"), r0_prob),
        ("R3", os.path.join(REG_DIR, "r3_drop02_wd1e3/val_predictions.npz"), r3_prob),
    ]:
        ref_npz = np.load(pred_path, allow_pickle=True)
        ref_sids = np.asarray(ref_npz["study_id"], dtype=str)
        ref_p = np.asarray(ref_npz["y_prob"], dtype=np.float64)
        repro_p = np.array([nat_p[nat_sid_to_idx[s]] for s in ref_sids])
        md = float(np.abs(repro_p - ref_p).max())
        assert md < 1e-4, f"{tag} reproduction mismatch on matched 3,311 Val: max_diff={md}"
        print(f"[REPRO CHECK {tag}] Matched 3,311 Val max_abs_prob_diff = {md:.2e} (PASS)", flush=True)

    # Save natural_validation_predictions.parquet
    pred_df = pd.DataFrame(
        {
            "subject_id": val_nat["subject_id"].astype(str),
            "index_study_id": val_nat["index_study_id"].astype(str),
            "label": val_nat["label"].to_numpy(dtype=np.int64),
            "in_matched_1_10_val": val_nat["in_matched_1_10_val"].to_numpy(dtype=bool),
            "original_historical_count": orig_counts,
            "selected_history_count": sel_counts,
            "r0_logit": r0_logit.astype(np.float32),
            "r0_prob": r0_prob.astype(np.float32),
            "r3_logit": r3_logit.astype(np.float32),
            "r3_prob": r3_prob.astype(np.float32),
        }
    )
    pred_df.to_parquet(os.path.join(OUT_DIR, "natural_validation_predictions.parquet"), index=False)

    # 6. Load previously frozen matched-Val operating thresholds & compute full metrics + 2,000-rep paired bootstrap
    with open(os.path.join(PROG_DIR, "d3_128d/validation_metrics.json")) as f:
        r0_matched_m = json.load(f)
    with open(os.path.join(REG_DIR, "r3_drop02_wd1e3/validation_metrics.json")) as f:
        r3_matched_m = json.load(f)

    y_nat = val_nat["label"].to_numpy(dtype=np.int64)
    prev_nat = float(y_nat.mean())

    # 2,000-replicate paired patient-level bootstrap (identical samples for R0 and R3)
    rng = np.random.default_rng(42)
    pos_idx = np.where(y_nat == 1)[0]
    neg_idx = np.where(y_nat == 0)[0]
    n_boot = 2000
    a0, a3, pr0, pr3, br0, br3, ec0, ec3 = [np.empty(n_boot) for _ in range(8)]
    for b in range(n_boot):
        idx = np.concatenate([
            pos_idx[rng.integers(0, len(pos_idx), len(pos_idx))],
            neg_idx[rng.integers(0, len(neg_idx), len(neg_idx))],
        ])
        yt = y_nat[idx]
        p0b, p3b = r0_prob[idx], r3_prob[idx]
        a0[b] = roc_auc_score(yt, p0b); a3[b] = roc_auc_score(yt, p3b)
        pr0[b] = average_precision_score(yt, p0b); pr3[b] = average_precision_score(yt, p3b)
        br0[b] = brier_score_loss(yt, p0b); br3[b] = brier_score_loss(yt, p3b)
        ec0[b] = compute_ece(yt, p0b, 15); ec3[b] = compute_ece(yt, p3b, 15)

    def _build_model_summary(prob: np.ndarray, matched_m: Dict[str, Any], a_arr: np.ndarray, pr_arr: np.ndarray) -> Dict[str, Any]:
        auroc = float(roc_auc_score(y_nat, prob))
        auprc = float(average_precision_score(y_nat, prob))
        brier = float(brier_score_loss(y_nat, prob))
        ece = compute_ece(y_nat, prob, 15)

        # 1. Previously frozen matched-Val thresholds (not re-tuned on natural Val)
        frozen_ops = {}
        for k in ("val_youden_j", "val_spec_90", "val_max_f1", "default_0_5"):
            th = float(matched_m["operating_points"][k]["threshold"])
            frozen_ops[f"frozen_matched_{k}"] = metrics_at_threshold(y_nat, prob, th, f"frozen_from_matched_1_10_val ({k})")

        # 2. Exploratory natural-Val thresholds at Spec >= 90% and Spec >= 95%
        th_s90 = find_exploratory_spec_threshold(y_nat, prob, 0.90)
        th_s95 = find_exploratory_spec_threshold(y_nat, prob, 0.95)
        exploratory_ops = {
            "exploratory_natural_val_spec_90": metrics_at_threshold(y_nat, prob, th_s90, "exploratory_selected_on_natural_val (Spec>=90%)"),
            "exploratory_natural_val_spec_95": metrics_at_threshold(y_nat, prob, th_s95, "exploratory_selected_on_natural_val (Spec>=95%)"),
        }
        return {
            "auroc": auroc,
            "auroc_95ci": [float(np.percentile(a_arr, 2.5)), float(np.percentile(a_arr, 97.5))],
            "auprc": auprc,
            "auprc_95ci": [float(np.percentile(pr_arr, 2.5)), float(np.percentile(pr_arr, 97.5))],
            "auprc_lift_over_prevalence": float(auprc / prev_nat),
            "brier": brier,
            "ece_15bins": ece,
            "frozen_matched_val_thresholds": frozen_ops,
            "exploratory_natural_val_thresholds": exploratory_ops,
        }

    m_r0 = _build_model_summary(r0_prob, r0_matched_m, a0, pr0)
    m_r3 = _build_model_summary(r3_prob, r3_matched_m, a3, pr3)

    nat_metrics = {
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "validation_only": True,
        "test_accessed": False,
        "cohort": {
            "n_total": int(len(y_nat)),
            "n_pos": int(y_nat.sum()),
            "n_neg": int((y_nat == 0).sum()),
            "prevalence": prev_nat,
            "n_selected_historical_ecgs": int(len(all_selected_rows)),
            "n_reused_historical_embeddings": int(n_reused),
            "n_newly_extracted_historical_embeddings": int(len(to_extract_rows)),
        },
        "r0_d3_128d_drop01_wd1e4": m_r0,
        "r3_d3_128d_drop02_wd1e3": m_r3,
        "elapsed_sec": round(time.perf_counter() - t0_all, 2),
    }
    with open(os.path.join(OUT_DIR, "natural_validation_metrics.json"), "w") as f:
        json.dump(nat_metrics, f, indent=2)

    # Paired bootstrap: positive direction consistently favors R3
    # (R3 - R0 for AUROC/AUPRC; R0 - R3 for Brier/ECE, also reporting raw R3 - R0)
    da = a3 - a0
    dpr = pr3 - pr0
    dbr_favor_r3 = br0 - br3
    dec_favor_r3 = ec0 - ec3
    paired = {
        "validation_only": True,
        "n_boot": n_boot,
        "seed": 42,
        "direction_convention": "Positive delta favors R3: AUROC/AUPRC = R3 - R0; Brier/ECE improvement = R0 - R3 (raw R3 - R0 also reported).",
        "delta_auroc_r3_minus_r0": float(m_r3["auroc"] - m_r0["auroc"]),
        "delta_auroc_95ci": [float(np.percentile(da, 2.5)), float(np.percentile(da, 97.5))],
        "delta_auroc_p_gt_0": float((da > 0).mean()),
        "delta_auprc_r3_minus_r0": float(m_r3["auprc"] - m_r0["auprc"]),
        "delta_auprc_95ci": [float(np.percentile(dpr, 2.5)), float(np.percentile(dpr, 97.5))],
        "delta_auprc_p_gt_0": float((dpr > 0).mean()),
        "brier_improvement_r0_minus_r3": float(m_r0["brier"] - m_r3["brier"]),
        "brier_improvement_95ci": [float(np.percentile(dbr_favor_r3, 2.5)), float(np.percentile(dbr_favor_r3, 97.5))],
        "brier_p_r3_better": float((dbr_favor_r3 > 0).mean()),
        "delta_brier_raw_r3_minus_r0": float(m_r3["brier"] - m_r0["brier"]),
        "ece_improvement_r0_minus_r3": float(m_r0["ece_15bins"] - m_r3["ece_15bins"]),
        "ece_improvement_95ci": [float(np.percentile(dec_favor_r3, 2.5)), float(np.percentile(dec_favor_r3, 97.5))],
        "ece_p_r3_better": float((dec_favor_r3 > 0).mean()),
        "delta_ece_raw_r3_minus_r0": float(m_r3["ece_15bins"] - m_r0["ece_15bins"]),
    }
    with open(os.path.join(OUT_DIR, "paired_bootstrap_r3_vs_r0.json"), "w") as f:
        json.dump(paired, f, indent=2)

    # 7. Plot ROC, Precision-Recall, and 15-bin Calibration Curves
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=150)

    # ROC
    for prob, lbl, col in [
        (r0_prob, f"R0 (0.1/1e-4): AUROC={m_r0['auroc']:.4f}", "#1f77b4"),
        (r3_prob, f"R3 (0.2/1e-3): AUROC={m_r3['auroc']:.4f}", "#d62728"),
    ]:
        fpr, tpr, _ = roc_curve(y_nat, prob)
        axes[0].plot(fpr, tpr, lw=2, color=col, label=lbl)
    axes[0].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    axes[0].set_title("Natural-Prevalence Val ROC (N=13,489)")
    axes[0].set_xlabel("1 - Specificity"); axes[0].set_ylabel("Sensitivity")
    axes[0].legend(fontsize=8.5); axes[0].grid(alpha=0.3)

    # PR
    for prob, lbl, col in [
        (r0_prob, f"R0: AUPRC={m_r0['auprc']:.4f} ({m_r0['auprc_lift_over_prevalence']:.2f}x)", "#1f77b4"),
        (r3_prob, f"R3: AUPRC={m_r3['auprc']:.4f} ({m_r3['auprc_lift_over_prevalence']:.2f}x)", "#d62728"),
    ]:
        prec, rec, _ = precision_recall_curve(y_nat, prob)
        axes[1].plot(rec, prec, lw=2, color=col, label=lbl)
    axes[1].axhline(prev_nat, color="gray", ls="--", lw=1.2, label=f"Prev Baseline ({prev_nat*100:.2f}%)")
    axes[1].set_title("Natural-Prevalence Val PR Curve")
    axes[1].set_xlabel("Recall (Sensitivity)"); axes[1].set_ylabel("Precision (PPV)")
    axes[1].set_ylim([0, 0.35]); axes[1].legend(fontsize=8.5); axes[1].grid(alpha=0.3)

    # Calibration (15 equal-width bins)
    bins = np.linspace(0.0, 1.0, 16)
    for prob, lbl, col, mk in [
        (r0_prob, f"R0: Brier={m_r0['brier']:.4f}, ECE={m_r0['ece_15bins']:.4f}", "#1f77b4", "o"),
        (r3_prob, f"R3: Brier={m_r3['brier']:.4f}, ECE={m_r3['ece_15bins']:.4f}", "#d62728", "s"),
    ]:
        bx, by = [], []
        for i in range(15):
            mask = (prob >= bins[i]) & (prob <= bins[i + 1]) if i == 14 else (prob >= bins[i]) & (prob < bins[i + 1])
            if mask.sum() >= 5:
                bx.append(float(prob[mask].mean()))
                by.append(float(y_nat[mask].mean()))
        axes[2].plot(bx, by, f"{mk}-", lw=1.8, ms=4.5, color=col, label=lbl)
    axes[2].plot([0, 0.6], [0, 0.6], "k--", lw=1, alpha=0.5, label="Perfect Calibration")
    axes[2].set_xlim([0, 0.6]); axes[2].set_ylim([0, 0.6])
    axes[2].set_title("Calibration Plot (Validation-Only, Prior-Shifted)")
    axes[2].set_xlabel("Mean Predicted Probability"); axes[2].set_ylabel("Observed Positive Rate")
    axes[2].legend(fontsize=8); axes[2].grid(alpha=0.3)

    fig.suptitle("Natural-Prevalence Validation (N=13,489, Prev=2.23%) — Frozen R0 vs R3 (Validation-Only)", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "natural_validation_curves.png"), bbox_inches="tight")
    plt.close(fig)

    print("\n=== NATURAL VALIDATION METRICS (VALIDATION-ONLY) ===")
    print(json.dumps(nat_metrics, indent=2))
    print("\n=== PAIRED BOOTSTRAP R3 vs R0 (2,000 REPLICATES) ===")
    print(json.dumps(paired, indent=2))


if __name__ == "__main__":
    main()
