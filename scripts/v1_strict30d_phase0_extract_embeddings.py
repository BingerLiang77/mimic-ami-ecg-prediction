#!/usr/bin/env python3
"""
Phase 0 Preflight Audit & Unified Frozen ECGFounder Embedding Extraction
for v1 Strict 30d Supplementary Branch (Train + Matched Validation ONLY; ZERO Test access).

- Audits frozen v1 Train (8,163) & Matched Validation (1,746) from waveform_preprocessed/preprocessed_metadata.parquet.
- Builds both H1 (Original v1 Top-3 from historical_waveforms_top3/) and H2 (M6 Temporal Top-5 via exact select_m6_for_patient).
- Extracts frozen 12_lead_ECGFounder.pth (1024-d, SHA-256 verified) embeddings ONCE for the exact union of
  Train+Val index ECGs and H1∪H2 historical ECGs on Apple Silicon MPS GPU.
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
os.makedirs(PREFLIGHT_DIR, exist_ok=True)
os.makedirs(EMB_DIR, exist_ok=True)

M6_SRC_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_m6_temporally_distributed_top5")
CA_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/cross_attention_m6")
REPO_ROOT = "/Users/bingerliang/antigravity_projects/mimic-ami-ecg-github"
for p in (M6_SRC_DIR, CA_DIR, REPO_ROOT):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np
import pandas as pd
import torch
import wfdb

from build_and_audit_m6 import select_m6_for_patient  # noqa: E402
from cross_attention_models import ECGFounderSharedFrozenEncoder  # noqa: E402
from dataset import interpolate_short_nans  # noqa: E402
from models.ecgfounder.ecgfounder_checkpoint import EXPECTED_12LEAD_CHECKPOINT_SHA256  # noqa: E402
from models.ecgfounder.ecgfounder_preprocessing import ECGFounderPreprocessor  # noqa: E402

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


def main() -> None:
    t0 = time.perf_counter()
    device = torch.device("mps" if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else "cpu")
    print(f"[DEVICE] {device} (torch {torch.__version__})", flush=True)

    # 1. Phase 0 Audit: Frozen v1 Train & Matched Validation (NEVER load Test)
    wp_meta_path = os.path.join(BASE_DIR, "waveform_preprocessed/preprocessed_metadata.parquet")
    wp_all = pd.read_parquet(wp_meta_path)
    wp_tv = wp_all[wp_all["split_partition"].isin(["train", "validation"])].copy().reset_index(drop=True)
    wp_tv["split"] = wp_tv["split_partition"].replace({"validation": "val"})

    # Verify exact Train/Val counts & zero overlap with Test (using patient_split_assignments.csv split column only)
    psa = pd.read_csv(os.path.join(BASE_DIR, "sampled_cohort_1_10/patient_split_assignments.csv"), usecols=["subject_id", "split_partition"])
    tr_psa = set(psa.loc[psa["split_partition"] == "train", "subject_id"].astype(np.int64))
    va_psa = set(psa.loc[psa["split_partition"] == "validation", "subject_id"].astype(np.int64))
    te_psa = set(psa.loc[psa["split_partition"] == "test", "subject_id"].astype(np.int64))
    assert len(tr_psa & va_psa) == 0 and len(tr_psa & te_psa) == 0 and len(va_psa & te_psa) == 0

    wp_tv["subject_id"] = wp_tv["subject_id"].astype(np.int64)
    tr_df = wp_tv[wp_tv["split"] == "train"].reset_index(drop=True)
    va_df = wp_tv[wp_tv["split"] == "val"].reset_index(drop=True)
    assert len(tr_df) == 8163 and len(va_df) == 1746
    assert set(tr_df["subject_id"]).issubset(tr_psa) and set(va_df["subject_id"]).issubset(va_psa)
    assert len(set(tr_df["subject_id"]) & te_psa) == 0 and len(set(va_df["subject_id"]) & te_psa) == 0

    # Verify strict 30d horizon [48h, 720h] from train_cohort.csv & validation_cohort.csv
    tr_raw = pd.read_csv(os.path.join(BASE_DIR, "sampled_cohort_1_10/train_cohort.csv"), usecols=["subject_id", "index_study_id", "index_ecg_time", "outcome_label", "lead_time_hours", "historical_ecg_count_12m"])
    va_raw = pd.read_csv(os.path.join(BASE_DIR, "sampled_cohort_1_10/validation_cohort.csv"), usecols=["subject_id", "index_study_id", "index_ecg_time", "outcome_label", "lead_time_hours", "historical_ecg_count_12m"])
    raw_tv = pd.concat([tr_raw, va_raw], ignore_index=True)
    pos_lt = raw_tv.loc[raw_tv["outcome_label"] == 1, "lead_time_hours"]
    assert float(pos_lt.min()) >= 48.0 and float(pos_lt.max()) <= 720.0, f"Horizon violation: [{pos_lt.min()}, {pos_lt.max()}]"

    # Merge exact index_ecg_time and historical_ecg_count_12m onto QC-clean wp_tv
    # Check which study_id column wp_tv uses
    sid_col = "index_study_id" if "index_study_id" in wp_tv.columns else "study_id"
    lbl_col = "outcome_label" if "outcome_label" in wp_tv.columns else "label"
    wp_tv["index_study_id"] = wp_tv[sid_col].astype(np.int64)
    wp_tv["label"] = wp_tv[lbl_col].astype(np.int64)
    wp_tv = wp_tv[["subject_id", "index_study_id", "split", "label"]].merge(
        raw_tv[["subject_id", "index_study_id", "index_ecg_time", "lead_time_hours", "historical_ecg_count_12m"]],
        on=["subject_id", "index_study_id"],
        how="left",
    )
    assert wp_tv["index_ecg_time"].notna().all()
    wp_tv["wfdb_rel_path"] = [
        f"files/p{str(int(s))[:4]}/p{int(s)}/s{int(st)}/{int(st)}"
        for s, st in zip(wp_tv["subject_id"], wp_tv["index_study_id"])
    ]

    # Verify exact alignment with diagnostics/exp8a_vs_baseline2_val_diagnostics/validation_predictions_paired.csv
    d8 = pd.read_csv(os.path.join(BASE_DIR, "diagnostics/exp8a_vs_baseline2_val_diagnostics/validation_predictions_paired.csv"))
    assert len(d8) == 1746
    assert set(d8["study_id"].astype(str)) == set(wp_tv.loc[wp_tv["split"] == "val", "index_study_id"].astype(str))
    # Sort val rows in exact d8 order for effortless paired bootstrap
    val_order = {str(s): i for i, s in enumerate(d8["study_id"].astype(str).tolist())}
    tr_part = wp_tv[wp_tv["split"] == "train"].sort_values(["subject_id", "index_study_id"]).reset_index(drop=True)
    va_part = wp_tv[wp_tv["split"] == "val"].copy()
    va_part["_ord"] = va_part["index_study_id"].astype(str).map(val_order)
    va_part = va_part.sort_values("_ord").drop(columns=["_ord"]).reset_index(drop=True)
    assert np.array_equal(va_part["index_study_id"].astype(str).to_numpy(), d8["study_id"].astype(str).to_numpy())
    assert np.array_equal(va_part["label"].to_numpy(dtype=np.int64), d8["label"].to_numpy(dtype=np.int64))
    wp_tv = pd.concat([tr_part, va_part], ignore_index=True)

    # 2. Load H1 (Original v1 Top-3) directly from historical_waveforms_top3/historical_ecg_manifest.parquet
    h1_all = pd.read_parquet(os.path.join(BASE_DIR, "historical_waveforms_top3/historical_ecg_manifest.parquet"))
    h1 = h1_all[h1_all["split"].isin(["train", "validation"])].copy()
    h1["split"] = h1["split"].replace({"validation": "val"})
    assert len(h1) == 11589 + 2442
    # Sort H1 old-to-new within each index_study_id (consistent with Cross-Attention sequence convention)
    h1 = h1.sort_values(["index_study_id", "days_before_index", "historical_study_id"], ascending=[True, False, True]).reset_index(drop=True)
    h1["old_to_new_rank"] = h1.groupby("index_study_id").cumcount() + 1

    # 3. Build H2 (M6 Temporal Top-5) on the exact same v1 Train+Val patients using 365-day QC-usable candidate pool
    tv_subjs = set(wp_tv["subject_id"].tolist())
    rl = pd.read_csv(RECORD_LIST_CSV, usecols=["subject_id", "study_id", "ecg_time", "path"])
    rl = rl[rl["subject_id"].isin(tv_subjs)].copy()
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

    wp_tv["index_dt"] = pd.to_datetime(wp_tv["index_ecg_time"])
    h2_rows: List[Dict[str, Any]] = []
    qc_cand_counts = np.zeros(len(wp_tv), dtype=np.int64)
    h2_sel_counts = np.zeros(len(wp_tv), dtype=np.int64)

    for pi, crow in enumerate(wp_tv.itertuples(index=False)):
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
                    "subject_id": str(sid),
                    "split": str(crow.split),
                    "label": int(crow.label),
                    "index_study_id": str(idx_stid),
                    "historical_study_id": str(rec["historical_study_id"]),
                    "historical_ecg_time": rec["historical_ecg_time"],
                    "wfdb_rel_path": rec["wfdb_rel_path"],
                    "days_before_index": float(days),
                }
            )
        selected = select_m6_for_patient(cands)
        qc_cand_counts[pi] = len(cands)
        h2_sel_counts[pi] = len(selected)
        h2_rows.extend(selected)

    h2_df = pd.DataFrame(h2_rows)
    wp_tv["original_qc_historical_count"] = qc_cand_counts
    wp_tv["h2_selected_count"] = h2_sel_counts
    h1_cnt_map = h1.groupby("index_study_id").size().to_dict()
    wp_tv["h1_selected_count"] = [int(h1_cnt_map.get(int(st), 0)) for st in wp_tv["index_study_id"]]
    wp_tv_save = wp_tv.drop(columns=["index_dt"])
    wp_tv_save.to_parquet(os.path.join(PREFLIGHT_DIR, "v1_tv_index_manifest.parquet"), index=False)
    h1.to_parquet(os.path.join(PREFLIGHT_DIR, "v1_h1_top3_history_manifest.parquet"), index=False)
    h2_df.to_parquet(os.path.join(PREFLIGHT_DIR, "v1_h2_m6_top5_history_manifest.parquet"), index=False)

    # 4. Collect unique union of WFDB ECGs to encode with frozen 12_lead_ECGFounder.pth
    unique_ecgs: Dict[str, str] = {}
    for st, rp in zip(wp_tv["index_study_id"].astype(str), wp_tv["wfdb_rel_path"].astype(str)):
        unique_ecgs[st] = rp
    for st, rp in zip(h1["historical_study_id"].astype(str), h1["wfdb_rel_path"].astype(str)):
        unique_ecgs[st] = rp
    for st, rp in zip(h2_df["historical_study_id"].astype(str), h2_df["wfdb_rel_path"].astype(str)):
        unique_ecgs[st] = rp

    study_ids_sorted = sorted(unique_ecgs.keys())
    rel_paths_sorted = [unique_ecgs[s] for s in study_ids_sorted]
    n_u = len(study_ids_sorted)
    print(
        f"[AUDIT PASS] Train={len(tr_part):,d} (pos={int(tr_part['label'].sum())}), Val={len(va_part):,d} (pos={int(va_part['label'].sum())}) | "
        f"H1={len(h1):,d}, H2={len(h2_df):,d} | Unique ECGs to encode={n_u:,d}",
        flush=True,
    )

    ckpt_sha = sha256_file(PRETRAINED_CKPT)
    assert ckpt_sha == EXPECTED_12LEAD_CHECKPOINT_SHA256
    encoder = ECGFounderSharedFrozenEncoder(PRETRAINED_CKPT, device=device, verify_sha256=True)
    enc_ref = {k: v.detach().cpu().clone() for k, v in encoder.backbone.state_dict().items()}

    embs = np.empty((n_u, 1024), dtype=np.float32)
    t_ex = time.perf_counter()
    workers, chunk_size, infer_bs = 8, 2048, 128
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as pool:
        for c0 in range(0, n_u, chunk_size):
            c1 = min(c0 + chunk_size, n_u)
            sub = rel_paths_sorted[c0:c1]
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
                    embs[c0 + i0 : c0 + i1] = eb
            print(f"  [v1_emb] {c1:,}/{n_u:,} ({c1 / max(time.perf_counter()-t_ex, 1e-6):.0f} ECG/s)", flush=True)

    assert not any(not torch.equal(enc_ref[k], v.detach().cpu()) for k, v in encoder.backbone.state_dict().items())
    emb_path = os.path.join(EMB_DIR, "v1_tv_and_history_embeddings.npz")
    np.savez(emb_path, study_ids=np.array(study_ids_sorted, dtype=object), embeddings=embs)
    emb_sha = sha256_file(emb_path)

    audit = {
        "audited_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_accessed": False,
        "horizon_verified_hours": [round(float(pos_lt.min()), 3), round(float(pos_lt.max()), 3)],
        "train_n": int(len(tr_part)),
        "train_pos": int(tr_part["label"].sum()),
        "val_n": int(len(va_part)),
        "val_pos": int(va_part["label"].sum()),
        "zero_patient_overlap_verified": True,
        "h1_top3_total_ecgs": int(len(h1)),
        "h2_m6_top5_total_ecgs": int(len(h2_df)),
        "unique_ecgs_encoded": int(n_u),
        "encoder_checkpoint_sha256": ckpt_sha,
        "encoder_zero_drift": True,
        "embeddings_npz_sha256": emb_sha,
        "extract_sec": round(time.perf_counter() - t_ex, 2),
        "total_sec": round(time.perf_counter() - t0, 2),
    }
    with open(os.path.join(PREFLIGHT_DIR, "phase0_audit.json"), "w") as f:
        json.dump(audit, f, indent=2)
    print(f"=== PHASE 0 & EMBEDDING EXTRACTION COMPLETE IN {audit['total_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
