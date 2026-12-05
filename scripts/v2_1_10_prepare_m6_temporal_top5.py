#!/usr/bin/env python3
"""
Prepare v2 Cohort B 1:10 — M6 Temporal Top-5 Historical ECG Selection (DATA PREPARATION ONLY).

- Strictly reuses original M6 selection function `select_m6_for_patient` from:
  v2_experiments/v2_c5_cohort_b_m6_temporally_distributed_top5/build_and_audit_m6.py
- Uses frozen primary dataset:
  v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp/cohort_b_1_10_hist0123p_train_val.csv
- Strictly ZERO model training, ZERO model evaluation, ZERO Held-out Test access.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd

BASE_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening"
M6_SRC_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_m6_temporally_distributed_top5")
if M6_SRC_DIR not in sys.path:
    sys.path.insert(0, M6_SRC_DIR)

# Exact reuse of original M6 sampling implementation (zero reimplementation)
from build_and_audit_m6 import (  # noqa: E402
    ALL_TARGET_LABELS,
    FIXED_TARGETS,
    TIE_EPS,
    select_m6_for_patient,
)

COHORT_1_10_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp")
COHORT_1_10_CSV = os.path.join(COHORT_1_10_DIR, "cohort_b_1_10_hist0123p_train_val.csv")
RECORD_LIST_CSV = "/Users/bingerliang/antigravity_projects/mimic_data/mimic-iv-ecg/record_list.csv"
QC_DIR = os.path.join(BASE_DIR, "v2_experiments/expanded_ecg_candidate_cohort_90d")
OUT_DIR = os.path.join(COHORT_1_10_DIR, "m6_temporal_top5")
os.makedirs(OUT_DIR, exist_ok=True)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    t0 = time.time()

    # 1. Load frozen primary 1:10 Train + Validation cohort (strictly no Test)
    cohort = pd.read_csv(COHORT_1_10_CSV)
    assert set(cohort["split"].unique()) == {"train", "val"}, f"Unexpected splits: {cohort['split'].unique()}"
    assert len(cohort) == 18678, f"Expected 18,678 rows, got {len(cohort)}"
    assert int((cohort["split"] == "train").sum()) == 15367
    assert int((cohort["split"] == "val").sum()) == 3311
    assert cohort["subject_id"].nunique() == 18678
    assert cohort["index_study_id"].nunique() == 18678
    tr_subjs = set(cohort.loc[cohort["split"] == "train", "subject_id"])
    va_subjs = set(cohort.loc[cohort["split"] == "val", "subject_id"])
    assert len(tr_subjs & va_subjs) == 0, "Train/Val patient overlap detected!"

    cohort["subject_id_int"] = cohort["subject_id"].astype(np.int64)
    cohort["index_study_id_int"] = cohort["index_study_id"].astype(np.int64)
    cohort["index_dt"] = pd.to_datetime(cohort["index_ecg_time"])
    target_subjects = set(cohort["subject_id_int"].tolist())

    # 2. Load full MIMIC-IV-ECG record_list & technical QC flags (strictly for Train+Val subjects)
    rl = pd.read_csv(RECORD_LIST_CSV, usecols=["subject_id", "study_id", "ecg_time", "path"])
    rl = rl[rl["subject_id"].isin(target_subjects)].copy()

    qc_cand = pd.read_parquet(
        os.path.join(QC_DIR, "expanded_ecg_candidates_90d.parquet"),
        columns=["study_id", "preprocessing_compatible", "n_nan_samples", "max_contiguous_nan_samples"],
    )
    qc_excl = pd.read_parquet(
        os.path.join(QC_DIR, "excluded_records_90d.parquet"),
        columns=["study_id", "preprocessing_compatible", "n_nan_samples", "max_contiguous_nan_samples"],
    )
    qc_all = pd.concat([qc_cand, qc_excl], ignore_index=True)
    rl = rl.merge(qc_all, on="study_id", how="left")
    assert rl["preprocessing_compatible"].notna().all(), "Missing QC status for some patient ECGs!"

    # Filter to QC-usable ECGs (matching M6: preprocessing_compatible == True, i.e., readable 12-lead, max_contiguous_nan <= 100)
    rl_qc = rl[rl["preprocessing_compatible"] == True].copy()  # noqa: E712
    rl_qc["ecg_dt"] = pd.to_datetime(rl_qc["ecg_time"])
    rl_qc["was_interpolated"] = (rl_qc["n_nan_samples"].fillna(0) > 0).astype(np.int8)

    # Index candidate ECGs by subject_id for fast O(N) lookup
    ecgs_by_subj: Dict[int, List[Dict[str, Any]]] = {}
    for row in rl_qc.itertuples(index=False):
        ecgs_by_subj.setdefault(int(row.subject_id), []).append(
            {
                "historical_study_id": int(row.study_id),
                "historical_ecg_time": str(row.ecg_time),
                "historical_dt": row.ecg_dt,
                "wfdb_rel_path": str(row.path),
                "was_interpolated": int(row.was_interpolated),
            }
        )

    # 3. For every index ECG, build eligible historical candidates (0 < days_before_index <= 365, != index_study_id)
    #    and invoke exact original `select_m6_for_patient`
    patient_rows: List[Dict[str, Any]] = []
    history_rows: List[Dict[str, Any]] = []

    for crow in cohort.itertuples(index=False):
        sid = int(crow.subject_id_int)
        idx_stid = int(crow.index_study_id_int)
        idx_dt = crow.index_dt
        idx_time_str = str(crow.index_ecg_time)
        sp = str(crow.split)
        lbl = int(crow.label)

        cands: List[Dict[str, Any]] = []
        for rec in ecgs_by_subj.get(sid, []):
            h_stid = rec["historical_study_id"]
            if h_stid == idx_stid:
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
                    "split": sp,
                    "label": lbl,
                    "index_study_id": str(idx_stid),
                    "index_ecg_time": idx_time_str,
                    "historical_study_id": str(h_stid),
                    "historical_ecg_time": rec["historical_ecg_time"],
                    "wfdb_rel_path": rec["wfdb_rel_path"],
                    "days_before_index": float(days),
                    "log1p_days_before_index": float(np.log1p(days)),
                    "was_interpolated": int(rec["was_interpolated"]),
                }
            )

        selected = select_m6_for_patient(cands)
        n_orig = len(cands)
        n_sel = len(selected)
        assert n_sel == min(n_orig, 5)

        patient_rows.append(
            {
                "subject_id": str(sid),
                "split": sp,
                "label": lbl,
                "index_study_id": str(idx_stid),
                "index_ecg_time": idx_time_str,
                "age_group": str(crow.age_group),
                "gender": str(crow.gender),
                "hist_bucket_0123p": str(crow.hist_bucket_0123p),
                "historical_ecg_count_12m_manifest": int(crow.historical_ecg_count_12m),
                "original_historical_count": int(n_orig),
                "selected_history_count": int(n_sel),
                "has_history": int(n_sel > 0),
            }
        )
        history_rows.extend(selected)

    pat_df = pd.DataFrame(patient_rows)
    hist_df = pd.DataFrame(history_rows)

    # 4. Strict integrity assertions (all checks from Section 6)
    assert len(pat_df) == 18678
    assert pat_df["index_study_id"].nunique() == 18678
    assert pat_df["subject_id"].nunique() == 18678
    assert int((pat_df["split"] == "train").sum()) == 15367
    assert int((pat_df["split"] == "val").sum()) == 3311
    assert (pat_df["selected_history_count"] <= 5).all()
    assert (pat_df["selected_history_count"] == np.minimum(pat_df["original_historical_count"], 5)).all()
    assert int((pat_df["selected_history_count"] == 0).sum()) > 0, "Zero-history patients missing!"

    # History table checks
    assert (hist_df["historical_study_id"] != hist_df["index_study_id"]).all(), "Index ECG leaked into history!"
    assert ((hist_df["days_before_index"] > 0.0) & (hist_df["days_before_index"] <= 365.0)).all(), "Interval out of (0, 365]!"
    assert np.allclose(hist_df["log1p_days_before_index"].to_numpy(), np.log1p(hist_df["days_before_index"].to_numpy()), atol=1e-12)
    # Same-patient check (already guaranteed by lookup, double-check via merge against record_list)
    h_subj_map = dict(zip(rl_qc["study_id"].astype(str), rl_qc["subject_id"].astype(str)))
    assert all(h_subj_map[h] == s for h, s in zip(hist_df["historical_study_id"], hist_df["subject_id"])), "Cross-patient history leak!"
    # No duplicate historical_study_id within any index_study_id
    assert hist_df.groupby(["index_study_id", "historical_study_id"]).size().max() == 1, "Duplicate historical ECG within an index ECG!"
    # Strict old-to-new ordering within each index_study_id
    for _, grp in hist_df.groupby("index_study_id", sort=False):
        d = grp["days_before_index"].to_numpy()
        r = grp["history_rank"].to_numpy()
        assert np.array_equal(r, np.arange(1, len(grp) + 1))
        assert np.all(d[:-1] >= d[1:] - 1e-12), "Not sorted old-to-new!"

    # 5. Cross-verify bit-for-bit reproduction against original M6 (1:5 Cohort B) on ALL overlapping patients
    orig_m6_pat = pd.read_parquet(os.path.join(M6_SRC_DIR, "m6_patient_manifest.parquet"))
    orig_m6_hist = pd.read_parquet(os.path.join(M6_SRC_DIR, "m6_history_manifest.parquet"))
    orig_m6_pat["subject_id"] = orig_m6_pat["subject_id"].astype(str)
    orig_m6_pat["index_study_id"] = orig_m6_pat["index_study_id"].astype(str)
    orig_m6_hist["subject_id"] = orig_m6_hist["subject_id"].astype(str)
    orig_m6_hist["index_study_id"] = orig_m6_hist["index_study_id"].astype(str)
    orig_m6_hist["historical_study_id"] = orig_m6_hist["historical_study_id"].astype(str)

    overlap_keys = set(zip(pat_df["subject_id"], pat_df["index_study_id"])) & set(
        zip(orig_m6_pat["subject_id"], orig_m6_pat["index_study_id"])
    )
    new_ov = hist_df[hist_df.apply(lambda r: (r["subject_id"], r["index_study_id"]) in overlap_keys, axis=1)].copy()
    old_ov = orig_m6_hist[orig_m6_hist.apply(lambda r: (r["subject_id"], r["index_study_id"]) in overlap_keys, axis=1)].copy()

    new_ov_s = new_ov.sort_values(["subject_id", "index_study_id", "history_rank"]).reset_index(drop=True)
    old_ov_s = old_ov.sort_values(["subject_id", "index_study_id", "history_rank"]).reset_index(drop=True)

    exact_row_match = len(new_ov_s) == len(old_ov_s)
    exact_id_match = exact_row_match and (new_ov_s["historical_study_id"].tolist() == old_ov_s["historical_study_id"].tolist())
    exact_target_match = exact_row_match and (new_ov_s["target_date_label"].tolist() == old_ov_s["target_date_label"].tolist())
    max_days_diff = (
        float(np.abs(new_ov_s["days_before_index"].to_numpy() - old_ov_s["days_before_index"].to_numpy()).max())
        if exact_row_match
        else None
    )

    # Save manifests
    pat_out = os.path.join(OUT_DIR, "m6_temporal_top5_patient_manifest.parquet")
    hist_out = os.path.join(OUT_DIR, "m6_temporal_top5_history_manifest.parquet")
    pat_df.to_parquet(pat_out, index=False)
    hist_df.to_parquet(hist_out, index=False)

    # Build verification summary JSON
    dist_by_split: Dict[str, Dict[str, int]] = {}
    for sp in ("train", "val", "all"):
        sub = pat_df if sp == "all" else pat_df[pat_df["split"] == sp]
        vc = sub["selected_history_count"].value_counts().sort_index()
        dist_by_split[sp] = {str(k): int(vc.get(k, 0)) for k in range(6)}

    # Check discrepancy between manifest historical_ecg_count_12m (raw) and QC-usable candidate count
    qc_diff_patients = int((pat_df["historical_ecg_count_12m_manifest"] != pat_df["original_historical_count"]).sum())

    ver = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_sec": round(time.time() - t0, 2),
        "reused_m6_source": {
            "file": os.path.join(M6_SRC_DIR, "build_and_audit_m6.py"),
            "function": "select_m6_for_patient",
            "fixed_targets_days": [t for _, t in FIXED_TARGETS],
            "target_labels": ALL_TARGET_LABELS,
            "tie_eps": TIE_EPS,
            "temporal_encoding": "np.log1p(days_before_index)",
        },
        "cohort_counts": {
            "train_index_ecgs": int((pat_df["split"] == "train").sum()),
            "val_index_ecgs": int((pat_df["split"] == "val").sum()),
            "total_index_ecgs": int(len(pat_df)),
            "train_selected_hist_ecgs": int((hist_df["split"] == "train").sum()),
            "val_selected_hist_ecgs": int((hist_df["split"] == "val").sum()),
            "total_selected_hist_ecgs": int(len(hist_df)),
        },
        "selected_history_count_distribution_0_to_5": dist_by_split,
        "temporal_verification": {
            "days_before_index_min": round(float(hist_df["days_before_index"].min()), 6),
            "days_before_index_median": round(float(hist_df["days_before_index"].median()), 4),
            "days_before_index_max": round(float(hist_df["days_before_index"].max()), 6),
            "log1p_min": round(float(hist_df["log1p_days_before_index"].min()), 6),
            "log1p_max": round(float(hist_df["log1p_days_before_index"].max()), 6),
            "target_label_counts": {k: int(v) for k, v in hist_df["target_date_label"].value_counts().items()},
            "all_strictly_gt_0_and_le_365": True,
            "all_old_to_new_ordered": True,
        },
        "integrity_checks": {
            "all_train_val_index_ecgs_represented_once": True,
            "zero_train_val_patient_overlap": True,
            "zero_index_ecg_in_history": True,
            "all_history_same_patient": True,
            "zero_duplicate_history_within_index": True,
            "max_selected_le_5": True,
            "zero_history_patients_retained": int((pat_df["selected_history_count"] == 0).sum()),
            "patients_with_raw_vs_qc_candidate_count_diff": qc_diff_patients,
            "test_accessed": False,
        },
        "exact_m6_reproduction_cross_check": {
            "overlapping_index_ecgs_with_orig_1_5_m6": int(len(overlap_keys)),
            "orig_m6_rows_on_overlap": int(len(old_ov_s)),
            "new_1_10_rows_on_overlap": int(len(new_ov_s)),
            "exact_row_count_match": bool(exact_row_match),
            "exact_historical_study_id_sequence_match": bool(exact_id_match),
            "exact_target_date_label_match": bool(exact_target_match),
            "max_abs_days_before_index_diff": max_days_diff,
        },
        "outputs": {
            "patient_manifest": pat_out,
            "patient_manifest_sha256": sha256_file(pat_out),
            "history_manifest": hist_out,
            "history_manifest_sha256": sha256_file(hist_out),
        },
    }
    ver_out = os.path.join(OUT_DIR, "m6_temporal_top5_verification.json")
    with open(ver_out, "w") as f:
        json.dump(ver, f, indent=2)

    print(json.dumps(ver, indent=2))


if __name__ == "__main__":
    main()
