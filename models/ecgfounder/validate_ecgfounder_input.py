#!/usr/bin/env python3
"""
Validate input compatibility between frozen v2 Cohort B MIMIC-IV-ECG waveforms
and official 12-lead ECGFounder preprocessing requirements.

Strictly read-only on Train (8,363) + Validation (1,799). ZERO Test access.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import h5py
import numpy as np

from models.ecgfounder.ecgfounder_preprocessing import (
    ECGFOUNDER_CANONICAL_LEADS,
    ECGFounderPreprocessor,
    V2CohortBECGFounderDataset,
    filter_bandpass_official,
)

DATA_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening/v2_waveform_preprocessed"
UPSTREAM_REPO = "/Users/bingerliang/antigravity_projects/ami_ecg_screening/ecgfounder_upstream/repo"
OUT_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening/v2_experiments/v2_c5_cohort_b_ecgfounder_audit"


def scan_split(h5_path: str, split_name: str) -> Dict[str, Any]:
    with h5py.File(h5_path, "r") as hf:
        fs_val = int(hf["fs"][()])
        leads = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:])
        cb_idx = np.flatnonzero(hf["in_cohort_B"][:].astype(np.int8) == 1)
        wf_ds = hf["waveforms"]
        total_shape = tuple(wf_ds.shape)
        dtype_str = str(wf_ds.dtype)
        was_interp = hf["was_interpolated"][:][cb_idx]

        # Scan all Cohort B waveforms sequentially in 512-row chunks for NaN/Inf/flatline/outliers
        idx_set = set(cb_idx.tolist())
        n_checked = 0
        n_nan = 0
        n_inf = 0
        n_all_zero = 0
        n_global_low_std = 0
        n_any_lead_flat = 0
        n_gt_10mv = 0
        n_gt_20mv = 0
        global_min = float("inf")
        global_max = float("-inf")

        for c0 in range(0, total_shape[0], 512):
            c1 = min(c0 + 512, total_shape[0])
            hits = [i - c0 for i in range(c0, c1) if i in idx_set]
            if not hits:
                continue
            chunk = wf_ds[c0:c1][hits]  # (k, 12, 5000)
            n_checked += chunk.shape[0]
            n_nan += int(np.isnan(chunk).any(axis=(1, 2)).sum())
            n_inf += int(np.isinf(chunk).any(axis=(1, 2)).sum())
            abs_max_per_ecg = np.abs(chunk).max(axis=(1, 2))
            n_all_zero += int((abs_max_per_ecg == 0.0).sum())
            n_gt_10mv += int((abs_max_per_ecg > 10.0).sum())
            n_gt_20mv += int((abs_max_per_ecg > 20.0).sum())
            g_std = chunk.std(axis=(1, 2))
            n_global_low_std += int((g_std < 1e-6).sum())
            lead_std = chunk.std(axis=2)
            n_any_lead_flat += int((lead_std < 1e-6).any(axis=1).sum())
            global_min = min(global_min, float(chunk.min()))
            global_max = max(global_max, float(chunk.max()))

    assert n_checked == len(cb_idx)
    return {
        "split": split_name,
        "h5_path": h5_path,
        "cohort_b_n": int(len(cb_idx)),
        "fs_hz": fs_val,
        "fs_matches_500hz": fs_val == 500,
        "waveform_dims_per_ecg": [int(total_shape[1]), int(total_shape[2])],
        "all_length_5000": int(total_shape[2]) == 5000,
        "dtype": dtype_str,
        "leads": list(leads),
        "leads_exact_match_ecgfounder": leads == ECGFOUNDER_CANONICAL_LEADS,
        "n_interpolated_short_nan_le100": int(was_interp.sum()),
        "n_with_nan": n_nan,
        "n_with_inf": n_inf,
        "n_all_zero": n_all_zero,
        "n_global_std_lt_1e6": n_global_low_std,
        "n_any_lead_flat_std_lt_1e6": n_any_lead_flat,
        "n_abs_amp_gt_10mv": n_gt_10mv,
        "n_abs_amp_gt_20mv": n_gt_20mv,
        "raw_min_mv": round(global_min, 4),
        "raw_max_mv": round(global_max, 4),
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)

    train_audit = scan_split(os.path.join(DATA_DIR, "train.h5"), "train")
    val_audit = scan_split(os.path.join(DATA_DIR, "validation.h5"), "validation")

    # Verify exact numerical equivalence between our filter_bandpass_official and upstream util.py::filter_bandpass
    sys.path.insert(0, UPSTREAM_REPO)
    from util import filter_bandpass as upstream_filter_bandpass  # type: ignore

    preproc = ECGFounderPreprocessor()
    ds_tr = V2CohortBECGFounderDataset(DATA_DIR, split="train", cohort_flag="in_cohort_B", preprocessor=preproc)

    with h5py.File(os.path.join(DATA_DIR, "train.h5"), "r") as hf:
        raw0 = hf["waveforms"][int(ds_tr.h5_indices[0])]
    ours_filt = filter_bandpass_official(raw0, fs=500)
    up_filt = upstream_filter_bandpass(raw0.astype(np.float64), 500).astype(np.float32)
    max_filt_diff = float(np.abs(ours_filt - up_filt).max())
    assert max_filt_diff == 0.0, f"Filter mismatch vs upstream util.py: {max_filt_diff}"

    # Verify adapter output statistics on 8 real Cohort B Train samples
    sample_stats: List[Dict[str, Any]] = []
    for i in range(8):
        item = ds_tr[i]
        wf = item["waveform"].numpy()
        assert wf.shape == (12, 5000) and wf.dtype == np.float32 and np.isfinite(wf).all()
        sample_stats.append({
            "subject_id": item["subject_id"],
            "study_id": item["study_id"],
            "label": int(item["label"].item()),
            "shape": list(wf.shape),
            "dtype": str(wf.dtype),
            "global_mean": round(float(wf.mean()), 6),
            "global_std": round(float(wf.std()), 6),
            "min": round(float(wf.min()), 4),
            "max": round(float(wf.max()), 4),
        })

    # Verify dynamic lead reordering works if a raw MIMIC (aVF before aVL) array is passed
    mimic_raw_leads = ("I", "II", "III", "aVR", "aVF", "aVL", "V1", "V2", "V3", "V4", "V5", "V6")
    swapped = raw0[[0, 1, 2, 3, 5, 4, 6, 7, 8, 9, 10, 11], :]
    reordered = preproc._reorder_leads(swapped, mimic_raw_leads)
    assert np.array_equal(reordered, raw0), "Dynamic lead reordering failed!"

    report = {
        "audit_time_sec": round(time.time() - t0, 2),
        "test_accessed": False,
        "preprocessor_config": preproc.config_dict(),
        "train_audit": train_audit,
        "validation_audit": val_audit,
        "upstream_filter_bandpass_max_abs_diff": max_filt_diff,
        "dynamic_lead_reorder_test_passed": True,
        "sample8_preprocessed_stats": sample_stats,
    }
    out_json = os.path.join(OUT_DIR, "input_compatibility_validation.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
