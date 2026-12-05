#!/usr/bin/env python3
"""
Step 1: Build Independent v2 C5 Cohort B 1:10 Matched Branch (hist_bucket: 0 / 1 / 2 / >=3)
- Strictly read-only on frozen v2_cohort_c5_90d/ manifests.
- Same patient-level Train/Val split; ZERO Test access/evaluation.
- Exact 1:10 without-replacement matching within each (age_group, gender, hist_bucket_0123p) stratum (seed=42).
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from typing import Any, Dict, List

import numpy as np
import pandas as pd

BASE_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening"
V2_DIR = os.path.join(BASE_DIR, "v2_cohort_c5_90d")
WFDB_ROOT = "/Users/bingerliang/antigravity_projects/mimic_data/mimic-iv-ecg"
OUT_DIR = os.path.join(BASE_DIR, "v2_experiments/v2_c5_cohort_b_1_10_hist0123p_ecgfounder_frozen_mlp")
os.makedirs(OUT_DIR, exist_ok=True)

SEED = 42
RATIO = 10


def hist_bucket_0123p(x: Any) -> str:
    v = int(x)
    if v <= 0:
        return "0"
    if v == 1:
        return "1"
    if v == 2:
        return "2"
    return ">=3"


def make_wfdb_rel_path(subject_id: int, study_id: int) -> str:
    s_str = str(int(subject_id))
    st_str = str(int(study_id))
    return f"files/p{s_str[:4]}/p{s_str}/s{st_str}/{st_str}"


def main() -> None:
    pos_df = pd.read_csv(os.path.join(V2_DIR, "v2_c5_positive_cohort_manifest.csv"))
    neg_df = pd.read_csv(os.path.join(V2_DIR, "v2_c5_negative_pool_manifest.csv"))

    # Disjointness check on patient IDs across splits
    tr_subjs = set(pos_df.loc[pos_df["split"] == "train", "subject_id"]) | set(neg_df.loc[neg_df["split"] == "train", "subject_id"])
    va_subjs = set(pos_df.loc[pos_df["split"] == "val", "subject_id"]) | set(neg_df.loc[neg_df["split"] == "val", "subject_id"])
    te_subjs = set(pos_df.loc[pos_df["split"] == "test", "subject_id"]) | set(neg_df.loc[neg_df["split"] == "test", "subject_id"])
    assert len(tr_subjs & va_subjs) == 0 and len(tr_subjs & te_subjs) == 0 and len(va_subjs & te_subjs) == 0

    rng = np.random.default_rng(SEED)
    matched_parts: List[pd.DataFrame] = []
    audit_rows: List[Dict[str, Any]] = []

    for sp in ("train", "val"):
        p_sp = pos_df[pos_df["split"] == sp].copy()
        n_sp = neg_df[neg_df["split"] == sp].copy()
        p_sp["hist_bucket_0123p"] = p_sp["historical_ecg_count_12m"].apply(hist_bucket_0123p)
        n_sp["hist_bucket_0123p"] = n_sp["historical_ecg_count_12m"].apply(hist_bucket_0123p)

        # Deterministic ordering before stratified sampling
        p_sp = p_sp.sort_values(["age_group", "gender", "hist_bucket_0123p", "subject_id", "index_study_id"]).reset_index(drop=True)
        n_sp = n_sp.sort_values(["age_group", "gender", "hist_bucket_0123p", "subject_id", "index_study_id"]).reset_index(drop=True)

        strata = sorted(p_sp.groupby(["age_group", "gender", "hist_bucket_0123p"]).groups.keys())
        chosen_neg_parts: List[pd.DataFrame] = []

        for ag, sex, hb in strata:
            p_sub = p_sp[(p_sp["age_group"] == ag) & (p_sp["gender"] == sex) & (p_sp["hist_bucket_0123p"] == hb)]
            n_sub = n_sp[(n_sp["age_group"] == ag) & (n_sp["gender"] == sex) & (n_sp["hist_bucket_0123p"] == hb)]
            n_pos = len(p_sub)
            req = n_pos * RATIO
            avail = len(n_sub)
            assert avail >= req, f"Shortfall in {sp} {ag}|{sex}|{hb}: avail={avail} < req={req}"

            pick_idx = rng.choice(avail, size=req, replace=False)
            pick_idx.sort()
            chosen_neg_parts.append(n_sub.iloc[pick_idx].copy())

            audit_rows.append(
                {
                    "split": sp,
                    "age_group": ag,
                    "gender": sex,
                    "hist_bucket_0123p": hb,
                    "n_pos": n_pos,
                    "req_neg_1_10": req,
                    "avail_neg": avail,
                    "margin": avail - req,
                    "avail_ratio": round(avail / n_pos, 2),
                    "matched_neg": req,
                }
            )

        sp_df = pd.concat([p_sp] + chosen_neg_parts, ignore_index=True)
        sp_df["wfdb_rel_path"] = [
            make_wfdb_rel_path(s, st) for s, st in zip(sp_df["subject_id"], sp_df["index_study_id"])
        ]
        # Verify 100% WFDB files exist
        missing = [
            rp for rp in sp_df["wfdb_rel_path"]
            if not os.path.exists(os.path.join(WFDB_ROOT, rp + ".hea"))
        ]
        assert len(missing) == 0, f"{sp}: {len(missing)} missing WFDB files! First: {missing[:3]}"
        assert sp_df["index_study_id"].nunique() == len(sp_df), f"{sp}: duplicate index_study_id!"
        assert sp_df["subject_id"].nunique() == len(sp_df), f"{sp}: duplicate subject_id!"
        matched_parts.append(sp_df)

    full_df = pd.concat(matched_parts, ignore_index=True)
    # Cross-split patient disjointness check on final manifest
    tr_final = set(full_df.loc[full_df["split"] == "train", "subject_id"])
    va_final = set(full_df.loc[full_df["split"] == "val", "subject_id"])
    assert len(tr_final & va_final) == 0
    assert len(tr_final & te_subjs) == 0
    assert len(va_final & te_subjs) == 0

    cohort_csv = os.path.join(OUT_DIR, "cohort_b_1_10_hist0123p_train_val.csv")
    audit_csv = os.path.join(OUT_DIR, "strata_matching_audit_1_10.csv")
    full_df.to_csv(cohort_csv, index=False)
    audit_df = pd.DataFrame(audit_rows)
    audit_df.to_csv(audit_csv, index=False)

    summary = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "ratio": "1:10",
        "matching_variables": ["age_group", "gender", "hist_bucket_0123p (0, 1, 2, >=3)"],
        "test_accessed": False,
        "train": {
            "n_total": int((full_df["split"] == "train").sum()),
            "n_pos": int(((full_df["split"] == "train") & (full_df["label"] == 1)).sum()),
            "n_neg": int(((full_df["split"] == "train") & (full_df["label"] == 0)).sum()),
            "prevalence": round(float(full_df.loc[full_df["split"] == "train", "label"].mean()), 6),
            "n_strata": int((audit_df["split"] == "train").sum()),
            "min_avail_ratio": float(audit_df.loc[audit_df["split"] == "train", "avail_ratio"].min()),
        },
        "val": {
            "n_total": int((full_df["split"] == "val").sum()),
            "n_pos": int(((full_df["split"] == "val") & (full_df["label"] == 1)).sum()),
            "n_neg": int(((full_df["split"] == "val") & (full_df["label"] == 0)).sum()),
            "prevalence": round(float(full_df.loc[full_df["split"] == "val", "label"].mean()), 6),
            "n_strata": int((audit_df["split"] == "val").sum()),
            "min_avail_ratio": float(audit_df.loc[audit_df["split"] == "val", "avail_ratio"].min()),
        },
        "zero_patient_overlap_verified": True,
        "all_wfdb_files_verified": True,
    }
    with open(os.path.join(OUT_DIR, "cohort_build_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
