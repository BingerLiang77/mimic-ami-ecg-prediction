#!/usr/bin/env python3
"""
Standalone & importable dataset verifier for `waveform_preprocessed_v1`.

Works identically on local machines and in Google Colab:
  1. Verifies SHA-256 checksums against `manifests/SHA256SUMS.txt` (or `<data_dir>/SHA256SUMS.txt`).
  2. Verifies `freeze_metadata.json` (`dataset_version == "waveform_preprocessed_v1"`).
  3. Verifies `train.h5` (8,163), `validation.h5` (1,746), and `natural_test.h5` (13,820; sampled_test=1,756):
     shapes, float32 dtype, 500 Hz, canonical 12-lead order, split disjointness, and metadata alignment.
  4. Optionally streams waveform chunks to verify 0 NaN and 0 Inf samples.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from typing import Dict, Optional
import h5py
import numpy as np
import pandas as pd

EXPECTED_VERSION = "waveform_preprocessed_v1"
CANONICAL_LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
]
EXPECTED_SPLITS = {
    "train": ("train.h5", 8163, 738, 7425),
    "validation": ("validation.h5", 1746, 158, 1588),
    "test": ("natural_test.h5", 13820, 160, 13660),
}
EXPECTED_SAMPLED_TEST = (1756, 160, 1596)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_sha256sums(manifest_path: str) -> Dict[str, str]:
    mapping: Dict[str, str] = {}
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                mapping[parts[1]] = parts[0]
    return mapping


def verify_dataset_package(
    data_dir: str,
    manifest_path: Optional[str] = None,
    scan_waveforms: bool = True,
) -> Dict[str, object]:
    data_dir = os.path.abspath(data_dir)
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory does not exist: {data_dir}")

    resolved_manifest = manifest_path or os.path.join(data_dir, "SHA256SUMS.txt")
    if not os.path.isfile(resolved_manifest):
        raise FileNotFoundError(f"SHA256SUMS.txt not found at: {resolved_manifest}")

    expected_hashes = parse_sha256sums(resolved_manifest)
    print(f"[1/4] Verifying SHA-256 checksums for {len(expected_hashes)} files in {data_dir} ...")
    for fname, exp_hash in expected_hashes.items():
        fpath = os.path.join(data_dir, fname)
        if not os.path.isfile(fpath):
            raise FileNotFoundError(f"Missing required dataset file: {fpath}")
        got_hash = sha256_file(fpath)
        if got_hash != exp_hash:
            raise RuntimeError(f"SHA-256 mismatch for {fname}: expected {exp_hash}, got {got_hash}")
        print(f"  OK  {fname}")

    fmeta_path = os.path.join(data_dir, "freeze_metadata.json")
    with open(fmeta_path, "r", encoding="utf-8") as f:
        fmeta = json.load(f)
    version = fmeta.get("dataset_version")
    if version != EXPECTED_VERSION:
        raise RuntimeError(f"Expected dataset_version='{EXPECTED_VERSION}', got '{version}'")
    print(f"[2/4] Verified freeze_metadata.json: dataset_version={version}")

    meta_pq = os.path.join(data_dir, "preprocessed_metadata.parquet")
    df_meta = pd.read_parquet(meta_pq)
    df_meta["study_id"] = df_meta["study_id"].astype(str)
    if len(df_meta) != 23729:
        raise RuntimeError(f"Expected 23,729 rows in preprocessed_metadata.parquet, got {len(df_meta)}")

    print("[3/4] Verifying HDF5 split shapes, alignment, and disjointness ...")
    seen_studies = set()
    for split_name, (h5_name, exp_tot, exp_pos, exp_neg) in EXPECTED_SPLITS.items():
        h5_path = os.path.join(data_dir, h5_name)
        sub_df = df_meta[df_meta["split_partition"] == split_name].reset_index(drop=True)
        if len(sub_df) != exp_tot:
            raise RuntimeError(f"Metadata count mismatch for {split_name}: {len(sub_df)} != {exp_tot}")

        with h5py.File(h5_path, "r") as hf:
            w = hf["waveforms"]
            if w.shape != (exp_tot, 12, 5000) or str(w.dtype) != "float32":
                raise RuntimeError(f"Unexpected shape/dtype in {h5_name}: {w.shape}, {w.dtype}")
            if int(hf["fs"][()]) != 500:
                raise RuntimeError(f"Unexpected fs in {h5_name}: {hf['fs'][()]}")
            leads = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:]]
            if leads != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected lead order in {h5_name}: {leads}")

            sids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]]
            if sids != list(sub_df["study_id"]):
                raise RuntimeError(f"study_id alignment mismatch in {h5_name}")
            if len(set(sids) & seen_studies) > 0:
                raise RuntimeError(f"Duplicate study_ids across splits in {h5_name}")
            seen_studies.update(sids)

            labels = hf["labels"][:]
            n_pos = int((labels == 1).sum())
            n_neg = int((labels == 0).sum())
            if (n_pos, n_neg) != (exp_pos, exp_neg):
                raise RuntimeError(f"Label count mismatch in {h5_name}: {(n_pos, n_neg)} != {(exp_pos, exp_neg)}")

            if split_name == "test":
                in10 = hf["in_1_10_sampled_cohort"][:]
                st_tot = int((in10 == 1).sum())
                st_pos = int(((in10 == 1) & (labels == 1)).sum())
                st_neg = int(((in10 == 1) & (labels == 0)).sum())
                if (st_tot, st_pos, st_neg) != EXPECTED_SAMPLED_TEST:
                    raise RuntimeError(f"Sampled test view mismatch: {(st_tot, st_pos, st_neg)}")

            if scan_waveforms:
                for i0 in range(0, exp_tot, 1024):
                    arr = w[i0 : i0 + 1024]
                    if np.isnan(arr).any() or np.isinf(arr).any():
                        raise RuntimeError(f"Detected NaN or Inf in {h5_name} chunk starting at {i0}")

        print(f"  OK  {h5_name}: shape=({exp_tot}, 12, 5000), pos={exp_pos}, neg={exp_neg}")

    print("[4/4] Verification PASSED: all checksums, shapes, labels, splits, and finite checks succeeded.")
    return {
        "dataset_version": version,
        "data_dir": data_dir,
        "verified_files": len(expected_hashes),
        "total_records": 23729,
        "scan_waveforms": scan_waveforms,
        "status": "PASSED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify waveform_preprocessed_v1 dataset package.")
    parser.add_argument(
        "--data-dir",
        default=os.environ.get("ECG_DATA_DIR", ""),
        help="Path to waveform_preprocessed_v1 directory (or set ECG_DATA_DIR).",
    )
    parser.add_argument(
        "--manifest",
        default=None,
        help="Optional path to SHA256SUMS.txt (defaults to <data-dir>/SHA256SUMS.txt).",
    )
    parser.add_argument(
        "--skip-waveform-scan",
        action="store_true",
        help="Verify SHA-256 checksums and HDF5 headers/metadata only without scanning tensor chunks.",
    )
    args = parser.parse_args()
    if not args.data_dir:
        parser.error("Provide --data-dir or set environment variable ECG_DATA_DIR.")

    verify_dataset_package(
        data_dir=args.data_dir,
        manifest_path=args.manifest,
        scan_waveforms=not args.skip_waveform_scan,
    )


if __name__ == "__main__":
    main()
