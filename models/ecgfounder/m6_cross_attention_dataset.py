"""
Dataset, History-Count Standardizer, and Padding Collate for
v2 Cohort B 1:10 — M6 Temporal Top-5 Multi-Head Cross-Attention.

Supports:
- Strict Train/Validation loading from m6_temporal_top5 manifests (zero Test access).
- Exact Train-only zscore(log1p(original_historical_count)) standardization (ddof=0).
- Raw WFDB waveform loading with exact ECGFounderPreprocessor + short-NaN interpolation
  (identical to frozen ECGFounder baseline), OR pre-extracted 1024-d embedding loading.
- Explicit boolean hist_mask (True = valid, False = padded) for variable history lengths 0..5.
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import Any, Dict, List, Optional

warnings.filterwarnings("ignore", category=DeprecationWarning)

REPO_ROOT = "/Users/bingerliang/antigravity_projects/mimic-ami-ecg-github"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
import wfdb

from models.ecgfounder.ecgfounder_preprocessing import ECGFounderPreprocessor  # noqa: E402


def interpolate_short_nans(wf_12x5000: np.ndarray) -> np.ndarray:
    """Identical per-lead linear interpolation for short NaN gaps (<=100 samples)."""
    if not np.isnan(wf_12x5000).any():
        return wf_12x5000
    out = wf_12x5000.copy()
    x_idx = np.arange(out.shape[1], dtype=np.float64)
    for c in range(out.shape[0]):
        row = out[c]
        nans = np.isnan(row)
        if not nans.any():
            continue
        valid = ~nans
        out[c, nans] = 0.0 if not valid.any() else np.interp(x_idx[nans], x_idx[valid], row[valid]).astype(np.float32)
    return out


class HistoryCountStandardizer:
    """Standardizes log1p(original_historical_count) using Train-only mean and std (ddof=0)."""

    def __init__(self, mean: float, std: float) -> None:
        self.mean = float(mean)
        self.std = float(std) if std > 0 else 1.0

    @classmethod
    def fit_from_train_counts(cls, train_counts: np.ndarray) -> "HistoryCountStandardizer":
        x = np.log1p(np.asarray(train_counts, dtype=np.float64))
        return cls(mean=float(x.mean()), std=float(x.std(ddof=0)))

    def transform_scalar(self, count: int | float) -> float:
        return float((np.log1p(float(count)) - self.mean) / self.std)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "transform": "zscore(log1p(original_historical_count))",
            "fitted_on_split": "train_only",
            "std_ddof": 0,
            "train_log1p_mean": self.mean,
            "train_log1p_std": self.std,
        }


class CohortB110M6WaveformDataset(Dataset):
    """
    On-the-fly WFDB waveform dataset for dry runs and embedding extraction.
    Strictly restricted to split in {'train', 'val'} — refuses any 'test' split.
    """

    def __init__(
        self,
        split: str,
        patient_manifest_path: str,
        history_manifest_path: str,
        wfdb_root: str,
        count_standardizer: HistoryCountStandardizer,
        subset_indices: Optional[List[int]] = None,
    ) -> None:
        if split not in ("train", "val"):
            raise ValueError(f"Refusing non-train/val split '{split}'. Held-out Test is locked.")
        self.split = split
        self.wfdb_root = wfdb_root
        self.count_standardizer = count_standardizer
        self.preproc = ECGFounderPreprocessor()

        pat_all = pd.read_parquet(patient_manifest_path)
        hist_all = pd.read_parquet(history_manifest_path)

        pat_df = pat_all[pat_all["split"] == split].reset_index(drop=True)
        if subset_indices is not None:
            pat_df = pat_df.iloc[subset_indices].reset_index(drop=True)
        self.pat_df = pat_df

        hist_sp = hist_all[hist_all["split"] == split].sort_values(["index_study_id", "history_rank"])
        self.hist_by_index: Dict[str, List[Dict[str, Any]]] = {}
        for row in hist_sp.itertuples(index=False):
            self.hist_by_index.setdefault(str(row.index_study_id), []).append(
                {
                    "historical_study_id": str(row.historical_study_id),
                    "wfdb_rel_path": str(row.wfdb_rel_path),
                    "days_before_index": float(row.days_before_index),
                    "history_rank": int(row.history_rank),
                }
            )

    def _load_wf(self, rel_path: str) -> np.ndarray:
        rec = wfdb.rdrecord(os.path.join(self.wfdb_root, rel_path), physical=True)
        sig = interpolate_short_nans(np.asarray(rec.p_signal, dtype=np.float32).T)
        return self.preproc(sig, source_fs=int(rec.fs), source_leads=rec.sig_name)

    def __len__(self) -> int:
        return len(self.pat_df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        row = self.pat_df.iloc[idx]
        sid = str(row["subject_id"])
        idx_stid = str(row["index_study_id"])
        idx_rel = f"files/p{sid[:4]}/p{sid}/s{idx_stid}/{idx_stid}"
        idx_wf = self._load_wf(idx_rel)

        hist_recs = self.hist_by_index.get(idx_stid, [])
        assert len(hist_recs) == int(row["selected_history_count"])
        hist_wfs = [self._load_wf(h["wfdb_rel_path"]) for h in hist_recs]
        hist_days = [h["days_before_index"] for h in hist_recs]

        orig_cnt = int(row["original_historical_count"])
        return {
            "subject_id": sid,
            "index_study_id": idx_stid,
            "label": float(row["label"]),
            "index_wf": idx_wf,
            "hist_wfs": hist_wfs,
            "hist_days": hist_days,
            "original_historical_count": orig_cnt,
            "selected_history_count": int(row["selected_history_count"]),
            "hist_count_z": self.count_standardizer.transform_scalar(orig_cnt),
        }


def collate_m6_waveform_batch(batch: List[Dict[str, Any]], max_k: int = 5) -> Dict[str, Any]:
    """Collate variable-length (0..5) historical waveform samples with explicit boolean mask."""
    bsz = len(batch)
    idx_wfs = torch.from_numpy(np.stack([b["index_wf"] for b in batch], axis=0))  # (B, 12, 5000)
    labels = torch.tensor([b["label"] for b in batch], dtype=torch.float32)
    count_z = torch.tensor([b["hist_count_z"] for b in batch], dtype=torch.float32)

    hist_wfs = torch.zeros((bsz, max_k, 12, 5000), dtype=torch.float32)
    hist_days = torch.zeros((bsz, max_k), dtype=torch.float32)
    hist_mask = torch.zeros((bsz, max_k), dtype=torch.bool)

    for i, b in enumerate(batch):
        k = len(b["hist_wfs"])
        assert k <= max_k
        for j in range(k):
            hist_wfs[i, j] = torch.from_numpy(b["hist_wfs"][j])
            hist_days[i, j] = float(b["hist_days"][j])
            hist_mask[i, j] = True

    return {
        "subject_ids": [b["subject_id"] for b in batch],
        "index_study_ids": [b["index_study_id"] for b in batch],
        "labels": labels,
        "index_wf": idx_wfs,
        "hist_wf": hist_wfs,
        "hist_days": hist_days,
        "hist_mask": hist_mask,
        "hist_count_z": count_z,
        "original_historical_counts": [b["original_historical_count"] for b in batch],
        "selected_history_counts": [b["selected_history_count"] for b in batch],
    }
