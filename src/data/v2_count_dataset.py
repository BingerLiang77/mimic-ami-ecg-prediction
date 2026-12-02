"""
PyTorch Dataset & DataLoader for v2 C5 Cohort B — M2 (Index ECG + Standardized log1p(historical_ecg_count_12m)).

Strictly enforces:
  - Uses ONLY frozen Cohort B (`in_cohort_B == 1`) Train and Validation splits.
  - Does NOT load historical ECG waveforms or any other EHR features.
  - Does NOT access held-out `natural_test.h5`.
  - Computes `log1p(historical_ecg_count_12m)` mean and SD STRICTLY on Train and applies
    the exact Train statistics to Validation (zero Val leakage).
  - Verifies zero missing/negative/non-finite count values, 100% subject_id & study_id uniqueness,
    and zero Train/Val patient overlap.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

CANONICAL_LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

SPLIT_TO_H5 = {
    "train": "train.h5",
    "validation": "validation.h5",
}


class V2CohortBIndexCountDataset(Dataset):
    """Index ECG (12, 5000) raw mV + standardized log1p(historical_ecg_count_12m) for Cohort B."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        cohort_flag: str = "in_cohort_B",
        count_mean: Optional[float] = None,
        count_std: Optional[float] = None,
        normalize: str = "none",
        in_memory: bool = True,
    ) -> None:
        if split not in SPLIT_TO_H5:
            raise ValueError(f"Unsupported dev split '{split}'. Expected 'train' or 'validation'.")
        if cohort_flag != "in_cohort_B":
            raise ValueError(f"M2 Cohort B dataset requires cohort_flag='in_cohort_B', got '{cohort_flag}'.")
        if normalize != "none":
            raise ValueError(f"Raw mV input required (normalize='none'), got '{normalize}'.")

        self.data_dir = os.path.abspath(data_dir)
        self.split = split
        self.cohort_flag = cohort_flag
        self.in_memory = bool(in_memory)
        self.h5_path = os.path.join(self.data_dir, SPLIT_TO_H5[split])
        self.meta_path = os.path.join(self.data_dir, "preprocessed_metadata.parquet")
        if not os.path.isfile(self.h5_path):
            raise FileNotFoundError(f"HDF5 file not found: {self.h5_path}")
        if not os.path.isfile(self.meta_path):
            raise FileNotFoundError(f"Metadata parquet not found: {self.meta_path}")

        self._hf: Optional[h5py.File] = None
        self._waveforms_mem: Optional[np.ndarray] = None

        # 1. Read HDF5 metadata & filter to in_cohort_B == 1
        with h5py.File(self.h5_path, "r") as hf:
            fs_val = int(hf["fs"][()])
            leads = tuple(
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in hf["lead_names"][:]
            )
            if fs_val != 500 or leads != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected HDF5 header in {self.h5_path}: fs={fs_val}, leads={leads}")

            mask = hf[cohort_flag][:].astype(np.int8) == 1
            sel_idx = np.flatnonzero(mask).astype(np.int64)

            all_subs = np.array(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]],
                dtype="<U16",
            )
            all_sids = np.array(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]],
                dtype="<U16",
            )
            all_labels = hf["labels"][:].astype(np.int64)

            self.h5_indices = sel_idx
            self.subject_ids = all_subs[sel_idx]
            self.study_ids = all_sids[sel_idx]
            self.labels = all_labels[sel_idx]

            if len(set(self.subject_ids.tolist())) != len(self.subject_ids):
                raise RuntimeError(f"Duplicate subject_ids in {self.h5_path} ({cohort_flag})!")
            if len(set(self.study_ids.tolist())) != len(self.study_ids):
                raise RuntimeError(f"Duplicate study_ids in {self.h5_path} ({cohort_flag})!")

            if self.in_memory:
                raw_w = hf["waveforms"][:]
                self._waveforms_mem = np.ascontiguousarray(raw_w[sel_idx], dtype=np.float32)
                if self._waveforms_mem.shape != (len(sel_idx), 12, 5000):
                    raise RuntimeError(f"Unexpected waveform shape: {self._waveforms_mem.shape}")
                if np.isnan(self._waveforms_mem).any() or np.isinf(self._waveforms_mem).any():
                    raise RuntimeError(f"Non-finite waveform values in {self.h5_path}!")

        # 2. Join raw historical_ecg_count_12m strictly by subject_id from preprocessed_metadata.parquet
        meta_df = pd.read_parquet(self.meta_path, columns=["subject_id", "index_study_id", "historical_ecg_count_12m"])
        meta_df["subject_id"] = meta_df["subject_id"].astype(str)
        meta_df["index_study_id"] = meta_df["index_study_id"].astype(str)
        if meta_df["subject_id"].nunique() != len(meta_df):
            raise RuntimeError("Duplicate subject_id in preprocessed_metadata.parquet!")
        meta_idx = meta_df.set_index("subject_id")

        raw_counts = []
        for sub, sid in zip(self.subject_ids.tolist(), self.study_ids.tolist()):
            if sub not in meta_idx.index:
                raise KeyError(f"subject_id {sub} missing from preprocessed_metadata.parquet!")
            row = meta_idx.loc[sub]
            if str(row["index_study_id"]) != str(sid):
                raise RuntimeError(f"study_id mismatch for {sub}: h5={sid} vs meta={row['index_study_id']}")
            val = row["historical_ecg_count_12m"]
            if pd.isna(val):
                raise ValueError(f"Missing historical_ecg_count_12m for subject {sub}!")
            iv = int(val)
            if iv < 0 or float(val) != float(iv):
                raise ValueError(f"Invalid historical_ecg_count_12m={val} for subject {sub}!")
            raw_counts.append(iv)

        self.raw_counts = np.array(raw_counts, dtype=np.int64)
        self.log1p_counts = np.log1p(self.raw_counts.astype(np.float64))
        assert np.isfinite(self.log1p_counts).all(), "Non-finite log1p(count)!"

        if count_mean is None or count_std is None:
            if split != "train":
                raise ValueError("Validation split MUST receive Train count_mean and count_std (never fit on Val)!")
            self.count_mean = float(np.mean(self.log1p_counts))
            self.count_std = float(np.std(self.log1p_counts, ddof=0))
        else:
            self.count_mean = float(count_mean)
            self.count_std = float(count_std)

        if self.count_std <= 0.0:
            raise RuntimeError(f"Invalid count_std={self.count_std}")

        self.std_counts = ((self.log1p_counts - self.count_mean) / self.count_std).astype(np.float32)
        assert np.isfinite(self.std_counts).all(), "Non-finite standardized count feature!"

    def _ensure_open(self) -> h5py.File:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        return self._hf

    def close(self) -> None:
        if self._hf is not None:
            try:
                self._hf.close()
            finally:
                self._hf = None

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return int(self.h5_indices.shape[0])

    @property
    def positive_count(self) -> int:
        return int((self.labels == 1).sum())

    @property
    def negative_count(self) -> int:
        return int((self.labels == 0).sum())

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        raw_h5_idx = int(self.h5_indices[idx])
        if self._waveforms_mem is not None:
            sig = self._waveforms_mem[idx]
        else:
            sig = self._ensure_open()["waveforms"][raw_h5_idx]

        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(sig, dtype=np.float32)),
            "count_feature": torch.tensor(float(self.std_counts[idx]), dtype=torch.float32),
            "raw_count": int(self.raw_counts[idx]),
            "label": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "study_id": str(self.study_ids[idx]),
            "subject_id": str(self.subject_ids[idx]),
            "h5_index": raw_h5_idx,
        }


def build_v2_cohort_b_count_dataloaders(
    data_dir: str,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    in_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    """Build Cohort B Train & Val DataLoaders with Train-only count standardization."""
    train_ds = V2CohortBIndexCountDataset(
        data_dir=data_dir,
        split="train",
        cohort_flag="in_cohort_B",
        count_mean=None,
        count_std=None,
        normalize="none",
        in_memory=in_memory,
    )
    val_ds = V2CohortBIndexCountDataset(
        data_dir=data_dir,
        split="validation",
        cohort_flag="in_cohort_B",
        count_mean=train_ds.count_mean,
        count_std=train_ds.count_std,
        normalize="none",
        in_memory=in_memory,
    )

    overlap = set(train_ds.subject_ids.tolist()) & set(val_ds.subject_ids.tolist())
    if overlap:
        raise RuntimeError(f"Patient leakage between Train and Val ({len(overlap)} subjects)!")

    count_stats = {
        "feature_transform": "zscore(log1p(historical_ecg_count_12m))",
        "fitted_on_split": "train_only",
        "n_train": len(train_ds),
        "train_log1p_mean": train_ds.count_mean,
        "train_log1p_std_ddof0": train_ds.count_std,
        "train_raw_count_min": int(train_ds.raw_counts.min()),
        "train_raw_count_max": int(train_ds.raw_counts.max()),
        "train_raw_count_median": float(np.median(train_ds.raw_counts)),
        "val_raw_count_min": int(val_ds.raw_counts.min()),
        "val_raw_count_max": int(val_ds.raw_counts.max()),
        "val_raw_count_median": float(np.median(val_ds.raw_counts)),
        "train_std_mean_check": round(float(np.mean(train_ds.std_counts)), 6),
        "train_std_sd_check": round(float(np.std(train_ds.std_counts, ddof=0)), 6),
        "val_std_mean_using_train_stats": round(float(np.mean(val_ds.std_counts)), 6),
        "val_std_sd_using_train_stats": round(float(np.std(val_ds.std_counts, ddof=0)), 6),
    }

    gen = torch.Generator()
    gen.manual_seed(seed)

    extra_kwargs: Dict[str, Any] = {}
    if num_workers > 0:
        extra_kwargs["persistent_workers"] = bool(persistent_workers)
        extra_kwargs["prefetch_factor"] = int(prefetch_factor)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=gen,
        **extra_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **extra_kwargs,
    )
    return train_loader, val_loader, count_stats
