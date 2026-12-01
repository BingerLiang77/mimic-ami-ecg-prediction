"""
Exp #9B Dataset: Preprocessed Index ECG Waveforms + Standardized `log1p(historical_ecg_count_12m)`.

Strictly:
  - Loads ONLY index ECG waveforms from `waveform_preprocessed_v1/{train,validation}.h5`.
  - Loads ONLY the frozen patient-level manifest (`historical_patient_manifest.parquet`) to
    obtain raw `historical_ecg_count_12m`.
  - NEVER opens or loads any historical waveform HDF5 file.
  - NEVER loads, inspects, or accesses held-out Test splits (`natural_test`, `sampled_test`).
  - Joins strictly by patient identifier (`subject_id`), verifying 1:1 matching and 0 missing values.
  - Standardizes `log1p(historical_ecg_count_12m)` using mean & SD computed on Train ONLY.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.models.historical_model import sha256_file


def _decode_str_array(arr: np.ndarray) -> np.ndarray:
    return np.array(
        [x.decode("utf-8") if isinstance(x, (bytes, np.bytes_)) else str(x) for x in arr],
        dtype=object,
    )


class IndexECGWithHistoryCountDataset(Dataset):
    """Dev-only (train / validation) index ECG + standardized log1p(historical_ecg_count_12m)."""

    def __init__(
        self,
        index_data_dir: str,
        patient_manifest_path: str,
        split: str,
        log1p_mean: Optional[float] = None,
        log1p_std: Optional[float] = None,
        in_memory: bool = True,
        rdcc_nbytes: int = 32 * 1024 * 1024,
    ) -> None:
        if split not in ("train", "validation"):
            raise ValueError(
                f"Exp #9B strictly permits only 'train' or 'validation' splits, got '{split}'."
            )

        self.index_data_dir = os.path.abspath(index_data_dir)
        self.patient_manifest_path = os.path.abspath(patient_manifest_path)
        self.split = split
        self.in_memory = bool(in_memory)
        self.rdcc_nbytes = int(rdcc_nbytes)
        self.h5_path = os.path.join(self.index_data_dir, f"{split}.h5")

        if not os.path.isfile(self.h5_path):
            raise FileNotFoundError(f"Index HDF5 not found: {self.h5_path}")
        if not os.path.isfile(self.patient_manifest_path):
            raise FileNotFoundError(f"Frozen patient manifest not found: {self.patient_manifest_path}")

        self._hf: Optional[h5py.File] = None
        self._waveforms_mem: Optional[np.ndarray] = None

        with h5py.File(self.h5_path, "r", rdcc_nbytes=self.rdcc_nbytes) as hf:
            self.subject_ids = _decode_str_array(hf["subject_ids"][:])
            self.study_ids = _decode_str_array(hf["study_ids"][:])
            self.labels = hf["labels"][:].astype(np.int64)
            if self.in_memory:
                self._waveforms_mem = np.ascontiguousarray(hf["waveforms"][:], dtype=np.float32)

        # Verify 1:1 unique subject_id in index HDF5
        n_h5 = len(self.subject_ids)
        if len(set(self.subject_ids.tolist())) != n_h5:
            raise ValueError(f"Duplicate subject_id found in {self.h5_path}!")

        # Load frozen patient-level manifest and filter to split
        manifest = pd.read_parquet(self.patient_manifest_path)
        if "subject_id" not in manifest.columns or "historical_ecg_count_12m" not in manifest.columns:
            raise KeyError(
                f"Manifest missing required columns ('subject_id', 'historical_ecg_count_12m'): {list(manifest.columns)}"
            )
        sub_m = manifest[manifest["split"] == split].copy()
        sub_m["subject_id_str"] = sub_m["subject_id"].astype(str)

        if sub_m["subject_id_str"].nunique() != len(sub_m):
            raise ValueError(f"Duplicate subject_id in patient manifest for split='{split}'!")
        if sub_m["historical_ecg_count_12m"].isna().any():
            raise ValueError(f"Missing values in historical_ecg_count_12m for split='{split}'!")

        # Strict 1:1 join by subject_id ONLY (never by study_id)
        h5_subj_set = set(self.subject_ids.tolist())
        man_subj_set = set(sub_m["subject_id_str"].tolist())
        if h5_subj_set != man_subj_set:
            raise ValueError(
                f"subject_id mismatch between {self.h5_path} and manifest for split='{split}': "
                f"missing={len(h5_subj_set - man_subj_set)}, extra={len(man_subj_set - h5_subj_set)}"
            )

        sub_m_idx = sub_m.set_index("subject_id_str")
        aligned = sub_m_idx.loc[self.subject_ids.tolist()]

        # Cross-verify labels match after subject_id join
        man_labels = aligned["label"].to_numpy(dtype=np.int64)
        if not np.array_equal(self.labels, man_labels):
            raise ValueError(f"Label mismatch after subject_id join for split='{split}'!")

        raw_counts = aligned["historical_ecg_count_12m"].to_numpy(dtype=np.int64)
        if np.any(raw_counts < 0):
            raise ValueError(f"Negative historical_ecg_count_12m values found in split='{split}'!")

        self.raw_counts_12m = raw_counts
        self.log1p_counts = np.log1p(raw_counts.astype(np.float64))

        if log1p_mean is None or log1p_std is None:
            if split != "train":
                raise ValueError(
                    "Validation split MUST receive train-only (log1p_mean, log1p_std) for standardization!"
                )
            self.log1p_mean = float(self.log1p_counts.mean())
            self.log1p_std = float(self.log1p_counts.std(ddof=0))
            if self.log1p_std <= 0.0:
                raise ValueError("Non-positive training std for log1p(historical_ecg_count_12m)!")
        else:
            self.log1p_mean = float(log1p_mean)
            self.log1p_std = float(log1p_std)

        self.standardized_counts = (
            (self.log1p_counts - self.log1p_mean) / self.log1p_std
        ).astype(np.float32)

    def _ensure_open(self) -> h5py.File:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r", rdcc_nbytes=self.rdcc_nbytes)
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
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._waveforms_mem is not None:
            sig = self._waveforms_mem[idx]
        else:
            hf = self._ensure_open()
            sig = hf["waveforms"][idx]

        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(sig, dtype=np.float32)),
            "count_feature": torch.tensor(float(self.standardized_counts[idx]), dtype=torch.float32),
            "raw_count_12m": int(self.raw_counts_12m[idx]),
            "label": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "subject_id": str(self.subject_ids[idx]),
            "study_id": str(self.study_ids[idx]),
        }


def build_index_count_dev_dataloaders(
    index_data_dir: str,
    patient_manifest_path: str,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    in_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> Tuple[DataLoader, DataLoader, Dict[str, Any]]:
    train_ds = IndexECGWithHistoryCountDataset(
        index_data_dir=index_data_dir,
        patient_manifest_path=patient_manifest_path,
        split="train",
        log1p_mean=None,
        log1p_std=None,
        in_memory=in_memory,
    )
    val_ds = IndexECGWithHistoryCountDataset(
        index_data_dir=index_data_dir,
        patient_manifest_path=patient_manifest_path,
        split="validation",
        log1p_mean=train_ds.log1p_mean,
        log1p_std=train_ds.log1p_std,
        in_memory=in_memory,
    )

    gen = torch.Generator()
    gen.manual_seed(int(seed))

    nw = int(num_workers)
    pw = bool(persistent_workers) and (nw > 0)
    pf = int(prefetch_factor) if nw > 0 else None

    train_loader = DataLoader(
        train_ds,
        batch_size=int(batch_size),
        shuffle=True,
        num_workers=nw,
        pin_memory=bool(pin_memory),
        drop_last=False,
        generator=gen,
        persistent_workers=pw,
        prefetch_factor=pf,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(eval_batch_size),
        shuffle=False,
        num_workers=nw,
        pin_memory=bool(pin_memory),
        drop_last=False,
        persistent_workers=pw,
        prefetch_factor=pf,
    )

    feature_stats = {
        "feature_name": "historical_ecg_count_12m",
        "transform": "standardize(log1p(count)) using train-only mean and std",
        "join_key": "subject_id",
        "patient_manifest_path": os.path.abspath(patient_manifest_path),
        "patient_manifest_sha256": sha256_file(patient_manifest_path),
        "historical_waveforms_loaded": False,
        "train_n": len(train_ds),
        "val_n": len(val_ds),
        "train_log1p_mean": train_ds.log1p_mean,
        "train_log1p_std": train_ds.log1p_std,
        "train_standardized_mean": float(train_ds.standardized_counts.mean()),
        "train_standardized_std": float(train_ds.standardized_counts.std(ddof=0)),
        "val_standardized_mean": float(val_ds.standardized_counts.mean()),
        "val_standardized_std": float(val_ds.standardized_counts.std(ddof=0)),
        "train_raw_count_min": int(train_ds.raw_counts_12m.min()),
        "train_raw_count_max": int(train_ds.raw_counts_12m.max()),
        "train_raw_count_mean": float(train_ds.raw_counts_12m.mean()),
        "val_raw_count_min": int(val_ds.raw_counts_12m.min()),
        "val_raw_count_max": int(val_ds.raw_counts_12m.max()),
        "val_raw_count_mean": float(val_ds.raw_counts_12m.mean()),
    }
    return train_loader, val_loader, feature_stats
