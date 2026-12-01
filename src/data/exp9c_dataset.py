"""
Exp #9C Datasets:
  - Model A: Uses `IndexECGWithHistoryCountDataset` (NO historical waveform files loaded).
  - Model B: `HistoricalECGWithCountDataset` wrapping the frozen `HistoricalECGDataset`
             and adding the EXACT same Train-only standardized `log1p(historical_ecg_count_12m)`
             joined strictly by `subject_id` from `historical_patient_manifest.parquet`.

Strictly permits ONLY 'train' and 'validation' splits. Never accesses held-out Test data.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.historical_dataset import HistoricalECGDataset
from src.data.index_count_dataset import build_index_count_dev_dataloaders
from src.models.historical_model import sha256_file


class HistoricalECGWithCountDataset(Dataset):
    """Exp #9C Model B dataset: real index + top-3 historical ECGs + standardized log1p(count_12m)."""

    def __init__(
        self,
        index_data_dir: str,
        hist_data_dir: str,
        patient_manifest_path: str,
        split: str,
        log1p_mean: Optional[float] = None,
        log1p_std: Optional[float] = None,
        in_memory: bool = True,
    ) -> None:
        if split not in ("train", "validation"):
            raise ValueError(
                f"Exp #9C strictly permits only 'train' or 'validation' splits, got '{split}'."
            )

        self.split = split
        self.patient_manifest_path = os.path.abspath(patient_manifest_path)
        self.base_ds = HistoricalECGDataset(
            index_data_dir=index_data_dir,
            hist_data_dir=hist_data_dir,
            split=split,
            in_memory=in_memory,
        )

        # Verify strict 1:1 subject_id join against frozen patient manifest
        manifest = pd.read_parquet(self.patient_manifest_path)
        sub_m = manifest[manifest["split"] == split].copy()
        sub_m["subject_id_str"] = sub_m["subject_id"].astype(str)
        if sub_m["subject_id_str"].nunique() != len(sub_m):
            raise ValueError(f"Duplicate subject_id in patient manifest for split='{split}'!")
        if sub_m["historical_ecg_count_12m"].isna().any():
            raise ValueError(f"Missing historical_ecg_count_12m in split='{split}'!")

        ds_subjs = [str(s) for s in self.base_ds.subject_ids.tolist()]
        if len(set(ds_subjs)) != len(ds_subjs):
            raise ValueError(f"Duplicate subject_id in HistoricalECGDataset for split='{split}'!")
        if set(ds_subjs) != set(sub_m["subject_id_str"].tolist()):
            raise ValueError(f"subject_id mismatch between HistoricalECGDataset and manifest for split='{split}'!")

        aligned = sub_m.set_index("subject_id_str").loc[ds_subjs]
        if not np.array_equal(self.base_ds.labels.astype(np.int64), aligned["label"].to_numpy(dtype=np.int64)):
            raise ValueError(f"Label mismatch after subject_id join in Model B for split='{split}'!")

        raw_counts = aligned["historical_ecg_count_12m"].to_numpy(dtype=np.int64)
        if not np.array_equal(raw_counts, self.base_ds.historical_ecg_count_12m.astype(np.int64)):
            raise ValueError("Manifest historical_ecg_count_12m mismatch with HistoricalECGDataset!")

        self.subject_ids = self.base_ds.subject_ids
        self.study_ids = self.base_ds.study_ids
        self.labels = self.base_ds.labels
        self.raw_counts_12m = raw_counts
        self.log1p_counts = np.log1p(raw_counts.astype(np.float64))

        if log1p_mean is None or log1p_std is None:
            if split != "train":
                raise ValueError("Validation split MUST receive train-only (log1p_mean, log1p_std)!")
            self.log1p_mean = float(self.log1p_counts.mean())
            self.log1p_std = float(self.log1p_counts.std(ddof=0))
        else:
            self.log1p_mean = float(log1p_mean)
            self.log1p_std = float(log1p_std)

        self.standardized_counts = (
            (self.log1p_counts - self.log1p_mean) / self.log1p_std
        ).astype(np.float32)

    def close(self) -> None:
        self.base_ds.close()

    def __len__(self) -> int:
        return len(self.base_ds)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.base_ds[idx]
        item["count_feature"] = torch.tensor(float(self.standardized_counts[idx]), dtype=torch.float32)
        item["raw_count_12m"] = int(self.raw_counts_12m[idx])
        return item


def build_exp9c_model_a_dataloaders(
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
    """Model A dataloaders: strictly index ECG + count ONLY (zero historical waveform access)."""
    return build_index_count_dev_dataloaders(
        index_data_dir=index_data_dir,
        patient_manifest_path=patient_manifest_path,
        batch_size=batch_size,
        eval_batch_size=eval_batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        seed=seed,
        in_memory=in_memory,
        persistent_workers=persistent_workers,
        prefetch_factor=prefetch_factor,
    )


def build_exp9c_model_b_dataloaders(
    index_data_dir: str,
    hist_data_dir: str,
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
    """Model B dataloaders: real index + top-3 historical ECGs + train-standardized log1p(count_12m)."""
    train_ds = HistoricalECGWithCountDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        patient_manifest_path=patient_manifest_path,
        split="train",
        log1p_mean=None,
        log1p_std=None,
        in_memory=in_memory,
    )
    val_ds = HistoricalECGWithCountDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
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
        "historical_waveforms_loaded": True,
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
