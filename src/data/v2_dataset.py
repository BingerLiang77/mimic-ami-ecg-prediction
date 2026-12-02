"""
PyTorch Dataset and DataLoader utilities for frozen `v2_waveform_preprocessed` (C5 48h-90d + Tier 3).

Supports independent Cohort A (Age x Sex, 1:5) and Cohort B (Age x Sex x Count, 1:5) views
stored inside the deduplicated union HDF5 files (`train.h5`, `validation.h5`) via `in_cohort_A` / `in_cohort_B`.

Strictly Index-Only:
  - Reads ONLY index ECG waveforms (`(12, 5000)`, float32, raw physical mV) and binary AMI labels.
  - Does NOT read historical ECG waveforms or historical ECG counts.
  - Does NOT access held-out `natural_test.h5` during dev training/validation.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple
import h5py
import numpy as np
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


class V2AMIWaveformDataset(Dataset):
    """Index-only 12-lead ECG Dataset for v2 C5 Cohort A or Cohort B (Train/Validation only)."""

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        cohort_flag: str = "in_cohort_A",
        normalize: str = "none",
        in_memory: bool = True,
        rdcc_nbytes: int = 64 * 1024 * 1024,
    ) -> None:
        if split not in SPLIT_TO_H5:
            raise ValueError(f"Unsupported dev split '{split}'. Choose from {list(SPLIT_TO_H5.keys())}.")
        if cohort_flag not in ("in_cohort_A", "in_cohort_B"):
            raise ValueError(f"Unsupported cohort_flag '{cohort_flag}'. Expected 'in_cohort_A' or 'in_cohort_B'.")
        if normalize != "none":
            raise ValueError(f"Baseline #2 spec requires normalize='none' (raw mV), got '{normalize}'.")

        self.data_dir = os.path.abspath(data_dir)
        self.split = split
        self.cohort_flag = cohort_flag
        self.normalize = normalize
        self.in_memory = bool(in_memory)
        self.rdcc_nbytes = rdcc_nbytes
        self.h5_path = os.path.join(self.data_dir, SPLIT_TO_H5[split])
        if not os.path.isfile(self.h5_path):
            raise FileNotFoundError(f"HDF5 split file not found: {self.h5_path}")

        self._hf: Optional[h5py.File] = None
        self._waveforms_mem: Optional[np.ndarray] = None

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
            all_interp = hf["was_interpolated"][:].astype(np.int8)

            self.h5_indices = sel_idx
            self.subject_ids = all_subs[sel_idx]
            self.study_ids = all_sids[sel_idx]
            self.labels = all_labels[sel_idx]
            self.was_interpolated = all_interp[sel_idx]

            # Strict uniqueness assertions
            if len(set(self.subject_ids.tolist())) != len(self.subject_ids):
                raise RuntimeError(f"Duplicate subject_ids detected in {self.h5_path} ({cohort_flag})!")
            if len(set(self.study_ids.tolist())) != len(self.study_ids):
                raise RuntimeError(f"Duplicate study_ids detected in {self.h5_path} ({cohort_flag})!")

            if self.in_memory:
                raw_w = hf["waveforms"][:]
                self._waveforms_mem = np.ascontiguousarray(raw_w[sel_idx], dtype=np.float32)
                if self._waveforms_mem.shape != (len(sel_idx), 12, 5000):
                    raise RuntimeError(f"Unexpected waveform shape: {self._waveforms_mem.shape}")
                if np.isnan(self._waveforms_mem).any() or np.isinf(self._waveforms_mem).any():
                    raise RuntimeError(f"Non-finite values found in {self.h5_path} ({cohort_flag})!")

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
        return int(self.h5_indices.shape[0])

    @property
    def positive_count(self) -> int:
        return int((self.labels == 1).sum())

    @property
    def negative_count(self) -> int:
        return int((self.labels == 0).sum())

    def __getitem__(self, idx: int) -> Dict[str, object]:
        raw_h5_idx = int(self.h5_indices[idx])
        if self._waveforms_mem is not None:
            sig = self._waveforms_mem[idx]
        else:
            hf = self._ensure_open()
            sig = hf["waveforms"][raw_h5_idx]

        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(sig, dtype=np.float32)),
            "label": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "study_id": str(self.study_ids[idx]),
            "subject_id": str(self.subject_ids[idx]),
            "h5_index": raw_h5_idx,
            "was_interpolated": int(self.was_interpolated[idx]),
        }


def build_v2_dev_dataloaders(
    data_dir: str,
    cohort_flag: str,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    normalize: str = "none",
    seed: int = 42,
    in_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    """Build strictly Train and Validation DataLoaders for v2 Cohort A or Cohort B (Index-Only)."""
    train_ds = V2AMIWaveformDataset(
        data_dir=data_dir,
        split="train",
        cohort_flag=cohort_flag,
        normalize=normalize,
        in_memory=in_memory,
    )
    val_ds = V2AMIWaveformDataset(
        data_dir=data_dir,
        split="validation",
        cohort_flag=cohort_flag,
        normalize=normalize,
        in_memory=in_memory,
    )

    # Patient-level disjointness check
    overlap_subs = set(train_ds.subject_ids.tolist()) & set(val_ds.subject_ids.tolist())
    if overlap_subs:
        raise RuntimeError(f"Patient leakage between Train and Val ({len(overlap_subs)} overlapping subjects)!")

    gen = torch.Generator()
    gen.manual_seed(seed)

    extra_kwargs: Dict[str, object] = {}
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
    return train_loader, val_loader
