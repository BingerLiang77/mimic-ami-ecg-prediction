"""
Shared PyTorch Dataset and DataLoader utilities for `waveform_preprocessed_v1`.

Compatible with both local execution and Google Colab (including multi-worker DataLoaders).
Uses lazy per-worker HDF5 file handles to prevent file-descriptor corruption across forks.
"""

from __future__ import annotations

import os
from typing import Callable, Dict, Optional, Tuple
import numpy as np
import h5py

try:
    import torch
    from torch.utils.data import Dataset, DataLoader
except ImportError:  # pragma: no cover - allows non-PyTorch metadata checks
    torch = None
    Dataset = object
    DataLoader = None

CANONICAL_LEADS = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)

SPLIT_TO_H5 = {
    "train": "train.h5",
    "validation": "validation.h5",
    "sampled_test": "natural_test.h5",
    "natural_test": "natural_test.h5",
}


class AMIWaveformDataset(Dataset):
    """
    Dataset wrapper over frozen `waveform_preprocessed_v1` HDF5 splits.

    Supported `split` values:
      - "train":        8,163 records in `train.h5` (738 pos / 7,425 neg)
      - "validation":   1,746 records in `validation.h5` (158 pos / 1,588 neg)
      - "sampled_test": 1,756 records in `natural_test.h5` filtered to `in_1_10_sampled_cohort == 1`
      - "natural_test": 13,820 records in `natural_test.h5` (full held-out natural prevalence view)
    """

    def __init__(
        self,
        data_dir: Optional[str] = None,
        split: str = "train",
        normalize: str = "none",
        transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        rdcc_nbytes: int = 64 * 1024 * 1024,
        in_memory: bool = False,
    ) -> None:
        if split not in SPLIT_TO_H5:
            raise ValueError(f"Unsupported split '{split}'. Choose from {list(SPLIT_TO_H5.keys())}.")
        if normalize not in ("none", "per_lead_zscore"):
            raise ValueError("normalize must be 'none' or 'per_lead_zscore'.")

        resolved_dir = data_dir or os.environ.get("ECG_DATA_DIR")
        if not resolved_dir:
            raise ValueError("Provide `data_dir` or set environment variable `ECG_DATA_DIR`.")

        self.data_dir = os.path.abspath(resolved_dir)
        self.split = split
        self.normalize = normalize
        self.transform = transform
        self.rdcc_nbytes = rdcc_nbytes
        self.in_memory = bool(in_memory)
        self.h5_path = os.path.join(self.data_dir, SPLIT_TO_H5[split])
        if not os.path.isfile(self.h5_path):
            raise FileNotFoundError(f"HDF5 split file not found: {self.h5_path}")

        self._hf: Optional[h5py.File] = None
        self._waveforms_mem: Optional[np.ndarray] = None

        # Read lightweight index/label metadata once (and optionally preload waveforms sequentially),
        # then close HDF5 handle prior to worker fork
        with h5py.File(self.h5_path, "r") as hf:
            fs_val = int(hf["fs"][()])
            leads = tuple(
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in hf["lead_names"][:]
            )
            if fs_val != 500 or leads != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected HDF5 header in {self.h5_path}: fs={fs_val}, leads={leads}")

            all_sids = np.array(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]],
                dtype="<U16",
            )
            all_labels = hf["labels"][:].astype(np.int64)
            all_in10 = hf["in_1_10_sampled_cohort"][:].astype(np.int8)
            all_interp = hf["was_interpolated"][:].astype(np.int8)

            if split == "sampled_test":
                sel_idx = np.flatnonzero(all_in10 == 1)
            else:
                sel_idx = np.arange(all_labels.shape[0], dtype=np.int64)

            self.h5_indices = sel_idx
            self.study_ids = all_sids[sel_idx]
            self.labels = all_labels[sel_idx]
            self.was_interpolated = all_interp[sel_idx]

            if self.in_memory:
                raw_waveforms = hf["waveforms"][:]
                if split == "sampled_test":
                    self._waveforms_mem = np.ascontiguousarray(raw_waveforms[sel_idx], dtype=np.float32)
                else:
                    self._waveforms_mem = np.ascontiguousarray(raw_waveforms, dtype=np.float32)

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
            sig = self._waveforms_mem[idx]  # (12, 5000), float32 physical mV
        else:
            hf = self._ensure_open()
            sig = hf["waveforms"][raw_h5_idx]  # (12, 5000), float32 physical mV

        if self.normalize == "per_lead_zscore":
            mean = sig.mean(axis=1, keepdims=True)
            std = sig.std(axis=1, keepdims=True)
            sig = (sig - mean) / np.maximum(std, 1e-6)

        if self.transform is not None:
            sig = self.transform(sig.copy())

        label_val = float(self.labels[idx])
        if torch is not None:
            sig_out = torch.from_numpy(np.ascontiguousarray(sig, dtype=np.float32))
            lbl_out = torch.tensor(label_val, dtype=torch.float32)
        else:
            sig_out = np.ascontiguousarray(sig, dtype=np.float32)
            lbl_out = label_val

        return {
            "waveform": sig_out,
            "label": lbl_out,
            "study_id": str(self.study_ids[idx]),
            "h5_index": raw_h5_idx,
            "was_interpolated": int(self.was_interpolated[idx]),
        }


def build_dev_dataloaders(
    data_dir: str,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    normalize: str = "none",
    seed: int = 42,
    in_memory: bool = False,
    persistent_workers: Optional[bool] = None,
    prefetch_factor: Optional[int] = 2,
    train_transform: Optional[Callable[[np.ndarray], np.ndarray]] = None,
) -> Tuple["DataLoader", "DataLoader"]:
    """Build strictly Train and Validation DataLoaders (augmentation applies to Train ONLY)."""
    if torch is None:
        raise ImportError("PyTorch is required to build DataLoaders.")

    train_ds = AMIWaveformDataset(
        data_dir=data_dir,
        split="train",
        normalize=normalize,
        transform=train_transform,
        in_memory=in_memory,
    )
    val_ds = AMIWaveformDataset(
        data_dir=data_dir,
        split="validation",
        normalize=normalize,
        transform=None,
        in_memory=in_memory,
    )

    gen = torch.Generator()
    gen.manual_seed(seed)

    use_persistent = (num_workers > 0) if persistent_workers is None else (bool(persistent_workers) and num_workers > 0)
    extra_worker_kwargs: Dict[str, object] = {}
    if num_workers > 0:
        extra_worker_kwargs["persistent_workers"] = use_persistent
        if prefetch_factor is not None:
            extra_worker_kwargs["prefetch_factor"] = int(prefetch_factor)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=gen,
        **extra_worker_kwargs,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        **extra_worker_kwargs,
    )
    return train_loader, val_loader


def build_test_dataloaders(
    data_dir: str,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    normalize: str = "none",
) -> Dict[str, "DataLoader"]:
    """
    Build held-out Test DataLoaders (both 1:10 sampled view and natural-prevalence view).
    Keep separate from training/tuning loops to prevent test-set leakage.
    """
    if torch is None:
        raise ImportError("PyTorch is required to build DataLoaders.")

    sampled_ds = AMIWaveformDataset(data_dir=data_dir, split="sampled_test", normalize=normalize)
    natural_ds = AMIWaveformDataset(data_dir=data_dir, split="natural_test", normalize=normalize)

    return {
        "sampled_test": DataLoader(
            sampled_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
        "natural_test": DataLoader(
            natural_ds,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
        ),
    }
