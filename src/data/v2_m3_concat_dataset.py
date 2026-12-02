"""
PyTorch Dataset & DataLoader for v2 C5 Cohort B — M3 Naive Historical ECG Concatenation.

Loads frozen Cohort B (`in_cohort_B == 1`) Train and Validation splits from:
  - Index waveforms:      `v2_waveform_preprocessed/{train.h5, validation.h5}`
  - Historical waveforms: `v2_historical_waveforms_top3/{train.h5, validation.h5}`
                          + `historical_ecg_manifest.parquet`

Ordering & Padding Convention (Verified for every patient):
  - Fixed 3 historical slots ordered strictly OLD-TO-NEW, right-aligned so slot 2 is always
    the most recent historical ECG when available:
      * 0-history: `[PAD,    PAD,    PAD   ]`, mask `[0, 0, 0]`
      * 1-history: `[PAD,    PAD,    h_1   ]`, mask `[0, 0, 1]`
      * 2-history: `[PAD,    h_2,    h_1   ]`, mask `[0, 1, 1]`  (h_2 older than h_1)
      * 3-history: `[h_3,    h_2,    h_1   ]`, mask `[1, 1, 1]`  (h_3 oldest -> h_1 newest)
  - Never duplicates or fabricates waveforms; padded slots are exact zeros (`0.0`).
  - Does NOT load count features or any EHR features; does NOT access held-out `natural_test.h5`.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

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
SPLIT_TO_MANIFEST_NAME = {
    "train": "train",
    "validation": "val",
}


class V2CohortBM3ConcatDataset(Dataset):
    """Index ECG + up to 3 old-to-new historical ECGs (right-aligned, zero-padded) for Cohort B."""

    def __init__(
        self,
        index_data_dir: str,
        hist_data_dir: str,
        split: str = "train",
        cohort_flag: str = "in_cohort_B",
        max_history: int = 3,
        in_memory: bool = True,
    ) -> None:
        if split not in SPLIT_TO_H5:
            raise ValueError(f"Unsupported dev split '{split}'. Expected 'train' or 'validation'.")
        if cohort_flag != "in_cohort_B":
            raise ValueError(f"M3 Cohort B dataset requires cohort_flag='in_cohort_B', got '{cohort_flag}'.")

        self.index_data_dir = os.path.abspath(index_data_dir)
        self.hist_data_dir = os.path.abspath(hist_data_dir)
        self.split = split
        self.cohort_flag = cohort_flag
        self.max_history = int(max_history)
        self.in_memory = bool(in_memory)

        h5_fn = SPLIT_TO_H5[split]
        self.idx_h5_path = os.path.join(self.index_data_dir, h5_fn)
        self.hist_h5_path = os.path.join(self.hist_data_dir, h5_fn)
        self.hist_manifest_path = os.path.join(self.hist_data_dir, "historical_ecg_manifest.parquet")

        for p in (self.idx_h5_path, self.hist_h5_path, self.hist_manifest_path):
            if not os.path.isfile(p):
                raise FileNotFoundError(f"Required M3 dataset file not found: {p}")

        self._idx_hf: Optional[h5py.File] = None
        self._hist_hf: Optional[h5py.File] = None
        self._idx_waveforms_mem: Optional[np.ndarray] = None
        self._hist_waveforms_mem: Optional[np.ndarray] = None
        self._idx_mmap_path: Optional[str] = None
        self._hist_mmap_path: Optional[str] = None

        # 1. Load index split filtered to in_cohort_B == 1
        with h5py.File(self.idx_h5_path, "r") as hf:
            fs_val = int(hf["fs"][()])
            leads = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:])
            if fs_val != 500 or leads != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected index HDF5 header in {self.idx_h5_path}")

            sel_idx = np.flatnonzero(hf[cohort_flag][:].astype(np.int8) == 1).astype(np.int64)
            all_subs = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]], dtype="<U16")
            all_sids = np.array([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]], dtype="<U16")
            all_labels = hf["labels"][:].astype(np.int64)

            self.idx_h5_indices = sel_idx
            self.subject_ids = all_subs[sel_idx]
            self.study_ids = all_sids[sel_idx]
            self.labels = all_labels[sel_idx]

            if len(set(self.subject_ids.tolist())) != len(self.subject_ids):
                raise RuntimeError(f"Duplicate subject_ids in {self.idx_h5_path} ({cohort_flag})!")
            if len(set(self.study_ids.tolist())) != len(self.study_ids):
                raise RuntimeError(f"Duplicate study_ids in {self.idx_h5_path} ({cohort_flag})!")

            if self.in_memory:
                raw_w = hf["waveforms"][:]
                self._idx_waveforms_mem = np.ascontiguousarray(raw_w[sel_idx], dtype=np.float32)
                if np.isnan(self._idx_waveforms_mem).any() or np.isinf(self._idx_waveforms_mem).any():
                    raise RuntimeError(f"Non-finite index waveforms in {self.idx_h5_path}!")

        # 2. Load historical ECG manifest for this split & build old-to-new right-aligned slot map
        sp_tag = SPLIT_TO_MANIFEST_NAME[split]
        hm = pd.read_parquet(self.hist_manifest_path)
        hm = hm[(hm["split"] == sp_tag) & (hm[cohort_flag] == 1)].copy()
        hm["subject_id"] = hm["subject_id"].astype(str)
        hm["index_study_id"] = hm["index_study_id"].astype(str)
        hm["historical_study_id"] = hm["historical_study_id"].astype(str)

        # Verify HDF5 header & alignment of historical split
        with h5py.File(self.hist_h5_path, "r") as hf_h:
            fs_h = int(hf_h["fs"][()])
            leads_h = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf_h["lead_names"][:])
            if fs_h != 500 or leads_h != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected historical HDF5 header in {self.hist_h5_path}")
            h_study_ids_h5 = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf_h["historical_study_ids"][:]]
            h_subj_ids_h5 = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf_h["subject_ids"][:]]
            if self.in_memory:
                self._hist_waveforms_mem = np.ascontiguousarray(hf_h["waveforms"][:], dtype=np.float32)
                if np.isnan(self._hist_waveforms_mem).any() or np.isinf(self._hist_waveforms_mem).any():
                    raise RuntimeError(f"Non-finite historical waveforms in {self.hist_h5_path}!")

        # Group historical records per subject
        hist_by_sub: Dict[str, List[Dict[str, Any]]] = {}
        for row in hm.to_dict(orient="records"):
            h_idx = int(row["h5_index"])
            assert h_study_ids_h5[h_idx] == row["historical_study_id"], f"Hist study_id mismatch at h5_index={h_idx}"
            assert h_subj_ids_h5[h_idx] == row["subject_id"], f"Hist subject_id mismatch at h5_index={h_idx}"
            assert row["historical_study_id"] != row["index_study_id"], "Index ECG leaked into history!"
            days_before = float(row["days_before_index"])
            assert 0.0 < days_before <= 365.0, f"Invalid days_before_index={days_before}"
            hist_by_sub.setdefault(row["subject_id"], []).append(row)

        # Build per-patient slot index array (-1 for padded) and availability mask (N, 3)
        n_pat = len(self.subject_ids)
        self.slot_h5_indices = np.full((n_pat, self.max_history), -1, dtype=np.int64)
        self.slot_masks = np.zeros((n_pat, self.max_history), dtype=np.float32)
        self.slot_days_before = np.full((n_pat, self.max_history), np.nan, dtype=np.float32)
        self.n_history_per_patient = np.zeros(n_pat, dtype=np.int64)

        for i, (sub, idx_sid) in enumerate(zip(self.subject_ids.tolist(), self.study_ids.tolist())):
            recs = hist_by_sub.get(sub, [])
            if not recs:
                continue
            # Sort strictly OLD-TO-NEW: largest days_before_index first (earliest timestamp), tie-break by study_id asc
            recs.sort(key=lambda r: (-float(r["days_before_index"]), int(r["historical_study_id"])))
            assert len(recs) <= self.max_history, f"Subject {sub} has >{self.max_history} historical ECGs!"

            # Verify chronological monotonicity (old -> new) & exact index_study_id match
            prev_days = float("inf")
            for r in recs:
                assert r["index_study_id"] == idx_sid, f"index_study_id mismatch for {sub}"
                d = float(r["days_before_index"])
                assert d <= prev_days + 1e-6, f"Non-monotonic old-to-new ordering for {sub}: {d} > {prev_days}"
                prev_days = d

            k = len(recs)
            self.n_history_per_patient[i] = k
            # Right-align into fixed slots: slot (max_history - k) .. (max_history - 1)
            start_slot = self.max_history - k
            for j, r in enumerate(recs):
                slot = start_slot + j
                self.slot_h5_indices[i, slot] = int(r["h5_index"])
                self.slot_masks[i, slot] = 1.0
                self.slot_days_before[i, slot] = float(r["days_before_index"])

        # Final mask-structure assertion on every patient
        for i in range(n_pat):
            k = int(self.n_history_per_patient[i])
            expected_mask = [0.0] * (self.max_history - k) + [1.0] * k
            assert self.slot_masks[i].tolist() == expected_mask, f"Mask error for patient idx {i}: {self.slot_masks[i]}"

        # 3. When in_memory=False, build a one-time uncompressed .npy mmap cache on local SSD
        #    so random __getitem__ reads have ZERO gzip chunk decompression overhead and <0.5 GB RAM.
        if not self.in_memory:
            self._prepare_mmap_caches()

    def _prepare_mmap_caches(self) -> None:
        cache_dir = os.environ.get("ECG_MMAP_CACHE_DIR", "/tmp/v2_m3_mmap_cache")
        os.makedirs(cache_dir, exist_ok=True)
        idx_npy = os.path.join(cache_dir, f"{self.split}_index_cohortB.npy")
        hist_npy = os.path.join(cache_dir, f"{self.split}_hist_cohortB.npy")

        # Compact unique historical h5 indices actually used by Cohort B in this split
        used_hist_mask = self.slot_h5_indices >= 0
        unique_hist_h5 = np.unique(self.slot_h5_indices[used_hist_mask])
        old_to_compact = {int(old_i): new_i for new_i, old_i in enumerate(unique_hist_h5.tolist())}
        compact_slots = np.full_like(self.slot_h5_indices, -1)
        for i in range(self.slot_h5_indices.shape[0]):
            for s in range(self.max_history):
                old_i = int(self.slot_h5_indices[i, s])
                if old_i >= 0:
                    compact_slots[i, s] = old_to_compact[old_i]
        self.slot_h5_indices = compact_slots

        n_idx = len(self.idx_h5_indices)
        if not (os.path.isfile(idx_npy) and os.path.getsize(idx_npy) > n_idx * 12 * 5000 * 4):
            print(f"[MMAP CACHE] Streaming {self.split} Cohort B index ECGs ({n_idx:,}) to uncompressed SSD cache ...", flush=True)
            tmp_idx = idx_npy + ".tmp.npy"
            mm = np.lib.format.open_memmap(tmp_idx, mode="w+", dtype=np.float32, shape=(n_idx, 12, 5000))
            with h5py.File(self.idx_h5_path, "r") as hf:
                ds = hf["waveforms"]
                # Stream sequentially through HDF5 chunks (512 rows) and pick selected indices
                sel_pos = {int(h_i): out_i for out_i, h_i in enumerate(self.idx_h5_indices.tolist())}
                total_h5 = ds.shape[0]
                for c0 in range(0, total_h5, 512):
                    c1 = min(c0 + 512, total_h5)
                    chunk = ds[c0:c1]
                    for local_i, h_i in enumerate(range(c0, c1)):
                        out_i = sel_pos.get(h_i)
                        if out_i is not None:
                            mm[out_i] = chunk[local_i]
            mm.flush()
            del mm
            os.replace(tmp_idx, idx_npy)

        n_hist = len(unique_hist_h5)
        if not (os.path.isfile(hist_npy) and os.path.getsize(hist_npy) > n_hist * 12 * 5000 * 4):
            print(f"[MMAP CACHE] Streaming {self.split} Cohort B historical ECGs ({n_hist:,}) to uncompressed SSD cache ...", flush=True)
            tmp_hist = hist_npy + ".tmp.npy"
            mm_h = np.lib.format.open_memmap(tmp_hist, mode="w+", dtype=np.float32, shape=(n_hist, 12, 5000))
            with h5py.File(self.hist_h5_path, "r") as hf_h:
                ds_h = hf_h["waveforms"]
                total_h5 = ds_h.shape[0]
                for c0 in range(0, total_h5, 512):
                    c1 = min(c0 + 512, total_h5)
                    chunk = ds_h[c0:c1]
                    for local_i, h_i in enumerate(range(c0, c1)):
                        out_i = old_to_compact.get(h_i)
                        if out_i is not None:
                            mm_h[out_i] = chunk[local_i]
            mm_h.flush()
            del mm_h
            os.replace(tmp_hist, hist_npy)

        self._idx_mmap_path = idx_npy
        self._hist_mmap_path = hist_npy
        self._idx_waveforms_mem = np.load(idx_npy, mmap_mode="r")
        self._hist_waveforms_mem = np.load(hist_npy, mmap_mode="r")
        print(f"[MMAP CACHE] Ready ({self.split}): index={self._idx_waveforms_mem.shape}, hist={self._hist_waveforms_mem.shape}", flush=True)

    def _ensure_open(self) -> Tuple[h5py.File, h5py.File]:
        if self._idx_hf is None:
            self._idx_hf = h5py.File(self.idx_h5_path, "r", rdcc_nbytes=64 * 1024 * 1024)
        if self._hist_hf is None:
            self._hist_hf = h5py.File(self.hist_h5_path, "r", rdcc_nbytes=64 * 1024 * 1024)
        return self._idx_hf, self._hist_hf

    def close(self) -> None:
        for attr in ("_idx_hf", "_hist_hf"):
            hf = getattr(self, attr, None)
            if hf is not None:
                try:
                    hf.close()
                finally:
                    setattr(self, attr, None)

    def __del__(self) -> None:
        self.close()

    def __len__(self) -> int:
        return int(self.idx_h5_indices.shape[0])

    @property
    def positive_count(self) -> int:
        return int((self.labels == 1).sum())

    @property
    def negative_count(self) -> int:
        return int((self.labels == 0).sum())

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._idx_waveforms_mem is not None:
            idx_sig = self._idx_waveforms_mem[idx]
        else:
            idx_hf, _ = self._ensure_open()
            idx_sig = idx_hf["waveforms"][int(self.idx_h5_indices[idx])]

        hist_sigs = np.zeros((self.max_history, 12, 5000), dtype=np.float32)
        slots = self.slot_h5_indices[idx]
        for s in range(self.max_history):
            h_i = int(slots[s])
            if h_i >= 0:
                if self._hist_waveforms_mem is not None:
                    hist_sigs[s] = self._hist_waveforms_mem[h_i]
                else:
                    _, hist_hf = self._ensure_open()
                    hist_sigs[s] = hist_hf["waveforms"][h_i]

        hist_days = np.nan_to_num(self.slot_days_before[idx], nan=0.0).astype(np.float32)
        return {
            "index_waveform": torch.from_numpy(np.array(idx_sig, dtype=np.float32, copy=True)),
            "hist_waveforms": torch.from_numpy(hist_sigs),
            "hist_days": torch.from_numpy(hist_days),
            "hist_mask": torch.from_numpy(self.slot_masks[idx].copy()),
            "n_history": int(self.n_history_per_patient[idx]),
            "label": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "study_id": str(self.study_ids[idx]),
            "subject_id": str(self.subject_ids[idx]),
        }


def build_v2_cohort_b_m3_dataloaders(
    index_data_dir: str,
    hist_data_dir: str,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    in_memory: bool = True,
    persistent_workers: bool = True,
    prefetch_factor: int = 2,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = V2CohortBM3ConcatDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        split="train",
        cohort_flag="in_cohort_B",
        in_memory=in_memory,
    )
    val_ds = V2CohortBM3ConcatDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        split="validation",
        cohort_flag="in_cohort_B",
        in_memory=in_memory,
    )

    overlap = set(train_ds.subject_ids.tolist()) & set(val_ds.subject_ids.tolist())
    if overlap:
        raise RuntimeError(f"Patient leakage between Train and Val ({len(overlap)} subjects)!")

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
    return train_loader, val_loader
