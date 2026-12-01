"""
Historical Sequence PyTorch Dataset & DataLoader for `waveform_preprocessed_v1` + `historical_waveforms_top3`.

Pairs each cohort patient's index ECG (`waveform_preprocessed_v1`) with their 0-3 most recent
historical ECGs from the prior 365 days (`historical_waveforms_top3`) by `subject_id` / `study_id`.

Supports:
  - RAM preloading (`in_memory=True`) for Train and Validation splits
  - Lazy per-worker HDF5 reading (`in_memory=False`) for held-out Test splits
  - Zero modification to single-ECG `AMIWaveformDataset` or frozen dataset archives
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

try:
    import torch
    from torch.utils.data import DataLoader, Dataset
except ImportError:  # pragma: no cover
    torch = None
    Dataset = object
    DataLoader = None

from src.data.dataset import CANONICAL_LEADS, SPLIT_TO_H5

SPLIT_TO_MANIFEST_NAME = {
    "train": "train",
    "validation": "validation",
    "sampled_test": "test",
    "natural_test": "test",
}


class HistoricalECGDataset(Dataset):
    """
    Sequence Dataset returning per patient:
      - `index_waveform`:          `(12, 5000)` float32 (physical mV)
      - `hist_waveforms`:          `(3, 12, 5000)` float32 (zero-padded for missing history slots)
      - `hist_days`:               `(3,)` float32 (`days_before_index` for valid slots, 0.0 for padded)
      - `hist_mask`:               `(3,)` bool (`True` = valid historical ECG, `False` = padded)
      - `n_history`:               int (`0..3`)
      - `historical_ecg_count_12m`: int (metadata only; not concatenated to classifier in v1)
      - `label`:                   float32 scalar
      - `subject_id`:              str
      - `study_id`:                str (`index_study_id`)
      - `hist_study_ids`:          str (pipe-joined valid historical study IDs)
    """

    def __init__(
        self,
        index_data_dir: str,
        hist_data_dir: str,
        split: str = "train",
        max_history: int = 3,
        in_memory: bool = False,
        rdcc_nbytes: int = 64 * 1024 * 1024,
    ) -> None:
        if split not in SPLIT_TO_H5:
            raise ValueError(f"Unsupported split '{split}'. Choose from {list(SPLIT_TO_H5.keys())}.")

        self.index_data_dir = os.path.abspath(index_data_dir)
        self.hist_data_dir = os.path.abspath(hist_data_dir)
        self.split = split
        self.max_history = int(max_history)
        self.in_memory = bool(in_memory)
        self.rdcc_nbytes = rdcc_nbytes

        h5_fn = SPLIT_TO_H5[split]
        self.index_h5_path = os.path.join(self.index_data_dir, h5_fn)
        self.hist_h5_path = os.path.join(self.hist_data_dir, h5_fn)
        if not os.path.isfile(self.index_h5_path):
            raise FileNotFoundError(f"Index HDF5 not found: {self.index_h5_path}")
        if not os.path.isfile(self.hist_h5_path):
            raise FileNotFoundError(f"Historical HDF5 not found: {self.hist_h5_path}")

        self._idx_hf: Optional[h5py.File] = None
        self._hist_hf: Optional[h5py.File] = None
        self._idx_mem: Optional[np.ndarray] = None
        self._hist_mem: Optional[np.ndarray] = None

        # 1. Load index HDF5 metadata (and optionally preload index waveforms)
        with h5py.File(self.index_h5_path, "r") as hf:
            fs_val = int(hf["fs"][()])
            leads = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:])
            if fs_val != 500 or leads != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected index HDF5 header in {self.index_h5_path}")

            all_idx_sids = np.array(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]],
                dtype="<U16",
            )
            all_idx_subjs = np.array(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]],
                dtype="<U16",
            )
            all_labels = hf["labels"][:].astype(np.int64)
            all_in10 = hf["in_1_10_sampled_cohort"][:].astype(np.int8)

            sel_idx = (
                np.flatnonzero(all_in10 == 1)
                if split == "sampled_test"
                else np.arange(all_labels.shape[0], dtype=np.int64)
            )
            self.index_h5_indices = sel_idx
            self.study_ids = all_idx_sids[sel_idx]
            self.subject_ids = all_idx_subjs[sel_idx]
            self.labels = all_labels[sel_idx]

            if self.in_memory:
                raw_idx = hf["waveforms"][:]
                self._idx_mem = (
                    np.ascontiguousarray(raw_idx[sel_idx], dtype=np.float32)
                    if split == "sampled_test"
                    else np.ascontiguousarray(raw_idx, dtype=np.float32)
                )

        # 2. Load historical manifests & verify exact patient/split alignment
        manifest_split = SPLIT_TO_MANIFEST_NAME[split]
        pat_pq = os.path.join(self.hist_data_dir, "historical_patient_manifest.parquet")
        ecg_pq = os.path.join(self.hist_data_dir, "historical_ecg_manifest.parquet")
        df_pat = pd.read_parquet(pat_pq)
        df_ecg = pd.read_parquet(ecg_pq)

        df_pat = df_pat[df_pat["split"] == manifest_split].copy()
        df_pat["subject_id"] = df_pat["subject_id"].astype(str)
        df_pat["index_study_id"] = df_pat["index_study_id"].astype(str)
        pat_lookup = df_pat.set_index("subject_id")

        df_ecg = df_ecg[df_ecg["split"] == manifest_split].copy()
        df_ecg["subject_id"] = df_ecg["subject_id"].astype(str)
        df_ecg["index_study_id"] = df_ecg["index_study_id"].astype(str)
        df_ecg["historical_study_id"] = df_ecg["historical_study_id"].astype(str)
        df_ecg = df_ecg.sort_values(["subject_id", "history_rank"]).reset_index(drop=True)

        # Verify historical HDF5 header and row alignment
        with h5py.File(self.hist_h5_path, "r") as hf_h:
            fs_h = int(hf_h["fs"][()])
            leads_h = tuple(x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf_h["lead_names"][:])
            if fs_h != 500 or leads_h != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected historical HDF5 header in {self.hist_h5_path}")
            h5_hist_sids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf_h["historical_study_ids"][:]]
            if self.in_memory:
                self._hist_mem = np.ascontiguousarray(hf_h["waveforms"][:], dtype=np.float32)

        # Group historical rows by subject_id
        hist_by_subj: Dict[str, List[Dict[str, object]]] = {}
        for row in df_ecg.to_dict(orient="records"):
            h_idx = int(row["h5_index"])
            if h5_hist_sids[h_idx] != row["historical_study_id"]:
                raise RuntimeError(
                    f"Historical HDF5 index mismatch at row {h_idx}: "
                    f"{h5_hist_sids[h_idx]} != {row['historical_study_id']}"
                )
            hist_by_subj.setdefault(row["subject_id"], []).append(row)

        # Build aligned per-patient historical index tables
        n_patients = len(self.subject_ids)
        self.hist_h5_indices = np.full((n_patients, self.max_history), -1, dtype=np.int64)
        self.hist_days = np.zeros((n_patients, self.max_history), dtype=np.float32)
        self.hist_mask = np.zeros((n_patients, self.max_history), dtype=bool)
        self.n_history = np.zeros(n_patients, dtype=np.int64)
        self.historical_ecg_count_12m = np.zeros(n_patients, dtype=np.int64)
        self.hist_study_ids_joined: List[str] = []

        for i in range(n_patients):
            subj = str(self.subject_ids[i])
            idx_sid = str(self.study_ids[i])
            lbl = int(self.labels[i])

            if subj not in pat_lookup.index:
                raise KeyError(f"Subject {subj} missing from historical_patient_manifest ({manifest_split})!")
            prow = pat_lookup.loc[subj]
            if str(prow["index_study_id"]) != idx_sid or int(prow["label"]) != lbl:
                raise RuntimeError(
                    f"Cohort alignment mismatch for subject {subj}: "
                    f"index_study_id/label differs between index HDF5 and historical_patient_manifest."
                )
            self.historical_ecg_count_12m[i] = int(prow["historical_ecg_count_12m"])

            h_rows = hist_by_subj.get(subj, [])[: self.max_history]
            if len(h_rows) != int(prow["n_historical_selected"]):
                raise RuntimeError(f"Selected history count mismatch for subject {subj}")

            sids_this: List[str] = []
            for k, hr in enumerate(h_rows):
                if str(hr["index_study_id"]) != idx_sid or str(hr["historical_study_id"]) == idx_sid:
                    raise RuntimeError(f"Historical study leakage/mismatch for subject {subj}")
                days_val = float(hr["days_before_index"])
                if not (0.0 < days_val <= 365.0 + 1e-6):
                    raise RuntimeError(f"Out-of-window historical ECG ({days_val} d) for subject {subj}")
                self.hist_h5_indices[i, k] = int(hr["h5_index"])
                self.hist_days[i, k] = np.float32(days_val)
                self.hist_mask[i, k] = True
                sids_this.append(str(hr["historical_study_id"]))

            self.n_history[i] = len(h_rows)
            self.hist_study_ids_joined.append("|".join(sids_this))

    def _ensure_open(self) -> Tuple[h5py.File, h5py.File]:
        if self._idx_hf is None:
            self._idx_hf = h5py.File(self.index_h5_path, "r", rdcc_nbytes=self.rdcc_nbytes)
        if self._hist_hf is None:
            self._hist_hf = h5py.File(self.hist_h5_path, "r", rdcc_nbytes=self.rdcc_nbytes)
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
        return int(self.subject_ids.shape[0])

    @property
    def positive_count(self) -> int:
        return int((self.labels == 1).sum())

    @property
    def negative_count(self) -> int:
        return int((self.labels == 0).sum())

    def __getitem__(self, idx: int) -> Dict[str, object]:
        if self._idx_mem is not None and self._hist_mem is not None:
            idx_sig = self._idx_mem[idx]
            hist_sigs = np.zeros((self.max_history, 12, 5000), dtype=np.float32)
            for k in range(int(self.n_history[idx])):
                hist_sigs[k] = self._hist_mem[int(self.hist_h5_indices[idx, k])]
        else:
            hf_idx, hf_hist = self._ensure_open()
            idx_sig = hf_idx["waveforms"][int(self.index_h5_indices[idx])]
            hist_sigs = np.zeros((self.max_history, 12, 5000), dtype=np.float32)
            for k in range(int(self.n_history[idx])):
                hist_sigs[k] = hf_hist["waveforms"][int(self.hist_h5_indices[idx, k])]

        idx_arr = np.ascontiguousarray(idx_sig, dtype=np.float32)
        days_arr = np.ascontiguousarray(self.hist_days[idx], dtype=np.float32)
        mask_arr = np.ascontiguousarray(self.hist_mask[idx], dtype=bool)
        lbl_val = float(self.labels[idx])

        if torch is not None:
            idx_out = torch.from_numpy(idx_arr)
            hist_out = torch.from_numpy(hist_sigs)
            days_out = torch.from_numpy(days_arr)
            mask_out = torch.from_numpy(mask_arr)
            lbl_out = torch.tensor(lbl_val, dtype=torch.float32)
        else:
            idx_out, hist_out, days_out, mask_out, lbl_out = idx_arr, hist_sigs, days_arr, mask_arr, lbl_val

        return {
            "index_waveform": idx_out,
            "hist_waveforms": hist_out,
            "hist_days": days_out,
            "hist_mask": mask_out,
            "n_history": int(self.n_history[idx]),
            "historical_ecg_count_12m": int(self.historical_ecg_count_12m[idx]),
            "label": lbl_out,
            "subject_id": str(self.subject_ids[idx]),
            "study_id": str(self.study_ids[idx]),
            "hist_study_ids": self.hist_study_ids_joined[idx],
        }


def build_historical_dev_dataloaders(
    index_data_dir: str,
    hist_data_dir: str,
    batch_size: int = 64,
    eval_batch_size: int = 128,
    num_workers: int = 2,
    pin_memory: bool = True,
    seed: int = 42,
    in_memory: bool = True,
    persistent_workers: Optional[bool] = None,
    prefetch_factor: Optional[int] = 2,
) -> Tuple["DataLoader", "DataLoader"]:
    """Build strictly Train and Validation Historical Sequence DataLoaders."""
    if torch is None:
        raise ImportError("PyTorch is required to build DataLoaders.")

    train_ds = HistoricalECGDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        split="train",
        in_memory=in_memory,
    )
    val_ds = HistoricalECGDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        split="validation",
        in_memory=in_memory,
    )

    gen = torch.Generator()
    gen.manual_seed(seed)
    use_persistent = (num_workers > 0) if persistent_workers is None else (bool(persistent_workers) and num_workers > 0)
    extra_kwargs: Dict[str, object] = {}
    if num_workers > 0:
        extra_kwargs["persistent_workers"] = use_persistent
        if prefetch_factor is not None:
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


def build_historical_test_dataloaders(
    index_data_dir: str,
    hist_data_dir: str,
    eval_batch_size: int = 128,
    num_workers: int = 0,
    pin_memory: bool = True,
) -> Dict[str, "DataLoader"]:
    """Build held-out Test Historical Sequence DataLoaders (lazy HDF5 loading, in_memory=False)."""
    if torch is None:
        raise ImportError("PyTorch is required to build DataLoaders.")

    sampled_ds = HistoricalECGDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        split="sampled_test",
        in_memory=False,
    )
    natural_ds = HistoricalECGDataset(
        index_data_dir=index_data_dir,
        hist_data_dir=hist_data_dir,
        split="natural_test",
        in_memory=False,
    )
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
