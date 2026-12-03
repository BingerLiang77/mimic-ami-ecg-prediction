"""
Independent ECGFounder preprocessing adapter for frozen MIMIC-IV-ECG v2 Cohort B waveforms.

Strictly faithful to PKUDigitalHealth/ECGFounder (`util.py::filter_bandpass`, `dataset.py::z_score_normalization`),
while fixing bugs found in upstream `dataset.py`:
  1. Dynamic lead reordering by reading `source_leads` (never hardcodes MIMIC raw aVF/aVL swap onto
     already-canonicalized HDF5 files, which would silently swap aVL and aVF!).
  2. Proper sampling-rate resampling via `scipy.signal.resample_poly` ONLY when `fs != 500 Hz`
     (fixes upstream `dataset.py` line 77 undefined `sample_rate`, missing `interp1d` import,
     and overwritten `signal` variable).
  3. Explicit signal-length normalization (exact 5000 samples at 500 Hz; center-crop or zero-pad only if != 5000).
  4. Exact official `filter_bandpass(signal, fs=500)`:
     - 50 Hz notch (`iirnotch(w0=50, Q=30, fs=500)` + `filtfilt`)
     - 4th-order Butterworth bandpass `0.67-40 Hz` (`butter(4, [0.67, 40], btype='bandpass', fs=500)` + `filtfilt`)
     - Per-lead median filter baseline wander removal (`medfilt`, `kernel_size = int(0.4*fs)+1 = 201`)
  5. Exact official GLOBAL Z-score normalization across entire `(12, 5000)` tensor:
     `(signal - np.mean(signal)) / (np.std(signal) + 1e-8)`
  6. Output `float32`, shape `[12, 5000]` (batched `[B, 12, 5000]`), finite check, preserving `subject_id` & `study_id`.

Does NOT modify any frozen HDF5 files, manifests, or existing ResNet-18 preprocessing.
"""

from __future__ import annotations

import os
from math import gcd
from typing import Any, Dict, List, Optional, Sequence, Tuple

import h5py
import numpy as np
from scipy.signal import butter, filtfilt, iirnotch, medfilt, resample_poly
import torch
from torch.utils.data import Dataset

ECGFOUNDER_CANONICAL_LEADS: Tuple[str, ...] = (
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6",
)


def filter_bandpass_official(signal_12xL: np.ndarray, fs: int = 500) -> np.ndarray:
    """
    Exact implementation of `PKUDigitalHealth/ECGFounder/util.py::filter_bandpass`.
    Input:  2D float array of shape (12, L)
    Output: 2D float64/float32 filtered array of shape (12, L)
    """
    sig = np.asarray(signal_12xL, dtype=np.float64)
    if sig.ndim != 2:
        raise ValueError(f"Expected 2D (channels, time) array, got shape {sig.shape}")

    # 1. Power-line interference notch filter (50 Hz, Q=30, zero-phase filtfilt)
    b_notch, a_notch = iirnotch(w0=50.0, Q=30.0, fs=float(fs))
    filtered = np.zeros_like(sig)
    for c in range(sig.shape[0]):
        filtered[c] = filtfilt(b_notch, a_notch, sig[c])

    # 2. 4th-order Butterworth bandpass filter (0.67 - 40 Hz, zero-phase filtfilt)
    b_bp, a_bp = butter(N=4, Wn=[0.67, 40.0], btype="bandpass", fs=float(fs))
    for c in range(sig.shape[0]):
        filtered[c] = filtfilt(b_bp, a_bp, filtered[c])

    # 3. Median filter baseline wander removal (0.4s window -> kernel_size=201 at 500Hz)
    kernel_size = int(0.4 * fs) + 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    baseline = np.zeros_like(filtered)
    for c in range(filtered.shape[0]):
        baseline[c] = medfilt(filtered[c], kernel_size=kernel_size)

    return (filtered - baseline).astype(np.float32)


class ECGFounderPreprocessor:
    """Reproducible, self-documenting preprocessing adapter for 12-lead ECGFounder."""

    def __init__(
        self,
        target_fs: int = 500,
        target_length: int = 5000,
        target_leads: Tuple[str, ...] = ECGFOUNDER_CANONICAL_LEADS,
        notch_freq_hz: float = 50.0,
        notch_q: float = 30.0,
        bandpass_low_hz: float = 0.67,
        bandpass_high_hz: float = 40.0,
        bandpass_order: int = 4,
        median_window_sec: float = 0.4,
        zscore_eps: float = 1e-8,
        zscore_mode: str = "global_12x5000",
    ):
        if zscore_mode != "global_12x5000":
            raise ValueError("Official ECGFounder requires global Z-score across the entire 12x5000 ECG.")
        self.target_fs = int(target_fs)
        self.target_length = int(target_length)
        self.target_leads = tuple(target_leads)
        self.notch_freq_hz = float(notch_freq_hz)
        self.notch_q = float(notch_q)
        self.bandpass_low_hz = float(bandpass_low_hz)
        self.bandpass_high_hz = float(bandpass_high_hz)
        self.bandpass_order = int(bandpass_order)
        self.median_window_sec = float(median_window_sec)
        self.zscore_eps = float(zscore_eps)
        self.zscore_mode = zscore_mode

    def config_dict(self) -> Dict[str, Any]:
        ks = int(self.median_window_sec * self.target_fs) + 1
        if ks % 2 == 0:
            ks += 1
        return {
            "target_fs_hz": self.target_fs,
            "target_length_samples": self.target_length,
            "target_leads": list(self.target_leads),
            "notch_freq_hz": self.notch_freq_hz,
            "notch_q": self.notch_q,
            "bandpass_hz": [self.bandpass_low_hz, self.bandpass_high_hz],
            "bandpass_order": self.bandpass_order,
            "median_baseline_window_sec": self.median_window_sec,
            "median_baseline_kernel_size": ks,
            "zscore_mode": self.zscore_mode,
            "zscore_eps": self.zscore_eps,
            "output_dtype": "float32",
            "output_shape_single": [len(self.target_leads), self.target_length],
        }

    def _reorder_leads(self, waveform: np.ndarray, source_leads: Optional[Sequence[str]]) -> np.ndarray:
        if source_leads is None:
            if waveform.shape[0] != len(self.target_leads):
                raise ValueError(f"Expected {len(self.target_leads)} leads, got {waveform.shape[0]}")
            return waveform
        src = [str(x).strip() for x in source_leads]
        if tuple(src) == self.target_leads:
            return waveform
        src_upper = {name.upper(): idx for idx, name in enumerate(src)}
        perm: List[int] = []
        for tgt in self.target_leads:
            if tgt.upper() not in src_upper:
                raise ValueError(f"Missing required lead '{tgt}' in source_leads={src}")
            perm.append(src_upper[tgt.upper()])
        return waveform[perm, :]

    def _resample_if_needed(self, waveform: np.ndarray, source_fs: int) -> np.ndarray:
        if int(source_fs) == self.target_fs:
            return waveform
        g = gcd(int(self.target_fs), int(source_fs))
        up = int(self.target_fs) // g
        down = int(source_fs) // g
        return resample_poly(waveform, up=up, down=down, axis=1).astype(np.float32)

    def _fix_length(self, waveform: np.ndarray) -> np.ndarray:
        cur_len = waveform.shape[1]
        if cur_len == self.target_length:
            return waveform
        if cur_len > self.target_length:
            # Deterministic center crop
            start = (cur_len - self.target_length) // 2
            return waveform[:, start : start + self.target_length]
        # Deterministic right zero-pad
        pad_right = self.target_length - cur_len
        return np.pad(waveform, ((0, 0), (0, pad_right)), mode="constant", constant_values=0.0)

    def __call__(
        self,
        waveform_12xL: np.ndarray,
        source_fs: int = 500,
        source_leads: Optional[Sequence[str]] = None,
    ) -> np.ndarray:
        x = np.asarray(waveform_12xL, dtype=np.float32)
        if x.ndim != 2 or x.shape[0] != 12:
            raise ValueError(f"Expected waveform shape (12, L), got {x.shape}")
        if not np.isfinite(x).all():
            raise ValueError("Input waveform contains NaN or Inf before ECGFounder preprocessing!")

        x = self._reorder_leads(x, source_leads)
        x = self._resample_if_needed(x, source_fs)
        x = self._fix_length(x)

        # Official bandpass + notch + median baseline filter
        x = filter_bandpass_official(x, fs=self.target_fs)

        # Official GLOBAL Z-score normalization across entire (12, 5000) waveform
        mean_val = float(np.mean(x, dtype=np.float64))
        std_val = float(np.std(x, dtype=np.float64))
        x = ((x - mean_val) / (std_val + self.zscore_eps)).astype(np.float32)

        if x.shape != (12, self.target_length) or x.dtype != np.float32 or not np.isfinite(x).all():
            raise RuntimeError(f"Invalid preprocessed output: shape={x.shape}, dtype={x.dtype}, finite={np.isfinite(x).all()}")
        return np.ascontiguousarray(x, dtype=np.float32)


class V2CohortBECGFounderDataset(Dataset):
    """
    Read-only Index-only Dataset for frozen v2 Cohort B (`train` / `validation` ONLY; zero Test access).
    Applies `ECGFounderPreprocessor` on-the-fly without modifying frozen HDF5 waveforms.
    Preserves `subject_id` and `study_id` tracking on every sample.
    """

    SPLIT_TO_H5 = {"train": "train.h5", "validation": "validation.h5"}

    def __init__(
        self,
        data_dir: str,
        split: str = "train",
        cohort_flag: str = "in_cohort_B",
        preprocessor: Optional[ECGFounderPreprocessor] = None,
    ):
        if split not in self.SPLIT_TO_H5:
            raise ValueError(f"Unsupported dev split '{split}'. Only {list(self.SPLIT_TO_H5.keys())} allowed.")
        self.h5_path = os.path.join(os.path.abspath(data_dir), self.SPLIT_TO_H5[split])
        if not os.path.isfile(self.h5_path):
            raise FileNotFoundError(f"HDF5 file not found: {self.h5_path}")
        self.preprocessor = preprocessor or ECGFounderPreprocessor()
        self._hf: Optional[h5py.File] = None

        with h5py.File(self.h5_path, "r") as hf:
            self.source_fs = int(hf["fs"][()])
            self.source_leads = tuple(
                x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["lead_names"][:]
            )
            mask = hf[cohort_flag][:].astype(np.int8) == 1
            self.h5_indices = np.flatnonzero(mask).astype(np.int64)
            all_subs = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["subject_ids"][:]]
            all_sids = [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]]
            all_lbls = hf["labels"][:].astype(np.int64)

            self.subject_ids = [all_subs[i] for i in self.h5_indices.tolist()]
            self.study_ids = [all_sids[i] for i in self.h5_indices.tolist()]
            self.labels = all_lbls[self.h5_indices]

    def __len__(self) -> int:
        return len(self.h5_indices)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self._hf is None:
            self._hf = h5py.File(self.h5_path, "r")
        h5_i = int(self.h5_indices[idx])
        raw_wf = self._hf["waveforms"][h5_i]
        proc_wf = self.preprocessor(raw_wf, source_fs=self.source_fs, source_leads=self.source_leads)
        return {
            "waveform": torch.from_numpy(proc_wf),  # float32 [12, 5000]
            "label": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "subject_id": self.subject_ids[idx],
            "study_id": self.study_ids[idx],
        }
