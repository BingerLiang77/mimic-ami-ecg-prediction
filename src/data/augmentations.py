"""
Physiology-preserving online ECG waveform augmentations (train split only).

Operates on `(12, 5000)` float32 arrays in physical mV without mutating input arrays
or modifying frozen HDF5 files.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class MildECGAugmentation:
    """
    Independent online mild ECG augmentations for 12-lead 500 Hz waveforms `(12, L)` in mV:
      1. Global amplitude scaling: p=0.5, single factor in [0.9, 1.1] shared across all 12 leads.
      2. Gaussian noise: p=0.5, independent per lead, zero-mean with sigma ~ U(0.005, 0.02) mV.
      3. Baseline wander: p=0.3, shared across all 12 leads, f ~ U(0.05, 0.3) Hz,
         amp ~ U(0.01, 0.05) mV, phase ~ U(0, 2*pi).
    """

    def __init__(
        self,
        scale_prob: float = 0.5,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        noise_prob: float = 0.5,
        noise_sigma_range: Tuple[float, float] = (0.005, 0.02),
        wander_prob: float = 0.3,
        wander_freq_range: Tuple[float, float] = (0.05, 0.3),
        wander_amp_range: Tuple[float, float] = (0.01, 0.05),
        fs_hz: float = 500.0,
        seed: int = 42,
    ) -> None:
        self.scale_prob = float(scale_prob)
        self.scale_range = (float(scale_range[0]), float(scale_range[1]))
        self.noise_prob = float(noise_prob)
        self.noise_sigma_range = (float(noise_sigma_range[0]), float(noise_sigma_range[1]))
        self.wander_prob = float(wander_prob)
        self.wander_freq_range = (float(wander_freq_range[0]), float(wander_freq_range[1]))
        self.wander_amp_range = (float(wander_amp_range[0]), float(wander_amp_range[1]))
        self.fs_hz = float(fs_hz)
        self.seed = int(seed)

        self._rng: Optional[np.random.Generator] = None
        self._rng_worker_id: Optional[int] = None
        self._t_cache: Optional[np.ndarray] = None

    def _get_rng(self) -> np.random.Generator:
        worker_id = -1
        if torch is not None:
            info = torch.utils.data.get_worker_info()
            if info is not None:
                worker_id = int(info.id)
        if self._rng is None or self._rng_worker_id != worker_id:
            # Deterministic per-worker seed derived from base seed and worker_id
            ss = np.random.SeedSequence([self.seed, worker_id + 1])
            self._rng = np.random.default_rng(ss)
            self._rng_worker_id = worker_id
        return self._rng

    def _get_time_axis(self, seq_len: int) -> np.ndarray:
        if self._t_cache is None or self._t_cache.shape[0] != seq_len:
            self._t_cache = np.arange(seq_len, dtype=np.float32) / np.float32(self.fs_hz)
        return self._t_cache

    def apply_with_metadata(self, sig: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Apply augmentations to a copy of `sig` and return `(augmented_sig, info_dict)`."""
        if sig.ndim != 2:
            raise ValueError(f"Expected 2D ECG array (n_leads, seq_len), got shape {sig.shape}")
        n_leads, seq_len = sig.shape
        rng = self._get_rng()
        out = np.array(sig, dtype=np.float32, copy=True)

        info: Dict[str, Any] = {
            "scale_applied": False,
            "scale_factor": 1.0,
            "noise_applied": False,
            "noise_sigmas_mv": None,
            "wander_applied": False,
            "wander_freq_hz": 0.0,
            "wander_amp_mv": 0.0,
            "wander_phase_rad": 0.0,
        }

        # 1. Global amplitude scaling (shared across all 12 leads)
        if self.scale_prob > 0.0 and rng.random() < self.scale_prob:
            factor = float(rng.uniform(self.scale_range[0], self.scale_range[1]))
            out *= np.float32(factor)
            info["scale_applied"] = True
            info["scale_factor"] = factor

        # 2. Per-lead independent zero-mean Gaussian noise
        if self.noise_prob > 0.0 and rng.random() < self.noise_prob:
            sigmas = rng.uniform(
                self.noise_sigma_range[0], self.noise_sigma_range[1], size=(n_leads, 1)
            ).astype(np.float32)
            noise = rng.standard_normal(size=(n_leads, seq_len), dtype=np.float32) * sigmas
            out += noise
            info["noise_applied"] = True
            info["noise_sigmas_mv"] = sigmas[:, 0].tolist()

        # 3. Shared low-frequency baseline wander across all 12 leads
        if self.wander_prob > 0.0 and rng.random() < self.wander_prob:
            freq = float(rng.uniform(self.wander_freq_range[0], self.wander_freq_range[1]))
            amp = float(rng.uniform(self.wander_amp_range[0], self.wander_amp_range[1]))
            phase = float(rng.uniform(0.0, 2.0 * math.pi))
            t = self._get_time_axis(seq_len)
            drift = (np.float32(amp) * np.sin(np.float32(2.0 * math.pi * freq) * t + np.float32(phase))).astype(
                np.float32
            )
            out += drift[np.newaxis, :]
            info["wander_applied"] = True
            info["wander_freq_hz"] = freq
            info["wander_amp_mv"] = amp
            info["wander_phase_rad"] = phase

        return out, info

    def __call__(self, sig: np.ndarray) -> np.ndarray:
        out, _ = self.apply_with_metadata(sig)
        return out


def build_train_transform(
    aug_cfg: Optional[Dict[str, Any]],
    seed: int = 42,
    fs_hz: float = 500.0,
) -> Optional[MildECGAugmentation]:
    """Build train-only augmentation transform from config, or return None if disabled."""
    if not aug_cfg or not bool(aug_cfg.get("enabled", False)):
        return None
    return MildECGAugmentation(
        scale_prob=float(aug_cfg.get("scale_prob", 0.5)),
        scale_range=tuple(aug_cfg.get("scale_range", (0.9, 1.1))),
        noise_prob=float(aug_cfg.get("noise_prob", 0.5)),
        noise_sigma_range=tuple(aug_cfg.get("noise_sigma_range", (0.005, 0.02))),
        wander_prob=float(aug_cfg.get("wander_prob", 0.3)),
        wander_freq_range=tuple(aug_cfg.get("wander_freq_range", (0.05, 0.3))),
        wander_amp_range=tuple(aug_cfg.get("wander_amp_range", (0.01, 0.05))),
        fs_hz=float(fs_hz),
        seed=int(seed),
    )
