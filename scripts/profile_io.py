#!/usr/bin/env python3
"""
I/O Profiling & Training Config Audit Tool for `waveform_preprocessed_v1`.

Measures without modifying any frozen dataset, model architecture, or training config:
  1. HDF5 chunking, compression, sequential vs random decompression latency, and RAM preload time.
  2. DataLoader batch waiting time (`data_wait_ms`) vs GPU compute time (`compute_ms`).
  3. Live GPU utilization (`utilization.gpu`, `utilization.memory`, `memory.used`) via `nvidia-smi`.
  4. Grid comparison across `num_workers`, `persistent_workers`, and `prefetch_factor`
     for both on-disk HDF5 reading and RAM-preloaded reading.
  5. Strict bit-for-bit equivalence of waveforms, labels, study_ids, and seeded shuffle order.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import h5py
import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Dataset

from src.data.dataset import AMIWaveformDataset, CANONICAL_LEADS, SPLIT_TO_H5
from src.models import build_model
from src.training import select_torch_device


class GPUMonitor:
    """Background thread polling `nvidia-smi` for GPU utilization and memory usage."""

    def __init__(self, interval_sec: float = 0.2) -> None:
        self.interval_sec = interval_sec
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.samples: List[Tuple[float, float, float]] = []

    def _poll(self) -> None:
        cmd = [
            "nvidia-smi",
            "--query-gpu=utilization.gpu,utilization.memory,memory.used",
            "--format=csv,noheader,nounits",
        ]
        while not self._stop_event.is_set():
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip()
                if out:
                    first_line = out.splitlines()[0]
                    parts = [float(x.strip()) for x in first_line.split(",")]
                    if len(parts) >= 3:
                        self.samples.append((parts[0], parts[1], parts[2]))
            except Exception:
                break
            self._stop_event.wait(self.interval_sec)

    def start(self) -> None:
        if not torch.cuda.is_available():
            return
        self.samples.clear()
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()

    def stop(self) -> Dict[str, Optional[float]]:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if not self.samples:
            return {
                "n_samples": 0,
                "gpu_util_mean_pct": None,
                "gpu_util_max_pct": None,
                "mem_util_mean_pct": None,
                "mem_used_max_mib": None,
            }
        arr = np.asarray(self.samples, dtype=np.float64)
        return {
            "n_samples": int(arr.shape[0]),
            "gpu_util_mean_pct": round(float(arr[:, 0].mean()), 2),
            "gpu_util_max_pct": round(float(arr[:, 0].max()), 2),
            "mem_util_mean_pct": round(float(arr[:, 1].mean()), 2),
            "mem_used_max_mib": round(float(arr[:, 2].max()), 1),
        }


class InMemoryWaveformDataset(Dataset):
    """Read-only RAM-preloaded mirror of AMIWaveformDataset for profiling & equivalence testing."""

    def __init__(self, data_dir: str, split: str = "train", normalize: str = "none") -> None:
        self.h5_path = os.path.join(os.path.abspath(data_dir), SPLIT_TO_H5[split])
        self.split = split
        self.normalize = normalize
        with h5py.File(self.h5_path, "r") as hf:
            fs_val = int(hf["fs"][()])
            leads = tuple(
                x.decode("utf-8") if isinstance(x, bytes) else str(x)
                for x in hf["lead_names"][:]
            )
            if fs_val != 500 or leads != CANONICAL_LEADS:
                raise RuntimeError(f"Unexpected HDF5 header in {self.h5_path}")
            all_sids = np.array(
                [x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in hf["study_ids"][:]],
                dtype="<U16",
            )
            all_labels = hf["labels"][:].astype(np.int64)
            all_in10 = hf["in_1_10_sampled_cohort"][:].astype(np.int8)
            all_interp = hf["was_interpolated"][:].astype(np.int8)
            sel_idx = np.flatnonzero(all_in10 == 1) if split == "sampled_test" else np.arange(all_labels.shape[0])

            raw_waveforms = hf["waveforms"][:]  # single sequential decompression pass
            self.waveforms = np.ascontiguousarray(raw_waveforms[sel_idx], dtype=np.float32)
            self.h5_indices = sel_idx.astype(np.int64)
            self.study_ids = all_sids[sel_idx]
            self.labels = all_labels[sel_idx]
            self.was_interpolated = all_interp[sel_idx]

    @property
    def positive_count(self) -> int:
        return int((self.labels == 1).sum())

    @property
    def negative_count(self) -> int:
        return int((self.labels == 0).sum())

    def __len__(self) -> int:
        return int(self.h5_indices.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, object]:
        sig = self.waveforms[idx]
        if self.normalize == "per_lead_zscore":
            mean = sig.mean(axis=1, keepdims=True)
            std = sig.std(axis=1, keepdims=True)
            sig = (sig - mean) / np.maximum(std, 1e-6)
        return {
            "waveform": torch.from_numpy(np.ascontiguousarray(sig, dtype=np.float32)),
            "label": torch.tensor(float(self.labels[idx]), dtype=torch.float32),
            "study_id": str(self.study_ids[idx]),
            "h5_index": int(self.h5_indices[idx]),
            "was_interpolated": int(self.was_interpolated[idx]),
        }


def profile_hdf5_storage(data_dir: str, n_samples: int = 256, seed: int = 42) -> Dict[str, Any]:
    """Measure HDF5 chunk layout, sequential vs random decompression, and full RAM preload time."""
    layout: Dict[str, Any] = {}
    for fn in ("train.h5", "validation.h5", "natural_test.h5"):
        path = os.path.join(data_dir, fn)
        with h5py.File(path, "r") as hf:
            w = hf["waveforms"]
            uncompressed_mib = float(np.prod(w.shape) * w.dtype.itemsize / (1024 ** 2))
            disk_mib = float(os.path.getsize(path) / (1024 ** 2))
            layout[fn] = {
                "shape": list(w.shape),
                "dtype": str(w.dtype),
                "chunks": list(w.chunks) if w.chunks else None,
                "compression": w.compression,
                "compression_opts": w.compression_opts,
                "shuffle_filter": bool(w.shuffle),
                "disk_mib": round(disk_mib, 2),
                "uncompressed_mib": round(uncompressed_mib, 2),
            }

    rng = np.random.default_rng(seed)
    train_h5 = os.path.join(data_dir, "train.h5")
    with h5py.File(train_h5, "r", rdcc_nbytes=64 * 1024 * 1024) as hf:
        w = hf["waveforms"]
        n_total = int(w.shape[0])
        k = min(n_samples, n_total)
        rand_idx = rng.choice(n_total, size=k, replace=False)

        t0 = time.perf_counter()
        for i in range(k):
            _ = w[i]
        t_seq = time.perf_counter() - t0

        t0 = time.perf_counter()
        for i in rand_idx:
            _ = w[int(i)]
        t_rnd = time.perf_counter() - t0

        t0 = time.perf_counter()
        arr = w[:]
        t_preload = time.perf_counter() - t0

        t0 = time.perf_counter()
        for i in rand_idx:
            _ = arr[int(i)]
        t_ram = time.perf_counter() - t0

    return {
        "layout": layout,
        "train_read_benchmark": {
            "sample_count": k,
            "seq_hdf5_ms_per_sample": round(t_seq / k * 1000.0, 3),
            "seq_hdf5_est_epoch_sec": round(t_seq / k * n_total, 2),
            "rnd_hdf5_ms_per_sample": round(t_rnd / k * 1000.0, 3),
            "rnd_hdf5_est_epoch_sec": round(t_rnd / k * n_total, 2),
            "random_slowdown_factor": round(t_rnd / max(t_seq, 1e-9), 1),
            "full_ram_preload_sec": round(t_preload, 2),
            "rnd_ram_ms_per_sample": round(t_ram / k * 1000.0, 5),
            "rnd_ram_est_epoch_ms": round(t_ram / k * n_total * 1000.0, 2),
        },
    }


def benchmark_dataloader_config(
    dataset: Dataset,
    model: nn.Module,
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
    num_workers: int,
    persistent_workers: bool,
    prefetch_factor: Optional[int],
    use_amp: bool,
    n_batches: int,
    seed: int,
    label: str,
) -> Dict[str, Any]:
    """Measure DataLoader batch wait time, GPU compute time, throughput, and live GPU utilization."""
    gen = torch.Generator()
    gen.manual_seed(seed)

    dl_kwargs: Dict[str, Any] = {
        "batch_size": batch_size,
        "shuffle": True,
        "num_workers": num_workers,
        "pin_memory": (device.type == "cuda"),
        "generator": gen,
    }
    if num_workers > 0:
        dl_kwargs["persistent_workers"] = persistent_workers
        if prefetch_factor is not None:
            dl_kwargs["prefetch_factor"] = prefetch_factor

    loader = DataLoader(dataset, **dl_kwargs)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()

    monitor = GPUMonitor(interval_sec=0.2)
    monitor.start()

    wait_ms_list: List[float] = []
    compute_ms_list: List[float] = []
    total_samples = 0

    t_wall_start = time.perf_counter()
    it = iter(loader)
    for b_idx in range(n_batches):
        t_wait0 = time.perf_counter()
        try:
            batch = next(it)
        except StopIteration:
            break
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wait_ms = (time.perf_counter() - t_wait0) * 1000.0

        t_comp0 = time.perf_counter()
        x = batch["waveform"].to(device, non_blocking=True)
        y = batch["label"].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        compute_ms = (time.perf_counter() - t_comp0) * 1000.0

        wait_ms_list.append(wait_ms)
        compute_ms_list.append(compute_ms)
        total_samples += int(y.shape[0])

    wall_sec = time.perf_counter() - t_wall_start
    gpu_stats = monitor.stop()
    del it, loader

    # Exclude batch 0 warmup from steady-state means when >= 3 batches
    steady_wait = wait_ms_list[1:] if len(wait_ms_list) >= 3 else wait_ms_list
    steady_comp = compute_ms_list[1:] if len(compute_ms_list) >= 3 else compute_ms_list
    mean_wait = float(np.mean(steady_wait)) if steady_wait else 0.0
    mean_comp = float(np.mean(steady_comp)) if steady_comp else 0.0
    step_ms = mean_wait + mean_comp
    n_train_batches = int(np.ceil(len(dataset) / batch_size))
    est_epoch_sec = (step_ms / 1000.0) * n_train_batches

    return {
        "label": label,
        "num_workers": num_workers,
        "persistent_workers": persistent_workers if num_workers > 0 else False,
        "prefetch_factor": prefetch_factor if num_workers > 0 else None,
        "batches_measured": len(wait_ms_list),
        "first_batch_wait_ms": round(wait_ms_list[0], 1) if wait_ms_list else 0.0,
        "steady_wait_ms": round(mean_wait, 1),
        "steady_compute_ms": round(mean_comp, 1),
        "wait_share_pct": round(100.0 * mean_wait / max(step_ms, 1e-6), 1),
        "samples_per_sec": round(total_samples / max(wall_sec, 1e-6), 1),
        "est_epoch_sec": round(est_epoch_sec, 1),
        "gpu_monitor": gpu_stats,
    }


def verify_exact_equivalence(
    data_dir: str,
    normalize: str = "none",
    batch_size: int = 64,
    seed: int = 42,
    n_shuffled_batches: int = 5,
) -> Dict[str, Any]:
    """Verify bit-for-bit identical ECGs, labels, study_ids, and seeded shuffle order."""
    ds_h5 = AMIWaveformDataset(data_dir=data_dir, split="train", normalize=normalize)
    ds_ram = InMemoryWaveformDataset(data_dir=data_dir, split="train", normalize=normalize)

    assert len(ds_h5) == len(ds_ram), f"Length mismatch: {len(ds_h5)} vs {len(ds_ram)}"
    assert np.array_equal(ds_h5.study_ids, ds_ram.study_ids), "study_ids mismatch!"
    assert np.array_equal(ds_h5.labels, ds_ram.labels), "labels mismatch!"

    gen1 = torch.Generator().manual_seed(seed)
    gen2 = torch.Generator().manual_seed(seed)
    loader_h5 = DataLoader(ds_h5, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen1)
    loader_ram = DataLoader(ds_ram, batch_size=batch_size, shuffle=True, num_workers=0, generator=gen2)

    checked_batches = 0
    max_abs_diff = 0.0
    for b1, b2 in zip(loader_h5, loader_ram):
        assert b1["study_id"] == b2["study_id"], f"Shuffle study_id order mismatch at batch {checked_batches}"
        assert torch.equal(b1["label"], b2["label"]), f"Label tensor mismatch at batch {checked_batches}"
        assert torch.equal(b1["waveform"], b2["waveform"]), f"Waveform tensor mismatch at batch {checked_batches}"
        diff = float((b1["waveform"] - b2["waveform"]).abs().max().item())
        max_abs_diff = max(max_abs_diff, diff)
        checked_batches += 1
        if checked_batches >= n_shuffled_batches:
            break

    ds_h5.close()
    return {
        "n_records_checked_metadata": len(ds_ram),
        "shuffled_batches_checked": checked_batches,
        "seed": seed,
        "study_id_order_identical": True,
        "labels_bit_exact": True,
        "waveforms_bit_exact": True,
        "max_abs_diff": max_abs_diff,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile HDF5 I/O, DataLoader configs, and GPU utilization.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/baseline_resnet18.yaml"))
    parser.add_argument("--data-dir", default=None, help="Path to waveform_preprocessed_v1 directory.")
    parser.add_argument("--n-batches", type=int, default=12, help="Batches per DataLoader benchmark config.")
    parser.add_argument("--hdf5-samples", type=int, default=256, help="Samples for direct HDF5 read benchmark.")
    parser.add_argument("--out-json", default=None, help="Optional path to save JSON report.")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    data_dir = os.path.abspath(args.data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["data_dir"])
    device = select_torch_device()
    use_amp = bool(cfg["training"].get("use_amp", True)) and (device.type == "cuda")
    batch_size = int(cfg["dataloader"].get("batch_size", 64))
    normalize = str(cfg["data"].get("normalize", "none"))
    seed = int(cfg["experiment"].get("seed", 42))

    print(f"=== I/O & Training Config Profiling on {device} (amp={use_amp}, batch_size={batch_size}) ===")
    print(f"Data dir: {data_dir}")

    print("\n[1/4] Profiling HDF5 chunking, compression, and read/decompression latency ...")
    hdf5_report = profile_hdf5_storage(data_dir=data_dir, n_samples=args.hdf5_samples, seed=seed)
    rb = hdf5_report["train_read_benchmark"]
    print(
        f"  train.h5 chunks={hdf5_report['layout']['train.h5']['chunks']}, "
        f"compression={hdf5_report['layout']['train.h5']['compression']}-{hdf5_report['layout']['train.h5']['compression_opts']}"
    )
    print(
        f"  Sequential HDF5 : {rb['seq_hdf5_ms_per_sample']:.2f} ms/sample "
        f"(est {rb['seq_hdf5_est_epoch_sec']:.1f}s/epoch)"
    )
    print(
        f"  Random HDF5     : {rb['rnd_hdf5_ms_per_sample']:.2f} ms/sample "
        f"(est {rb['rnd_hdf5_est_epoch_sec']:.1f}s/epoch, {rb['random_slowdown_factor']:.1f}x slower)"
    )
    print(
        f"  Full RAM preload: {rb['full_ram_preload_sec']:.2f}s one-time | "
        f"Random RAM read: {rb['rnd_ram_ms_per_sample']:.5f} ms/sample "
        f"(est {rb['rnd_ram_est_epoch_ms']:.1f} ms/epoch)"
    )

    print("\n[2/4] Verifying bit-for-bit data, label, and seeded shuffle order equivalence ...")
    equiv_report = verify_exact_equivalence(
        data_dir=data_dir, normalize=normalize, batch_size=batch_size, seed=seed, n_shuffled_batches=5
    )
    print(f"  Equivalence PASSED: {equiv_report}")

    print("\n[3/4] Benchmarking DataLoader configurations + GPU utilization ...")
    model = build_model(cfg["model"]).to(device)
    ds_h5 = AMIWaveformDataset(data_dir=data_dir, split="train", normalize=normalize)
    pw = float(ds_h5.negative_count / max(ds_h5.positive_count, 1))
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw, dtype=torch.float32, device=device))

    # Compare on-disk HDF5 across worker configs (fewer batches since random HDF5 is slow)
    h5_batches = min(args.n_batches, 6)
    configs_h5 = [
        ("hdf5_w0", 0, False, None),
        ("hdf5_w2_pTrue_pf2 (current)", 2, True, 2),
        ("hdf5_w2_pFalse_pf2", 2, False, 2),
        ("hdf5_w2_pTrue_pf4", 2, True, 4),
        ("hdf5_w4_pTrue_pf2", 4, True, 2),
    ]
    results: List[Dict[str, Any]] = []
    for lbl, nw, pw_flag, pf in configs_h5:
        res = benchmark_dataloader_config(
            dataset=ds_h5,
            model=model,
            criterion=criterion,
            device=device,
            batch_size=batch_size,
            num_workers=nw,
            persistent_workers=pw_flag,
            prefetch_factor=pf,
            use_amp=use_amp,
            n_batches=h5_batches,
            seed=seed,
            label=lbl,
        )
        results.append(res)
        print(
            f"  {lbl:28s} | wait={res['steady_wait_ms']:7.1f}ms ({res['wait_share_pct']:5.1f}%) | "
            f"comp={res['steady_compute_ms']:6.1f}ms | est_epoch={res['est_epoch_sec']:6.1f}s | "
            f"gpu_util={res['gpu_monitor']['gpu_util_mean_pct']}%"
        )
    ds_h5.close()

    ds_ram = InMemoryWaveformDataset(data_dir=data_dir, split="train", normalize=normalize)
    configs_ram = [
        ("ram_w0", 0, False, None),
        ("ram_w2_pTrue_pf2", 2, True, 2),
        ("ram_w2_pTrue_pf4", 2, True, 4),
        ("ram_w4_pTrue_pf2", 4, True, 2),
    ]
    for lbl, nw, pw_flag, pf in configs_ram:
        res = benchmark_dataloader_config(
            dataset=ds_ram,
            model=model,
            criterion=criterion,
            device=device,
            batch_size=batch_size,
            num_workers=nw,
            persistent_workers=pw_flag,
            prefetch_factor=pf,
            use_amp=use_amp,
            n_batches=args.n_batches,
            seed=seed,
            label=lbl,
        )
        results.append(res)
        print(
            f"  {lbl:28s} | wait={res['steady_wait_ms']:7.1f}ms ({res['wait_share_pct']:5.1f}%) | "
            f"comp={res['steady_compute_ms']:6.1f}ms | est_epoch={res['est_epoch_sec']:6.1f}s | "
            f"gpu_util={res['gpu_monitor']['gpu_util_mean_pct']}%"
        )

    full_report = {
        "device": str(device),
        "use_amp": use_amp,
        "batch_size": batch_size,
        "hdf5_storage": hdf5_report,
        "equivalence_check": equiv_report,
        "dataloader_benchmarks": results,
    }
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)
        print(f"\n[4/4] Saved profiling report to {args.out_json}")
    else:
        print("\n[4/4] Profiling completed.")


if __name__ == "__main__":
    main()
