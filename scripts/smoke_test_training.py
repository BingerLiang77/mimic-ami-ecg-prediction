#!/usr/bin/env python3
"""
Pre-training smoke test for `waveform_preprocessed_v1` + 1D ResNet-18 baseline.

Verifies without modifying any frozen dataset or starting full training:
  1. Bit-for-bit equivalence of `waveform`, `label`, and `study_id` between
     RAM-preloaded (`in_memory=True`) and lazy HDF5 (`in_memory=False`) datasets.
  2. Train and Validation DataLoaders (`build_dev_dataloaders`) with configured workers/prefetch.
  3. Both `pos_weight_mode` settings (`"none"` -> 1.0, `"balanced"` -> n_neg / n_pos).
  4. One real-batch forward, loss, backward, and optimizer step on GPU (or CPU),
     checking finite loss, finite non-zero gradients, parameter update, and CUDA memory.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from typing import Any, Dict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import torch
import torch.nn as nn
import yaml

from src.data import AMIWaveformDataset, build_dev_dataloaders, build_train_transform
from src.models import build_model
from src.training import select_torch_device


def resolve_pos_weight(pos_weight_mode: Any, n_pos: int, n_neg: int) -> float:
    if pos_weight_mode == "balanced":
        return float(n_neg / max(n_pos, 1))
    if pos_weight_mode in ("none", None):
        return 1.0
    return float(pos_weight_mode)


def check_ram_vs_hdf5_equivalence(data_dir: str, normalize: str = "none", n_samples: int = 64, seed: int = 42) -> None:
    rng = np.random.default_rng(seed)
    for split in ("train", "validation"):
        ds_h5 = AMIWaveformDataset(data_dir=data_dir, split=split, normalize=normalize, in_memory=False)
        ds_ram = AMIWaveformDataset(data_dir=data_dir, split=split, normalize=normalize, in_memory=True)
        try:
            assert len(ds_h5) == len(ds_ram), f"{split} length mismatch: {len(ds_h5)} vs {len(ds_ram)}"
            assert np.array_equal(ds_h5.study_ids, ds_ram.study_ids), f"{split} study_ids mismatch!"
            assert np.array_equal(ds_h5.labels, ds_ram.labels), f"{split} labels mismatch!"

            idxs = rng.choice(len(ds_h5), size=min(n_samples, len(ds_h5)), replace=False)
            for idx in idxs:
                a = ds_h5[int(idx)]
                b = ds_ram[int(idx)]
                assert a["study_id"] == b["study_id"], f"{split}[{idx}] study_id mismatch"
                assert torch.equal(a["label"], b["label"]), f"{split}[{idx}] label mismatch"
                assert torch.equal(a["waveform"], b["waveform"]), f"{split}[{idx}] waveform mismatch"
        finally:
            ds_h5.close()
            ds_ram.close()
        print(f"  [OK] {split:10s}: RAM vs HDF5 bit-exact match (all metadata + {min(n_samples, len(ds_ram))} random samples)")


def run_smoke_test(config_path: str, data_dir: str | None = None) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    resolved_data_dir = os.path.abspath(
        data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["data_dir"]
    )
    dl_cfg = cfg["dataloader"]
    t_cfg = cfg["training"]
    normalize = str(cfg["data"].get("normalize", "none"))
    seed = int(cfg["experiment"].get("seed", 42))
    device = select_torch_device()
    use_amp = bool(t_cfg.get("use_amp", True)) and (device.type == "cuda")

    print(f"=== Training Smoke Test (device={device}, amp={use_amp}, config={os.path.basename(config_path)}) ===")

    # 1. RAM vs HDF5 equivalence
    print("\n[1/4] Verifying RAM vs HDF5 waveform, label, and study_id equivalence ...")
    check_ram_vs_hdf5_equivalence(resolved_data_dir, normalize=normalize, n_samples=64, seed=seed)

    # 2. Train & Validation DataLoaders
    print("\n[2/4] Verifying Train & Validation DataLoaders ...")
    train_transform = build_train_transform(
        cfg.get("augmentation"),
        seed=seed,
        fs_hz=float(cfg["data"].get("fs_hz", 500)),
    )
    t0 = time.perf_counter()
    train_loader, val_loader = build_dev_dataloaders(
        data_dir=resolved_data_dir,
        batch_size=int(dl_cfg.get("batch_size", 64)),
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=int(dl_cfg.get("num_workers", 2)),
        pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
        normalize=normalize,
        seed=seed,
        in_memory=bool(dl_cfg.get("in_memory", True)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
        train_transform=train_transform,
    )
    assert val_loader.dataset.transform is None, "Validation dataset must NOT have augmentation!"
    train_batch = next(iter(train_loader))
    val_batch = next(iter(val_loader))
    dl_sec = time.perf_counter() - t0
    assert train_batch["waveform"].ndim == 3 and train_batch["waveform"].shape[1:] == (12, 5000)
    assert val_batch["waveform"].ndim == 3 and val_batch["waveform"].shape[1:] == (12, 5000)
    assert torch.isfinite(train_batch["waveform"]).all() and torch.isfinite(val_batch["waveform"]).all()
    print(
        f"  [OK] DataLoaders ready in {dl_sec:.2f}s (in_memory={dl_cfg.get('in_memory')}, "
        f"num_workers={train_loader.num_workers}, train_aug={train_transform is not None}, val_aug=False): "
        f"train_batch={tuple(train_batch['waveform'].shape)}, val_batch={tuple(val_batch['waveform'].shape)}"
    )

    # 3. Verify both pos_weight_mode values
    print("\n[3/4] Verifying pos_weight_mode resolution ('none' and 'balanced') ...")
    n_pos = train_loader.dataset.positive_count
    n_neg = train_loader.dataset.negative_count
    pw_none = resolve_pos_weight("none", n_pos, n_neg)
    pw_bal = resolve_pos_weight("balanced", n_pos, n_neg)
    assert pw_none == 1.0, f"Expected 1.0 for 'none', got {pw_none}"
    assert abs(pw_bal - (n_neg / n_pos)) < 1e-9, f"Expected {n_neg / n_pos} for 'balanced', got {pw_bal}"
    active_mode = t_cfg.get("pos_weight_mode", "none")
    active_pw = resolve_pos_weight(active_mode, n_pos, n_neg)
    print(
        f"  [OK] pos_weight('none')={pw_none:.4f}, pos_weight('balanced')={pw_bal:.4f} "
        f"| active config mode='{active_mode}' -> {active_pw:.4f}"
    )

    # 4. One-batch GPU/CPU forward, loss, backward, optimizer step
    print("\n[4/4] Running one real-batch forward, loss, backward, and optimizer step ...")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    model = build_model(cfg["model"]).to(device)
    model.train()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(active_pw, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    init_params = {k: p.detach().float().clone() for k, p in model.named_parameters() if p.requires_grad}

    x = train_batch["waveform"].to(device, non_blocking=True)
    y = train_batch["label"].to(device, non_blocking=True)
    bs = int(x.shape[0])

    max_grad_norm = float(t_cfg.get("max_grad_norm", 1.0))
    max_retries = 8 if use_amp else 1
    amp_backoffs = 0
    step_ok = False
    grad_l2_norm = 0.0
    nonzero_grads = 0

    for attempt in range(1, max_retries + 1):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type="cuda", enabled=use_amp):
            logits = model(x)
            loss = criterion(logits, y)

        assert tuple(logits.shape) == (bs,), f"Unexpected logits shape: {tuple(logits.shape)}"
        assert torch.isfinite(logits).all(), "Non-finite logits!"
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)

        nonfinite = [
            name for name, p in model.named_parameters()
            if p.requires_grad and (p.grad is None or not torch.isfinite(p.grad).all())
        ]
        if nonfinite:
            if use_amp and attempt < max_retries:
                amp_backoffs += 1
                scaler.step(optimizer)
                scaler.update()
                continue
            raise AssertionError(f"Non-finite gradients remained: {nonfinite[:5]}")

        grad_sq = 0.0
        nonzero_grads = 0
        for _, p in model.named_parameters():
            if p.requires_grad:
                gn = float(p.grad.detach().float().norm().item())
                if gn > 0.0:
                    nonzero_grads += 1
                grad_sq += gn ** 2
        grad_l2_norm = grad_sq ** 0.5
        assert nonzero_grads > 0 and grad_l2_norm > 0.0, "All gradients are zero!"

        if max_grad_norm > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
        scaler.step(optimizer)
        scaler.update()
        step_ok = True
        break

    assert step_ok, "One-batch optimizer step failed!"
    max_delta = max(
        float((p.detach().float() - init_params[k]).abs().max().item())
        for k, p in model.named_parameters()
        if p.requires_grad
    )
    assert max_delta > 0.0, "Parameters did not update after optimizer.step()!"

    peak_mem_mb = None
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        peak_mem_mb = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)

    print(
        f"  [OK] One-batch step PASSED on {device} (amp={use_amp}, backoffs={amp_backoffs}): "
        f"loss={loss.item():.6f}, grad_l2={grad_l2_norm:.4f}, nonzero_grads={nonzero_grads}/{len(init_params)}, "
        f"max_param_delta={max_delta:.6e}"
        + (f", peak_cuda_mib={peak_mem_mb}" if peak_mem_mb is not None else "")
    )

    del model, optimizer, scaler, criterion, init_params, train_batch, val_batch, x, y, logits, loss
    if device.type == "cuda":
        torch.cuda.empty_cache()

    print("\n=== ALL SMOKE TESTS PASSED ===")
    return {
        "device": str(device),
        "active_pos_weight_mode": active_mode,
        "active_pos_weight": active_pw,
        "amp_backoffs": amp_backoffs,
        "peak_cuda_mib": peak_mem_mb,
        "status": "PASSED",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run pre-training smoke test on waveform_preprocessed_v1.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/baseline_resnet18.yaml"))
    parser.add_argument("--data-dir", default=None, help="Path to waveform_preprocessed_v1 directory.")
    args = parser.parse_args()
    run_smoke_test(config_path=args.config, data_dir=args.data_dir)


if __name__ == "__main__":
    main()
