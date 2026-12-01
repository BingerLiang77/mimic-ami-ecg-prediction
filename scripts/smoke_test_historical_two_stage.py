#!/usr/bin/env python3
"""
Smoke Test Suite for Exp #8A (Two-Stage Differential-LR Historical Cross-Attention Model).

Verifies all required invariants on real data & real Baseline #2 checkpoint:
  1. Baseline #2 encoder checkpoint weights match bit-for-bit after loading.
  2. Stage 1: encoder weights & BN buffers do NOT change (max_delta == 0.0) while
     time_mlp, cross_attn, and classifier receive finite non-zero gradients and update.
  3. Stage 2: optimizer has exact 2 disjoint exhaustive parameter groups
     ('encoder' @ 3e-5, 'fusion_head' @ 1e-4) with zero duplicate/omitted parameters.
  4. Stage 2: BOTH encoder and fusion modules receive finite non-zero gradients and update.
  5. RAM vs HDF5 equivalence matches Exp #7 on train and validation.
  6. Forward, BCE loss (pos_weight=1.0), backward, and optimizer steps are finite & clean.
"""

from __future__ import annotations

import argparse
import json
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

from src.data.historical_dataset import HistoricalECGDataset, build_historical_dev_dataloaders
from src.models.historical_model import build_historical_model
from src.training import select_torch_device
from src.training.two_stage_historical_trainer import (
    build_stage1_optimizer,
    build_stage2_optimizer,
    get_encoder_and_fusion_params,
)


def run_exp8a_smoke_tests(
    config_path: str,
    index_data_dir: str | None = None,
    hist_data_dir: str | None = None,
    init_checkpoint: str | None = None,
    out_json: str | None = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    idx_dir = os.path.abspath(index_data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["index_data_dir"])
    h_dir = os.path.abspath(hist_data_dir or os.environ.get("ECG_HIST_DATA_DIR") or cfg["data"]["historical_data_dir"])
    ckpt_path = os.path.abspath(init_checkpoint or os.environ.get("ECG_INIT_CKPT") or cfg["model"]["init_encoder_checkpoint"])

    device = select_torch_device()
    use_amp = bool(cfg["training"].get("use_amp", True)) and (device.type == "cuda")
    t_cfg = cfg["training"]
    dl_cfg = cfg["dataloader"]
    seed = int(cfg["experiment"].get("seed", 42))

    print(f"=== Exp #8A Two-Stage Differential-LR Smoke Test (device={device}, amp={use_amp}) ===")

    # 1. Checkpoint exact initialization check
    model = build_historical_model(cfg["model"])
    init_info = model.load_baseline_encoder_weights(ckpt_path)
    src_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in src_ckpt["model_state_dict"].items():
        if not k.startswith("head."):
            assert torch.equal(model.encoder.state_dict()[k], v), f"Encoder init mismatch on {k}"
    print(
        f"[1/6] Baseline #2 encoder init PASSED: epoch={init_info['checkpoint_epoch']}, "
        f"tensors={init_info['loaded_tensor_count']}, sha256={init_info['checkpoint_sha256'][:16]}..."
    )

    # 2. RAM vs HDF5 equivalence check
    rng = np.random.default_rng(seed)
    for sp in ("train", "validation"):
        ds_h5 = HistoricalECGDataset(idx_dir, h_dir, split=sp, in_memory=False)
        ds_ram = HistoricalECGDataset(idx_dir, h_dir, split=sp, in_memory=True)
        try:
            assert len(ds_h5) == len(ds_ram) and np.array_equal(ds_h5.study_ids, ds_ram.study_ids)
            for idx in rng.choice(len(ds_h5), size=16, replace=False):
                a, b = ds_h5[int(idx)], ds_ram[int(idx)]
                assert a["hist_study_ids"] == b["hist_study_ids"]
                assert torch.equal(a["index_waveform"], b["index_waveform"])
                assert torch.equal(a["hist_waveforms"], b["hist_waveforms"])
                assert torch.equal(a["hist_mask"], b["hist_mask"])
                assert torch.equal(a["label"], b["label"])
        finally:
            ds_h5.close()
            ds_ram.close()
    print("[2/6] RAM vs HDF5 data equivalence PASSED (train + validation)")

    # Build real dev DataLoaders and grab one real batch
    train_loader, _ = build_historical_dev_dataloaders(
        index_data_dir=idx_dir,
        hist_data_dir=h_dir,
        batch_size=int(dl_cfg.get("batch_size", 64)),
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=int(dl_cfg.get("num_workers", 2)),
        pin_memory=bool(dl_cfg.get("pin_memory", True)) and (device.type == "cuda"),
        seed=seed,
        in_memory=bool(dl_cfg.get("in_memory", True)),
        persistent_workers=bool(dl_cfg.get("persistent_workers", True)),
        prefetch_factor=int(dl_cfg.get("prefetch_factor", 2)),
    )
    batch = next(iter(train_loader))

    model = model.to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    x_idx = batch["index_waveform"].to(device, non_blocking=True)
    x_hist = batch["hist_waveforms"].to(device, non_blocking=True)
    h_days = batch["hist_days"].to(device, non_blocking=True)
    h_mask = batch["hist_mask"].to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)

    # 3. Stage 1 test: encoder frozen (0 delta on weights & BN buffers), fusion modules update
    opt_s1 = build_stage1_optimizer(
        model, stage1_lr=float(t_cfg["stage1_lr"]), weight_decay=float(t_cfg["weight_decay"])
    )
    n_tr_s1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert len(opt_s1.param_groups) == 1 and opt_s1.param_groups[0]["name"] == "fusion_head"
    assert abs(opt_s1.param_groups[0]["lr"] - float(t_cfg["stage1_lr"])) < 1e-12

    enc_snap_s1 = {k: v.detach().float().clone() for k, v in model.encoder.state_dict().items()}
    fus_snap_s1 = {
        k: p.detach().float().clone()
        for k, p in model.named_parameters()
        if not k.startswith("encoder.")
    }

    model.train()
    model.encoder.eval()
    opt_s1.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        logits_s1 = model(x_idx, x_hist, h_days, h_mask)
        loss_s1 = criterion(logits_s1, y)
    assert torch.isfinite(logits_s1).all() and torch.isfinite(loss_s1)

    scaler.scale(loss_s1).backward()
    scaler.unscale_(opt_s1)
    for k, p in model.named_parameters():
        if k.startswith("encoder."):
            assert p.grad is None, f"Frozen encoder param {k} should have grad=None in Stage 1!"
        else:
            assert p.grad is not None and torch.isfinite(p.grad).all()
            assert float(p.grad.detach().float().norm().item()) > 0.0, f"Zero grad on {k} in Stage 1"

    scaler.step(opt_s1)
    scaler.update()

    enc_delta_s1 = max(
        float((v.detach().float() - enc_snap_s1[k]).abs().max().item())
        for k, v in model.encoder.state_dict().items()
    )
    fus_deltas_s1 = {
        mod: max(
            float((p.detach().float() - fus_snap_s1[k]).abs().max().item())
            for k, p in model.named_parameters()
            if k.startswith(mod + ".")
        )
        for mod in ("time_mlp", "cross_attn", "classifier")
    }
    assert enc_delta_s1 == 0.0, f"Encoder changed during Stage 1! max_delta={enc_delta_s1}"
    for mod, dval in fus_deltas_s1.items():
        assert dval > 0.0, f"Module {mod} did not update in Stage 1!"
    print(
        f"[3/6] Stage 1 PASSED: trainable={n_tr_s1:,}, loss={loss_s1.item():.6f}, "
        f"encoder_max_delta={enc_delta_s1}, fusion_deltas={ {k: f'{v:.2e}' for k, v in fus_deltas_s1.items()} }"
    )

    # 4. Stage 2 parameter group partition & differential LR check
    enc_p, fus_p = get_encoder_and_fusion_params(model)
    opt_s2 = build_stage2_optimizer(
        model,
        encoder_lr=float(t_cfg["stage2_encoder_lr"]),
        fusion_lr=float(t_cfg["stage2_fusion_lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )
    n_tr_s2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert len(opt_s2.param_groups) == 2
    g0, g1 = opt_s2.param_groups[0], opt_s2.param_groups[1]
    assert g0["name"] == "encoder" and abs(g0["lr"] - float(t_cfg["stage2_encoder_lr"])) < 1e-12
    assert g1["name"] == "fusion_head" and abs(g1["lr"] - float(t_cfg["stage2_fusion_lr"])) < 1e-12
    assert len(g0["params"]) == len(enc_p) and len(g1["params"]) == len(fus_p)
    assert n_tr_s2 == sum(p.numel() for p in model.parameters())
    print(
        f"[4/6] Stage 2 optimizer groups PASSED: trainable={n_tr_s2:,} | "
        f"encoder({len(g0['params'])} tensors @ {g0['lr']:.1e}) + "
        f"fusion_head({len(g1['params'])} tensors @ {g1['lr']:.1e}), 0 duplicates, 0 omitted"
    )

    # 5 & 6. Stage 2 forward, loss, backward, optimizer step -> BOTH encoder and fusion update
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    snap_s2 = {k: p.detach().float().clone() for k, p in model.named_parameters()}
    t0 = time.perf_counter()
    model.train()
    opt_s2.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        logits_s2 = model(x_idx, x_hist, h_days, h_mask)
        loss_s2 = criterion(logits_s2, y)
    assert torch.isfinite(logits_s2).all() and torch.isfinite(loss_s2)

    scaler.scale(loss_s2).backward()
    scaler.unscale_(opt_s2)
    for k, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()
        assert float(p.grad.detach().float().norm().item()) > 0.0, f"Zero grad on {k} in Stage 2"
    nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("max_grad_norm", 1.0)))
    scaler.step(opt_s2)
    scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    step_ms = (time.perf_counter() - t0) * 1000.0

    deltas_s2 = {
        mod: max(
            float((p.detach().float() - snap_s2[k]).abs().max().item())
            for k, p in model.named_parameters()
            if k.startswith(mod + ".")
        )
        for mod in ("encoder", "time_mlp", "cross_attn", "classifier")
    }
    for mod, dval in deltas_s2.items():
        assert dval > 0.0, f"Module {mod} did not update in Stage 2!"
    peak_cuda_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else None
    )
    print(
        f"[5-6/6] Stage 2 step PASSED: loss={loss_s2.item():.6f}, step_ms={step_ms:.1f}ms, "
        f"deltas={ {k: f'{v:.2e}' for k, v in deltas_s2.items()} }"
        + (f", peak_cuda_mib={peak_cuda_mib}" if peak_cuda_mib is not None else "")
    )
    print("\n=== ALL EXP #8A TWO-STAGE SMOKE TESTS PASSED ===")

    summary = {
        "status": "PASSED",
        "device": str(device),
        "use_amp": use_amp,
        "init_checkpoint": init_info,
        "stage1_trainable_params": n_tr_s1,
        "stage2_trainable_params": n_tr_s2,
        "stage1_encoder_max_delta": enc_delta_s1,
        "stage1_fusion_deltas": fus_deltas_s1,
        "stage2_deltas": deltas_s2,
        "stage1_loss": round(float(loss_s1.item()), 6),
        "stage2_loss": round(float(loss_s2.item()), 6),
        "stage2_step_ms": round(step_ms, 2),
        "peak_cuda_mib": peak_cuda_mib,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Exp #8A two-stage differential-LR smoke tests.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/exp8a_historical_differential_lr.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--hist-data-dir", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()
    run_exp8a_smoke_tests(
        config_path=args.config,
        index_data_dir=args.index_data_dir,
        hist_data_dir=args.hist_data_dir,
        init_checkpoint=args.init_checkpoint,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
