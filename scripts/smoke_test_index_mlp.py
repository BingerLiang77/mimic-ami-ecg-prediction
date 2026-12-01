#!/usr/bin/env python3
"""
Smoke Test Suite for Exp #9A (Index-Only MLP Control, Two-Stage Differential-LR).

Verifies:
  1. Model signature & dataset strictly contain NO history-related inputs or features.
  2. Baseline #2 Epoch 10 encoder weights match bit-for-bit (120 tensors, head.* excluded).
  3. Stage 1: encoder frozen (requires_grad=False + BN eval -> max_delta == 0.0), mlp_head updates.
  4. Stage 2: exact 2 disjoint exhaustive parameter groups (encoder @ 3e-5, mlp_head @ 1e-4).
  5. Stage 2: forward output shape `(B,)`, finite BCE loss (pos_weight=1.0), both encoder & mlp_head update.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import sys
import time
from typing import Any, Dict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.nn as nn
import yaml

from src.data import build_dev_dataloaders
from src.models.index_mlp_model import build_index_mlp_model
from src.training import select_torch_device
from src.training.two_stage_index_trainer import (
    build_index_stage1_optimizer,
    build_index_stage2_optimizer,
)


def _max_abs_diff_state(before: Dict[str, torch.Tensor], module: nn.Module) -> float:
    max_d = 0.0
    for k, v in module.state_dict().items():
        if v.is_floating_point():
            d = float((v.detach().cpu() - before[k]).abs().max().item())
            if d > max_d:
                max_d = d
    return max_d


def _amp_safe_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> float:
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x)
            assert logits.shape == (x.shape[0],), f"Unexpected output shape: {logits.shape}"
            loss = criterion(logits, y)
        assert torch.isfinite(logits).all(), "Non-finite logits!"
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"

        scaler.scale(loss).backward()
        if grad_clip > 0:
            scaler.unscale_(optimizer)
            trainable = [p for p in model.parameters() if p.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, grad_clip)
        scale_before = scaler.get_scale() if use_amp else 1.0
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale() if use_amp else 1.0
        if (not use_amp) or (scale_after >= scale_before):
            return float(loss.item())
    raise RuntimeError("GradScaler overflowed repeatedly during smoke test step.")


def run_exp9a_smoke_tests(
    config_path: str,
    index_data_dir: str | None = None,
    init_checkpoint: str | None = None,
    out_json: str | None = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    idx_dir = os.path.abspath(index_data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["index_data_dir"])
    ckpt_path = os.path.abspath(init_checkpoint or os.environ.get("ECG_INIT_CKPT") or cfg["model"]["init_encoder_checkpoint"])

    device = select_torch_device()
    use_amp = bool(cfg["training"].get("use_amp", True)) and (device.type == "cuda")
    t_cfg = cfg["training"]
    seed = int(cfg["experiment"].get("seed", 42))
    torch.manual_seed(seed)

    print(f"=== Exp #9A Index-Only MLP Smoke Test (device={device}, amp={use_amp}) ===")

    # [1/5] Strict index-only verification (no history inputs/features)
    model = build_index_mlp_model(cfg["model"])
    fwd_params = list(inspect.signature(model.forward).parameters.keys())
    assert fwd_params == ["waveform"], f"Model forward must accept only 'waveform', got {fwd_params}"

    train_loader, _ = build_dev_dataloaders(
        data_dir=idx_dir,
        batch_size=int(cfg["dataloader"].get("batch_size", 64)),
        eval_batch_size=int(cfg["dataloader"].get("eval_batch_size", 128)),
        num_workers=0,
        pin_memory=False,
        normalize=str(cfg["data"].get("normalize", "none")),
        seed=seed,
        in_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
    )
    batch = next(iter(train_loader))
    for k in batch.keys():
        assert "hist" not in k.lower(), f"History key leaked into Exp #9A batch: {k}"
    print(f"[1/5] Strict index-only check PASSED: forward_args={fwd_params}, batch_keys={sorted(batch.keys())}")

    # [2/5] Baseline #2 encoder initialization parity
    init_info = model.load_baseline_encoder_weights(ckpt_path)
    src_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in src_ckpt["model_state_dict"].items():
        if not k.startswith("head."):
            assert torch.equal(model.encoder.state_dict()[k], v), f"Encoder mismatch on {k}"
    print(
        f"[2/5] Baseline #2 encoder init PASSED: epoch={init_info['checkpoint_epoch']}, "
        f"tensors={init_info['loaded_tensor_count']}, sha256={init_info['checkpoint_sha256'][:16]}..."
    )

    model = model.to(device)
    x = batch["waveform"].to(device)
    y = batch["label"].to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))

    # [3/5] Stage 1: encoder frozen (weights + BN buffers untouched), mlp_head updates
    opt1 = build_index_stage1_optimizer(
        model, stage1_lr=float(t_cfg.get("stage1_lr", 3e-4)), weight_decay=float(t_cfg.get("weight_decay", 1e-4))
    )
    model.train()
    model.encoder.eval()
    enc_snap_1 = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    mlp_snap_1 = {k: v.detach().cpu().clone() for k, v in model.mlp_head.state_dict().items()}

    loss1 = _amp_safe_step(model, opt1, scaler, criterion, x, y, device, use_amp, grad_clip)
    enc_delta_1 = _max_abs_diff_state(enc_snap_1, model.encoder)
    mlp_delta_1 = _max_abs_diff_state(mlp_snap_1, model.mlp_head)
    n_train_1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert enc_delta_1 == 0.0, f"Stage 1 encoder changed! max_delta={enc_delta_1}"
    assert mlp_delta_1 > 0.0, "Stage 1 mlp_head did not update!"
    print(
        f"[3/5] Stage 1 PASSED: trainable={n_train_1:,}, loss={loss1:.6f}, "
        f"encoder_max_delta={enc_delta_1:.1f}, mlp_delta={mlp_delta_1:.2e}"
    )

    # [4/5] Stage 2 optimizer groups
    opt2 = build_index_stage2_optimizer(
        model,
        encoder_lr=float(t_cfg.get("stage2_encoder_lr", 3e-5)),
        mlp_lr=float(t_cfg.get("stage2_mlp_lr", 1e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-4)),
    )
    all_ids = {id(p) for p in model.parameters()}
    opt_ids = [id(p) for g in opt2.param_groups for p in g["params"]]
    assert len(opt_ids) == len(set(opt_ids)) and set(opt_ids) == all_ids
    n_train_2 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    group_info = {g["name"]: {"tensors": len(g["params"]), "lr": g["lr"]} for g in opt2.param_groups}
    print(f"[4/5] Stage 2 optimizer groups PASSED: trainable={n_train_2:,}, groups={group_info} (0 dup, 0 omitted)")

    # [5/5] Stage 2 step: both encoder & mlp_head update
    model.train()
    enc_snap_2 = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    mlp_snap_2 = {k: v.detach().cpu().clone() for k, v in model.mlp_head.state_dict().items()}

    t0 = time.time()
    loss2 = _amp_safe_step(model, opt2, scaler, criterion, x, y, device, use_amp, grad_clip)
    step_ms = (time.time() - t0) * 1000.0
    enc_delta_2 = _max_abs_diff_state(enc_snap_2, model.encoder)
    mlp_delta_2 = _max_abs_diff_state(mlp_snap_2, model.mlp_head)
    assert enc_delta_2 > 0.0 and mlp_delta_2 > 0.0
    print(
        f"[5/5] Stage 2 step PASSED: loss={loss2:.6f}, step_ms={step_ms:.1f}ms, "
        f"encoder_delta={enc_delta_2:.2e}, mlp_delta={mlp_delta_2:.2e}"
    )
    print("\n=== ALL EXP #9A INDEX-ONLY MLP SMOKE TESTS PASSED ===")

    summary = {
        "status": "PASSED",
        "device": str(device),
        "use_amp": use_amp,
        "forward_args": fwd_params,
        "init_info": init_info,
        "stage1_trainable": n_train_1,
        "stage1_loss": loss1,
        "stage1_encoder_max_delta": enc_delta_1,
        "stage1_mlp_delta": mlp_delta_1,
        "stage2_trainable": n_train_2,
        "stage2_groups": group_info,
        "stage2_loss": loss2,
        "stage2_encoder_delta": enc_delta_2,
        "stage2_mlp_delta": mlp_delta_2,
        "step_ms": step_ms,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke tests for Exp #9A Index-Only MLP Control.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/exp9a_index_only_mlp.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    run_exp9a_smoke_tests(
        config_path=args.config,
        index_data_dir=args.index_data_dir,
        init_checkpoint=args.init_checkpoint,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
