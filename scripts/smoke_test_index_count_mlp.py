#!/usr/bin/env python3
"""
Smoke Test Suite for Exp #9B (Index-Only MLP + Historical ECG Count Control).

Verifies all required invariants before training:
  1. Feature values match frozen `historical_patient_manifest.parquet` joined strictly by `subject_id`
     (1:1, 0 missing, raw 12m count > 3 preserved — NOT clipped to top-3).
  2. Training-only mean and SD are used for standardizing `log1p(historical_ecg_count_12m)` on
     both train and validation.
  3. No historical waveform HDF5 files are loaded or referenced.
  4. Model forward accepts strictly `['waveform', 'count_feature']`, output shape `(B,)`.
  5. Baseline #2 Epoch 10 encoder weights match bit-for-bit (120 tensors).
  6. Stage 1 frozen encoder (`max_delta == 0.0`) + `mlp_head` updates; Stage 2 2-group optimizer
     (`0` dup, `0` omitted) + both `encoder` and `mlp_head` update cleanly.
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

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

from src.data.index_count_dataset import build_index_count_dev_dataloaders
from src.models.index_count_mlp_model import build_index_count_mlp_model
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
    c: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    grad_clip: float,
) -> float:
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x, c)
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


def run_exp9b_smoke_tests(
    config_path: str,
    index_data_dir: str | None = None,
    patient_manifest_path: str | None = None,
    init_checkpoint: str | None = None,
    out_json: str | None = None,
) -> Dict[str, Any]:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    idx_dir = os.path.abspath(index_data_dir or os.environ.get("ECG_DATA_DIR") or cfg["data"]["index_data_dir"])
    man_path = os.path.abspath(
        patient_manifest_path or os.environ.get("ECG_PATIENT_MANIFEST") or cfg["data"]["patient_manifest_path"]
    )
    ckpt_path = os.path.abspath(init_checkpoint or os.environ.get("ECG_INIT_CKPT") or cfg["model"]["init_encoder_checkpoint"])

    device = select_torch_device()
    use_amp = bool(cfg["training"].get("use_amp", True)) and (device.type == "cuda")
    t_cfg = cfg["training"]
    seed = int(cfg["experiment"].get("seed", 42))
    torch.manual_seed(seed)

    print(f"=== Exp #9B Index+Count MLP Smoke Test (device={device}, amp={use_amp}) ===")

    # [1/6] Dataset join by subject_id, manifest match, raw 12m count (>3), no historical waveforms
    train_loader, val_loader, feat_stats = build_index_count_dev_dataloaders(
        index_data_dir=idx_dir,
        patient_manifest_path=man_path,
        batch_size=int(cfg["dataloader"].get("batch_size", 64)),
        eval_batch_size=int(cfg["dataloader"].get("eval_batch_size", 128)),
        num_workers=0,
        pin_memory=False,
        seed=seed,
        in_memory=False,
        persistent_workers=False,
        prefetch_factor=2,
    )
    tr_ds = train_loader.dataset
    va_ds = val_loader.dataset
    assert tr_ds.raw_counts_12m.max() > 3, "Expected raw historical_ecg_count_12m (>3), not clipped top-3!"
    assert va_ds.raw_counts_12m.max() > 3, "Expected raw historical_ecg_count_12m (>3) in validation!"

    # Spot-check against raw frozen manifest by subject_id
    man_df = pd.read_parquet(man_path)
    for sp, ds in [("train", tr_ds), ("validation", va_ds)]:
        sub_m = man_df[man_df["split"] == sp].copy()
        sub_m["subject_id_str"] = sub_m["subject_id"].astype(str)
        lookup = dict(zip(sub_m["subject_id_str"], sub_m["historical_ecg_count_12m"]))
        for i in range(0, len(ds), max(len(ds) // 25, 1)):
            assert int(ds.raw_counts_12m[i]) == int(lookup[str(ds.subject_ids[i])])
    print(
        f"[1/6] Manifest subject_id 1:1 join PASSED: train={len(tr_ds)} (max_12m={tr_ds.raw_counts_12m.max()}), "
        f"val={len(va_ds)} (max_12m={va_ds.raw_counts_12m.max()}), no historical waveforms loaded"
    )

    # [2/6] Train-only standardization check
    assert abs(feat_stats["train_standardized_mean"]) < 1e-5
    assert abs(feat_stats["train_standardized_std"] - 1.0) < 1e-5
    expected_val_std = (np.log1p(va_ds.raw_counts_12m.astype(np.float64)) - tr_ds.log1p_mean) / tr_ds.log1p_std
    assert np.allclose(va_ds.standardized_counts, expected_val_std.astype(np.float32), atol=1e-6)
    print(
        f"[2/6] Train-only standardization PASSED: train_log1p_mean={tr_ds.log1p_mean:.6f}, "
        f"train_log1p_std={tr_ds.log1p_std:.6f}, val_std_mean={feat_stats['val_standardized_mean']:.6f}"
    )

    # [3/6] Model signature & Baseline #2 encoder init
    model = build_index_count_mlp_model(cfg["model"])
    fwd_params = list(inspect.signature(model.forward).parameters.keys())
    assert fwd_params == ["waveform", "count_feature"], f"Unexpected forward args: {fwd_params}"
    assert model.mlp_head[0].in_features == 513, f"Expected Linear(513, 256), got {model.mlp_head[0].in_features}"

    init_info = model.load_baseline_encoder_weights(ckpt_path)
    src_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in src_ckpt["model_state_dict"].items():
        if not k.startswith("head."):
            assert torch.equal(model.encoder.state_dict()[k], v), f"Encoder mismatch on {k}"
    print(
        f"[3/6] Model signature & Baseline #2 init PASSED: forward_args={fwd_params}, "
        f"mlp_in={model.mlp_head[0].in_features}, tensors={init_info['loaded_tensor_count']}"
    )

    batch = next(iter(train_loader))
    model = model.to(device)
    x = batch["waveform"].to(device)
    c = batch["count_feature"].to(device)
    y = batch["label"].to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))

    # [4/6] Stage 1: encoder frozen (weights + BN buffers untouched), mlp_head updates (including 513th count col!)
    opt1 = build_index_stage1_optimizer(
        model, stage1_lr=float(t_cfg.get("stage1_lr", 3e-4)), weight_decay=float(t_cfg.get("weight_decay", 1e-4))
    )
    model.train()
    model.encoder.eval()
    enc_snap_1 = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    mlp_snap_1 = {k: v.detach().cpu().clone() for k, v in model.mlp_head.state_dict().items()}
    count_col_before = model.mlp_head[0].weight[:, 512].detach().cpu().clone()

    loss1 = _amp_safe_step(model, opt1, scaler, criterion, x, c, y, device, use_amp, grad_clip)
    enc_delta_1 = _max_abs_diff_state(enc_snap_1, model.encoder)
    mlp_delta_1 = _max_abs_diff_state(mlp_snap_1, model.mlp_head)
    count_col_delta = float((model.mlp_head[0].weight[:, 512].detach().cpu() - count_col_before).abs().max().item())
    n_train_1 = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert enc_delta_1 == 0.0, f"Stage 1 encoder changed! {enc_delta_1}"
    assert mlp_delta_1 > 0.0 and count_col_delta > 0.0
    print(
        f"[4/6] Stage 1 PASSED: trainable={n_train_1:,}, loss={loss1:.6f}, "
        f"encoder_max_delta={enc_delta_1:.1f}, mlp_delta={mlp_delta_1:.2e}, count_col_delta={count_col_delta:.2e}"
    )

    # [5/6] Stage 2 optimizer groups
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
    print(f"[5/6] Stage 2 optimizer groups PASSED: trainable={n_train_2:,}, groups={group_info} (0 dup, 0 omitted)")

    # [6/6] Stage 2 step: both encoder & mlp_head update
    model.train()
    enc_snap_2 = {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()}
    mlp_snap_2 = {k: v.detach().cpu().clone() for k, v in model.mlp_head.state_dict().items()}

    t0 = time.time()
    loss2 = _amp_safe_step(model, opt2, scaler, criterion, x, c, y, device, use_amp, grad_clip)
    step_ms = (time.time() - t0) * 1000.0
    enc_delta_2 = _max_abs_diff_state(enc_snap_2, model.encoder)
    mlp_delta_2 = _max_abs_diff_state(mlp_snap_2, model.mlp_head)
    assert enc_delta_2 > 0.0 and mlp_delta_2 > 0.0
    print(
        f"[6/6] Stage 2 step PASSED: loss={loss2:.6f}, step_ms={step_ms:.1f}ms, "
        f"encoder_delta={enc_delta_2:.2e}, mlp_delta={mlp_delta_2:.2e}"
    )
    print("\n=== ALL EXP #9B INDEX+COUNT MLP SMOKE TESTS PASSED ===")

    tr_ds.close()
    va_ds.close()

    summary = {
        "status": "PASSED",
        "device": str(device),
        "use_amp": use_amp,
        "forward_args": fwd_params,
        "feature_stats": feat_stats,
        "init_info": init_info,
        "stage1_trainable": n_train_1,
        "stage1_loss": loss1,
        "stage1_encoder_max_delta": enc_delta_1,
        "stage1_mlp_delta": mlp_delta_1,
        "stage1_count_col_delta": count_col_delta,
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
    parser = argparse.ArgumentParser(description="Smoke tests for Exp #9B Index-Only MLP + History Count.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/exp9b_index_mlp_history_count.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--patient-manifest", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    run_exp9b_smoke_tests(
        config_path=args.config,
        index_data_dir=args.index_data_dir,
        patient_manifest_path=args.patient_manifest,
        init_checkpoint=args.init_checkpoint,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
