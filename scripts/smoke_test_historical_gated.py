#!/usr/bin/env python3
"""
Smoke Test Suite for Exp #8C (Gated Residual Cross-Attention Historical ECG Model).

Verifies all required invariants on real data & real Baseline #2 checkpoint:
  1. Encoder AND original classifier (`head.*`) weights match Baseline #2 bit-for-bit.
  2. When `alpha == 0.0`, model output matches standalone Baseline #2 (`resnet18_1d`) logits
     numerically on a real batch spanning 0-, 1-, 2-, and 3-history patients.
  3. 0-, 1-, 2-, and 3-history patients all forward cleanly; for 0-history patients,
     `hist_context == 0.0` and `delta_logit_history == 0.0` (so `final_logit == index_logit`
     identically even when `alpha != 0`).
  4. RAM vs HDF5 data equivalence on train and validation.
  5. Optimizer parameter groups (`pretrained_base` @ 3e-5, `history_branch` @ 1e-4,
     `gate_alpha` @ 1e-4 wd=0.0) have 0 duplicates and 0 omitted parameters.
  6. Step 1 (from `alpha = 0.0`): `alpha` gets finite non-zero gradient and updates away from 0.0.
  7. Step 2 (with updated non-zero `alpha`): `time_mlp`, `cross_attn`, `history_head`, `alpha`,
     and `encoder` ALL receive finite non-zero gradients and update cleanly.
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
from src.models.gated_historical_model import build_gated_historical_model
from src.models.resnet1d import resnet18_1d
from src.training import select_torch_device
from src.training.gated_historical_trainer import build_gated_optimizer


def _max_abs_diff_state(before: Dict[str, torch.Tensor], module: nn.Module) -> float:
    max_d = 0.0
    for k, v in module.state_dict().items():
        if v.is_floating_point():
            d = float((v.detach().cpu() - before[k]).abs().max().item())
            if d > max_d:
                max_d = d
    return max_d


def _run_amp_safe_step(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    criterion: nn.Module,
    x_idx: torch.Tensor,
    x_hist: torch.Tensor,
    h_days: torch.Tensor,
    h_mask: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> tuple[float, float]:
    """Execute one optimizer step, backing off GradScaler if FP16 initial scale overflows."""
    for _ in range(10):
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(x_idx, x_hist, h_days, h_mask)
            loss = criterion(logits, y)
        assert torch.isfinite(logits).all(), "Non-finite logits!"
        assert torch.isfinite(loss), f"Non-finite loss: {loss.item()}"

        scaler.scale(loss).backward()
        if grad_clip_norm > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

        alpha_grad = float(model.alpha.grad.detach().cpu().item()) if model.alpha.grad is not None else 0.0
        scale_before = scaler.get_scale() if use_amp else 1.0
        scaler.step(optimizer)
        scaler.update()
        scale_after = scaler.get_scale() if use_amp else 1.0

        if (not use_amp) or (scale_after >= scale_before):
            return float(loss.item()), alpha_grad
    raise RuntimeError("GradScaler overflowed repeatedly during smoke test step.")


def run_exp8c_smoke_tests(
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

    torch.manual_seed(seed)
    np.random.seed(seed)

    print(f"=== Exp #8C Gated Residual Cross-Attention Smoke Test (device={device}, amp={use_amp}) ===")

    # [1/7] Baseline #2 full weight init (encoder + original head)
    model = build_gated_historical_model(cfg["model"])
    init_info = model.load_baseline_full_weights(ckpt_path)
    src_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in src_ckpt["model_state_dict"].items():
        assert torch.equal(model.encoder.state_dict()[k], v), f"Mismatch on {k}"
    assert float(model.alpha.item()) == 0.0, f"Expected alpha=0.0, got {model.alpha.item()}"
    assert len(init_info["loaded_head_keys"]) == 2, f"Expected 2 head keys, got {init_info['loaded_head_keys']}"
    print(
        f"[1/7] Baseline #2 full init PASSED: epoch={init_info['checkpoint_epoch']}, "
        f"tensors={init_info['loaded_tensor_count']}, head_keys={init_info['loaded_head_keys']}, "
        f"alpha_init={float(model.alpha.item()):.4f}"
    )

    # [2/7] RAM vs HDF5 data equivalence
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
    print("[2/7] RAM vs HDF5 data equivalence PASSED (train + validation)")

    # Build a real batch guaranteed to contain 0-, 1-, 2-, and 3-history patients
    train_loader, val_loader = build_historical_dev_dataloaders(
        index_data_dir=idx_dir,
        hist_data_dir=h_dir,
        batch_size=int(dl_cfg.get("batch_size", 64)),
        eval_batch_size=int(dl_cfg.get("eval_batch_size", 128)),
        num_workers=0,
        pin_memory=False,
        seed=seed,
        in_memory=True,
        persistent_workers=False,
        prefetch_factor=2,
    )
    batch = next(iter(train_loader))
    h_counts = batch["hist_mask"].sum(dim=1).numpy()
    count_dist = {int(c): int((h_counts == c).sum()) for c in (0, 1, 2, 3)}
    assert all(count_dist[c] > 0 for c in (0, 1, 2, 3)), f"Batch missing history count bucket: {count_dist}"

    # [3/7] alpha == 0.0 matches standalone Baseline #2 logits numerically + 0-history invariance
    baseline = resnet18_1d(
        in_channels=int(cfg["model"].get("in_channels", 12)),
        base_filters=int(cfg["model"].get("base_filters", 64)),
        kernel_size=int(cfg["model"].get("kernel_size", 7)),
        dropout=float(cfg["model"].get("index_head_dropout", 0.2)),
        num_classes=1,
        pool_type="avg",
    )
    baseline.load_state_dict(src_ckpt["model_state_dict"], strict=True)

    model = model.to(device).eval()
    baseline = baseline.to(device).eval()

    x_idx = batch["index_waveform"].to(device)
    x_hist = batch["hist_waveforms"].to(device)
    h_days = batch["hist_days"].to(device)
    h_mask = batch["hist_mask"].to(device)
    y = batch["label"].to(device)

    with torch.no_grad():
        base_logits = baseline(x_idx)
        final_logit, index_logit, delta_hist, hist_ctx = model.forward_with_components(
            x_idx, x_hist, h_days, h_mask
        )

    diff_alpha0_vs_base = float((final_logit - base_logits).abs().max().item())
    diff_alpha0_vs_idx = float((final_logit - index_logit).abs().max().item())
    assert diff_alpha0_vs_base < 1e-4, f"alpha=0 output differs from Baseline #2: max_diff={diff_alpha0_vs_base}"
    assert diff_alpha0_vs_idx == 0.0, f"alpha=0 final_logit != index_logit: {diff_alpha0_vs_idx}"
    print(
        f"[3/7] alpha=0 Baseline #2 parity PASSED: max_abs_diff={diff_alpha0_vs_base:.2e}, "
        f"history_count_buckets={count_dist}"
    )

    # [4/7] 0-history strict zero-shift check even when alpha = 1.0
    zero_mask = ~h_mask.any(dim=1)
    assert int(zero_mask.sum().item()) > 0
    assert float(hist_ctx[zero_mask].abs().max().item()) == 0.0, "0-history hist_context must be exact 0.0"
    assert float(delta_hist[zero_mask].abs().max().item()) == 0.0, "0-history delta_logit_history must be exact 0.0"
    with torch.no_grad():
        model.alpha.fill_(1.0)
        final_a1, idx_a1, delta_a1, _ = model.forward_with_components(x_idx, x_hist, h_days, h_mask)
        zero_shift_a1 = float((final_a1[zero_mask] - idx_a1[zero_mask]).abs().max().item())
        has_hist_delta_max = float(delta_a1[~zero_mask].abs().max().item())
        model.alpha.fill_(0.0)
    assert zero_shift_a1 == 0.0, f"0-history prediction shifted when alpha=1.0: {zero_shift_a1}"
    assert has_hist_delta_max > 0.0, "Patients with history produced all-zero delta_logit_history!"
    print(
        f"[4/7] 0-history & 1/2/3-history forward PASSED: "
        f"0-hist_shift_at_alpha1={zero_shift_a1:.1f}, has_hist_delta_max={has_hist_delta_max:.4f}"
    )

    # [5/7] Optimizer parameter groups verification
    opt = build_gated_optimizer(
        model,
        encoder_lr=float(t_cfg.get("encoder_lr", 3e-5)),
        history_lr=float(t_cfg.get("history_lr", 1e-4)),
        gate_lr=float(t_cfg.get("gate_lr", 1e-4)),
        weight_decay=float(t_cfg.get("weight_decay", 1e-4)),
        gate_weight_decay=float(t_cfg.get("gate_weight_decay", 0.0)),
    )
    assert len(opt.param_groups) == 3
    all_model_ids = {id(p) for p in model.parameters()}
    opt_ids = [id(p) for g in opt.param_groups for p in g["params"]]
    assert len(opt_ids) == len(set(opt_ids)), "Duplicate parameter in optimizer!"
    assert set(opt_ids) == all_model_ids, "Missing or extra parameter in optimizer!"
    group_summary = {
        g["name"]: {"tensors": len(g["params"]), "lr": g["lr"], "wd": g["weight_decay"]}
        for g in opt.param_groups
    }
    print(f"[5/7] Optimizer parameter groups PASSED: {group_summary} (0 duplicates, 0 omitted)")

    # [6/7] Step 1 from alpha=0.0: verify alpha gets non-zero grad and updates away from 0.0
    model.train()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    grad_clip = float(t_cfg.get("grad_clip_norm", 1.0))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t0 = time.time()
    loss1, alpha_grad1 = _run_amp_safe_step(
        model, opt, scaler, criterion, x_idx, x_hist, h_days, h_mask, y, device, use_amp, grad_clip
    )
    alpha_after_1 = float(model.alpha.detach().cpu().item())
    assert abs(alpha_grad1) > 0.0, f"Step 1 alpha gradient was 0!"
    assert abs(alpha_after_1) > 0.0, f"Step 1 alpha did not update from 0.0!"
    print(
        f"[6/7] Step 1 (from alpha=0.0) PASSED: loss={loss1:.6f}, "
        f"alpha_grad={alpha_grad1:+.6e}, alpha_after_step1={alpha_after_1:+.6e}"
    )

    # [7/7] Step 2 (with alpha != 0.0): verify encoder, time_mlp, cross_attn, history_head, alpha ALL update
    snap_before_2 = {
        "encoder": {k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()},
        "time_mlp": {k: v.detach().cpu().clone() for k, v in model.time_mlp.state_dict().items()},
        "cross_attn": {k: v.detach().cpu().clone() for k, v in model.cross_attn.state_dict().items()},
        "history_head": {k: v.detach().cpu().clone() for k, v in model.history_head.state_dict().items()},
    }
    alpha_before_2 = float(model.alpha.detach().cpu().item())

    loss2, alpha_grad2 = _run_amp_safe_step(
        model, opt, scaler, criterion, x_idx, x_hist, h_days, h_mask, y, device, use_amp, grad_clip
    )
    step_ms = (time.time() - t0) * 1000.0 / 2.0

    deltas_step2 = {
        "encoder": _max_abs_diff_state(snap_before_2["encoder"], model.encoder),
        "time_mlp": _max_abs_diff_state(snap_before_2["time_mlp"], model.time_mlp),
        "cross_attn": _max_abs_diff_state(snap_before_2["cross_attn"], model.cross_attn),
        "history_head": _max_abs_diff_state(snap_before_2["history_head"], model.history_head),
        "alpha": abs(float(model.alpha.detach().cpu().item()) - alpha_before_2),
    }
    for name, d in deltas_step2.items():
        assert d > 0.0, f"Step 2 module '{name}' did not update (delta={d})!"

    peak_mib = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else None
    )
    print(
        f"[7/7] Step 2 (alpha!=0) ALL modules updated PASSED: loss={loss2:.6f}, avg_step_ms={step_ms:.1f}ms, "
        f"deltas={{ {', '.join(f'{k}: {v:.2e}' for k, v in deltas_step2.items())} }}"
        + (f", peak_cuda_mib={peak_mib:.1f}" if peak_mib is not None else "")
    )
    print("\n=== ALL EXP #8C GATED RESIDUAL SMOKE TESTS PASSED ===")

    summary = {
        "status": "PASSED",
        "device": str(device),
        "use_amp": use_amp,
        "init_info": init_info,
        "alpha0_vs_baseline_max_diff": diff_alpha0_vs_base,
        "zero_history_shift_at_alpha1": zero_shift_a1,
        "batch_history_count_buckets": count_dist,
        "param_groups": group_summary,
        "step1_loss": loss1,
        "step1_alpha_grad": alpha_grad1,
        "step1_alpha_after": alpha_after_1,
        "step2_loss": loss2,
        "step2_alpha_grad": alpha_grad2,
        "step2_alpha_after": float(model.alpha.detach().cpu().item()),
        "step2_module_deltas": deltas_step2,
        "avg_step_ms": step_ms,
        "peak_cuda_mib": peak_mib,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke tests for Exp #8C Gated Residual Cross-Attention.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/exp8c_historical_gated_residual.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--hist-data-dir", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    run_exp8c_smoke_tests(
        config_path=args.config,
        index_data_dir=args.index_data_dir,
        hist_data_dir=args.hist_data_dir,
        init_checkpoint=args.init_checkpoint,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
