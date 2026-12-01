#!/usr/bin/env python3
"""
Comprehensive 10-Point Validation & Smoke Test for Exp #7:
  HistoricalCrossAttentionECGModel (Shared ResNet-18 + Relative-Time MLP + Index-Conditioned Cross-Attention).

Checks all 10 pre-training requirements without modifying any dataset or starting full training:
  1. Baseline #2 checkpoint encoder weight loading (exact mapping, SHA-256, zero missing/unexpected keys).
  2. Shared encoder verification (single ResNet1D module, all parameters trainable).
  3. Explicit tests for history_count = 0, 1, 2, 3.
  4. Padding mask & encoder exclusion invariance (poisoned padded slots produce 0.0 diff).
  5. All-0-history batch stability (finite logits, zero NaN/Inf).
  6. Gradient flow across ALL submodules (encoder, time_mlp, cross_attn, classifier).
  7. One real-batch forward, BCE loss (pos_weight=1.0), backward, and AdamW optimizer step.
  8. RAM vs HDF5 bit-exact equivalence (waveforms, labels, study_ids, historical sequences).
  9. Cross-patient and cross-split leakage check.
 10. Parameter breakdown, GPU memory, and batch execution timing.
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
from src.models.resnet1d import ResNet1D
from src.training import select_torch_device


def run_all_smoke_tests(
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
    dl_cfg = cfg["dataloader"]
    t_cfg = cfg["training"]
    seed = int(cfg["experiment"].get("seed", 42))

    print(f"=== Exp #7 Historical Cross-Attention 10-Point Smoke Test (device={device}, amp={use_amp}) ===")

    # 1. Load Baseline #2 checkpoint into shared encoder
    model = build_historical_model(cfg["model"])
    init_info = model.load_baseline_encoder_weights(ckpt_path)
    src_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    for k, v in src_ckpt["model_state_dict"].items():
        if not k.startswith("head."):
            assert torch.equal(model.encoder.state_dict()[k], v), f"Weight mismatch on {k}"
    print(
        f"[1/10] Baseline #2 encoder load PASSED: epoch={init_info['checkpoint_epoch']}, "
        f"tensors={init_info['loaded_tensor_count']}, excluded={init_info['excluded_head_keys']}, "
        f"sha256={init_info['checkpoint_sha256'][:16]}..."
    )

    # 2. Verify shared encoder (single ResNet1D instance, all params trainable)
    resnet_instances = [m for m in model.modules() if isinstance(m, ResNet1D)]
    assert len(resnet_instances) == 1, f"Expected 1 shared ResNet1D encoder, found {len(resnet_instances)}"
    assert all(p.requires_grad for p in model.parameters()), "Found frozen parameter!"
    n_enc = sum(p.numel() for p in model.encoder.parameters())
    n_time = sum(p.numel() for p in model.time_mlp.parameters())
    n_attn = sum(p.numel() for p in model.cross_attn.parameters())
    n_cls = sum(p.numel() for p in model.classifier.parameters())
    n_tot = sum(p.numel() for p in model.parameters())
    assert n_tot == n_enc + n_time + n_attn + n_cls
    print(
        f"[2/10] Shared encoder PASSED: 1 ResNet1D instance, all trainable | "
        f"total={n_tot:,} (enc={n_enc:,}, time={n_time:,}, attn={n_attn:,}, cls={n_cls:,})"
    )

    model = model.to(device)
    model.eval()

    # 3 & 4 & 5. Synthetic tests for history_count = 0, 1, 2, 3 + padding invariance + all-0 stability
    torch.manual_seed(seed)
    x_idx_syn = torch.randn(4, 12, 5000, device=device)
    x_hist_syn = torch.randn(4, 3, 12, 5000, device=device)
    days_syn = torch.tensor(
        [
            [0.0, 0.0, 0.0],      # count = 0
            [5.0, 0.0, 0.0],      # count = 1
            [3.0, 45.0, 0.0],     # count = 2
            [2.0, 30.0, 180.0],   # count = 3
        ],
        dtype=torch.float32,
        device=device,
    )
    mask_syn = torch.tensor(
        [
            [False, False, False],
            [True, False, False],
            [True, True, False],
            [True, True, True],
        ],
        dtype=torch.bool,
        device=device,
    )
    with torch.no_grad():
        logits_clean = model(x_idx_syn, x_hist_syn, days_syn, mask_syn)
    assert tuple(logits_clean.shape) == (4,) and torch.isfinite(logits_clean).all()

    # Poison padded slots with NaN and huge numbers -> output must remain bit-exact identical
    x_hist_poison = x_hist_syn.clone()
    days_poison = days_syn.clone()
    x_hist_poison[~mask_syn] = float("nan")
    days_poison[~mask_syn] = 1e9
    with torch.no_grad():
        logits_poison = model(x_idx_syn, x_hist_poison, days_poison, mask_syn)
    pad_diff = float((logits_clean - logits_poison).abs().max().item())
    assert pad_diff == 0.0, f"Padding affected output! max_diff={pad_diff}"

    # All-0-history batch test (2 samples, all masked)
    with torch.no_grad():
        logits_zero = model(
            x_idx_syn[:2],
            torch.full((2, 3, 12, 5000), float("nan"), device=device),
            torch.full((2, 3), float("nan"), device=device),
            torch.zeros((2, 3), dtype=torch.bool, device=device),
        )
    assert tuple(logits_zero.shape) == (2,) and torch.isfinite(logits_zero).all()
    print(
        f"[3-5/10] History counts (0/1/2/3), padding-poison invariance (diff={pad_diff}), "
        f"and all-0-history finite stability PASSED"
    )

    # 8 & 9. RAM vs HDF5 equivalence + cross-patient/cross-split isolation
    rng = np.random.default_rng(seed)
    split_hist_sets: Dict[str, set] = {}
    split_subj_sets: Dict[str, set] = {}
    for sp in ("train", "validation"):
        ds_h5 = HistoricalECGDataset(idx_dir, h_dir, split=sp, in_memory=False)
        ds_ram = HistoricalECGDataset(idx_dir, h_dir, split=sp, in_memory=True)
        try:
            assert len(ds_h5) == len(ds_ram)
            assert np.array_equal(ds_h5.subject_ids, ds_ram.subject_ids)
            assert np.array_equal(ds_h5.study_ids, ds_ram.study_ids)
            assert np.array_equal(ds_h5.labels, ds_ram.labels)
            assert np.array_equal(ds_h5.n_history, ds_ram.n_history)
            for idx in rng.choice(len(ds_h5), size=32, replace=False):
                a, b = ds_h5[int(idx)], ds_ram[int(idx)]
                assert a["subject_id"] == b["subject_id"] and a["study_id"] == b["study_id"]
                assert a["hist_study_ids"] == b["hist_study_ids"]
                assert torch.equal(a["label"], b["label"])
                assert torch.equal(a["index_waveform"], b["index_waveform"])
                assert torch.equal(a["hist_waveforms"], b["hist_waveforms"])
                assert torch.equal(a["hist_days"], b["hist_days"])
                assert torch.equal(a["hist_mask"], b["hist_mask"])

            split_subj_sets[sp] = set(ds_ram.subject_ids)
            h_set = set()
            for s in ds_ram.hist_study_ids_joined:
                if s:
                    h_set.update(s.split("|"))
            split_hist_sets[sp] = h_set
        finally:
            ds_h5.close()
            ds_ram.close()
    assert split_subj_sets["train"].isdisjoint(split_subj_sets["validation"])
    assert split_hist_sets["train"].isdisjoint(split_hist_sets["validation"])
    print("[8-9/10] RAM vs HDF5 bit-exact equivalence & zero cross-split/patient leakage PASSED")

    # 6, 7 & 10. Real batch forward, BCE loss, backward, gradient flow across ALL submodules, optimizer step, timing & GPU mem
    t_dl0 = time.perf_counter()
    train_loader, val_loader = build_historical_dev_dataloaders(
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
    dl_sec = time.perf_counter() - t_dl0

    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(1.0, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(t_cfg["learning_rate"]),
        weight_decay=float(t_cfg["weight_decay"]),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    init_params = {k: p.detach().float().clone() for k, p in model.named_parameters()}

    t_step0 = time.perf_counter()
    x_idx = batch["index_waveform"].to(device, non_blocking=True)
    x_hist = batch["hist_waveforms"].to(device, non_blocking=True)
    h_days = batch["hist_days"].to(device, non_blocking=True)
    h_mask = batch["hist_mask"].to(device, non_blocking=True)
    y = batch["label"].to(device, non_blocking=True)

    optimizer.zero_grad(set_to_none=True)
    with torch.amp.autocast(device_type="cuda", enabled=use_amp):
        logits = model(x_idx, x_hist, h_days, h_mask)
        loss = criterion(logits, y)
    assert torch.isfinite(logits).all() and torch.isfinite(loss)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    submod_grad_ok: Dict[str, int] = {"encoder": 0, "time_mlp": 0, "cross_attn": 0, "classifier": 0}
    submod_tot: Dict[str, int] = {"encoder": 0, "time_mlp": 0, "cross_attn": 0, "classifier": 0}
    for name, p in model.named_parameters():
        prefix = name.split(".")[0]
        submod_tot[prefix] = submod_tot.get(prefix, 0) + 1
        assert p.grad is not None, f"Missing grad on {name}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"
        if float(p.grad.detach().float().norm().item()) > 0.0:
            submod_grad_ok[prefix] = submod_grad_ok.get(prefix, 0) + 1

    for k in ("encoder", "time_mlp", "cross_attn", "classifier"):
        assert submod_grad_ok[k] == submod_tot[k], f"Zero grad in {k}: {submod_grad_ok[k]}/{submod_tot[k]}"

    nn.utils.clip_grad_norm_(model.parameters(), float(t_cfg.get("max_grad_norm", 1.0)))
    scaler.step(optimizer)
    scaler.update()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    step_ms = (time.perf_counter() - t_step0) * 1000.0

    max_delta = max(
        float((p.detach().float() - init_params[k]).abs().max().item())
        for k, p in model.named_parameters()
    )
    assert max_delta > 0.0, "Parameters did not update!"
    peak_cuda_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else None
    )

    h_counts = batch["n_history"].numpy()
    dist_batch = {int(c): int((h_counts == c).sum()) for c in (0, 1, 2, 3)}
    print(
        f"[6-7,10/10] Real-batch step PASSED: batch_hist_dist={dist_batch}, loss={loss.item():.6f}, "
        f"grads_nonzero={submod_grad_ok}, max_param_delta={max_delta:.6e}, "
        f"step_ms={step_ms:.1f}ms, dl_preload_sec={dl_sec:.2f}s"
        + (f", peak_cuda_mib={peak_cuda_mib}" if peak_cuda_mib is not None else "")
    )
    print("\n=== ALL 10 HISTORICAL MODEL SMOKE TESTS PASSED ===")

    summary = {
        "status": "PASSED",
        "device": str(device),
        "use_amp": use_amp,
        "init_checkpoint": init_info,
        "parameters": {
            "total": n_tot,
            "encoder": n_enc,
            "time_mlp": n_time,
            "cross_attn": n_attn,
            "classifier": n_cls,
        },
        "padding_poison_max_diff": pad_diff,
        "batch_hist_dist": dist_batch,
        "real_batch_loss": round(float(loss.item()), 6),
        "submodule_nonzero_grads": submod_grad_ok,
        "max_param_delta": max_delta,
        "step_ms": round(step_ms, 2),
        "dl_preload_sec": round(dl_sec, 2),
        "peak_cuda_mib": peak_cuda_mib,
    }
    if out_json:
        os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 10-point smoke test for Historical Cross-Attention ECG model.")
    parser.add_argument("--config", default=os.path.join(REPO_ROOT, "configs/exp7_historical_cross_attention.yaml"))
    parser.add_argument("--index-data-dir", default=None)
    parser.add_argument("--hist-data-dir", default=None)
    parser.add_argument("--init-checkpoint", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()
    run_all_smoke_tests(
        config_path=args.config,
        index_data_dir=args.index_data_dir,
        hist_data_dir=args.hist_data_dir,
        init_checkpoint=args.init_checkpoint,
        out_json=args.out_json,
    )


if __name__ == "__main__":
    main()
