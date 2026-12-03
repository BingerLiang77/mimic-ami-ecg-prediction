#!/usr/bin/env python3
"""
Validate official 12-lead ECGFounder checkpoint loading, stage dimensions,
forward pass, and gradient flow (Mode A: Linear Probing & Mode B: Full Fine-tuning)
on a real small batch (B=8) from frozen Cohort B Train.

STRICTLY NO TRAINING, NO optimizer.step(), NO Test access, NO formal metrics.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from models.ecgfounder.ecgfounder_checkpoint import load_ecgfounder_pretrained_backbone
from models.ecgfounder.ecgfounder_model import ECGFOUNDER_12LEAD_CONFIG, ECGFounderAMIBinaryModel
from models.ecgfounder.ecgfounder_preprocessing import ECGFounderPreprocessor, V2CohortBECGFounderDataset

DATA_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening/v2_waveform_preprocessed"
CKPT_PATH = "/Users/bingerliang/antigravity_projects/ami_ecg_screening/ecgfounder_upstream/checkpoints/12_lead_ECGFounder.pth"
OUT_DIR = "/Users/bingerliang/antigravity_projects/ami_ecg_screening/v2_experiments/v2_c5_cohort_b_ecgfounder_audit"


def run_gradient_flow_check(
    model: ECGFounderAMIBinaryModel,
    x: torch.Tensor,
    y: torch.Tensor,
    mode: str,
) -> Dict[str, Any]:
    """Run forward + BCEWithLogitsLoss + backward ONLY (NO optimizer.step())."""
    model.set_mode(mode)
    model.zero_grad(set_to_none=True)
    param_summary = model.parameter_summary()

    # Record pre-backward weight checksum to confirm zero weight mutation
    pre_bb_norm = float(sum(p.detach().float().norm().item() for p in model.backbone.parameters()))
    pre_hd_norm = float(sum(p.detach().float().norm().item() for p in model.ami_head.parameters()))

    logits, emb = model(x, return_embedding=True)
    loss = nn.BCEWithLogitsLoss()(logits, y.unsqueeze(1))
    loss.backward()

    bb_with_grad = 0
    bb_nonzero_grad = 0
    bb_unused_bn_with_grad = 0
    for name, p in model.backbone.named_parameters():
        if p.grad is not None:
            bb_with_grad += 1
            if float(p.grad.abs().max().item()) > 0.0:
                bb_nonzero_grad += 1
            if model._is_unused_bn_param(name, model.backbone.use_bn):
                bb_unused_bn_with_grad += 1

    head_with_grad = sum(1 for p in model.ami_head.parameters() if p.grad is not None)
    head_nonzero_grad = sum(
        1 for p in model.ami_head.parameters() if p.grad is not None and float(p.grad.abs().max().item()) > 0.0
    )

    post_bb_norm = float(sum(p.detach().float().norm().item() for p in model.backbone.parameters()))
    post_hd_norm = float(sum(p.detach().float().norm().item() for p in model.ami_head.parameters()))
    assert pre_bb_norm == post_bb_norm and pre_hd_norm == post_hd_norm, "Weights mutated without optimizer.step()!"

    if mode == "linear_probe":
        assert bb_with_grad == 0, f"Linear probe leaked gradients to {bb_with_grad} backbone tensors!"
        assert head_nonzero_grad == 2, f"Linear probe head expected 2 nonzero grads, got {head_nonzero_grad}"
    else:
        assert bb_nonzero_grad > 0, "Full fine-tuning produced zero backbone gradients!"
        assert bb_unused_bn_with_grad == 0, "Unused BN params unexpectedly received gradients!"
        assert head_nonzero_grad == 2, f"Full fine-tuning head expected 2 nonzero grads, got {head_nonzero_grad}"

    model.zero_grad(set_to_none=True)
    return {
        "mode": mode,
        "parameter_summary": param_summary,
        "loss_value": round(float(loss.item()), 6),
        "loss_finite": bool(torch.isfinite(loss).item()),
        "backbone_tensors_with_grad": bb_with_grad,
        "backbone_tensors_with_nonzero_grad": bb_nonzero_grad,
        "backbone_unused_bn_with_grad": bb_unused_bn_with_grad,
        "ami_head_tensors_with_grad": head_with_grad,
        "ami_head_tensors_with_nonzero_grad": head_nonzero_grad,
        "optimizer_step_called": False,
        "weights_unchanged": True,
    }


def main() -> None:
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.manual_seed(42)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    env_info = {
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "mps_available": bool(hasattr(torch.backends, "mps") and torch.backends.mps.is_available()),
        "validation_device": str(device),
    }

    # 1. Build model & strictly load official pretrained backbone
    model = ECGFounderAMIBinaryModel(mode="linear_probe", head_dropout=0.0)
    load_report = load_ecgfounder_pretrained_backbone(model, CKPT_PATH, verify_sha256=True, device=device)

    # 2. Extract real small batch (B=8) from frozen Cohort B Train (NO Test, NO augmentation)
    preproc = ECGFounderPreprocessor()
    ds_tr = V2CohortBECGFounderDataset(DATA_DIR, split="train", cohort_flag="in_cohort_B", preprocessor=preproc)
    loader = DataLoader(Subset(ds_tr, list(range(8))), batch_size=8, shuffle=False, num_workers=0)
    batch = next(iter(loader))

    x = batch["waveform"].to(device)
    y = batch["label"].to(device)
    assert tuple(x.shape) == (8, 12, 5000) and x.dtype == torch.float32
    assert bool(torch.isfinite(x).all().item())

    # 3. Stage-by-stage shape verification + forward pass
    model.eval()
    with torch.no_grad():
        emb_stages, stage_shapes = model.backbone.forward_stages(x)
        logits, emb = model(x, return_embedding=True)
        assert torch.equal(emb_stages, emb)

    assert tuple(emb.shape) == (8, 1024), f"Unexpected embedding shape: {emb.shape}"
    assert tuple(logits.shape) == (8, 1), f"Unexpected logits shape: {logits.shape}"
    assert bool(torch.isfinite(emb).all().item()), "Non-finite embeddings!"
    assert bool(torch.isfinite(logits).all().item()), "Non-finite logits!"

    # 4. Gradient-flow verification for Mode A (Linear Probing) and Mode B (Full Fine-tuning)
    model.train()
    grad_linear = run_gradient_flow_check(model, x, y, mode="linear_probe")
    grad_full = run_gradient_flow_check(model, x, y, mode="full_finetune")

    report = {
        "validation_time_sec": round(time.time() - t0, 2),
        "environment": env_info,
        "architecture_config": ECGFOUNDER_12LEAD_CONFIG,
        "checkpoint_load_report": load_report,
        "batch_info": {
            "source": "v2_waveform_preprocessed/train.h5 (Cohort B first 8 patients, no augmentation)",
            "batch_size": 8,
            "subject_ids": batch["subject_id"],
            "study_ids": batch["study_id"],
            "labels": [int(v) for v in batch["label"].tolist()],
            "input_tensor_shape": list(x.shape),
            "input_dtype": str(x.dtype),
            "input_finite": True,
        },
        "stage_output_shapes": [{ "stage": name, "shape": list(sh) } for name, sh in stage_shapes],
        "forward_outputs": {
            "embedding_shape": list(emb.shape),
            "embedding_finite": True,
            "embedding_mean": round(float(emb.mean().item()), 6),
            "embedding_std": round(float(emb.std().item()), 6),
            "logits_shape": list(logits.shape),
            "logits_finite": True,
            "logits_min": round(float(logits.min().item()), 6),
            "logits_max": round(float(logits.max().item()), 6),
        },
        "gradient_flow_linear_probe": grad_linear,
        "gradient_flow_full_finetune": grad_full,
        "training_executed": False,
        "test_accessed": False,
    }
    out_json = os.path.join(OUT_DIR, "forward_and_checkpoint_validation.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
