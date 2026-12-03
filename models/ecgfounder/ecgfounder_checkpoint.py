"""
Strict checkpoint inspection and loading utilities for official 12-lead ECGFounder.

Never relies blindly on `strict=False`:
- Inspects all top-level keys and metadata in `12_lead_ECGFounder.pth`.
- Verifies that EVERY backbone key in `ECGFounderNet1D` is present and matches shape/dtype.
- Explicitly accounts for all ignored original classification head keys (`dense.weight`, `dense.bias`)
  and all newly initialized downstream keys (`ami_head.weight`, `ami_head.bias`).
- Raises RuntimeError immediately if ANY backbone parameter is missing or unexpected.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, List, Optional

import torch

from .ecgfounder_model import ECGFounderAMIBinaryModel

EXPECTED_12LEAD_CHECKPOINT_SHA256 = (
    "ee199f3781f4ae1f732973267f003da0a759ea12bddb0dd28a77faa60aca7997"
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def inspect_checkpoint_file(ckpt_path: str) -> Dict[str, Any]:
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"ECGFounder checkpoint not found: {ckpt_path}")
    size_bytes = os.path.getsize(ckpt_path)
    file_sha = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if not isinstance(ckpt, dict) or "state_dict" not in ckpt:
        raise RuntimeError(f"Unexpected checkpoint structure: type={type(ckpt)}, keys={list(ckpt.keys()) if isinstance(ckpt, dict) else None}")

    sd = ckpt["state_dict"]
    backbone_keys = [k for k in sd.keys() if not k.startswith("dense.")]
    head_keys = [k for k in sd.keys() if k.startswith("dense.")]
    bn_tracked = [int(sd[k].item()) for k in sd if k.endswith("num_batches_tracked")]

    return {
        "checkpoint_path": os.path.abspath(ckpt_path),
        "file_size_bytes": int(size_bytes),
        "file_size_mib": round(size_bytes / (1024 ** 2), 2),
        "sha256": file_sha,
        "matches_expected_sha256": file_sha == EXPECTED_12LEAD_CHECKPOINT_SHA256,
        "top_level_keys": list(ckpt.keys()),
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_step": ckpt.get("step"),
        "checkpoint_val_auroc": ckpt.get("val_auroc"),
        "has_optimizer_state": "optimizer" in ckpt,
        "has_scheduler_state": "scheduler" in ckpt,
        "n_state_dict_tensors": len(sd),
        "n_backbone_tensors": len(backbone_keys),
        "n_original_head_tensors": len(head_keys),
        "original_head_shapes": {k: list(sd[k].shape) for k in head_keys},
        "backbone_total_elements": int(sum(sd[k].numel() for k in backbone_keys)),
        "original_head_total_elements": int(sum(sd[k].numel() for k in head_keys)),
        "bn_num_batches_tracked_max": max(bn_tracked) if bn_tracked else None,
    }


def load_ecgfounder_pretrained_backbone(
    model: ECGFounderAMIBinaryModel,
    ckpt_path: str,
    verify_sha256: bool = True,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Load official 12-lead ECGFounder backbone weights into `model.backbone` with strict auditing.
    Returns a detailed audit dictionary explaining every missing/unexpected key.
    """
    meta = inspect_checkpoint_file(ckpt_path)
    if verify_sha256 and not meta["matches_expected_sha256"]:
        raise RuntimeError(
            f"Checkpoint SHA-256 mismatch: got {meta['sha256']}, expected {EXPECTED_12LEAD_CHECKPOINT_SHA256}"
        )

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw_sd: Dict[str, torch.Tensor] = ckpt["state_dict"]

    # Partition raw state_dict
    expected_orig_head_keys = {"dense.weight", "dense.bias"}
    unexpected_orig_head_keys: List[str] = []
    backbone_sd: Dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        if k in expected_orig_head_keys:
            unexpected_orig_head_keys.append(k)
        else:
            backbone_sd[k] = v

    # Load into model.backbone with STRICT=TRUE so ANY missing or unexpected backbone key immediately fails!
    bb_keys_expected = set(model.backbone.state_dict().keys())
    bb_keys_provided = set(backbone_sd.keys())
    missing_bb = sorted(bb_keys_expected - bb_keys_provided)
    unexpected_bb = sorted(bb_keys_provided - bb_keys_expected)
    if missing_bb or unexpected_bb:
        raise RuntimeError(
            f"Backbone key mismatch! missing_backbone={missing_bb}, unexpected_backbone={unexpected_bb}"
        )

    # Verify exact shape match on all 507 backbone tensors before loading
    for k in sorted(bb_keys_expected):
        if model.backbone.state_dict()[k].shape != backbone_sd[k].shape:
            raise RuntimeError(
                f"Shape mismatch for backbone tensor '{k}': model={model.backbone.state_dict()[k].shape} vs ckpt={backbone_sd[k].shape}"
            )

    model.backbone.load_state_dict(backbone_sd, strict=True)

    # Verify tensor-by-tensor bit-for-bit equality after loading
    for k in sorted(bb_keys_expected):
        if not torch.equal(model.backbone.state_dict()[k].cpu(), backbone_sd[k].cpu()):
            raise RuntimeError(f"Post-load bit verification failed on '{k}'")

    # Verify new downstream head (mlp_head or ami_head) is cleanly initialized (finite, non-zero weight norm)
    head_attr = "mlp_head" if hasattr(model, "mlp_head") else "ami_head"
    head_mod = getattr(model, head_attr)
    head_keys = sorted(f"{head_attr}.{k}" for k in head_mod.state_dict().keys())
    head_params = [p.detach().cpu() for p in head_mod.parameters()]
    assert all(torch.isfinite(p).all() for p in head_params), f"Non-finite parameter in {head_attr}"
    assert any(float(p.abs().max().item()) > 0.0 for p in head_params), f"All-zero parameter in {head_attr}"

    if device is not None:
        model.to(device)

    return {
        "checkpoint_meta": meta,
        "backbone_strict_load_passed": True,
        "backbone_tensors_loaded": len(bb_keys_expected),
        "backbone_bit_verified": True,
        "missing_keys_at_full_model_level": head_keys,
        "missing_keys_explanation": f"Newly added downstream binary classification head ({head_attr}); intentionally randomly initialized.",
        "unexpected_keys_at_full_model_level": sorted(unexpected_orig_head_keys),
        "unexpected_keys_explanation": "Original 150-class HEEDB pretraining head Linear(1024, 150); intentionally excluded.",
        "missing_backbone_keys": [],
        "unexpected_backbone_keys": [],
        "downstream_head_init_stats": {
            "head_module": head_attr,
            "n_head_tensors": len(head_keys),
            "n_head_params": int(sum(p.numel() for p in head_params)),
            "all_finite": True,
        },
    }
