"""
Exp #9B: Index-Only MLP + Historical ECG Count Control Model.

Architecture:
  - Same 1D ResNet-18 encoder (`resnet18_1d`, classification head removed -> 512-d GAP).
  - Initialized from Baseline #2 Epoch 10 `best_model.pt` (`strict=True`, excluding `head.*`).
  - Inputs:
      1. `waveform`: `(B, 12, 5000)` index ECG waveform.
      2. `count_feature`: `(B,)` standardized `log1p(historical_ecg_count_12m)` scalar.
  - Concatenates 512-d index embedding + 1-d count scalar -> 513-d vector.
  - Classifier: `Linear(513, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import torch
import torch.nn as nn

from src.models.historical_model import sha256_file
from src.models.resnet1d import resnet18_1d


class IndexCountMLPResNet18(nn.Module):
    """1D ResNet-18 encoder + 2-layer MLP head over [index_embedding (512), count_scalar (1)]."""

    def __init__(
        self,
        in_channels: int = 12,
        base_filters: int = 64,
        kernel_size: int = 7,
        mlp_hidden_dim: int = 256,
        mlp_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.encoder = resnet18_1d(
            in_channels=in_channels,
            base_filters=base_filters,
            kernel_size=kernel_size,
            dropout=0.0,
            num_classes=1,
            pool_type="avg",
        )
        self.encoder.head = nn.Identity()

        self.embed_dim = base_filters * 8  # 512 for base_filters=64
        self.mlp_head = nn.Sequential(
            nn.Linear(self.embed_dim + 1, mlp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=mlp_dropout),
            nn.Linear(mlp_hidden_dim, 1),
        )

    def encode_ecg(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `(B, 12, 5000)` index ECG waveforms into `(B, 512)` GAP embeddings."""
        h = self.encoder.stem(x)
        h = self.encoder.layer1(h)
        h = self.encoder.layer2(h)
        h = self.encoder.layer3(h)
        h = self.encoder.layer4(h)
        return self.encoder.avgpool(h).flatten(1)

    def load_baseline_encoder_weights(self, ckpt_path: str) -> Dict[str, Any]:
        ckpt_path = os.path.abspath(ckpt_path)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Baseline checkpoint not found: {ckpt_path}")

        ckpt_sha256 = sha256_file(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_state = ckpt["model_state_dict"]

        excluded_head_keys = sorted([k for k in src_state.keys() if k.startswith("head.")])
        encoder_state = {k: v for k, v in src_state.items() if not k.startswith("head.")}

        load_result = self.encoder.load_state_dict(encoder_state, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                f"Encoder weight loading mismatch: missing={load_result.missing_keys}, "
                f"unexpected={load_result.unexpected_keys}"
            )

        for p in self.encoder.parameters():
            p.requires_grad = True

        return {
            "checkpoint_path": ckpt_path,
            "checkpoint_sha256": ckpt_sha256,
            "checkpoint_epoch": ckpt.get("epoch"),
            "loaded_tensor_count": len(encoder_state),
            "excluded_head_keys": excluded_head_keys,
            "missing_keys": list(load_result.missing_keys),
            "unexpected_keys": list(load_result.unexpected_keys),
        }

    def forward(self, waveform: torch.Tensor, count_feature: torch.Tensor) -> torch.Tensor:
        """
        Args:
          waveform:      `(B, 12, 5000)` float32 index ECG.
          count_feature: `(B,)` or `(B, 1)` standardized `log1p(historical_ecg_count_12m)`.
        Returns:
          logits: `(B,)` float32
        """
        emb = self.encode_ecg(waveform)
        c = count_feature.view(-1, 1).to(device=emb.device, dtype=emb.dtype)
        fused = torch.cat([emb, c], dim=1)  # (B, 513)
        return self.mlp_head(fused).squeeze(-1)


def build_index_count_mlp_model(model_cfg: Dict[str, Any]) -> IndexCountMLPResNet18:
    arch = model_cfg.get("architecture", "index_count_mlp_resnet18")
    if arch != "index_count_mlp_resnet18":
        raise ValueError(
            f"Unsupported architecture '{arch}'. Expected 'index_count_mlp_resnet18'."
        )
    return IndexCountMLPResNet18(
        in_channels=int(model_cfg.get("in_channels", 12)),
        base_filters=int(model_cfg.get("base_filters", 64)),
        kernel_size=int(model_cfg.get("kernel_size", 7)),
        mlp_hidden_dim=int(model_cfg.get("mlp_hidden_dim", 256)),
        mlp_dropout=float(model_cfg.get("mlp_dropout", 0.3)),
    )
