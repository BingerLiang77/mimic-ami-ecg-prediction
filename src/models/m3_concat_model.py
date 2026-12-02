"""
v2 C5 Cohort B — M3 Naive Historical ECG Concatenation Model.

Architecture (strictly no Cross-Attention, no count feature, no time embedding):
  - Shared 1D ResNet-18 encoder (`resnet18_1d`, classification head removed -> 512-d GAP).
    All encoder weights are trainable and initialized from scratch (identical to M1).
  - Inputs:
      1. `index_waveform`: `(B, 12, 5000)` raw mV float32.
      2. `hist_waveforms`: `(B, 3, 12, 5000)` raw mV float32, ordered old-to-new (right-aligned:
         slot 2 = most recent, slot 1 = 2nd most recent, slot 0 = 3rd most recent; missing slots = 0).
      3. `hist_mask`: `(B, 3)` float32/bool availability mask (1.0 = valid ECG, 0.0 = zero-padded).
  - Encoding:
      * Only VALID historical ECGs (`hist_mask == 1`) are passed through the shared ResNet-18 encoder
        so zero-padded slots never corrupt BatchNorm statistics and produce EXACT zero 512-d vectors.
      * 0-history patients have all 3 historical slots identically 0.0; only the index embedding is nonzero.
  - Concatenation (old-to-new chronological order):
      `[hist_emb_0 (512), hist_emb_1 (512), hist_emb_2 (512), index_emb (512)]` -> `(B, 2048)`.
  - Classifier:
      `Linear(2048, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn

from src.models.resnet1d import resnet18_1d


class NaiveConcatHistoricalResNet18(nn.Module):
    """Shared 1D ResNet-18 + Old-to-New Naive Concatenation (2048-d) + 2-Layer MLP."""

    def __init__(
        self,
        in_channels: int = 12,
        base_filters: int = 64,
        kernel_size: int = 7,
        max_history: int = 3,
        mlp_hidden_dim: int = 256,
        mlp_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.max_history = int(max_history)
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
        concat_dim = self.embed_dim * (self.max_history + 1)  # 2048 for max_history=3
        self.mlp_head = nn.Sequential(
            nn.Linear(concat_dim, mlp_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=mlp_dropout),
            nn.Linear(mlp_hidden_dim, 1),
        )

    def encode_ecg(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `(N, 12, 5000)` waveforms into `(N, 512)` GAP embeddings."""
        h = self.encoder.stem(x)
        h = self.encoder.layer1(h)
        h = self.encoder.layer2(h)
        h = self.encoder.layer3(h)
        h = self.encoder.layer4(h)
        return self.encoder.avgpool(h).flatten(1)

    def forward(
        self,
        index_waveform: torch.Tensor,
        hist_waveforms: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          index_waveform: `(B, 12, 5000)` float32
          hist_waveforms: `(B, 3, 12, 5000)` float32 (old-to-new, right-aligned)
          hist_mask:      `(B, 3)` float32/bool (1 = valid, 0 = padded)
        Returns:
          logits: `(B,)` float32
        """
        bsz = index_waveform.shape[0]
        # Encode index ECGs
        idx_emb = self.encode_ecg(index_waveform)  # (B, 512)

        # Allocate exact-zero historical embedding buffer (B, 3, 512)
        hist_embs = torch.zeros(
            (bsz, self.max_history, self.embed_dim),
            device=idx_emb.device,
            dtype=idx_emb.dtype,
        )

        valid_mask = hist_mask > 0.5  # (B, 3) bool
        if valid_mask.any():
            valid_x = hist_waveforms[valid_mask]  # (N_valid, 12, 5000)
            valid_emb = self.encode_ecg(valid_x)  # (N_valid, 512)
            hist_embs[valid_mask] = valid_emb.to(dtype=hist_embs.dtype)

        # Flatten old-to-new historical slots + index embedding -> (B, 2048)
        hist_flat = hist_embs.reshape(bsz, self.max_history * self.embed_dim)
        fused = torch.cat([hist_flat, idx_emb], dim=1)  # (B, 2048)
        return self.mlp_head(fused).squeeze(-1)


def build_m3_concat_model(model_cfg: Dict[str, Any]) -> NaiveConcatHistoricalResNet18:
    arch = model_cfg.get("architecture", "m3_naive_concat_resnet18")
    if arch != "m3_naive_concat_resnet18":
        raise ValueError(f"Unsupported architecture '{arch}'. Expected 'm3_naive_concat_resnet18'.")
    return NaiveConcatHistoricalResNet18(
        in_channels=int(model_cfg.get("in_channels", 12)),
        base_filters=int(model_cfg.get("base_filters", 64)),
        kernel_size=int(model_cfg.get("kernel_size", 7)),
        max_history=int(model_cfg.get("max_history", 3)),
        mlp_hidden_dim=int(model_cfg.get("mlp_hidden_dim", 256)),
        mlp_dropout=float(model_cfg.get("mlp_dropout", 0.3)),
    )
