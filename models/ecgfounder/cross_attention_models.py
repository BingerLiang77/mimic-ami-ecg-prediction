"""
Models for v2 Cohort B 1:10 — M6 Temporal Top-5 Multi-Head Cross-Attention.

Implements:
- Shared frozen official 12-lead ECGFounder encoder (1024-d, SHA-256 verified, locked eval mode)
- M6 relative temporal encoding: log1p(days_before_index) -> Linear(1, 128) -> ReLU -> Linear(128, 1024)
  (reusing exact M5/M6 temporal MLP design from mimic-ami-ecg-github/src/models/m5_unlimited_model.py)
- Baseline A: Index-only ECGFounder MLP (compatible with existing 1:10 best_model.pt)
- Baseline B: Index ECG + standardized log1p(original_historical_count) MLP
- Experiment C: Index-query Multi-Head Cross-Attention over M6 Top-5 historical ECGs
  with explicit key_padding_mask, exact zero-history bypass (zero context, no NaNs),
  fused with z_index and standardized log1p(original_historical_count).
"""

from __future__ import annotations

import os
import sys
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

REPO_ROOT = "/Users/bingerliang/antigravity_projects/mimic-ami-ecg-github"
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from models.ecgfounder.ecgfounder_checkpoint import (  # noqa: E402
    EXPECTED_12LEAD_CHECKPOINT_SHA256,
    load_ecgfounder_pretrained_backbone,
)
from models.ecgfounder.ecgfounder_model import ECGFounderAMIMLPModel, ECGFounderMLPHead  # noqa: E402


class ECGFounderSharedFrozenEncoder(nn.Module):
    """
    Shared frozen 12-lead ECGFounder backbone producing 1024-d embeddings for index and historical ECGs.
    Strictly enforces requires_grad=False and eval() mode even if .train() is called on parent modules.
    """

    def __init__(self, checkpoint_path: str, device: torch.device, verify_sha256: bool = True) -> None:
        super().__init__()
        wrapper = ECGFounderAMIMLPModel(mode="frozen_backbone", mlp_hidden_dim=256, mlp_dropout=0.3)
        self.load_report = load_ecgfounder_pretrained_backbone(
            wrapper,
            checkpoint_path,
            verify_sha256=verify_sha256,
            device=device,
        )
        self.backbone = wrapper.backbone
        for p in self.backbone.parameters():
            p.requires_grad = False
        self.backbone.eval()
        self.embed_dim = 1024
        self.expected_sha256 = EXPECTED_12LEAD_CHECKPOINT_SHA256

    def train(self, mode: bool = True) -> "ECGFounderSharedFrozenEncoder":
        # Permanently lock backbone in eval mode
        super().train(False)
        self.backbone.eval()
        return self

    @torch.no_grad()
    def forward(self, waveforms: torch.Tensor) -> torch.Tensor:
        """waveforms: (N, 12, 5000) float32 -> embeddings: (N, 1024) float32"""
        self.backbone.eval()
        return self.backbone(waveforms)


class M6RelativeTimeEncoding(nn.Module):
    """Exact M6 temporal encoding: log1p(days_before_index) -> Linear(1, 128) -> ReLU -> Linear(128, embed_dim)."""

    def __init__(self, embed_dim: int = 1024, time_hidden_dim: int = 128) -> None:
        super().__init__()
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(time_hidden_dim, embed_dim),
        )

    def forward(self, days_before_index: torch.Tensor) -> torch.Tensor:
        t_in = torch.log1p(days_before_index.clamp(min=0.0)).unsqueeze(-1)
        return self.time_mlp(t_in)


class BaselineAIndexOnlyHead(nn.Module):
    """Baseline A: Index-only 2-layer MLP head (exact match to existing 1:10 best_model.pt)."""

    def __init__(self, embed_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.head = ECGFounderMLPHead(in_dim=embed_dim, hidden_dim=hidden_dim, dropout=dropout)

    def load_from_1_10_checkpoint(self, ckpt_path: str) -> Dict[str, Any]:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.head.load_state_dict(ckpt["head_state_dict"], strict=True)
        return {
            "best_epoch": ckpt.get("best_epoch"),
            "best_val_1_10_auprc": ckpt.get("best_val_1_10_auprc"),
            "best_val_1_10_auroc": ckpt.get("best_val_1_10_auroc"),
            "backbone_sha256": ckpt.get("backbone_sha256"),
        }

    def forward(self, z_index: torch.Tensor) -> torch.Tensor:
        return self.head(z_index).squeeze(-1)


class BaselineBIndexCountHead(nn.Module):
    """Baseline B: Index ECG embedding (1024) + standardized log1p(original_historical_count) (1) -> MLP."""

    def __init__(self, embed_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.3) -> None:
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(embed_dim + 1, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, z_index: torch.Tensor, hist_count_z: torch.Tensor) -> torch.Tensor:
        x = torch.cat([z_index, hist_count_z.unsqueeze(-1).to(dtype=z_index.dtype)], dim=1)
        return self.classifier(x).squeeze(-1)


class ExperimentCM6CrossAttentionHead(nn.Module):
    """
    Experiment C: Index-query Multi-Head Cross-Attention over M6 Temporal Top-5 historical ECGs
    + exact M6 log1p(days_before_index) temporal encoding + standardized history count control.

    Design choices:
    - Q = z_index: (B, 1, 1024)
    - K = V = z_history + M6RelativeTimeEncoding(days_before_index) on valid tokens ONLY (mask == True)
    - Explicit key_padding_mask = ~hist_mask (True = ignore padded positions)
    - Zero-history policy: samples with no valid historical tokens bypass MultiheadAttention and
      receive an exact 0.0 context vector (no NaNs, valid index-only + count pathway).
    - Fusion: concat([z_index, hist_context, hist_count_z]) -> 2-layer MLP prediction head.
    - No self-attention over historical ECGs.
    """

    def __init__(
        self,
        embed_dim: int = 1024,
        time_hidden_dim: int = 128,
        attn_num_heads: int = 8,
        attn_dropout: float = 0.1,
        classifier_hidden_dim: int = 256,
        classifier_dropout: float = 0.3,
        use_history_count: bool = True,
    ) -> None:
        super().__init__()
        if embed_dim % attn_num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by attn_num_heads ({attn_num_heads})")
        self.embed_dim = int(embed_dim)
        self.attn_num_heads = int(attn_num_heads)
        self.use_history_count = bool(use_history_count)

        self.time_encoding = M6RelativeTimeEncoding(embed_dim=self.embed_dim, time_hidden_dim=time_hidden_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=self.attn_num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        fused_dim = self.embed_dim * 2 + (1 if self.use_history_count else 0)
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=classifier_dropout),
            nn.Linear(classifier_hidden_dim, 1),
        )

    def compute_context(
        self,
        z_index: torch.Tensor,
        z_history: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute historical context vector (B, embed_dim).
        Zero-history rows receive exact 0.0 and never enter MultiheadAttention.
        """
        bsz = int(z_index.shape[0])
        hist_context = torch.zeros((bsz, self.embed_dim), device=z_index.device, dtype=z_index.dtype)

        if z_history.shape[1] > 0:
            has_hist = hist_mask.any(dim=1)  # (B,) bool
            if has_hist.any():
                sub_idx = z_index[has_hist]    # (B_h, D)
                sub_he = z_history[has_hist]   # (B_h, H, D)
                sub_hd = hist_days[has_hist]   # (B_h, H)
                sub_hm = hist_mask[has_hist]   # (B_h, H) bool

                # Add M6 temporal encoding ONLY to valid historical tokens
                valid_b, valid_t = torch.nonzero(sub_hm, as_tuple=True)
                t_emb = self.time_encoding(sub_hd[valid_b, valid_t].to(dtype=sub_he.dtype))

                kv = torch.zeros_like(sub_he)
                kv[valid_b, valid_t] = sub_he[valid_b, valid_t] + t_emb

                q = sub_idx.unsqueeze(1).to(dtype=kv.dtype)  # (B_h, 1, D)
                key_padding_mask = ~sub_hm                    # True = masked/padded

                attn_out, _ = self.cross_attn(
                    query=q,
                    key=kv,
                    value=kv,
                    key_padding_mask=key_padding_mask,
                    need_weights=False,
                )
                hist_context[has_hist] = attn_out.squeeze(1).to(dtype=hist_context.dtype)

        return hist_context

    def forward(
        self,
        z_index: torch.Tensor,
        z_history: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
        hist_count_z: torch.Tensor | None = None,
    ) -> torch.Tensor:
        hist_context = self.compute_context(z_index, z_history, hist_days, hist_mask)
        if self.use_history_count:
            if hist_count_z is None:
                raise ValueError("hist_count_z is required when use_history_count=True")
            fused = torch.cat([z_index, hist_context, hist_count_z.unsqueeze(-1).to(dtype=z_index.dtype)], dim=1)
        else:
            fused = torch.cat([z_index, hist_context], dim=1)
        return self.classifier(fused).squeeze(-1)


def count_parameters(module: nn.Module) -> Tuple[int, int]:
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, trainable
