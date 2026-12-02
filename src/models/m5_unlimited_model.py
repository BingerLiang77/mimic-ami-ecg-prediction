"""
v2 C5 Cohort B — M5 Unlimited Historical ECG Cross-Attention (Operating on Pre-Extracted M1 512-d Embeddings).

Architecture (strictly identical to M4-R1 fusion/classifier, generalized to variable length L >= 0):
  - Index embedding: `(B, 512)` float32 (extracted by frozen M1 Epoch 5 encoder, NO normalization) -> Query `(B, 1, 512)`.
  - Historical embeddings: `(B, L_max, 512)` float32 (variable length per batch, dynamic padding, old-to-new) -> Key / Value.
  - Relative time embedding: `log1p(days_before_index)` -> `Linear(1, 128) -> ReLU -> Linear(128, 512)`,
    added ONLY to valid historical embeddings (`mask == True`).
  - Multi-head Cross-Attention: `MultiheadAttention(embed_dim=512, num_heads=4, dropout=0.1, batch_first=True)`
    with `key_padding_mask = ~hist_mask`.
  - History=0 patients strictly bypass Cross-Attention and receive an exact 512-d zero context vector.
  - Concat(index_emb, hist_context) -> `1024-d`.
  - Classifier: `Linear(1024, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`.
  - NO explicit history count feature.
"""

from __future__ import annotations

from typing import Any, Dict

import torch
import torch.nn as nn


class UnlimitedHistoricalCrossAttentionHead(nn.Module):
    """Variable-length Cross-Attention + Relative-Time MLP + 2-Layer Classifier over 512-d ECG embeddings."""

    def __init__(
        self,
        embed_dim: int = 512,
        time_hidden_dim: int = 128,
        attn_num_heads: int = 4,
        attn_dropout: float = 0.1,
        classifier_hidden_dim: int = 256,
        classifier_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(1, time_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(time_hidden_dim, self.embed_dim),
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim,
            num_heads=attn_num_heads,
            dropout=attn_dropout,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(self.embed_dim * 2, classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=classifier_dropout),
            nn.Linear(classifier_hidden_dim, 1),
        )

    def forward(
        self,
        index_emb: torch.Tensor,
        hist_embs: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          index_emb: `(B, 512)` float32
          hist_embs: `(B, L_max, 512)` float32 (L_max can be 0 if all patients in batch have History=0)
          hist_days: `(B, L_max)` float32 (`days_before_index` on valid slots, 0.0 on padded)
          hist_mask: `(B, L_max)` bool (`True` = valid historical ECG, `False` = padded)
        Returns:
          logits: `(B,)` float32
        """
        bsz = int(index_emb.shape[0])
        hist_context = torch.zeros((bsz, self.embed_dim), device=index_emb.device, dtype=index_emb.dtype)

        if hist_embs.shape[1] > 0:
            has_hist = hist_mask.any(dim=1)  # (B,) bool
            if has_hist.any():
                sub_idx = index_emb[has_hist]         # (B_h, 512)
                sub_he = hist_embs[has_hist]          # (B_h, L_max, 512)
                sub_hd = hist_days[has_hist]          # (B_h, L_max)
                sub_hm = hist_mask[has_hist]          # (B_h, L_max) bool

                # Add relative-time embedding ONLY to valid historical tokens
                valid_b, valid_t = torch.nonzero(sub_hm, as_tuple=True)
                t_in = torch.log1p(sub_hd[valid_b, valid_t].clamp(min=0.0)).unsqueeze(-1).to(dtype=sub_he.dtype)
                t_emb = self.time_mlp(t_in)

                kv = torch.zeros_like(sub_he)
                kv[valid_b, valid_t] = sub_he[valid_b, valid_t] + t_emb

                q = sub_idx.unsqueeze(1).to(dtype=kv.dtype)  # (B_h, 1, 512)
                key_padding_mask = ~sub_hm                    # True = ignore padded position

                attn_out, _ = self.cross_attn(
                    query=q,
                    key=kv,
                    value=kv,
                    key_padding_mask=key_padding_mask,
                    need_weights=False,
                )
                hist_context[has_hist] = attn_out.squeeze(1).to(dtype=hist_context.dtype)

        fusion = torch.cat([index_emb, hist_context], dim=1)  # (B, 1024)
        return self.classifier(fusion).squeeze(-1)


def build_m5_unlimited_model(model_cfg: Dict[str, Any]) -> UnlimitedHistoricalCrossAttentionHead:
    return UnlimitedHistoricalCrossAttentionHead(
        embed_dim=int(model_cfg.get("embed_dim", 512)),
        time_hidden_dim=int(model_cfg.get("time_hidden_dim", 128)),
        attn_num_heads=int(model_cfg.get("attn_num_heads", 4)),
        attn_dropout=float(model_cfg.get("attn_dropout", 0.1)),
        classifier_hidden_dim=int(model_cfg.get("classifier_hidden_dim", 256)),
        classifier_dropout=float(model_cfg.get("classifier_dropout", 0.3)),
    )
