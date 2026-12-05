"""
Projected Index-Query Multi-Head Cross-Attention Model for Progressive Dimensionality Study
(D1: 512-d, D2: 256-d, D3: 128-d; all 8 heads) and Phase 2 Regularization Study.

Exact architecture:
- Exact M6 1024-d relative time encoding added to valid historical embeddings BEFORE shared projection.
- One shared Linear(1024, proj_dim) projection for Index and History embeddings.
- MultiheadAttention(embed_dim=proj_dim, num_heads=8, dropout=attn_dropout, batch_first=True).
- Zero-history (H0) exact bypass: skips attention and produces exact 0.0 context vector.
- Fusion: [proj_index, context, hist_count_z] -> Linear(2*proj_dim + 1, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1).
"""

from __future__ import annotations

import os
import sys
from typing import Tuple

import torch
import torch.nn as nn

PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PARENT_DIR not in sys.path:
    sys.path.insert(0, PARENT_DIR)

from cross_attention_models import M6RelativeTimeEncoding  # noqa: E402


class ProjectedM6CrossAttentionHead(nn.Module):
    def __init__(
        self,
        in_embed_dim: int = 1024,
        proj_dim: int = 512,
        time_hidden_dim: int = 128,
        attn_num_heads: int = 8,
        attn_dropout: float = 0.1,
        classifier_hidden_dim: int = 256,
        classifier_dropout: float = 0.3,
    ) -> None:
        super().__init__()
        if proj_dim % attn_num_heads != 0:
            raise ValueError(f"proj_dim ({proj_dim}) must be divisible by attn_num_heads ({attn_num_heads})")
        self.in_embed_dim = int(in_embed_dim)
        self.proj_dim = int(proj_dim)
        self.attn_num_heads = int(attn_num_heads)
        self.attn_dropout = float(attn_dropout)
        self.classifier_dropout = float(classifier_dropout)

        # Exact M6 1024-d time encoding applied BEFORE shared projection
        self.time_encoding = M6RelativeTimeEncoding(embed_dim=self.in_embed_dim, time_hidden_dim=time_hidden_dim)
        # Single shared projection for both Index and History embeddings
        self.shared_proj = nn.Linear(self.in_embed_dim, self.proj_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.proj_dim,
            num_heads=self.attn_num_heads,
            dropout=self.attn_dropout,
            batch_first=True,
        )
        fused_dim = self.proj_dim * 2 + 1
        self.classifier = nn.Sequential(
            nn.Linear(fused_dim, classifier_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.classifier_dropout),
            nn.Linear(classifier_hidden_dim, 1),
        )

    def compute_projected_and_context(
        self,
        z_index: torch.Tensor,
        z_history: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz = int(z_index.shape[0])
        proj_index = self.shared_proj(z_index)  # (B, proj_dim)
        hist_context = torch.zeros((bsz, self.proj_dim), device=z_index.device, dtype=proj_index.dtype)

        if z_history.shape[1] > 0:
            has_hist = hist_mask.any(dim=1)
            if has_hist.any():
                sub_pidx = proj_index[has_hist]  # (B_h, proj_dim)
                sub_he = z_history[has_hist]     # (B_h, H, 1024)
                sub_hd = hist_days[has_hist]     # (B_h, H)
                sub_hm = hist_mask[has_hist]     # (B_h, H) bool

                valid_b, valid_t = torch.nonzero(sub_hm, as_tuple=True)
                t_emb = self.time_encoding(sub_hd[valid_b, valid_t].to(dtype=sub_he.dtype))
                he_plus_t = sub_he[valid_b, valid_t] + t_emb  # (N_valid, 1024)
                proj_valid = self.shared_proj(he_plus_t)      # (N_valid, proj_dim)

                kv = torch.zeros(
                    (sub_he.shape[0], sub_he.shape[1], self.proj_dim),
                    device=z_index.device,
                    dtype=proj_valid.dtype,
                )
                kv[valid_b, valid_t] = proj_valid

                q = sub_pidx.unsqueeze(1).to(dtype=kv.dtype)
                key_padding_mask = ~sub_hm

                attn_out, _ = self.cross_attn(
                    query=q,
                    key=kv,
                    value=kv,
                    key_padding_mask=key_padding_mask,
                    need_weights=False,
                )
                hist_context[has_hist] = attn_out.squeeze(1).to(dtype=hist_context.dtype)

        return proj_index, hist_context

    def forward(
        self,
        z_index: torch.Tensor,
        z_history: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
        hist_count_z: torch.Tensor,
    ) -> torch.Tensor:
        proj_index, hist_context = self.compute_projected_and_context(z_index, z_history, hist_days, hist_mask)
        fused = torch.cat([proj_index, hist_context, hist_count_z.unsqueeze(-1).to(dtype=proj_index.dtype)], dim=1)
        return self.classifier(fused).squeeze(-1)


def run_architecture_sanity_check(proj_dim: int, attn_num_heads: int = 8, attn_dropout: float = 0.1) -> Dict[str, Any]:
    """Verify H0 zero-context bypass, all-zero batch skip, and padding-mask invariance before training."""
    torch.manual_seed(42)
    m = ProjectedM6CrossAttentionHead(
        proj_dim=proj_dim,
        attn_num_heads=attn_num_heads,
        attn_dropout=0.0,
        classifier_dropout=0.0,
    )
    m.eval()

    # Mixed batch H = [0, 1, 2, 3, 4, 5]
    bsz, max_k = 6, 5
    zi = torch.randn(bsz, 1024)
    zh = torch.randn(bsz, max_k, 1024)
    hd = torch.zeros(bsz, max_k)
    hm = torch.zeros(bsz, max_k, dtype=torch.bool)
    cz = torch.randn(bsz)
    for i, k in enumerate([0, 1, 2, 3, 4, 5]):
        if k > 0:
            hm[i, :k] = True
            hd[i, :k] = torch.linspace(250.0, 5.0, k)

    zh_p = zh.clone(); hd_p = hd.clone()
    for i, k in enumerate([0, 1, 2, 3, 4, 5]):
        if k < max_k:
            zh_p[i, k:] = 999.0
            hd_p[i, k:] = 999.0

    with torch.no_grad():
        _, ctx = m.compute_projected_and_context(zi, zh, hd, hm)
        la = m(zi, zh, hd, hm, cz)
        lb = m(zi, zh_p, hd_p, hm, cz)
    h0_abs = float(ctx[0].abs().max().item())
    pad_diff = float((la - lb).abs().max().item())
    assert h0_abs == 0.0 and pad_diff == 0.0 and torch.isfinite(la).all()

    # All-zero batch skip check
    called = {"attn": False}
    hk = m.cross_attn.register_forward_hook(lambda mod, inp, out: called.__setitem__("attn", True))
    with torch.no_grad():
        _, ctx0 = m.compute_projected_and_context(zi[:2], zh[:2], torch.zeros(2, 5), torch.zeros(2, 5, dtype=torch.bool))
    hk.remove()
    assert (not called["attn"]) and float(ctx0.abs().max().item()) == 0.0

    # Parameter count for actual requested dropout
    m_real = ProjectedM6CrossAttentionHead(proj_dim=proj_dim, attn_num_heads=attn_num_heads, attn_dropout=attn_dropout)
    trainable = sum(p.numel() for p in m_real.parameters() if p.requires_grad)
    return {
        "proj_dim": proj_dim,
        "attn_num_heads": attn_num_heads,
        "dim_per_head": proj_dim // attn_num_heads,
        "trainable_params": trainable,
        "h0_ctx_max_abs": h0_abs,
        "padded_perturbation_diff": pad_diff,
        "all_zero_batch_attn_skipped": not called["attn"],
    }
