"""
Exp #8C: Gated Residual Cross-Attention Historical ECG Model.

Architecture:
  1. Shared 1D ResNet-18 Encoder + Original Baseline #2 Classifier Head:
     - Reuses `resnet18_1d` untouched, retaining its original `head` (`Dropout(0.2) -> Linear(512, 1)`).
     - Loads 100% of Baseline #2 `best_model.pt` weights (`strict=True`, backbone + `head.*`).
     - `index_logit = encoder.head(h_idx)` preserves the exact Baseline #2 index-only prediction.
  2. Relative-Time Embedding + 4-Head Index-Conditioned Cross-Attention (identical to Exp #7):
     - Only real ECGs (index + valid historical ECGs) ever enter the shared encoder.
     - `log1p(days_before_index) -> Linear(1, 128) -> ReLU -> Linear(128, 512)` added to valid historical embeddings.
     - Query: index embedding `(B_has, 1, 512)`; Key/Value: time-enriched historical embeddings `(B_has, 3, 512)`.
  3. Residual Historical Prediction Branch & Learnable Scalar Gate `alpha`:
     - `history_head`: `Linear(512, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)` -> `delta_logit_history`.
     - For 0-history patients, `hist_context` is zero AND `delta_logit_history` is explicitly masked to `0.0`
       so `history_head` biases never shift 0-history predictions for any value of `alpha`.
     - `final_logit = index_logit + alpha * delta_logit_history`, with `alpha` initialized to `0.0`.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple

import torch
import torch.nn as nn

from src.models.historical_model import sha256_file
from src.models.resnet1d import resnet18_1d


class GatedResidualHistoricalECGModel(nn.Module):
    """Shared ResNet-18 (with Baseline #2 head) + Gated Residual Historical Cross-Attention."""

    def __init__(
        self,
        in_channels: int = 12,
        base_filters: int = 64,
        kernel_size: int = 7,
        index_head_dropout: float = 0.2,
        time_hidden_dim: int = 128,
        attn_num_heads: int = 4,
        attn_dropout: float = 0.1,
        history_hidden_dim: int = 256,
        history_dropout: float = 0.3,
        alpha_init: float = 0.0,
    ) -> None:
        super().__init__()
        # Keep the exact Baseline #2 resnet18_1d backbone + original classification head
        self.encoder = resnet18_1d(
            in_channels=in_channels,
            base_filters=base_filters,
            kernel_size=kernel_size,
            dropout=index_head_dropout,
            num_classes=1,
            pool_type="avg",
        )
        self.embed_dim = base_filters * 8  # 512 for base_filters=64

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
        self.history_head = nn.Sequential(
            nn.Linear(self.embed_dim, history_hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=history_dropout),
            nn.Linear(history_hidden_dim, 1),
        )
        self.alpha = nn.Parameter(torch.full((1,), float(alpha_init), dtype=torch.float32))

    def encode_ecgs(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `(N, 12, 5000)` real ECG waveforms into `(N, 512)` GAP embeddings."""
        h = self.encoder.stem(x)
        h = self.encoder.layer1(h)
        h = self.encoder.layer2(h)
        h = self.encoder.layer3(h)
        h = self.encoder.layer4(h)
        return self.encoder.avgpool(h).flatten(1)

    def load_baseline_full_weights(self, ckpt_path: str) -> Dict[str, Any]:
        """
        Load ALL pretrained weights (backbone + original classifier `head.*`) from
        Baseline #2 `best_model.pt` with `strict=True`.
        """
        ckpt_path = os.path.abspath(ckpt_path)
        if not os.path.isfile(ckpt_path):
            raise FileNotFoundError(f"Baseline checkpoint not found: {ckpt_path}")

        ckpt_sha256 = sha256_file(ckpt_path)
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        src_state = ckpt["model_state_dict"]

        load_result = self.encoder.load_state_dict(src_state, strict=True)
        if load_result.missing_keys or load_result.unexpected_keys:
            raise RuntimeError(
                f"Full Baseline #2 weight loading mismatch: missing={load_result.missing_keys}, "
                f"unexpected={load_result.unexpected_keys}"
            )

        for p in self.encoder.parameters():
            p.requires_grad = True

        head_keys = sorted([k for k in src_state.keys() if k.startswith("head.")])
        return {
            "checkpoint_path": ckpt_path,
            "checkpoint_sha256": ckpt_sha256,
            "checkpoint_epoch": ckpt.get("epoch"),
            "loaded_tensor_count": len(src_state),
            "loaded_head_keys": head_keys,
            "missing_keys": list(load_result.missing_keys),
            "unexpected_keys": list(load_result.unexpected_keys),
        }

    def forward_with_components(
        self,
        index_waveform: torch.Tensor,
        hist_waveforms: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
          final_logit:         `(B,)` float tensor
          index_logit:         `(B,)` float tensor from Baseline #2 head
          delta_logit_history: `(B,)` float tensor (strictly 0.0 for 0-history patients)
          hist_context:        `(B, 512)` float tensor (strictly 0.0 for 0-history patients)
        """
        bsz = int(index_waveform.shape[0])
        max_hist = int(hist_waveforms.shape[1])
        valid_b, valid_t = torch.nonzero(hist_mask, as_tuple=True)

        # Encode ONLY real ECGs (index + valid historical ECGs)
        if valid_b.numel() > 0:
            valid_hist_x = hist_waveforms[valid_b, valid_t]
            all_real_x = torch.cat([index_waveform, valid_hist_x], dim=0)
            all_emb = self.encode_ecgs(all_real_x)
            h_idx = all_emb[:bsz]
            h_valid_hist = all_emb[bsz:]
        else:
            h_idx = self.encode_ecgs(index_waveform)
            h_valid_hist = None

        # Baseline #2 index-only logit
        index_logit = self.encoder.head(h_idx).squeeze(-1)

        hist_context = torch.zeros(
            (bsz, self.embed_dim), device=h_idx.device, dtype=h_idx.dtype
        )
        delta_logit_history = torch.zeros(
            (bsz,), device=index_logit.device, dtype=index_logit.dtype
        )

        if valid_b.numel() > 0 and h_valid_hist is not None:
            days_valid = hist_days[valid_b, valid_t].clamp(min=0.0)
            t_in = torch.log1p(days_valid).unsqueeze(-1).to(dtype=h_valid_hist.dtype)
            t_emb = self.time_mlp(t_in)
            h_valid_enriched = h_valid_hist + t_emb

            kv = torch.zeros(
                (bsz, max_hist, self.embed_dim),
                device=h_idx.device,
                dtype=h_valid_enriched.dtype,
            )
            kv[valid_b, valid_t] = h_valid_enriched

            has_hist = hist_mask.any(dim=1)
            q_sub = h_idx[has_hist].unsqueeze(1).to(dtype=kv.dtype)
            kv_sub = kv[has_hist]
            key_padding_mask = ~hist_mask[has_hist]

            attn_out, _ = self.cross_attn(
                query=q_sub,
                key=kv_sub,
                value=kv_sub,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            ctx_has = attn_out.squeeze(1).to(dtype=hist_context.dtype)
            hist_context[has_hist] = ctx_has

            # Apply history_head ONLY to patients with >= 1 historical ECG so 0-history patients
            # strictly keep delta_logit_history == 0.0 (zero bias shift for any alpha).
            delta_has = self.history_head(ctx_has).squeeze(-1).to(dtype=delta_logit_history.dtype)
            delta_logit_history[has_hist] = delta_has

        alpha_cast = self.alpha.to(device=index_logit.device, dtype=index_logit.dtype)
        final_logit = index_logit + alpha_cast * delta_logit_history
        return final_logit, index_logit, delta_logit_history, hist_context

    def forward(
        self,
        index_waveform: torch.Tensor,
        hist_waveforms: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        final_logit, _, _, _ = self.forward_with_components(
            index_waveform=index_waveform,
            hist_waveforms=hist_waveforms,
            hist_days=hist_days,
            hist_mask=hist_mask,
        )
        return final_logit


def build_gated_historical_model(model_cfg: Dict[str, Any]) -> GatedResidualHistoricalECGModel:
    arch = model_cfg.get("architecture", "gated_residual_historical_resnet18")
    if arch != "gated_residual_historical_resnet18":
        raise ValueError(
            f"Unsupported gated historical architecture '{arch}'. "
            "Expected 'gated_residual_historical_resnet18'."
        )
    return GatedResidualHistoricalECGModel(
        in_channels=int(model_cfg.get("in_channels", 12)),
        base_filters=int(model_cfg.get("base_filters", 64)),
        kernel_size=int(model_cfg.get("kernel_size", 7)),
        index_head_dropout=float(model_cfg.get("index_head_dropout", 0.2)),
        time_hidden_dim=int(model_cfg.get("time_hidden_dim", 128)),
        attn_num_heads=int(model_cfg.get("attn_num_heads", 4)),
        attn_dropout=float(model_cfg.get("attn_dropout", 0.1)),
        history_hidden_dim=int(model_cfg.get("history_hidden_dim", 256)),
        history_dropout=float(model_cfg.get("history_dropout", 0.3)),
        alpha_init=float(model_cfg.get("alpha_init", 0.0)),
    )
