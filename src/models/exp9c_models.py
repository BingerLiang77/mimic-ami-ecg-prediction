"""
Exp #9C: Count-Matched Historical Waveform Ablation Models.

Two architecture-matched models whose ONLY intended difference is whether real
historical ECG waveforms generate the 512-d historical context:

  - Model A (`CountMatchedZeroContextModel`):
      * Index ECG -> shared ResNet-18 encoder -> 512-d embedding.
      * Historical context = fixed 512-d zero vector (NO historical waveform loading/encoding).
      * Concatenates `[index_embedding (512), zero_context (512), standardized_count (1)]` (1025-d).
      * Classifier: `Linear(1025, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`.

  - Model B (`CountMatchedHistoricalWaveformModel`):
      * Index ECG + up to 3 real historical ECGs -> shared ResNet-18 encoder -> 512-d embeddings.
      * Exact Exp #8A relative-time MLP (`log1p(days) -> 128 -> 512`) + 4-head Cross-Attention
        with padding mask and 0-history zero-context bypass.
      * Concatenates `[index_embedding (512), historical_context (512), standardized_count (1)]` (1025-d).
      * Identical classifier: `Linear(1025, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)`.
"""

from __future__ import annotations

import os
from typing import Any, Dict

import torch
import torch.nn as nn

from src.models.historical_model import sha256_file
from src.models.resnet1d import resnet18_1d


def _load_baseline_encoder(encoder: nn.Module, ckpt_path: str) -> Dict[str, Any]:
    ckpt_path = os.path.abspath(ckpt_path)
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Baseline checkpoint not found: {ckpt_path}")

    ckpt_sha256 = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    src_state = ckpt["model_state_dict"]

    excluded_head_keys = sorted([k for k in src_state.keys() if k.startswith("head.")])
    encoder_state = {k: v for k, v in src_state.items() if not k.startswith("head.")}

    load_result = encoder.load_state_dict(encoder_state, strict=True)
    if load_result.missing_keys or load_result.unexpected_keys:
        raise RuntimeError(
            f"Encoder weight loading mismatch: missing={load_result.missing_keys}, "
            f"unexpected={load_result.unexpected_keys}"
        )

    for p in encoder.parameters():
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


def _build_classifier_1025(embed_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(embed_dim * 2 + 1, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(p=dropout),
        nn.Linear(hidden_dim, 1),
    )


class CountMatchedZeroContextModel(nn.Module):
    """Exp #9C Model A: Index ECG + Fixed Zero Context (512-d) + Standardized Count (1-d)."""

    def __init__(
        self,
        in_channels: int = 12,
        base_filters: int = 64,
        kernel_size: int = 7,
        classifier_hidden_dim: int = 256,
        classifier_dropout: float = 0.3,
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
        self.embed_dim = base_filters * 8  # 512
        self.classifier = _build_classifier_1025(self.embed_dim, classifier_hidden_dim, classifier_dropout)

    def encode_ecgs(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder.stem(x)
        h = self.encoder.layer1(h)
        h = self.encoder.layer2(h)
        h = self.encoder.layer3(h)
        h = self.encoder.layer4(h)
        return self.encoder.avgpool(h).flatten(1)

    def load_baseline_encoder_weights(self, ckpt_path: str) -> Dict[str, Any]:
        return _load_baseline_encoder(self.encoder, ckpt_path)

    def forward(self, waveform: torch.Tensor, count_feature: torch.Tensor) -> torch.Tensor:
        """
        Args:
          waveform:      `(B, 12, 5000)` index ECG only.
          count_feature: `(B,)` standardized `log1p(historical_ecg_count_12m)`.
        Returns:
          logits: `(B,)`
        """
        h_idx = self.encode_ecgs(waveform)
        zero_context = torch.zeros(
            (h_idx.shape[0], self.embed_dim), device=h_idx.device, dtype=h_idx.dtype
        )
        c = count_feature.view(-1, 1).to(device=h_idx.device, dtype=h_idx.dtype)
        fused = torch.cat([h_idx, zero_context, c], dim=1)  # (B, 1025)
        return self.classifier(fused).squeeze(-1)


class CountMatchedHistoricalWaveformModel(nn.Module):
    """Exp #9C Model B: Index ECG + Exp #8A Historical Cross-Attention Context (512-d) + Standardized Count (1-d)."""

    def __init__(
        self,
        in_channels: int = 12,
        base_filters: int = 64,
        kernel_size: int = 7,
        time_hidden_dim: int = 128,
        attn_num_heads: int = 4,
        attn_dropout: float = 0.1,
        classifier_hidden_dim: int = 256,
        classifier_dropout: float = 0.3,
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
        self.embed_dim = base_filters * 8  # 512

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
        self.classifier = _build_classifier_1025(self.embed_dim, classifier_hidden_dim, classifier_dropout)

    def encode_ecgs(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder.stem(x)
        h = self.encoder.layer1(h)
        h = self.encoder.layer2(h)
        h = self.encoder.layer3(h)
        h = self.encoder.layer4(h)
        return self.encoder.avgpool(h).flatten(1)

    def load_baseline_encoder_weights(self, ckpt_path: str) -> Dict[str, Any]:
        return _load_baseline_encoder(self.encoder, ckpt_path)

    def forward(
        self,
        index_waveform: torch.Tensor,
        hist_waveforms: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
        count_feature: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          index_waveform: `(B, 12, 5000)` float32
          hist_waveforms: `(B, 3, 12, 5000)` float32 (padded slots never enter encoder)
          hist_days:      `(B, 3)` float32
          hist_mask:      `(B, 3)` bool (`True` = real historical ECG, `False` = padded)
          count_feature:  `(B,)` standardized `log1p(historical_ecg_count_12m)`
        Returns:
          logits: `(B,)`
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

        hist_context = torch.zeros(
            (bsz, self.embed_dim), device=h_idx.device, dtype=h_idx.dtype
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
            hist_context[has_hist] = attn_out.squeeze(1).to(dtype=hist_context.dtype)

        c = count_feature.view(-1, 1).to(device=h_idx.device, dtype=h_idx.dtype)
        fused = torch.cat([h_idx, hist_context, c], dim=1)  # (B, 1025)
        return self.classifier(fused).squeeze(-1)


def build_exp9c_model(variant: str, model_cfg: Dict[str, Any]) -> nn.Module:
    if variant == "model_a":
        return CountMatchedZeroContextModel(
            in_channels=int(model_cfg.get("in_channels", 12)),
            base_filters=int(model_cfg.get("base_filters", 64)),
            kernel_size=int(model_cfg.get("kernel_size", 7)),
            classifier_hidden_dim=int(model_cfg.get("classifier_hidden_dim", 256)),
            classifier_dropout=float(model_cfg.get("classifier_dropout", 0.3)),
        )
    if variant == "model_b":
        return CountMatchedHistoricalWaveformModel(
            in_channels=int(model_cfg.get("in_channels", 12)),
            base_filters=int(model_cfg.get("base_filters", 64)),
            kernel_size=int(model_cfg.get("kernel_size", 7)),
            time_hidden_dim=int(model_cfg.get("time_hidden_dim", 128)),
            attn_num_heads=int(model_cfg.get("attn_num_heads", 4)),
            attn_dropout=float(model_cfg.get("attn_dropout", 0.1)),
            classifier_hidden_dim=int(model_cfg.get("classifier_hidden_dim", 256)),
            classifier_dropout=float(model_cfg.get("classifier_dropout", 0.3)),
        )
    raise ValueError(f"Unsupported Exp #9C variant '{variant}'. Expected 'model_a' or 'model_b'.")
