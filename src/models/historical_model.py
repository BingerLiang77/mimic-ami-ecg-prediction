"""
Historical ECG Model:
  Shared 1D ResNet-18 Encoder + Relative-Time Embedding + Index-Conditioned Cross-Attention.

Architecture:
  1. Shared Encoder: existing `resnet18_1d` backbone (classification head removed) -> 512-d GAP embedding.
     All parameters end-to-end trainable; initialized from Baseline #2 `best_model.pt` encoder weights.
     Only real ECGs (index + valid historical ECGs) ever enter the encoder; padding never enters the encoder.
  2. Relative-Time Embedding: `log1p(days_before_index)` -> `Linear(1, 128) -> ReLU -> Linear(128, 512)`,
     added to each valid historical ECG embedding (`h_hist_time = h_hist + time_embedding`).
  3. Index-Conditioned Cross-Attention (ECG-level, batch_first=True):
     - Query: index embedding `(B, 1, 512)`
     - Key / Value: time-enriched historical embeddings `(B, 3, 512)`
     - `MultiheadAttention(embed_dim=512, num_heads=4, dropout=0.1, batch_first=True)`
     - Patients with `history_count == 0` bypass attention and receive a 512-d zero context vector.
  4. Fusion & Classifier:
     `concat(index_embedding, historical_context)` (1024-d)
     -> `Linear(1024, 256) -> ReLU -> Dropout(0.3) -> Linear(256, 1)` -> `(B,)` logits.
"""

from __future__ import annotations

import hashlib
import os
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.models.resnet1d import resnet18_1d


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HistoricalCrossAttentionECGModel(nn.Module):
    """Shared ResNet-18 + Relative-Time MLP + Index-Conditioned Cross-Attention."""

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
        # Reuse existing resnet18_1d without modifying ResNet1D implementation; remove classification head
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

    def encode_ecgs(self, x: torch.Tensor) -> torch.Tensor:
        """Encode `(N, 12, 5000)` real ECG waveforms into `(N, 512)` GAP embeddings."""
        h = self.encoder.stem(x)
        h = self.encoder.layer1(h)
        h = self.encoder.layer2(h)
        h = self.encoder.layer3(h)
        h = self.encoder.layer4(h)
        return self.encoder.avgpool(h).flatten(1)

    def load_baseline_encoder_weights(self, ckpt_path: str) -> Dict[str, Any]:
        """
        Load pretrained backbone weights from a Baseline #2 `best_model.pt` checkpoint.
        Strictly excludes `head.*` keys and verifies exact 100% key match on the encoder.
        """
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

        # Ensure every encoder parameter remains trainable (end-to-end fine-tuning)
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

    def forward(
        self,
        index_waveform: torch.Tensor,
        hist_waveforms: torch.Tensor,
        hist_days: torch.Tensor,
        hist_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
          index_waveform: `(B, 12, 5000)` float32
          hist_waveforms: `(B, K, 12, 5000)` float32 (K=3; padded slots are ignored and never encoded)
          hist_days:      `(B, K)` float32 (`days_before_index` for valid slots, 0.0 for padded)
          hist_mask:      `(B, K)` bool (`True` = real historical ECG, `False` = padded)
        Returns:
          logits: `(B,)` float32
        """
        bsz = int(index_waveform.shape[0])
        max_hist = int(hist_waveforms.shape[1])
        valid_b, valid_t = torch.nonzero(hist_mask, as_tuple=True)

        # Encode ONLY real ECGs (index + valid historical ECGs) in one shared-encoder pass
        if valid_b.numel() > 0:
            valid_hist_x = hist_waveforms[valid_b, valid_t]  # (N_valid, 12, 5000)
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
            # Relative-time embedding on valid historical ECGs only
            days_valid = hist_days[valid_b, valid_t].clamp(min=0.0)
            t_in = torch.log1p(days_valid).unsqueeze(-1).to(dtype=h_valid_hist.dtype)
            t_emb = self.time_mlp(t_in)
            h_valid_enriched = h_valid_hist + t_emb

            # Scatter time-enriched historical embeddings into (B, K, 512)
            kv = torch.zeros(
                (bsz, max_hist, self.embed_dim),
                device=h_idx.device,
                dtype=h_valid_enriched.dtype,
            )
            kv[valid_b, valid_t] = h_valid_enriched

            # Execute Cross-Attention ONLY on patients with >= 1 real historical ECG
            has_hist = hist_mask.any(dim=1)
            q_sub = h_idx[has_hist].unsqueeze(1).to(dtype=kv.dtype)  # (B_has, 1, 512)
            kv_sub = kv[has_hist]                                    # (B_has, K, 512)
            key_padding_mask = ~hist_mask[has_hist]                  # True = ignore padded slot

            attn_out, _ = self.cross_attn(
                query=q_sub,
                key=kv_sub,
                value=kv_sub,
                key_padding_mask=key_padding_mask,
                need_weights=False,
            )
            hist_context[has_hist] = attn_out.squeeze(1).to(dtype=hist_context.dtype)

        fusion = torch.cat([h_idx, hist_context], dim=1)  # (B, 1024)
        logits = self.classifier(fusion).squeeze(-1)      # (B,)
        return logits


def build_historical_model(model_cfg: Dict[str, Any]) -> HistoricalCrossAttentionECGModel:
    arch = model_cfg.get("architecture", "historical_cross_attention_resnet18")
    if arch != "historical_cross_attention_resnet18":
        raise ValueError(
            f"Unsupported historical architecture '{arch}'. "
            "Expected 'historical_cross_attention_resnet18'."
        )
    return HistoricalCrossAttentionECGModel(
        in_channels=int(model_cfg.get("in_channels", 12)),
        base_filters=int(model_cfg.get("base_filters", 64)),
        kernel_size=int(model_cfg.get("kernel_size", 7)),
        time_hidden_dim=int(model_cfg.get("time_hidden_dim", 128)),
        attn_num_heads=int(model_cfg.get("attn_num_heads", 4)),
        attn_dropout=float(model_cfg.get("attn_dropout", 0.1)),
        classifier_hidden_dim=int(model_cfg.get("classifier_hidden_dim", 256)),
        classifier_dropout=float(model_cfg.get("classifier_dropout", 0.3)),
    )
