"""
Independent ECGFounder 12-lead Net1D backbone and AMI binary classification interface.

Architecture faithfully matches PKUDigitalHealth/ECGFounder (`net1d.py`, `finetune_model.py`,
commit 04edac702b61c91face519774ddcc0cd712fef23):
  - in_channels = 12
  - base_filters = 64, ratio = 1
  - filter_list = [64, 160, 160, 400, 400, 1024, 1024]
  - m_blocks_list = [2, 2, 2, 3, 3, 4, 4]
  - kernel_size = 16, stride = 2, groups_width = 16
  - use_bn = False, use_do = False
  - Final global average pooled embedding dimension = 1024 (NOT 512)

Provides:
  - Mode A (`linear_probe`): freezes entire pretrained backbone; only binary `ami_head` updates.
  - Mode B (`full_finetune`): unfreezes all active backbone layers + `ami_head`
    (unused BN submodules remain frozen when `use_bn=False` so AdamW has zero dead params).
"""

from __future__ import annotations

from typing import Dict, List, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

ECGFOUNDER_12LEAD_CONFIG: Dict[str, object] = {
    "in_channels": 12,
    "base_filters": 64,
    "ratio": 1,
    "filter_list": [64, 160, 160, 400, 400, 1024, 1024],
    "m_blocks_list": [2, 2, 2, 3, 3, 4, 4],
    "kernel_size": 16,
    "stride": 2,
    "groups_width": 16,
    "use_bn": False,
    "use_do": False,
    "embedding_dim": 1024,
    "pretrained_num_classes": 150,
}


class MyConv1dPadSame(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int, groups: int = 1):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.groups = groups
        self.conv = nn.Conv1d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            groups=groups,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dim = x.shape[-1]
        out_dim = (in_dim + self.stride - 1) // self.stride
        p = max(0, (out_dim - 1) * self.stride + self.kernel_size - in_dim)
        pad_left = p // 2
        pad_right = p - pad_left
        x = F.pad(x, (pad_left, pad_right), "constant", 0)
        return self.conv(x)


class MyMaxPool1dPadSame(nn.Module):
    def __init__(self, kernel_size: int):
        super().__init__()
        self.kernel_size = kernel_size
        self.max_pool = nn.MaxPool1d(kernel_size=kernel_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = max(0, self.kernel_size - 1)
        pad_left = p // 2
        pad_right = p - pad_left
        x = F.pad(x, (pad_left, pad_right), "constant", 0)
        return self.max_pool(x)


class Swish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(x)


class BasicBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ratio: int,
        kernel_size: int,
        stride: int,
        groups: int,
        downsample: bool,
        is_first_block: bool = False,
        use_bn: bool = False,
        use_do: bool = False,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.ratio = ratio
        self.kernel_size = kernel_size
        self.groups = groups
        self.downsample = downsample
        self.stride = stride if downsample else 1
        self.is_first_block = is_first_block
        self.use_bn = use_bn
        self.use_do = use_do
        self.middle_channels = int(out_channels * ratio)

        # Keep bn1/bn2/bn3 attributes for 100% state_dict key compatibility with official checkpoint
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.activation1 = Swish()
        self.do1 = nn.Dropout(p=0.5)
        self.conv1 = MyConv1dPadSame(in_channels, self.middle_channels, kernel_size=1, stride=1, groups=1)

        self.bn2 = nn.BatchNorm1d(self.middle_channels)
        self.activation2 = Swish()
        self.do2 = nn.Dropout(p=0.5)
        self.conv2 = MyConv1dPadSame(
            self.middle_channels, self.middle_channels, kernel_size=kernel_size, stride=self.stride, groups=groups
        )

        self.bn3 = nn.BatchNorm1d(self.middle_channels)
        self.activation3 = Swish()
        self.do3 = nn.Dropout(p=0.5)
        self.conv3 = MyConv1dPadSame(self.middle_channels, out_channels, kernel_size=1, stride=1, groups=1)

        r = 2
        self.se_fc1 = nn.Linear(out_channels, out_channels // r)
        self.se_fc2 = nn.Linear(out_channels // r, out_channels)
        self.se_activation = Swish()

        if self.downsample:
            self.max_pool = MyMaxPool1dPadSame(kernel_size=self.stride)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = x
        if not self.is_first_block:
            if self.use_bn:
                out = self.bn1(out)
            out = self.activation1(out)
            if self.use_do:
                out = self.do1(out)
        out = self.conv1(out)

        if self.use_bn:
            out = self.bn2(out)
        out = self.activation2(out)
        if self.use_do:
            out = self.do2(out)
        out = self.conv2(out)

        if self.use_bn:
            out = self.bn3(out)
        out = self.activation3(out)
        if self.use_do:
            out = self.do3(out)
        out = self.conv3(out)

        se = out.mean(-1)
        se = self.se_fc1(se)
        se = self.se_activation(se)
        se = self.se_fc2(se)
        se = torch.sigmoid(se)
        out = torch.einsum("abc,ab->abc", out, se)

        if self.downsample:
            identity = self.max_pool(identity)
        if self.out_channels != self.in_channels:
            identity = identity.transpose(-1, -2)
            ch1 = (self.out_channels - self.in_channels) // 2
            ch2 = self.out_channels - self.in_channels - ch1
            identity = F.pad(identity, (ch1, ch2), "constant", 0)
            identity = identity.transpose(-1, -2)

        out = out + identity
        return out


class BasicStage(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        ratio: int,
        kernel_size: int,
        stride: int,
        groups: int,
        i_stage: int,
        m_blocks: int,
        use_bn: bool = False,
        use_do: bool = False,
    ):
        super().__init__()
        self.block_list = nn.ModuleList()
        for i_block in range(m_blocks):
            is_first = (i_stage == 0 and i_block == 0)
            downsample = (i_block == 0)
            blk_stride = stride if downsample else 1
            blk_in = in_channels if i_block == 0 else out_channels
            self.block_list.append(
                BasicBlock(
                    in_channels=blk_in,
                    out_channels=out_channels,
                    ratio=ratio,
                    kernel_size=kernel_size,
                    stride=blk_stride,
                    groups=groups,
                    downsample=downsample,
                    is_first_block=is_first,
                    use_bn=use_bn,
                    use_do=use_do,
                )
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x
        for blk in self.block_list:
            out = blk(out)
        return out


class ECGFounderNet1D(nn.Module):
    """Exact official 12-lead ECGFounder backbone (without the 150-class `dense` head)."""

    def __init__(
        self,
        in_channels: int = 12,
        base_filters: int = 64,
        ratio: int = 1,
        filter_list: List[int] = None,
        m_blocks_list: List[int] = None,
        kernel_size: int = 16,
        stride: int = 2,
        groups_width: int = 16,
        use_bn: bool = False,
        use_do: bool = False,
    ):
        super().__init__()
        if filter_list is None:
            filter_list = [64, 160, 160, 400, 400, 1024, 1024]
        if m_blocks_list is None:
            m_blocks_list = [2, 2, 2, 3, 3, 4, 4]

        self.in_channels = in_channels
        self.base_filters = base_filters
        self.filter_list = list(filter_list)
        self.m_blocks_list = list(m_blocks_list)
        self.use_bn = use_bn
        self.use_do = use_do
        self.embedding_dim = int(self.filter_list[-1])

        self.first_conv = MyConv1dPadSame(in_channels, base_filters, kernel_size=kernel_size, stride=2)
        self.first_bn = nn.BatchNorm1d(base_filters)
        self.first_activation = Swish()

        self.stage_list = nn.ModuleList()
        cur_in = base_filters
        for i_stage, (out_ch, m_blk) in enumerate(zip(self.filter_list, self.m_blocks_list)):
            self.stage_list.append(
                BasicStage(
                    in_channels=cur_in,
                    out_channels=out_ch,
                    ratio=ratio,
                    kernel_size=kernel_size,
                    stride=stride,
                    groups=out_ch // groups_width,
                    i_stage=i_stage,
                    m_blocks=m_blk,
                    use_bn=use_bn,
                    use_do=use_do,
                )
            )
            cur_in = out_ch

    def forward_stages(self, x: torch.Tensor) -> Tuple[torch.Tensor, List[Tuple[str, Tuple[int, ...]]]]:
        """Forward through stem + all 7 stages, recording intermediate shapes."""
        shapes: List[Tuple[str, Tuple[int, ...]]] = [("input", tuple(x.shape))]
        out = self.first_conv(x)
        if self.use_bn:
            out = self.first_bn(out)
        out = self.first_activation(out)
        shapes.append(("first_conv", tuple(out.shape)))
        for idx, stage in enumerate(self.stage_list):
            out = stage(out)
            shapes.append((f"stage_{idx}", tuple(out.shape)))
        emb = out.mean(-1)
        shapes.append(("global_avg_pool_embedding", tuple(emb.shape)))
        return emb, shapes

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.first_conv(x)
        if self.use_bn:
            out = self.first_bn(out)
        out = self.first_activation(out)
        for stage in self.stage_list:
            out = stage(out)
        return out.mean(-1)  # (B, 1024)


class ECGFounderAMIBinaryModel(nn.Module):
    """
    Downstream Index-Only AMI Binary Classification model built on ECGFounder 12-lead backbone.
    - Removes original 150-class `dense` head.
    - Adds binary linear head `ami_head: Linear(1024, 1)` producing raw logits `[B, 1]` for BCEWithLogitsLoss.
    - Supports Mode A (`linear_probe`) and Mode B (`full_finetune`).
    """

    def __init__(self, mode: str = "linear_probe", head_dropout: float = 0.0):
        super().__init__()
        self.backbone = ECGFounderNet1D(
            in_channels=12,
            base_filters=64,
            ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            use_bn=False,
            use_do=False,
        )
        self.embedding_dim = self.backbone.embedding_dim  # 1024
        self.head_dropout = nn.Dropout(p=float(head_dropout)) if head_dropout > 0.0 else nn.Identity()
        self.ami_head = nn.Linear(self.embedding_dim, 1)
        self.mode = mode
        self.set_mode(mode)

    @staticmethod
    def _is_unused_bn_param(name: str, use_bn: bool) -> bool:
        if use_bn:
            return False
        return (".bn1." in name) or (".bn2." in name) or (".bn3." in name) or name.startswith("first_bn.")

    def set_mode(self, mode: str) -> None:
        if mode not in ("linear_probe", "full_finetune"):
            raise ValueError(f"Unsupported mode '{mode}'. Choose 'linear_probe' or 'full_finetune'.")
        self.mode = mode
        if mode == "linear_probe":
            for p in self.backbone.parameters():
                p.requires_grad = False
            for p in self.ami_head.parameters():
                p.requires_grad = True
        else:
            for name, p in self.backbone.named_parameters():
                p.requires_grad = not self._is_unused_bn_param(name, self.backbone.use_bn)
            for p in self.ami_head.parameters():
                p.requires_grad = True

    def parameter_summary(self) -> Dict[str, int]:
        bb_total = sum(p.numel() for p in self.backbone.parameters())
        bb_unused_bn = sum(
            p.numel() for n, p in self.backbone.named_parameters()
            if self._is_unused_bn_param(n, self.backbone.use_bn)
        )
        bb_active = bb_total - bb_unused_bn
        bb_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        head_total = sum(p.numel() for p in self.ami_head.parameters())
        head_trainable = sum(p.numel() for p in self.ami_head.parameters() if p.requires_grad)
        return {
            "mode": self.mode,
            "backbone_total_params": bb_total,
            "backbone_active_params": bb_active,
            "backbone_unused_bn_params": bb_unused_bn,
            "backbone_trainable_params": bb_trainable,
            "ami_head_total_params": head_total,
            "ami_head_trainable_params": head_trainable,
            "total_trainable_params": bb_trainable + head_trainable,
        }

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.mode == "linear_probe":
            with torch.no_grad():
                emb = self.backbone(x)
        else:
            emb = self.backbone(x)
        logits = self.ami_head(self.head_dropout(emb))  # (B, 1)
        if return_embedding:
            return logits, emb
        return logits


class ECGFounderMLPHead(nn.Module):
    """
    Modular 2-layer binary MLP classification head matching v2 Cohort B M1-MLP Control:
      Linear(in_dim=1024, hidden_dim=256) -> ReLU(inplace=True) -> Dropout(0.3) -> Linear(256, 1)
    Outputs a single raw binary logit [B, 1] for BCEWithLogitsLoss (no sigmoid).
    """

    def __init__(self, in_dim: int = 1024, hidden_dim: int = 256, dropout: float = 0.3):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden_dim = int(hidden_dim)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout),
            nn.Linear(self.hidden_dim, 1),
        )

    def forward(self, emb: torch.Tensor) -> torch.Tensor:
        return self.net(emb)  # (B, 1)


class ECGFounderAMIMLPModel(nn.Module):
    """
    Modular Index-ECG-only AMI model:
      Index ECG (B, 12, 5000) -> ECGFounderNet1D -> Global Avg Pool (B, 1024) -> MLP (B, 1)

    Supports both:
      - `frozen_backbone`: backbone frozen (`requires_grad=False`) AND kept in `eval()` even when
        `model.train()` is called; only `mlp_head` is trainable.
      - `full_finetune`: unfreezes all active backbone parameters + `mlp_head` (reusing identical
        architecture & checkpoint for the next stage).
    """

    def __init__(
        self,
        mode: str = "frozen_backbone",
        mlp_hidden_dim: int = 256,
        mlp_dropout: float = 0.3,
    ):
        super().__init__()
        self.backbone = ECGFounderNet1D(
            in_channels=12,
            base_filters=64,
            ratio=1,
            filter_list=[64, 160, 160, 400, 400, 1024, 1024],
            m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            use_bn=False,
            use_do=False,
        )
        self.embedding_dim = self.backbone.embedding_dim  # 1024
        self.mlp_head = ECGFounderMLPHead(
            in_dim=self.embedding_dim,
            hidden_dim=mlp_hidden_dim,
            dropout=mlp_dropout,
        )
        self.mode = mode
        self.set_mode(mode)

    @staticmethod
    def _is_unused_bn_param(name: str, use_bn: bool) -> bool:
        if use_bn:
            return False
        return (".bn1." in name) or (".bn2." in name) or (".bn3." in name) or name.startswith("first_bn.")

    @staticmethod
    def _is_stage5_or_stage6_param(name: str) -> bool:
        return name.startswith("stage_list.5.") or name.startswith("stage_list.6.")

    def set_mode(self, mode: str) -> None:
        if mode not in ("frozen_backbone", "partial_stage56", "full_finetune"):
            raise ValueError(
                f"Unsupported mode '{mode}'. Choose 'frozen_backbone', 'partial_stage56', or 'full_finetune'."
            )
        self.mode = mode
        if mode == "frozen_backbone":
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
            for p in self.mlp_head.parameters():
                p.requires_grad = True
        elif mode == "partial_stage56":
            for name, p in self.backbone.named_parameters():
                is_target = self._is_stage5_or_stage6_param(name)
                is_unused_bn = self._is_unused_bn_param(name, self.backbone.use_bn)
                p.requires_grad = bool(is_target and not is_unused_bn)
            # Keep lower frozen backbone in eval()
            self.backbone.first_conv.eval()
            self.backbone.first_bn.eval()
            for idx in range(5):
                self.backbone.stage_list[idx].eval()
            for p in self.mlp_head.parameters():
                p.requires_grad = True
        else:
            for name, p in self.backbone.named_parameters():
                p.requires_grad = not self._is_unused_bn_param(name, self.backbone.use_bn)
            for p in self.mlp_head.parameters():
                p.requires_grad = True

    def train(self, mode: bool = True) -> "ECGFounderAMIMLPModel":
        super().train(mode)
        if self.mode == "frozen_backbone":
            # Strictly keep frozen backbone in eval() even when model.train() is called
            self.backbone.eval()
        elif self.mode == "partial_stage56":
            # Strictly keep frozen lower backbone (first_conv + stage_0..4) in eval()
            self.backbone.first_conv.eval()
            self.backbone.first_bn.eval()
            for idx in range(5):
                self.backbone.stage_list[idx].eval()
        return self

    def parameter_summary(self) -> Dict[str, int]:
        bb_total = sum(p.numel() for p in self.backbone.parameters())
        bb_unused_bn = sum(
            p.numel() for n, p in self.backbone.named_parameters()
            if self._is_unused_bn_param(n, self.backbone.use_bn)
        )
        bb_active = bb_total - bb_unused_bn
        bb_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        head_total = sum(p.numel() for p in self.mlp_head.parameters())
        head_trainable = sum(p.numel() for p in self.mlp_head.parameters() if p.requires_grad)
        return {
            "mode": self.mode,
            "backbone_total_params": bb_total,
            "backbone_active_params": bb_active,
            "backbone_unused_bn_params": bb_unused_bn,
            "backbone_trainable_params": bb_trainable,
            "mlp_head_total_params": head_total,
            "mlp_head_trainable_params": head_trainable,
            "total_trainable_params": bb_trainable + head_trainable,
        }

    def forward(
        self,
        x: torch.Tensor,
        return_embedding: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if self.mode == "frozen_backbone":
            with torch.no_grad():
                emb = self.backbone(x)
        else:
            emb = self.backbone(x)
        logits = self.mlp_head(emb)  # (B, 1)
        if return_embedding:
            return logits, emb
        return logits

