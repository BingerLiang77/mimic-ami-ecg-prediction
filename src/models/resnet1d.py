"""
1D ResNet-18 Baseline Architecture for 12-Lead 500 Hz ECG Waveforms `(B, 12, 5000)`.
"""

from __future__ import annotations

from typing import Dict, Any, Sequence
import torch
import torch.nn as nn


class SEBlock1D(nn.Module):
    """Standard Squeeze-and-Excitation block for 1D feature maps `(B, C, L)`."""

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid_channels = max(channels // reduction, 1)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, mid_channels),
            nn.ReLU(inplace=True),
            nn.Linear(mid_channels, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.squeeze(x).flatten(1)
        w = self.excitation(w).unsqueeze(-1)
        return x * w


class BasicBlock1D(nn.Module):
    expansion: int = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        kernel_size: int = 7,
        downsample: nn.Module | None = None,
        use_se: bool = False,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(
            in_planes, planes, kernel_size=kernel_size, stride=stride, padding=pad, bias=False
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(
            planes, planes, kernel_size=kernel_size, stride=1, padding=pad, bias=False
        )
        self.bn2 = nn.BatchNorm1d(planes)
        self.se = SEBlock1D(planes, reduction=se_reduction) if use_se else None
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.se is not None:
            out = self.se(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out = self.relu(out + identity)
        return out


class ResNet1D(nn.Module):
    """
    1D Residual Network for multi-lead ECG classification.
    Input shape:  `(batch_size, in_channels, seq_len)` -> default `(B, 12, 5000)`
    Output shape: `(batch_size,)` raw logits when `num_classes == 1`, else `(B, num_classes)`
    """

    def __init__(
        self,
        layers: Sequence[int] = (2, 2, 2, 2),
        in_channels: int = 12,
        base_filters: int = 64,
        kernel_size: int = 7,
        stem_kernel_size: int = 15,
        dropout: float = 0.2,
        num_classes: int = 1,
        pool_type: str = "avg",
        use_se: bool = False,
        se_reduction: int = 16,
    ) -> None:
        super().__init__()
        if pool_type not in ("avg", "avgmax"):
            raise ValueError("pool_type must be 'avg' or 'avgmax'.")

        self.in_planes = base_filters
        self.num_classes = num_classes
        self.pool_type = pool_type
        self.use_se = bool(use_se)
        self.se_reduction = int(se_reduction)

        self.stem = nn.Sequential(
            nn.Conv1d(
                in_channels,
                base_filters,
                kernel_size=stem_kernel_size,
                stride=2,
                padding=stem_kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(base_filters),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

        self.layer1 = self._make_layer(base_filters, layers[0], stride=1, kernel_size=kernel_size)
        self.layer2 = self._make_layer(base_filters * 2, layers[1], stride=2, kernel_size=kernel_size)
        self.layer3 = self._make_layer(base_filters * 4, layers[2], stride=2, kernel_size=kernel_size)
        self.layer4 = self._make_layer(base_filters * 8, layers[3], stride=2, kernel_size=kernel_size)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.maxpool = nn.AdaptiveMaxPool1d(1)
        feat_dim = base_filters * 8 * (2 if pool_type == "avgmax" else 1)

        self.head = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(feat_dim, num_classes),
        )
        self._init_weights()

    def _make_layer(
        self, planes: int, num_blocks: int, stride: int, kernel_size: int
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.in_planes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.in_planes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )

        blocks = [
            BasicBlock1D(
                self.in_planes,
                planes,
                stride=stride,
                kernel_size=kernel_size,
                downsample=downsample,
                use_se=self.use_se,
                se_reduction=self.se_reduction,
            )
        ]
        self.in_planes = planes
        for _ in range(1, num_blocks):
            blocks.append(
                BasicBlock1D(
                    self.in_planes,
                    planes,
                    stride=1,
                    kernel_size=kernel_size,
                    use_se=self.use_se,
                    se_reduction=self.se_reduction,
                )
            )
        return nn.Sequential(*blocks)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if self.pool_type == "avgmax":
            feat = torch.cat([self.avgpool(x).flatten(1), self.maxpool(x).flatten(1)], dim=1)
        else:
            feat = self.avgpool(x).flatten(1)

        logits = self.head(feat)
        if self.num_classes == 1:
            return logits.squeeze(-1)
        return logits


def resnet18_1d(
    in_channels: int = 12,
    base_filters: int = 64,
    kernel_size: int = 7,
    dropout: float = 0.2,
    num_classes: int = 1,
    pool_type: str = "avg",
) -> ResNet1D:
    return ResNet1D(
        layers=(2, 2, 2, 2),
        in_channels=in_channels,
        base_filters=base_filters,
        kernel_size=kernel_size,
        dropout=dropout,
        num_classes=num_classes,
        pool_type=pool_type,
    )


def resnet34_1d(
    in_channels: int = 12,
    base_filters: int = 64,
    kernel_size: int = 7,
    dropout: float = 0.2,
    num_classes: int = 1,
    pool_type: str = "avg",
) -> ResNet1D:
    return ResNet1D(
        layers=(3, 4, 6, 3),
        in_channels=in_channels,
        base_filters=base_filters,
        kernel_size=kernel_size,
        dropout=dropout,
        num_classes=num_classes,
        pool_type=pool_type,
    )


def se_resnet18_1d(
    in_channels: int = 12,
    base_filters: int = 64,
    kernel_size: int = 7,
    dropout: float = 0.2,
    num_classes: int = 1,
    pool_type: str = "avg",
    se_reduction: int = 16,
) -> ResNet1D:
    return ResNet1D(
        layers=(2, 2, 2, 2),
        in_channels=in_channels,
        base_filters=base_filters,
        kernel_size=kernel_size,
        dropout=dropout,
        num_classes=num_classes,
        pool_type=pool_type,
        use_se=True,
        se_reduction=se_reduction,
    )


def build_model(model_cfg: Dict[str, Any]) -> nn.Module:
    arch = model_cfg.get("architecture", "resnet18_1d")
    common_kwargs = dict(
        in_channels=int(model_cfg.get("in_channels", 12)),
        base_filters=int(model_cfg.get("base_filters", 64)),
        kernel_size=int(model_cfg.get("kernel_size", 7)),
        dropout=float(model_cfg.get("dropout", 0.2)),
        num_classes=int(model_cfg.get("num_classes", 1)),
        pool_type=str(model_cfg.get("pool_type", "avg")),
    )
    if arch == "resnet18_1d":
        return resnet18_1d(**common_kwargs)
    if arch == "resnet34_1d":
        return resnet34_1d(**common_kwargs)
    if arch == "se_resnet18_1d":
        return se_resnet18_1d(**common_kwargs, se_reduction=int(model_cfg.get("se_reduction", 16)))
    raise ValueError(
        f"Unsupported architecture '{arch}'. Expected one of ['resnet18_1d', 'resnet34_1d', 'se_resnet18_1d']."
    )
