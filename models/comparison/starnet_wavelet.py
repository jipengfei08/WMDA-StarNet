"""WMDA-StarNet variants that replace only the WCA wavelet function."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
from timm.layers import DropPath, trunc_normal_

from models.attention.MSA import MultiScaleSpatialAtt
from models.base.layers import ConvBN
from models.comparison.wavelet import get_wavelet


class WaveletChannelAttention(nn.Module):
    def __init__(self, channels, wavelet_type, ratio=4, kernel_size=None):
        super().__init__()
        reduced_channels = channels // ratio
        if kernel_size is None:
            gamma, offset = 2, 1
            value = int(abs(math.log2(channels) + offset) / gamma)
            kernel_size = value * 2 + 1
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.channel_conv = nn.Conv1d(
            1, 1, kernel_size, padding=(kernel_size - 1) // 2, bias=False
        )
        self.reduce = nn.Conv2d(channels, reduced_channels, 1, bias=False)
        self.wavelet = get_wavelet(wavelet_type, reduced_channels)
        self.norm = nn.BatchNorm2d(reduced_channels)
        self.expand = nn.Conv2d(reduced_channels, channels, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        weights = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        weights = self.channel_conv(weights).transpose(-1, -2).unsqueeze(-1)
        weights = self.reduce(weights)
        weights = self.wavelet(weights)
        weights = self.norm(weights)
        weights = self.sigmoid(self.expand(weights))
        return x * weights


class WaveletStarBlock(nn.Module):
    def __init__(self, dim, wavelet_type, mlp_ratio=3, drop_path=0.0):
        super().__init__()
        self.dwconv = ConvBN(dim, dim, 7, 1, 3, groups=dim, with_bn=True)
        self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
        self.dwconv2 = ConvBN(dim, dim, 7, 1, 3, groups=dim, with_bn=False)
        self.act = nn.ReLU6()
        self.wca = WaveletChannelAttention(dim, wavelet_type=wavelet_type, ratio=4)
        self.msa = MultiScaleSpatialAtt()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.act(self.f1(x)) * self.f2(x)
        x = self.dwconv2(self.g(x))
        x = self.msa(self.wca(x))
        return residual + self.drop_path(x)


class WaveletStarNet(nn.Module):
    def __init__(
        self,
        wavelet_type,
        base_dim=24,
        depths=(1, 2, 4, 2),
        mlp_ratio=3,
        drop_path_rate=0.0,
        num_classes=1000,
    ):
        super().__init__()
        self.in_channel = 32
        self.stem = nn.Sequential(ConvBN(3, 32, 3, 2, 1), nn.ReLU6())
        drop_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.stages = nn.ModuleList()
        cursor = 0
        for stage_index, depth in enumerate(depths):
            stage_dim = base_dim * 2**stage_index
            downsample = ConvBN(self.in_channel, stage_dim, 3, 2, 1)
            self.in_channel = stage_dim
            blocks = [
                WaveletStarBlock(
                    stage_dim,
                    wavelet_type,
                    mlp_ratio=mlp_ratio,
                    drop_path=drop_rates[cursor + block_index],
                )
                for block_index in range(depth)
            ]
            cursor += depth
            self.stages.append(nn.Sequential(downsample, *blocks))
        self.norm = nn.BatchNorm2d(self.in_channel)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(self.in_channel, num_classes)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Conv2d)):
            trunc_normal_(module.weight, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.constant_(module.bias, 0)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)
            if module.weight is not None:
                nn.init.constant_(module.weight, 1.0)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        return self.head(torch.flatten(self.avgpool(self.norm(x)), 1))


def build_wavelet_starnet(wavelet_type, num_classes):
    return WaveletStarNet(wavelet_type=wavelet_type, num_classes=num_classes)


__all__ = ["WaveletChannelAttention", "WaveletStarNet", "build_wavelet_starnet"]
