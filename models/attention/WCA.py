"""
WCA: Wavelet Channel Attention (小波通道注意力)

基于Morlet小波变换的通道注意力机制，增强通道维度的特征表达
"""

import math
import torch
import torch.nn as nn


class Wavelet(nn.Module):
    """
    Morlet小波变换层
    公式: y = cos(1.75 * t) * exp(-t^2 / 2), 其中 t = (x - b) / a
    """
    def __init__(self, num_channels):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(num_channels))
        self.a = nn.Parameter(torch.ones(num_channels))
        self.eps = 1e-4

    def forward(self, x):
        b = self.b.view(1, -1, 1, 1)
        a = torch.clamp(self.a.view(1, -1, 1, 1), min=self.eps)
        t = (x - b) / a
        return torch.cos(1.75 * t) * torch.exp(-t ** 2 / 2)


class WCA(nn.Module):
    """
    Wavelet Channel Attention (WCA) - 小波通道注意力

    改进点:
        1. 结合ECA的高效一维卷积通道注意力
        2. 引入Morlet小波变换层，增强非线性和多尺度特征
        3. 使用降维/升维瓶颈结构减少参数量

    Args:
        in_planes: 输入通道数
        k_size: ECA卷积核大小，默认根据通道数自适应计算
        ratio: 通道压缩比
    """
    def __init__(self, in_planes, k_size=None, ratio=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        if k_size is None:
            gamma, b = 2, 1
            t = int(abs(math.log2(in_planes) + b) / gamma)
            k_size = t * 2 + 1

        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.wavelet = Wavelet(in_planes // ratio)
        self.bn = nn.BatchNorm2d(in_planes // ratio)
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg_pool(x)
        y = y.squeeze(-1).transpose(-1, -2)
        y = self.conv(y)
        y = y.transpose(-1, -2).unsqueeze(-1)
        y = self.fc1(y)
        y = self.wavelet(y)
        y = self.bn(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y.expand_as(x)