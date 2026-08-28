"""
MSA: Multi-scale Spatial Attention (多尺度空间注意力)

三路并行深度可分离卷积，捕获不同尺度的空间特征
"""

import torch
import torch.nn as nn


class MultiScaleSpatialAtt(nn.Module):
    """
    Multi-scale Spatial Attention (MSA) - 多尺度空间注意力

    改进点:
        1. 三路并行深度可分离卷积分支:
            - Branch 1: DWConv 3x3  → 细粒度局部特征(手势、表情)
            - Branch 2: DWConv 7x7  → 中等尺度特征(头部、上肢)
            - Branch 3: DWConv 3x3 (dilation=3) → 全局姿态
        2. 可学习标量权重 α, β, γ 加权融合三路输出
        3. 深度可分离结构，参数量少
    """
    def __init__(self):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(2, 2, kernel_size=3, padding=1, groups=2, bias=False),
            nn.Conv2d(2, 1, kernel_size=1, bias=False)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(2, 2, kernel_size=7, padding=3, groups=2, bias=False),
            nn.Conv2d(2, 1, kernel_size=1, bias=False)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(2, 2, kernel_size=3, padding=3, dilation=3, groups=2, bias=False),
            nn.Conv2d(2, 1, kernel_size=1, bias=False)
        )
        self.alpha = nn.Parameter(torch.ones(1) / 3)
        self.beta = nn.Parameter(torch.ones(1) / 3)
        self.gamma = nn.Parameter(torch.ones(1) / 3)
        self.drop = nn.Dropout2d(p=0.10)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg_out, max_out], dim=1)

        out1 = self.branch1(pooled)
        out2 = self.branch2(pooled)
        out3 = self.branch3(pooled)

        fused = self.alpha * out1 + self.beta * out2 + self.gamma * out3
        att = self.sigmoid(fused)
        att = self.drop(att)
        return x * att