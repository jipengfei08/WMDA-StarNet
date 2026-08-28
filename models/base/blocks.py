"""
StarNet Block模块定义

每个Block包含:
    - Depthwise Convolution (7x7)
    - 门控MLP (Gated MLP)
    - DropPath残差连接
"""

import torch
import torch.nn as nn
from timm.layers import DropPath

from .layers import ConvBN


class Block(nn.Module):
    """
    StarNet基本Block

    特点:
        1. 深度可分离卷积捕获空间特征
        2. 门控MLP机制 (act(x1) * x2)
        3. 无复杂注意力机制，保持轻量化
    """
    def __init__(self, dim, mlp_ratio=3, drop_path=0.):
        super().__init__()
        self.dwconv = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=True)
        self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
        self.dwconv2 = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=False)
        self.act = nn.ReLU6()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        x = input + self.drop_path(x)
        return x