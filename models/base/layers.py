"""
StarNet基础模块层定义
"""

import torch
import torch.nn as nn
from timm.layers import DropPath, trunc_normal_


class ConvBN(nn.Module):
    """
    Convolution + BatchNorm 组合模块
    """
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1,
                 padding=0, dilation=1, groups=1, with_bn=True):
        super().__init__()
        self.add_module('conv', nn.Conv2d(in_planes, out_planes, kernel_size,
                                         stride, padding, dilation, groups))
        if with_bn:
            self.add_module('bn', nn.BatchNorm2d(out_planes))
            nn.init.constant_(self.bn.weight, 1)
            nn.init.constant_(self.bn.bias, 0)

    def forward(self, x):
        x = self.conv(x)
        if hasattr(self, 'bn'):
            x = self.bn(x)
        return x
