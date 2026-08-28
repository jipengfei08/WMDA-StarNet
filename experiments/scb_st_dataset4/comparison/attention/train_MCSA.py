import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from tensorboardX import SummaryWriter
from skimage import filters
import torch.nn.functional as F
import math
import numpy as np
from torch.optim.lr_scheduler import CosineAnnealingLR
from sklearn.metrics import precision_score, recall_score, f1_score
import pandas as pd
import os
import datetime
import time
import warnings
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torchvision import datasets, transforms
warnings.filterwarnings('ignore')
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from timm.layers import DropPath, trunc_normal_
from timm.models import register_model

seed = 2021
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=FutureWarning)

import os
from torchvision import transforms








model_urls = {
    "starnet_s1": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s1.pth.tar",
    "starnet_s2": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s2.pth.tar",
    "starnet_s3": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s3.pth.tar",
    "starnet_s4": "https://github.com/ma-xu/Rewrite-the-Stars/releases/download/checkpoints_v1/starnet_s4.pth.tar",
}


class ConvBN(torch.nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, with_bn=True):
        super().__init__()
        self.add_module('conv', torch.nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups))
        if with_bn:
            self.add_module('bn', torch.nn.BatchNorm2d(out_planes))
            torch.nn.init.constant_(self.bn.weight, 1)
            torch.nn.init.constant_(self.bn.bias, 0)


class MCSA(nn.Module):
    """多尺度通道空间注意力(Multiscale Channel Spatial Attention)
    UNet-NNI: A Collaborative Inpainting Method Based on Deep-Sea Multibeam Backscatter Intensity Images (TGRS 2026)
    核心设计:
    1. 多尺度通道注意力: 使用1×1、2×2、4×4三种尺度的平均池化提取全局上下文
    2. 多尺度空间注意力: 使用3×3、5×5、7×7三种尺度的卷积提取多尺度空间特征
    3. 快捷连接(SC): 1×1卷积+BN调整通道数，保证特征维度匹配
    """
    def __init__(self, in_channels, out_channels=None, reduction=16):
        """
        参数:
            in_channels: 输入特征图通道数
            out_channels: 输出特征图通道数，默认为in_channels
            reduction: 通道注意力的压缩比，论文中使用16
        """
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels if out_channels is not None else in_channels
        self.reduction = reduction

        # ====================== 多尺度通道注意力部分 ======================
        # 多尺度平均池化层 (核大小=步长，CA1、CA4、CA16)
        self.pool1 = nn.AvgPool2d(kernel_size=1, stride=1, padding=0)   # 1×1池化，步长1
        self.pool4 = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)   # 2×2池化，步长2
        self.pool16 = nn.AvgPool2d(kernel_size=4, stride=4, padding=0)  # 4×4池化，步长4

        # 共享多层感知机(MLP)，使用1×1卷积实现
        self.mlp = nn.Sequential(
            nn.Conv2d(3 * in_channels, in_channels // reduction, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction, in_channels, kernel_size=1, bias=False)
        )

        # ====================== 多尺度空间注意力部分 ======================
        # 多尺度卷积层 (SA31、SA52、SA74)
        self.conv3 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=3, stride=1, padding=1, bias=False
        )  # 3×3卷积，步长1
        self.conv5 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=5, stride=2, padding=2, bias=False
        )  # 5×5卷积，步长2
        self.conv7 = nn.Conv2d(
            in_channels, in_channels,
            kernel_size=7, stride=4, padding=3, bias=False
        )  # 7×7卷积，步长4

        # 空间注意力生成层: 将3C通道的拼接特征降为1通道的注意力图
        self.spatial_conv = nn.Conv2d(3 * in_channels, 1, kernel_size=1, bias=False)

        # ====================== 快捷连接(SC)部分 ======================
        # 1×1卷积+BN调整通道数，匹配下一层跳跃连接的维度
        self.sc = nn.Sequential(
            nn.Conv2d(in_channels, self.out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.out_channels)
        )

    def forward(self, x):
        """
        参数:
            x: 输入特征图，形状为[B, C_in, H, W]
        返回:
            out: 输出特征图，形状为[B, C_out, H, W]
        """
        B, C, H, W = x.size()

        # ---------------------- 1. 多尺度通道注意力计算 ----------------------
        # 步骤1: 多尺度平均池化
        pool1 = self.pool1(x)    # [B, C, H, W]
        pool4 = self.pool4(x)    # [B, C, H//2, W//2]
        pool16 = self.pool16(x)  # [B, C, H//4, W//4]

        # 步骤2: 对每个尺度的池化结果进行全局平均池化
        gap1 = F.adaptive_avg_pool2d(pool1, 1)    # [B, C, 1, 1]
        gap4 = F.adaptive_avg_pool2d(pool4, 1)    # [B, C, 1, 1]
        gap16 = F.adaptive_avg_pool2d(pool16, 1)  # [B, C, 1, 1]

        # 步骤3: 拼接三个尺度的全局特征
        ca = torch.cat([gap1, gap4, gap16], dim=1)  # [B, 3C, 1, 1]

        # 步骤4: 共享MLP生成通道注意力权重
        a_c = self.mlp(ca)
        a_c = torch.sigmoid(a_c)  # [B, C, 1, 1]

        # 步骤5: 通道注意力加权
        z_prime = x * a_c  # 逐通道相乘，[B, C, H, W]

        # ---------------------- 2. 多尺度空间注意力计算 ----------------------
        # 步骤1: 多尺度卷积提取不同感受野的空间特征
        conv3 = self.conv3(z_prime)  # [B, C, H, W]
        conv5 = self.conv5(z_prime)  # [B, C, H//2, W//2]
        conv7 = self.conv7(z_prime)  # [B, C, H//4, W//4]

        # 步骤2: 将低分辨率特征上采样到原始尺寸
        up5 = F.interpolate(conv5, size=(H, W), mode='bilinear', align_corners=False)  # [B, C, H, W]
        up7 = F.interpolate(conv7, size=(H, W), mode='bilinear', align_corners=False)  # [B, C, H, W]

        # 步骤3: 拼接三个尺度的空间特征
        sa = torch.cat([conv3, up5, up7], dim=1)  # [B, 3C, H, W]

        # 步骤4: 生成空间注意力权重
        a_s = self.spatial_conv(sa)
        a_s = torch.sigmoid(a_s)  # [B, 1, H, W]

        # 步骤5: 空间注意力加权
        f_m = z_prime * a_s  # 逐像素相乘，[B, C, H, W]

        # ---------------------- 3. 快捷连接调整通道数 ----------------------
        out = self.sc(f_m)  # [B, C_out, H, W]
        return out


class Block(nn.Module):
    def __init__(self, dim, mlp_ratio=3, drop_path=0.):
        super().__init__()
        self.dwconv = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=True)
        self.f1 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.f2 = ConvBN(dim, mlp_ratio * dim, 1, with_bn=False)
        self.g = ConvBN(mlp_ratio * dim, dim, 1, with_bn=True)
        self.dwconv2 = ConvBN(dim, dim, 7, 1, (7 - 1) // 2, groups=dim, with_bn=False)
        self.act = nn.ReLU6()
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.mcsa = MCSA(dim)  # MCSA混合注意力机制

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        x = self.mcsa(x)  # 应用MCSA混合注意力
        x = input + self.drop_path(x)
        return x


class StarNet(nn.Module):
    def __init__(self, base_dim=16, depths=[1, 1, 3, 1], mlp_ratio=3, drop_path_rate=0.0, num_classes=1000, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.in_channel = 32
        # stem layer
        self.stem = nn.Sequential(ConvBN(3, self.in_channel, kernel_size=3, stride=2, padding=1), nn.ReLU6())
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]  # stochastic depth
        # build stages
        self.stages = nn.ModuleList()
        cur = 0
        for i_layer in range(len(depths)):
            embed_dim = base_dim * 2 ** i_layer
            down_sampler = ConvBN(self.in_channel, embed_dim, 3, 2, 1)
            self.in_channel = embed_dim
            blocks = [Block(self.in_channel, mlp_ratio, dpr[cur + i]) for i in range(depths[i_layer])]
            cur += depths[i_layer]
            self.stages.append(nn.Sequential(down_sampler, *blocks))
        # head
        self.norm = nn.BatchNorm2d(self.in_channel)
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(self.in_channel, num_classes)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Conv2d)):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.LayerNorm, nn.BatchNorm2d)):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)

    def forward(self, x):
        x = self.stem(x)
        for stage in self.stages:
            x = stage(x)
        x = torch.flatten(self.avgpool(self.norm(x)), 1)
        return self.head(x)


def starnet_s1(pretrained=False, **kwargs):
    model = StarNet(24, [2, 2, 8, 3], **kwargs)
    if pretrained:
        url = model_urls['starnet_s1']
        checkpoint = torch.hub.load_state_dict_from_url(url=url, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
    return model


def starnet_s2(pretrained=False, **kwargs):
    model = StarNet(32, [1, 2, 6, 2], **kwargs)
    if pretrained:
        url = model_urls['starnet_s2']
        checkpoint = torch.hub.load_state_dict_from_url(url=url, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
    return model


def starnet_s3(pretrained=False, **kwargs):
    model = StarNet(32, [2, 2, 8, 4], **kwargs)
    if pretrained:
        url = model_urls['starnet_s3']
        checkpoint = torch.hub.load_state_dict_from_url(url=url, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
    return model


def starnet_s4(pretrained=False, **kwargs):
    model = StarNet(32, [3, 3, 12, 5], **kwargs)
    if pretrained:
        url = model_urls['starnet_s4']
        checkpoint = torch.hub.load_state_dict_from_url(url=url, map_location="cpu")
        model.load_state_dict(checkpoint["state_dict"])
    return model


# very small networks #
def starnet_s050(pretrained=False, **kwargs):
    return StarNet(16, [1, 1, 3, 1], 3, **kwargs)


def starnet_s100(pretrained=False, **kwargs):
    return StarNet(20, [1, 2, 4, 1], 4, **kwargs)


def starnet_s150(pretrained=False, **kwargs):
    return StarNet(24, [1, 2, 4, 2], 3, **kwargs)

# Public reproducible entry point (shared paper configuration).
def _public_build_model(num_classes, _img_size):
    return starnet_s150(num_classes=num_classes)


if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _ROOT = _Path(__file__).resolve().parents[4]
    if str(_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_ROOT))
    from experiments._common import run_experiment as _run_experiment
    _run_experiment(dataset="scb_st_dataset4", group="comparison/attention", model_name="MCSA-StarNet", build_model=_public_build_model)
