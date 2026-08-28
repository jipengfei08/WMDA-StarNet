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

seed = 2021  # 设定随机种子2025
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


# ============================================================
# SCACA: Spatial-Channel Abundance Cross-Attention
# 替换原 WMDA（wECA + MultiScaleSpatialAtt）用于对比实验
# window_size 设为 7，适配 StarNet 各阶段特征图尺寸
# (56×56 → 28×28 → 14×14 → 7×7，均可被 7 整除)
# ============================================================
class SCACA(nn.Module):
    def __init__(self, dim, window_size=7, num_heads=4):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        # 自调制深度卷积
        self.self_modulate = nn.Sequential(
            nn.Conv2d(dim, dim, 5, 1, 2, groups=dim),
            nn.Sigmoid()
        )
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        # QKV 投影
        self.spatial_qkv = nn.Conv2d(dim, dim * 3, 1)
        self.channel_qkv = nn.Conv2d(dim, dim * 3, 1)
        # 相对位置偏置
        self.relative_pos_bias = nn.Parameter(
            torch.randn(num_heads, window_size * window_size, window_size * window_size)
        )
        # FFN
        self.ffn = nn.Sequential(
            nn.Conv2d(dim, dim * 4, 1),
            nn.GELU(),
            nn.Conv2d(dim * 4, dim, 1)
        )

    def window_partition(self, x):
        B, C, H, W = x.shape
        x = x.view(B, C, H // self.window_size, self.window_size, W // self.window_size, self.window_size)
        x = x.permute(0, 2, 4, 1, 3, 5).contiguous()       # [B, h_num, w_num, C, win, win]
        return x.view(-1, C, self.window_size, self.window_size)  # [B*N_win, C, win, win]

    def window_reverse(self, x, H, W):
        B = x.shape[0] // ((H // self.window_size) * (W // self.window_size))
        x = x.view(B, H // self.window_size, W // self.window_size, self.dim, self.window_size, self.window_size)
        x = x.permute(0, 3, 1, 4, 2, 5).contiguous()
        return x.view(B, self.dim, H, W)

    def spatial_abundance_cross_attention(self, x, ref):
        B, C, H, W = x.shape
        N = self.window_size ** 2
        # 窗口切分
        x_win = self.window_partition(x)
        ref_win = self.window_partition(ref)
        # QKV [B*N_win, 3C, win, win]
        qkv = self.spatial_qkv(x_win)
        q, k, v = torch.chunk(qkv, 3, dim=1)
        # 拆多头 [B*N_win, heads, N, head_dim]
        q = q.flatten(2).permute(0, 2, 1).view(-1, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.flatten(2).permute(0, 2, 1).view(-1, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.flatten(2).permute(0, 2, 1).view(-1, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # 参考特征维度对齐
        ref_v = ref_win.flatten(2).permute(0, 2, 1)  # [B*N_win, N, C]
        ref_v = ref_v.view(-1, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v_mod = v * ref_v
        # 注意力
        attn = (q @ k.transpose(-2, -1)) * self.scale + self.relative_pos_bias
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v_mod).permute(0, 2, 1, 3).contiguous().view(-1, N, C)
        out = out.view(-1, C, self.window_size, self.window_size)
        return self.window_reverse(out, H, W)

    def channel_abundance_cross_attention(self, x, ref):
        B, C, H, W = x.shape
        qkv = self.channel_qkv(x)
        q, k, v = torch.chunk(qkv, 3, dim=1)
        # 多头：[B, num_heads, H×W, head_dim]
        q = q.flatten(2).permute(0, 2, 1).view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.flatten(2).permute(0, 2, 1).view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        v = v.flatten(2).permute(0, 2, 1).view(B, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        # 参考全局调制
        ref_g = F.adaptive_avg_pool2d(ref, 1).view(B, 1, 1, C)
        ref_g = ref_g.view(B, self.num_heads, 1, self.head_dim)
        v_mod = v * ref_g
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        out = (attn @ v_mod).permute(0, 2, 1, 3).contiguous().view(B, C, H, W)
        return out

    def forward(self, x, ref):
        original_h, original_w = x.shape[-2:]
        pad_h = (-original_h) % self.window_size
        pad_w = (-original_w) % self.window_size
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
            ref = F.pad(ref, (0, pad_w, 0, pad_h))
        # 自调制
        ref = ref * (1 + self.self_modulate(ref))
        # 空间丰度交叉注意力分支
        x_norm = self.norm1(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = x + self.ffn(self.spatial_abundance_cross_attention(x_norm, ref))
        # 通道丰度交叉注意力分支
        x_norm = self.norm2(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        x = x + self.ffn(self.channel_abundance_cross_attention(x_norm, ref))
        return x[..., :original_h, :original_w]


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
        # 用 SCACA 替换原 WMDA（wECA + MultiScaleSpatialAtt）
        # window_size=7：与 StarNet 各阶段特征图尺寸对齐
        # ref 使用 Block 输入（残差路径起点），为交叉注意力提供参考特征
        self.scaca = SCACA(dim, window_size=7, num_heads=4)

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        x = self.scaca(x, input)  # 应用 SCACA 混合注意力，input 作为交叉注意力参考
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
    _run_experiment(dataset="scb_st_dataset4", group="comparison/attention", model_name="SCACA-StarNet", build_model=_public_build_model)
