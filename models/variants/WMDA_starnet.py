"""
WMDA-StarNet: 基线StarNet + WCA + MSA (最终改进模型)

完整版WMDA-StarNet，同时集成:
    - WCA: Wavelet Channel Attention (小波通道注意力)
    - MSA: Multi-scale Spatial Attention (多尺度空间注意力)
"""

import torch
import torch.nn as nn
from timm.layers import DropPath, trunc_normal_
from timm.models import register_model

from models.base.layers import ConvBN
from models.attention.WCA import WCA
from models.attention.MSA import MultiScaleSpatialAtt


class Block_WMDA(nn.Module):
    """
    WMDA Block: 集成WCA和MSA双重注意力的StarNet Block

    注意力顺序: WCA(通道) → MSA(空间)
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
        self.wca = WCA(dim, ratio=4)
        self.msa = MultiScaleSpatialAtt()

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        x = self.wca(x)
        x = self.msa(x)
        x = input + self.drop_path(x)
        return x


class StarNet_WMDA(nn.Module):
    """
    WMDA-StarNet: 完整改进版本

    Args:
        base_dim: 基础通道维度
        depths: 每个stage的block数量
        mlp_ratio: MLP扩展比率
        drop_path_rate: DropPath比率
        num_classes: 分类类别数
    """
    def __init__(self, base_dim=16, depths=[1, 1, 3, 1], mlp_ratio=3,
                 drop_path_rate=0.0, num_classes=1000, **kwargs):
        super().__init__()
        self.num_classes = num_classes
        self.in_channel = 32
        self.stem = nn.Sequential(ConvBN(3, self.in_channel, kernel_size=3, stride=2, padding=1), nn.ReLU6())

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        self.stages = nn.ModuleList()
        cur = 0
        for i_layer in range(len(depths)):
            embed_dim = base_dim * 2 ** i_layer
            down_sampler = ConvBN(self.in_channel, embed_dim, 3, 2, 1)
            self.in_channel = embed_dim
            blocks = [Block_WMDA(self.in_channel, mlp_ratio, dpr[cur + i]) for i in range(depths[i_layer])]
            cur += depths[i_layer]
            self.stages.append(nn.Sequential(down_sampler, *blocks))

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


@register_model
def wMDA_StarNet(pretrained=False, **kwargs):
    """
    WMDA-StarNet-s150: 轻量级完整改进模型
    配置: base_dim=24, depths=[1, 2, 4, 2], mlp_ratio=3
    """
    return StarNet_WMDA(24, [1, 2, 4, 2], 3, **kwargs)


def build_wmda_starnet(num_classes=6):
    """构建WMDA-StarNet"""
    return wMDA_StarNet(num_classes=num_classes)


# Public alias with the paper/repository spelling.
WMDA_StarNet = wMDA_StarNet
