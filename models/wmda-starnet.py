from .starnet import ConvBN, StarNet, Block as BaseBlock
from .attention.wca import WCA
from .attention.msa import MSA
import torch
import torch.nn as nn
from timm.layers import DropPath
from timm.models import register_model


class WMDA_Block(BaseBlock):

  def __init__(self, dim, mlp_ratio=3, drop_path=0.):
    super().__init__(dim, mlp_ratio, drop_path)
    self.wca = WCA(dim)  # Wavelet Channel Attention
    self.msa = MSA()  # Multi-Scale Spatial Attention

  def forward(self, x):
    input = x

    x = self.dwconv(x)
    x1, x2 = self.f1(x), self.f2(x)
    x = self.act(x1) * x2
    x = self.dwconv2(self.g(x))

    # === 关键：顺序集成 WCA → MSA ===
    x = self.wca(x)  # 先做通道注意力（Wavelet）
    x = self.msa(x)  # 再做多尺度空间注意力

    # 残差连接 + DropPath
    x = input + self.drop_path(x)
    return x


class WMDA_StarNet(StarNet):

  def __init__(self, base_dim=16, depths=[1, 1, 3, 1], mlp_ratio=3,
               drop_path_rate=0.0, num_classes=1000, **kwargs):
    super().__init__(base_dim=base_dim, depths=depths, mlp_ratio=mlp_ratio,
                     drop_path_rate=drop_path_rate, num_classes=num_classes, **kwargs)

    self.stages = nn.ModuleList()
    cur = 0
    dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]

    for i_layer in range(len(depths)):
      embed_dim = base_dim * (2 ** i_layer)

      # Downsampler（除第一个 stage 外）
      if i_layer == 0:
        down_sampler = None
      else:
        down_sampler = ConvBN(self.in_channel, embed_dim, 3, 2, 1)
      self.in_channel = embed_dim

      # 使用 WMDA_Block
      blocks = [WMDA_Block(self.in_channel, mlp_ratio, dpr[cur + i])
                for i in range(depths[i_layer])]
      cur += depths[i_layer]

      stage = nn.Sequential(down_sampler, *blocks) if down_sampler is not None \
        else nn.Sequential(*blocks)
      self.stages.append(stage)

  def forward(self, x):
    return super().forward(x)


@register_model
def wmda_starnet_s150(pretrained=False, **kwargs):
  return WMDA_StarNet(base_dim=24, depths=[1, 2, 4, 2], mlp_ratio=3, **kwargs)


@register_model
def wmda_starnet_s050(pretrained=False, **kwargs):
  return WMDA_StarNet(16, [1, 1, 3, 1], 3, **kwargs)


@register_model
def wmda_starnet_s100(pretrained=False, **kwargs):
  return WMDA_StarNet(20, [1, 2, 4, 1], 4, **kwargs)