from .starnet import ConvBN, StarNet, Block as BaseBlock
from .attention.wca import WCA
import torch
import torch.nn as nn
from timm.layers import DropPath


class WCA_Block(BaseBlock):
    def __init__(self, dim, mlp_ratio=3, drop_path=0.):
        super().__init__(dim, mlp_ratio, drop_path)
        self.wca = WCA(dim)

    def forward(self, x):
        input = x
        x = self.dwconv(x)
        x1, x2 = self.f1(x), self.f2(x)
        x = self.act(x1) * x2
        x = self.dwconv2(self.g(x))
        x = self.wca(x)
        x = input + self.drop_path(x)
        return x


class WCA_StarNet(StarNet):
    def __init__(self, base_dim=16, depths=[1, 1, 3, 1], mlp_ratio=3,
                 drop_path_rate=0.0, num_classes=1000, **kwargs):
        super().__init__(base_dim=base_dim, depths=depths, mlp_ratio=mlp_ratio,
                         drop_path_rate=drop_path_rate, num_classes=num_classes, **kwargs)

        self.stages = nn.ModuleList()
        cur = 0
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        for i_layer in range(len(depths)):
            embed_dim = base_dim * (2 ** i_layer)
            down_sampler = ConvBN(self.in_channel if i_layer == 0 else embed_dim,
                                  embed_dim, 3, 2, 1) if i_layer > 0 else None
            self.in_channel = embed_dim
            blocks = [WCA_Block(self.in_channel, mlp_ratio, dpr[cur + i])
                      for i in range(depths[i_layer])]
            cur += depths[i_layer]
            stage = nn.Sequential(down_sampler, *blocks) if down_sampler else nn.Sequential(*blocks)
            self.stages.append(stage)

    def forward(self, x):
        return super().forward(x)


from timm.models import register_model
@register_model
def wca_starnet_s150(pretrained=False, **kwargs):
    return WCA_StarNet(24, [1, 2, 4, 2], 3, **kwargs)