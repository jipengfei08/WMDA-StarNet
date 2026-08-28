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
from timm.layers import DropPath, trunc_normal_, to_2tuple
from timm.models import register_model

seed = 2021  # 设定随机种子2025
# Python 内置的随机数
# NumPy
np.random.seed(seed)
# PyTorch
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)  # 为当前 GPU 设定随机种子
torch.cuda.manual_seed_all(seed)  # 为所有 GPU 设定相同的随机种子
torch.backends.cudnn.deterministic = True  # 确保每次运行相同的计算图
torch.backends.cudnn.benchmark = False  # 可能会影响性能，但保证结果一致
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=FutureWarning)

import os
from torchvision import transforms






class PatchEmbed(nn.Module):
    """ Image to Patch Embedding """
    def __init__(self, img_size=(224, 224), patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)  # Ensure img_size is a tuple (height, width)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        B, C, H, W = x.shape
        assert H == self.img_size[0] and W == self.img_size[1], \
            f"Input image size ({H}*{W}) doesn't match model ({self.img_size[0]}*{self.img_size[1]})."
        x = self.proj(x).flatten(2).transpose(1, 2)  # [B, embed_dim, num_patches] -> [B, num_patches, embed_dim]
        return x

class GlobalFilter(nn.Module):
    def __init__(self, dim, h=14, w=8):
        super().__init__()
        # 调整 complex_weight 的宽度维度为 w//2 + 1
        self.complex_weight = nn.Parameter(torch.randn(h, w//2 + 1, dim, 2, dtype=torch.float32) * 0.02)
        self.w = w
        self.h = h

    def forward(self, x, spatial_size):
        B, N, C = x.shape
        assert spatial_size is not None, "spatial_size must be provided"
        a, b = spatial_size
        assert N == a * b, f"Input num_patches {N} does not match spatial_size {a}*{b} = {a*b}"

        x = x.view(B, a, b, C)
        x = x.to(torch.float32)

        x = torch.fft.rfft2(x, dim=(1, 2), norm='ortho')
        weight = torch.view_as_complex(self.complex_weight)
        x = x * weight
        x = torch.fft.irfft2(x, s=(a, b), dim=(1, 2), norm='ortho')

        x = x.reshape(B, N, C)
        return x

class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x

class Block(nn.Module):
    def __init__(self, dim, mlp_ratio=4., drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, h=14, w=8):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.filter = GlobalFilter(dim, h=h, w=w)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(in_features=dim, hidden_features=mlp_hidden_dim, act_layer=act_layer, drop=drop)
        self.spatial_size = (h, w)  # 保存 spatial_size

    def forward(self, x):
        x = x + self.drop_path(self.mlp(self.norm2(self.filter(self.norm1(x), spatial_size=self.spatial_size))))
        return x
#%%
class GFNet(nn.Module):
    def __init__(self, embed_dim=384, img_size=(224, 224), patch_size=16, mlp_ratio=4, depth=4, num_classes=1000):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size, embed_dim=embed_dim)
        img_size = to_2tuple(img_size)
        h = img_size[0] // patch_size  # 例如 190 // 16 = 11
        w = img_size[1] // patch_size  # 例如 130 // 16 = 8

        self.blocks = nn.ModuleList([
            Block(dim=embed_dim, mlp_ratio=mlp_ratio, h=h, w=w)
            for i in range(depth)
        ])

        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        for blk in self.blocks:
            x = blk(x)
        x = x.mean(dim=1)  # Global average pooling
        x = self.head(x)   # Output raw logits
        return x

# Public reproducible entry point (shared paper configuration).
def _public_build_model(num_classes, img_size):
    return GFNet(embed_dim=384, img_size=(img_size, img_size), patch_size=16, mlp_ratio=4, depth=4, num_classes=num_classes)


if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _ROOT = _Path(__file__).resolve().parents[4]
    if str(_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_ROOT))
    from experiments._common import run_experiment as _run_experiment
    _run_experiment(dataset="scb_st_dataset4", group="comparison/model", model_name="GFNet", build_model=_public_build_model)
