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
from functools import lru_cache
from typing import Tuple
warnings.filterwarnings('ignore')
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix

seed = 2021
np.random.seed(seed)
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False
warnings.filterwarnings('ignore')
warnings.filterwarnings('ignore', category=FutureWarning)


# ======================================================================
# Dataset
# ======================================================================





# ======================================================================
# EarlyStopper
# ======================================================================



# ======================================================================
# LocAtViT Model
# ======================================================================

def to_2tuple(x):
    if isinstance(x, tuple):
        return x
    return (x, x)


def get_eps(grid_size):
    eps = 1e-1
    nominator_abs_max = 0.5 * (max(grid_size) - 1) ** 2
    while nominator_abs_max / eps ** 2 > 65000 / 2:
        eps *= 2
    return eps


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class PatchEmbed(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)
        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (img_size[0] // patch_size[0], img_size[1] // patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x):
        x = self.proj(x)
        x = x.flatten(2).transpose(1, 2)
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class GaussianAugment(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.log_var = nn.Linear(self.head_dim, 2, bias=True)
        self.log_alpha = nn.Linear(self.head_dim, 1, bias=True)
        self.initial_grid_size = None
        self.current_grid_size = None
        self.EPS = None
        self.num_prefix_tokens = 0

    def command(self, initial_grid_size: Tuple[int, int], num_prefix_tokens: int):
        self.initial_grid_size = initial_grid_size
        self.current_grid_size = initial_grid_size
        self.EPS = get_eps(initial_grid_size)
        self.num_prefix_tokens = num_prefix_tokens

    def set_grid_size(self, grid_size: Tuple[int, int]):
        self.current_grid_size = grid_size

    def sigmoid_fn(self, x: torch.Tensor) -> torch.Tensor:
        coef = max(self.initial_grid_size) ** 2
        b = math.log(coef - 1) if coef > 2 else 0
        return coef * torch.special.expit(x - b)

    def pad_beginning(self, addition: torch.Tensor, value: float = 0.0) -> torch.Tensor:
        if self.num_prefix_tokens == 0:
            return addition
        return F.pad(
            addition,
            pad=(self.num_prefix_tokens, 0, self.num_prefix_tokens, 0),
            mode="constant",
            value=value,
        )

    def get_var_and_alpha(self, q: torch.Tensor):
        var = self.sigmoid_fn(self.log_var(q))
        if self.current_grid_size != self.initial_grid_size:
            var = var * (min(self.current_grid_size) / min(self.initial_grid_size))
        alpha = F.softplus(self.log_alpha(q))
        return var, alpha

    @lru_cache
    def gaussian_2d_numerator(self, grid_size: Tuple[int, int], device_str: str, dtype_str: str):
        n0, n1 = grid_size
        device = torch.device(device_str)
        dtype = getattr(torch, dtype_str.split(".")[-1])
        y, x = torch.meshgrid(
            torch.arange(n0, device=device),
            torch.arange(n1, device=device),
            indexing="ij",
        )
        i = torch.stack((y, x), dim=2)
        d = (i.unsqueeze(0).unsqueeze(1) - i.unsqueeze(2).unsqueeze(3)) ** 2
        d = (-0.5 * d.to(dtype)).view(1, 1, n0 * n1, n0 * n1, 2)
        clamp_value = -0.5 * (max(self.initial_grid_size) - 1) ** 2
        clamp_value = max(clamp_value, -6550)
        d = torch.clamp(d, min=clamp_value)
        return d

    def addition_2d(self, q: torch.Tensor):
        q_spatial = q[..., self.num_prefix_tokens:, :]
        var, alpha = self.get_var_and_alpha(q_spatial)
        var = var.unsqueeze(3)
        d = self.gaussian_2d_numerator(
            self.current_grid_size,
            str(var.device),
            str(var.dtype),
        )
        gaussian = (d / (var + self.EPS)).sum(dim=-1)
        gaussian = torch.exp(gaussian)
        addition = alpha * gaussian
        addition = self.pad_beginning(addition, value=0.0)
        return addition

    def forward(self, q: torch.Tensor):
        return self.addition_2d(q)


class MultiHeadSelfAttentionWithGaussian(nn.Module):
    def __init__(self, dim, num_heads=8, qkv_bias=True, attn_drop=0.0, proj_drop=0.0, num_prefix_tokens=1):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.num_prefix_tokens = num_prefix_tokens
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.q_norm = nn.LayerNorm(self.head_dim)
        self.k_norm = nn.LayerNorm(self.head_dim)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.gaug = GaussianAugment(dim, num_heads)

    def forward(self, x: torch.Tensor):
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = self.q_norm(q)
        k = self.k_norm(k)
        addition = self.gaug(q)
        attn = (q * self.scale) @ k.transpose(-2, -1)
        attn = torch.softmax(attn + addition, dim=-1)
        attn = self.attn_drop(attn)
        out = attn @ v
        out = out.transpose(1, 2).reshape(B, N, C)
        out = self.proj(out)
        out = self.proj_drop(out)
        return out


class LocAtBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=True,
                 proj_drop=0.0, attn_drop=0.0, drop_path=0.0, num_prefix_tokens=1):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = MultiHeadSelfAttentionWithGaussian(
            dim=dim, num_heads=num_heads, qkv_bias=qkv_bias,
            attn_drop=attn_drop, proj_drop=proj_drop, num_prefix_tokens=num_prefix_tokens,
        )
        self.drop_path1 = DropPath(drop_path)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio), drop=proj_drop)
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path1(self.attn(self.norm1(x)))
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class PRR(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5
        self.pre_norm = nn.LayerNorm(dim)
        self.post_norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor):
        shape = x.shape
        x = self.pre_norm(x)
        x = x.view(x.shape[0], x.shape[1], self.num_heads, -1).permute(0, 2, 1, 3)
        attn = (x * self.scale) @ x.transpose(-2, -1)
        attn = torch.softmax(attn, dim=-1)
        x = attn @ x
        x = x.permute(0, 2, 1, 3).flatten(2, 3)
        x = self.post_norm(x)
        return x.reshape(shape)


class LocAtViT(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
                 class_token=True, use_abs_pos_emb=True):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.num_prefix_tokens = 1 if class_token else 0

        self.patch_embed = PatchEmbed(img_size=img_size, patch_size=patch_size,
                                      in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches
        self.grid_size = self.patch_embed.grid_size

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim)) if class_token else None

        if use_abs_pos_emb:
            self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + self.num_prefix_tokens, embed_dim))
        else:
            self.pos_embed = None

        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = torch.linspace(0, drop_path_rate, depth).tolist()
        self.blocks = nn.ModuleList([
            LocAtBlock(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                       proj_drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i],
                       num_prefix_tokens=self.num_prefix_tokens)
            for i in range(depth)
        ])

        for blk in self.blocks:
            blk.attn.gaug.command(
                initial_grid_size=self.grid_size,
                num_prefix_tokens=self.num_prefix_tokens,
            )

        self.norm = nn.LayerNorm(embed_dim)
        self.prr = PRR(embed_dim, num_heads)
        self.head = nn.Linear(embed_dim, num_classes)
        self._init_weights()

    def _init_weights(self):
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor):
        x = self.patch_embed(x)
        if self.cls_token is not None:
            cls_token = self.cls_token.expand(x.shape[0], -1, -1)
            x = torch.cat((cls_token, x), dim=1)
        if self.pos_embed is not None:
            x = x + self.pos_embed
        x = self.pos_drop(x)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return x

    def forward_head(self, x: torch.Tensor):
        if self.cls_token is not None:
            x = x[:, 0]
        else:
            x = x.mean(dim=1)
        x = self.head(x)
        return x

    def forward(self, x: torch.Tensor):
        x = self.forward_features(x)
        x = self.prr(x)
        x = self.forward_head(x)
        return x


def locatvit_tiny(num_classes=1000, img_size=224):
    return LocAtViT(img_size=img_size, patch_size=16, num_classes=num_classes,
                    embed_dim=192, depth=12, num_heads=3, mlp_ratio=4.0)


def locatvit_base(num_classes=1000, img_size=224):
    return LocAtViT(img_size=img_size, patch_size=16, num_classes=num_classes,
                    embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0)


# ======================================================================
# Training & Testing
# ======================================================================

# Public reproducible entry point (shared paper configuration).
def _public_build_model(num_classes, img_size):
    return locatvit_tiny(num_classes=num_classes, img_size=img_size)


if __name__ == "__main__":
    import sys as _sys
    from pathlib import Path as _Path
    _ROOT = _Path(__file__).resolve().parents[4]
    if str(_ROOT) not in _sys.path:
        _sys.path.insert(0, str(_ROOT))
    from experiments._common import run_experiment as _run_experiment
    _run_experiment(dataset="sbrc", group="comparison/model", model_name="LocAtViT(tiny)", build_model=_public_build_model)
