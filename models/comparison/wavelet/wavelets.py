"""
小波变体模块汇总

包含多种小波变换用于对比实验:
- Morlet (默认，WCA使用)
- Gaussian-only
- Mexican Hat
- Haar
- Shannon
- Sinc
- Bump
- Gaussian 3rd Derivative
"""

import math
import torch
import torch.nn as nn


class WaveletBase(nn.Module):
    """小波变换基类"""
    def __init__(self, num_channels):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(num_channels))
        self.a = nn.Parameter(torch.ones(num_channels))
        self.eps = 1e-4

    def get_t(self, x):
        b = self.b.view(1, -1, 1, 1)
        a = torch.clamp(self.a.view(1, -1, 1, 1), min=self.eps)
        return (x - b) / a


class MorletWavelet(WaveletBase):
    """Morlet小波 (默认): cos(1.75*t) * exp(-t^2/2)"""
    def forward(self, x):
        t = self.get_t(x)
        return torch.cos(1.75 * t) * torch.exp(-t ** 2 / 2)


class GaussianWavelet(WaveletBase):
    """Gaussian-only小波: exp(-t^2/2)"""
    def forward(self, x):
        t = self.get_t(x)
        return torch.exp(-t ** 2 / 2)


class MexicanHatWavelet(WaveletBase):
    """Mexican Hat小波: (1-t^2) * exp(-t^2/2)"""
    def forward(self, x):
        t = self.get_t(x)
        return (1 - t ** 2) * torch.exp(-t ** 2 / 2)


class HaarWavelet(WaveletBase):
    """Haar wavelet used in the paper comparison."""
    def __init__(self, num_channels):
        super().__init__(num_channels)

    def forward(self, x):
        t = self.get_t(x)
        positive = ((t >= 0.0) & (t < 0.5)).to(t.dtype)
        negative = ((t >= 0.5) & (t < 1.0)).to(t.dtype)
        return positive - negative


class ShannonWavelet(WaveletBase):
    """Shannon wavelet: sinc(t) - 2*sinc(2t)."""
    def forward(self, x):
        t = self.get_t(x)
        return torch.sinc(t) - 2 * torch.sinc(2 * t)


class SincWavelet(WaveletBase):
    """Sinc wavelet using PyTorch's normalized sinc."""
    def forward(self, x):
        t = self.get_t(x)
        return torch.sinc(t)


class BumpWavelet(WaveletBase):
    """Bump小波: 平滑窗口函数"""
    def forward(self, x):
        t = self.get_t(x)
        squared = t**2
        mask = squared < (1.0 - 1e-6)
        output = torch.zeros_like(t)
        denominator = 1.0 - squared + 1e-8
        output[mask] = torch.exp(1.0 - 1.0 / denominator[mask])
        return output


class Gaussian3rdDerivativeWavelet(WaveletBase):
    """Gaussian 3rd Derivative小波"""
    def forward(self, x):
        t = self.get_t(x)
        return (t**3 - 3 * t) * torch.exp(-(t**2) / 2)


# 小波类型映射
WAVELET_TYPES = {
    'morlet': MorletWavelet,
    'gaussian': GaussianWavelet,
    'mexican_hat': MexicanHatWavelet,
    'haar': HaarWavelet,
    'shannon': ShannonWavelet,
    'sinc': SincWavelet,
    'bump': BumpWavelet,
    'gaussian_3rd': Gaussian3rdDerivativeWavelet,
}


def get_wavelet(wavelet_type, num_channels):
    """获取指定类型的小波模块"""
    if wavelet_type not in WAVELET_TYPES:
        raise ValueError(f"Unknown wavelet type: {wavelet_type}. "
                        f"Available: {list(WAVELET_TYPES.keys())}")
    return WAVELET_TYPES[wavelet_type](num_channels)
