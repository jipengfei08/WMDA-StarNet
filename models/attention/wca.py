import torch
import torch.nn as nn
import math

class Wavelet(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.b = nn.Parameter(torch.zeros(num_channels))
        self.a = nn.Parameter(torch.ones(num_channels))
        self.eps = 1e-4

    def forward(self, x):
        b = self.b.view(1, -1, 1, 1)
        a = torch.clamp(self.a.view(1, -1, 1, 1), min=self.eps)
        t = (x - b) / a
        return torch.cos(1.75 * t) * torch.exp(-t ** 2 / 2)


class WCA(nn.Module):
    def __init__(self, in_planes, ratio=4):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_planes, in_planes // ratio, 1, bias=False)
        self.wavelet = Wavelet(in_planes // ratio)
        self.bn = nn.BatchNorm2d(in_planes // ratio)
        self.fc2 = nn.Conv2d(in_planes // ratio, in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

        gamma, b = 2, 1
        t = int(abs(math.log2(in_planes) + b) / gamma)
        k_size = t * 2 + 1
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size-1)//2, bias=False)

    def forward(self, x):
        y = self.avg_pool(x).squeeze(-1).transpose(-1, -2)
        y = self.conv(y).transpose(-1, -2).unsqueeze(-1)
        y = self.fc1(y)
        y = self.wavelet(y)
        y = self.bn(y)
        y = self.fc2(y)
        y = self.sigmoid(y)
        return x * y.expand_as(x)