import torch
import torch.nn as nn

class MSA(nn.Module):
    def __init__(self):
        super().__init__()
        self.branch1 = nn.Sequential(
            nn.Conv2d(2, 2, 3, padding=1, groups=2, bias=False),
            nn.Conv2d(2, 1, 1, bias=False)
        )
        self.branch2 = nn.Sequential(
            nn.Conv2d(2, 2, 7, padding=3, groups=2, bias=False),
            nn.Conv2d(2, 1, 1, bias=False)
        )
        self.branch3 = nn.Sequential(
            nn.Conv2d(2, 2, 3, padding=3, dilation=3, groups=2, bias=False),
            nn.Conv2d(2, 1, 1, bias=False)
        )
        self.alpha = nn.Parameter(torch.ones(1)/3)
        self.beta  = nn.Parameter(torch.ones(1)/3)
        self.gamma = nn.Parameter(torch.ones(1)/3)
        self.drop = nn.Dropout2d(p=0.1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        pooled = torch.cat([avg_out, max_out], dim=1)   # [B,2,H,W]

        out1 = self.branch1(pooled)
        out2 = self.branch2(pooled)
        out3 = self.branch3(pooled)

        fused = self.alpha * out1 + self.beta * out2 + self.gamma * out3
        att = self.sigmoid(fused)
        att = self.drop(att)
        return x * att