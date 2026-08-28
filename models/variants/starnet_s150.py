"""
StarNet-s150 基线模型 (消融实验对照组)

无任何改进的StarNet基础版本
"""

from models.base.starnet import StarNet


def starnet_s150(pretrained=False, **kwargs):
    """
    StarNet-s150: 基线模型，用于消融实验
    配置: base_dim=24, depths=[1, 2, 4, 2], mlp_ratio=3
    """
    return StarNet(24, [1, 2, 4, 2], 3, **kwargs)


def build_baseline(num_classes=6):
    """构建基线模型"""
    return starnet_s150(num_classes=num_classes)
