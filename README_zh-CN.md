# WMDA-StarNet

[English](README.md) · [复现实验说明](docs/REPRODUCIBILITY.md) · [论文结果汇总](docs/RESULTS.md)

本仓库是论文 **“WMDA-StarNet: A Lightweight StarNet with Wavelet-based Multi-Scale Dual Attention for Efficient Classroom Behavior Recognition”** 的官方实现。

WMDA-StarNet 在轻量级 StarNet 主干中依次加入两个互补模块：

- **WCA（Wavelet Channel Attention）**：通过自适应跨通道交互和可学习 Morlet 小波激活重新标定通道响应；
- **MSA（Multi-Scale Spatial Attention）**：使用 3 × 3、7 × 7 和空洞 3 × 3 深度可分离卷积分支，并通过可学习权重进行融合。

论文报告的 WMDA-StarNet 测试集准确率为 SBRC **84.77%（412/486）**、SCB-ST-Dataset4 **80.11%（1,482/1,850）**。模型规模约为 **1.43 M 参数、0.23 GFLOPs**。

## 仓库包含的内容

- StarNet、WCA-StarNet、MSA-StarNet 和 WMDA-StarNet 四组消融模型；
- 论文所列 11 种注意力机制、8 种小波函数和 20 种轻量模型对比代码；
- 两个 WMDA-StarNet 预训练权重及旧权重键名兼容加载；
- 统一训练流程、固定数据划分、指标与混淆矩阵输出；
- 作者自建 SBRC 数据集及数据说明；
- SCB-ST-Dataset4 的下载和目录配置说明。

## 环境安装

推荐使用 Python 3.11 或 3.12。论文实验环境为 Python 3.12.11、PyTorch 2.5.1、torchvision 0.20.1、CUDA 12.1。

```bash
git clone https://github.com/jipengfei08/WMDA-StarNet.git
cd WMDA-StarNet
python -m venv .venv
# Windows
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

## 数据集

### SBRC

SBRC 数据位于 `datasets/sbrc`，共 4,858 张、6 个类别。[公开划分清单](datasets/sbrc/splits.csv)包含 3,886 张训练图像、486 张验证图像和 486 张测试图像。按 Listening、Lowering Head、Others、Touching Face、Using Phone、Whispering 的顺序，CSV 的测试类别数为 102、217、63、53、12、39，论文混淆矩阵的对应类别数为 90、228、75、48、12、33。公开使用前请阅读[数据集说明](datasets/sbrc/DATASET_CARD.md)和[数据许可](datasets/sbrc/DATA_LICENSE.md)。

### SCB-ST-Dataset4

SCB-ST-Dataset4 属于第三方数据，本仓库不重新分发其图片。请从[官方 SCB 数据集仓库](https://github.com/Whiffe/SCB-dataset)下载，并按照[数据准备说明](datasets/scb_st_dataset4/README.md)放置数据。[公开划分清单](splits/scb_st_dataset4_seed2021.csv)包含 14,797 张训练图像、1,850 张验证图像和 1,850 张测试图像。按 hand-raising、reading、writing 的顺序，CSV 的测试类别数为 1,005、596、249，论文混淆矩阵的对应类别数为 998、585、267。

上述准确率来自原实验测试日志。原训练脚本以 2021 为随机种子，先用 PyTorch `random_split` 切出训练集，再把余下图像分成测试集和验证集。仓库中的 CSV 用于当前公开实验，原实验的逐图名单仍在核对。

## 常用命令

请在仓库根目录执行：

```bash
# SBRC 最终模型
python experiments/sbrc/ablation/train_WMDA.py

# SCB-ST-Dataset4 最终模型
python experiments/scb_st_dataset4/ablation/train_WMDA.py

# 注意力、小波和模型对比示例
python experiments/sbrc/comparison/attention/train_CBAM.py
python experiments/sbrc/comparison/wavelet/train_Morlet.py
python experiments/sbrc/comparison/model/train_ConvNeXt_T.py

# 无需数据集的全部模型前向验证
python scripts/validate_release.py --dataset both

# 校验划分清单并解码检查全部数据图片
python scripts/validate_datasets.py --dataset both --verify-images

# 一批次端到端冒烟测试
python experiments/sbrc/ablation/train_WMDA.py --smoke-test --device cpu

# 单图推理
python demo/inference_demo.py path/to/image.jpg --dataset sbrc
```

所有训练入口共享论文配置，并将结果保存在彼此隔离的 `outputs/<dataset>/<group>/<model>/<timestamp>/` 目录中，避免覆盖已有权重和日志。详细配置见[复现实验说明](docs/REPRODUCIBILITY.md)。

## 发布范围

本仓库不包含 Fig. 13、14、16 的原始绘图代码和逐轮 CSV、Grad-CAM 脚本以及独立参数量/FLOPs 统计脚本；论文中的数值结果与绘图协议已汇总在 [docs/RESULTS.md](docs/RESULTS.md)。

代码使用 [MIT License](LICENSE)，SBRC 数据使用单独的 [`DATA_LICENSE.md`](datasets/sbrc/DATA_LICENSE.md)，SCB-ST-Dataset4 遵循原作者许可。
