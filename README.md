# DDPM & DDIM · CIFAR-10 复现记录

我用 PyTorch 在 CIFAR-10 上训练了一个预测噪声的 U-Net，再用同一份权重分别做 DDPM 和 DDIM 采样。这里记录我当时的推导、训练过程和复现实验。

[数学推导与代码对照](show/ddpm.md) · [前向加噪演示](noise/forward.png) · [EMA 权重](ddpm_cifar10_ema.pt)

<img src="show/samples.png" width="544" alt="DDIM 50 步生成的 32 张 CIFAR-10 样本">

上图用第 50,000 步的 EMA 权重生成。DDIM 去噪 50 次，η = 0，随机种子为 42。原图每张 32 × 32，部分样本仍比较模糊。

## 我做了什么

- **推导**　从「为什么能一步加噪」出发，整理了反向后验、变分下界和噪声预测损失，再推到 DDIM 为什么可以跳步采样。
- **训练**　在 CIFAR-10 上跑完 50,000 步，batch size 为 64，学习率为 0.0002，扩散时间步为 1,000。保留训练过程记录，导出约 34.5 MiB 的 EMA 权重供推理。
- **采样**　整理了 DDPM 和 DDIM 的统一入口，修正了 DDIM 随机项和 EMA 评估模式，验证了固定种子下的确定性采样与断点续训。

## 代码来源

训练框架和 U-Net 参考 [w86763777/pytorch-ddpm](https://github.com/w86763777/pytorch-ddpm)（[上游许可](https://github.com/w86763777/pytorch-ddpm/blob/master/LICENSE)），也参考了 [Deja vu 的推导与实现](https://zhuanlan.zhihu.com/p/666552214)。原论文见 [DDPM](https://arxiv.org/abs/2006.11239) 和 [DDIM](https://arxiv.org/abs/2010.02502)。

## 目录

| 文件 | 内容 |
| --- | --- |
| [constant.py](constant.py) | 训练参数、噪声调度和采样设置 |
| [model.py](model.py) | 时间嵌入、残差块、注意力和 U-Net |
| [diffusion.py](diffusion.py) | 前向加噪、训练损失、DDPM 与 DDIM 采样 |
| [main.py](main.py) | 训练、续训、EMA 更新与推理 |
| [noise/learn.py](noise/learn.py) | 用一张汽车图片演示加噪并检验反解公式 |
| [show/ddpm.md](show/ddpm.md) | 从手写讲稿整理的数学推导与实验记录 |

## 如何运行

在项目根目录执行。先按 [PyTorch 安装指南](https://pytorch.org/get-started/locally/) 安装匹配显卡的 `torch` 和 `torchvision`，再安装其余依赖。我的测试环境为 PyTorch 2.11.0、torchvision 0.26.0、CUDA 12.6。

```bash
python -m pip install tqdm tensorboard

# 用仓库自带的权重复现上图，无需下载训练集
python main.py ddim --steps 50 --count 32 --seed 42

# 用同一份权重运行 DDPM，完整去噪 1000 次
python main.py ddpm --count 1 --seed 42 --process

# 加噪演示和从头训练会自动下载 CIFAR-10
python noise/learn.py
python main.py train
```

默认使用 CUDA。采样和训练结果按运行时间分目录保存在 `logs/DDPM_CIFAR10_EPS/`。续训用 `python main.py train --resume <完整检查点路径>`，单独的 EMA 权重仅供推理。
