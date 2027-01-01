"""运行 python noise/learn.py，复现讲稿中的一步加噪实验。"""

from pathlib import Path

import torch
from torchvision.datasets import CIFAR10
from torchvision.transforms.functional import to_tensor
from torchvision.utils import save_image

ROOT = Path(__file__).resolve().parents[1]


def main():
    dataset = CIFAR10(ROOT / "data", train=False, download=True)
    # 选测试集里第一辆汽车，保留原始 32×32 像素。
    index = dataset.targets.index(dataset.class_to_idx["automobile"])
    image, _ = dataset[index]
    x_0 = to_tensor(image) * 2 - 1

    # 沿用讲稿的演示参数，1000 个等距的 beta 中只展示前 20 步。
    betas = torch.linspace(0.02, 0.1, 1000, dtype=torch.float64)
    alpha_bar = (1 - betas).cumprod(0)[:20, None, None, None]
    # 固定同一份噪声，直观看到原图信号逐渐减弱。
    noise = torch.randn(x_0.shape, generator=torch.Generator().manual_seed(42))
    x_t = alpha_bar.sqrt() * x_0 + (1 - alpha_bar).sqrt() * noise

    # 从加噪结果反解原图，检查两个根号系数以及广播维度。
    recovered = (x_t - (1 - alpha_bar).sqrt() * noise) / alpha_bar.sqrt()
    torch.testing.assert_close(recovered, x_0.double().expand_as(x_t))
    assert x_t.shape == (20, 3, 32, 32)
    frames = torch.cat([x_0[None], x_t])
    # 反归一化只用于显示。每行 7 张，左上角为原图。
    path = ROOT / "noise" / "forward.png"
    save_image(
        ((frames + 1) / 2).repeat_interleave(3, 2).repeat_interleave(3, 3), path, nrow=7
    )
    print(f"CIFAR-10 test #{index} -> {path}")


if __name__ == "__main__":
    main()
