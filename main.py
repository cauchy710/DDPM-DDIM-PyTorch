import copy
import argparse
from pathlib import Path
from datetime import datetime
import torch
from torchvision.datasets import CIFAR10
from torchvision import transforms
from torch.utils.data import DataLoader
from torchvision.utils import make_grid, save_image
from constant import (
    T,
    ch,
    ch_mult,
    attn,
    num_res_blocks,
    dropout,
    beta_1,
    beta_T,
    img_size,
    mean_type,
    var_type,
    lr,
    warmup,
    grad_clip,
    batch_size_own,
    num_workers,
    sample_size,
    sample_step,
    save_step,
    ema_decay,
    total_steps,
    logdir,
    ddim_steps,
)
from tqdm import trange
from model import UNet
from diffusion import GaussianDiffusionTrainer, GaussianDiffusionSampler, DDIM


def build_model():
    return UNet(T, ch, ch_mult, attn, num_res_blocks, dropout)


def new_run(name):
    # 每次单独建目录，防止覆盖原来的权重和采样图。
    path = Path(logdir) / (name + datetime.now().strftime("_%Y%m%d_%H%M%S_%f"))
    path.mkdir(parents=True)
    print("输出目录", path)
    return path


@torch.no_grad()
# 指数平滑模型，附录B中强调，每次只更新0.0001，用备份的数据当主体
def ema(source, target, decay):
    # source: 训练更新的模型
    # target: 后台备份的模型
    # decay: 衰减率，constant.py 里设的是 0.9999，进行0.0001的新特征更新
    source_dict = source.state_dict()
    target_dict = target.state_dict()
    for key in source_dict.keys():
        target_dict[key].copy_(
            target_dict[key] * decay + source_dict[key] * (1 - decay)
        )


def infiniteloop(dataloader):
    while True:
        for x, _ in dataloader:
            yield x


def warmup_lr(step):
    return min(step, warmup) / warmup


# 设定 warmup=5000，防止数值爆炸，学习率从0增加到100%的设定值（2e-4）
def train(resume=None, device="cuda", steps=total_steps):
    from torch.utils.tensorboard import SummaryWriter

    # 准备数据集，dataloader拼成一批[64，3，32，32]
    dataset = CIFAR10(
        root="./data",
        train=True,
        download=True,
        transform=transforms.Compose(
            [
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ]
        ),
    )  # 像素值映为-1到1的小数
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size_own,
        shuffle=True,
        num_workers=num_workers,
        drop_last=True,
    )
    datalooper = infiniteloop(dataloader)  # 生成迭代器,无限数据
    net_model = build_model().to(device)
    # 复制一份做指数滑动平均。采样时关闭这份模型的 Dropout。
    ema_model = copy.deepcopy(net_model).requires_grad_(False).eval()
    # 配置数值优化器，optim调参
    optim = torch.optim.Adam(net_model.parameters(), lr=lr)  # Adam梯度下降优化器
    # Adam梯度下降优化器,lr是步长
    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda=warmup_lr)

    # 前向加噪算损失loss
    trainer = GaussianDiffusionTrainer(net_model, beta_1, beta_T, T).to(device)
    # 采样方式，每隔1000步生成一张图测试能力（可以用GaussianDiffusionsample）
    ema_sampler = DDIM(ema_model, beta_1, beta_T, T, img_size, mean_type, var_type).to(
        device
    )

    start_step = 0
    if resume:
        ckpt = torch.load(resume, map_location="cpu", weights_only=True)
        if "optim" not in ckpt:
            raise ValueError("续训需要完整检查点，单独的 EMA 权重仅供推理")
        net_model.load_state_dict(ckpt["net_model"])
        ema_model.load_state_dict(ckpt["ema_model"])
        optim.load_state_dict(ckpt["optim"])
        sched.load_state_dict(ckpt["sched"])
        # 旧的中间存档 step 从 0 开始，调度器记录的才是已完成的更新次数。
        start_step = sched.last_epoch
        x_T = ckpt["x_T"].to(device)
        del ckpt
    else:
        # 每次从相同的高斯噪声开始采样，方便对比训练效果。
        x_T = torch.randn(sample_size, 3, img_size, img_size, device=device)
    if start_step >= steps:
        raise ValueError(f"已经完成 {start_step} 步，请增大目标总步数")

    output = new_run("train")
    (output / "sample").mkdir()

    def save_checkpoint(name, step):
        torch.save(
            dict(
                net_model=net_model.state_dict(),
                ema_model=ema_model.state_dict(),
                sched=sched.state_dict(),
                optim=optim.state_dict(),
                step=step,
                x_T=x_T,
            ),
            output / name,
        )

    with (
        SummaryWriter(str(output)) as writer,
        trange(start_step + 1, steps + 1) as pbar,
    ):
        grid = (
            make_grid(next(iter(dataloader))[0][:sample_size]) + 1
        ) / 2  # 反向归一化
        writer.add_image("real_sample", grid, start_step)
        for step in pbar:
            # 把上一步残留的梯度清零，避免梯度累加。
            optim.zero_grad()
            x_0 = next(datalooper).to(device)
            loss = trainer(x_0).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                net_model.parameters(), grad_clip
            )  # 梯度裁剪
            optim.step()
            sched.step()  # warmup 调整学习率
            ema(net_model, ema_model, ema_decay)
            writer.add_scalar("loss", loss.item(), step)
            pbar.set_postfix(loss=f"{loss.item():.4f}")
            if sample_step > 0 and step % sample_step == 0:
                with torch.no_grad():
                    grid = (
                        make_grid(ema_sampler(x_T, sample_steps=ddim_steps)) + 1
                    ) / 2
                    save_image(grid, output / "sample" / f"{step}.png")
                    writer.add_image("sample", grid, step)
            if save_step > 0 and step % save_step == 0:
                save_checkpoint(f"ckpt_{step}.pt", step)
    save_checkpoint("ckpt_final.pt", steps)


@torch.inference_mode()
def sample(method, checkpoint, steps, eta, count, seed, process, device):
    # 加载滑动平均模型，DDPM 和 DDIM 使用同一份权重。
    model = build_model()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("ema_model", state))
    del state
    args = (model, beta_1, beta_T, T, img_size, mean_type, var_type)
    sampler = (
        DDIM(*args, ddim_eta=eta)
        if method == "ddim"
        else GaussianDiffusionSampler(*args)
    )
    sampler.to(device).eval()
    torch.manual_seed(seed)
    # 生成一批“电视雪花”高斯噪声图 x_T。
    x_T = torch.randn(count, 3, img_size, img_size, device=device)
    # DDPM 走完 1000 步马尔可夫链，DDIM 可以跳步。
    kwargs = {"sample_steps": steps} if method == "ddim" else {}
    result = sampler(x_T, process=process, **kwargs)
    output = new_run(method)
    if process:
        result, imgs = result
        for i, frames in enumerate(imgs):
            save_image((frames + 1) / 2, output / f"process_{i}.png", nrow=20)
    save_image((result + 1) / 2, output / "sample.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="CIFAR-10 扩散模型训练与采样")
    parser.add_argument("mode", choices=["train", "ddpm", "ddim"])
    parser.add_argument("--resume", type=Path, help="续训使用完整检查点")
    parser.add_argument("--checkpoint", type=Path, default=Path("ddpm_cifar10_ema.pt"))
    parser.add_argument("--steps", type=int, help="训练目标总步数或 DDIM 去噪次数")
    parser.add_argument("--eta", type=float, default=0.0)
    parser.add_argument("--count", type=int, default=sample_size)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--process", action="store_true", help="保存中间去噪过程")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    opt = parser.parse_args()
    if opt.device == "cuda" and not torch.cuda.is_available():
        parser.error(
            "CUDA 不可用，请检查 PyTorch 环境。轻量测试可显式指定 --device cpu"
        )
    if opt.mode != "train" and opt.resume:
        parser.error("--resume 仅用于训练")
    if opt.mode == "ddpm" and opt.steps is not None:
        parser.error("DDPM 固定执行全部扩散步")
    if opt.mode != "ddim" and opt.eta:
        parser.error("--eta 仅用于 DDIM")
    if opt.mode == "train":
        train(opt.resume, opt.device, total_steps if opt.steps is None else opt.steps)
    else:
        sample(
            opt.mode,
            opt.checkpoint,
            ddim_steps if opt.steps is None else opt.steps,
            opt.eta,
            opt.count,
            opt.seed,
            opt.process,
            opt.device,
        )
