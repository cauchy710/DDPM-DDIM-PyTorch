import torch
from torch import nn
import torch.nn.functional as F
from tqdm import tqdm


# %%训练网络
# 根据时间t来取对应的系数，方便训练时直接根据t选取系数
# 由于x_t同时选64张，需要把维度对齐一致
def extract(v, t, x_shape):
    # V[t]系数，长度为1000的一维常量表 (比如 sqrt_alphas_bar)
    # t[B] x_shape [B,C,H,W]
    out = torch.gather(v, index=t, dim=0).float()
    # [B,1,1,1]，分别代表batch_size,通道数,长,宽
    return out.view([t.shape[0]] + [1] * (len(x_shape) - 1))


# 训练时前向加噪
class GaussianDiffusionTrainer(nn.Module):
    # 定义\alpha相关的表达式
    def __init__(self, model, beta_1, beta_T, T):
        super(GaussianDiffusionTrainer, self).__init__()
        self.model = model
        self.T = T
        self.register_buffer("betas", torch.linspace(beta_1, beta_T, T).double())
        # \beta_t，给定时间T获得beta，自动生成
        alphas = 1.0 - self.betas  # \alpha
        alphas_bar = torch.cumprod(alphas, dim=0)  ## 累乘，得到 alpha_bar
        # 这里和知乎有些不同，没有变形
        self.register_buffer("sqrt_alphas_bar", torch.sqrt(alphas_bar))
        # 提前算好 \sqrt{1 - \bar{\alpha}_t}
        self.register_buffer("sqrt_one_minus_alphas_bar", torch.sqrt(1.0 - alphas_bar))

    # 一步到位，直接从x_0 到 x_t,训练的基础，避免for循环，前向过程的基础是Important1
    def forward(self, x_0):
        # 一步到位前向加噪
        # x_0=[64, 3, 32, 32]
        # 随机生成64个时间步,Q1
        t = torch.randint(self.T, size=(x_0.shape[0],), device=x_0.device)
        # 随机生成一个和x_0形状相同的噪声，这是已知的作为标签label
        noise = torch.randn_like(x_0)  # 人为加入噪声
        # 加噪，按照公式加噪即可，直接从x_0加噪
        x_t = (
            extract(self.sqrt_alphas_bar, t, x_0.shape) * x_0
            + extract(self.sqrt_one_minus_alphas_bar, t, x_0.shape) * noise
        )
        # 直接用1步就把损失函数全部表示了，另外梯度和求优化在main.py里面
        loss = F.mse_loss(self.model(x_t, t), noise, reduction="none")
        return loss


# 反向过程：采样（算法 2）
class GaussianDiffusionSampler(nn.Module):
    # 保存常数系数
    def __init__(
        self,
        model,
        beta_1,
        beta_T,
        T,
        img_size=32,
        mean_type="epsilon",
        var_type="fixedlarge",
    ):
        super(GaussianDiffusionSampler, self).__init__()
        self.model = model
        self.T = T
        self.img_size = img_size
        self.mean_type = mean_type
        self.var_type = var_type
        # beta_1,...,beta_T
        self.register_buffer("betas", torch.linspace(beta_1, beta_T, T).double())
        alphas = 1.0 - self.betas  # alpha_1,...,alpha_T
        alphas_bar = torch.cumprod(alphas, dim=0)
        # 表示q(t-1/t,0)的mu,var
        # 在最前面填充了一个1元素，整个数组往后平移，也就是t-1
        alphas_bar_prev = F.pad(alphas_bar, [1, 0], value=1)[:T]
        ##表示x_0的两个系数
        self.register_buffer("sqrt_recip_alphas_bar", torch.sqrt(1.0 / alphas_bar))
        self.register_buffer(
            "sqrt_recipm1_alphas_bar", torch.sqrt(1.0 / alphas_bar - 1)
        )
        self.register_buffer(
            "posterior_var", self.betas * (1.0 - alphas_bar_prev) / (1.0 - alphas_bar)
        )
        # 第一步后验方差是 0，取对数前用第二步的方差替代，避免 log(0)。
        # 方差的log
        self.register_buffer(
            "posterior_log_var_clipped",
            torch.log(torch.cat([self.posterior_var[1:2], self.posterior_var[1:]])),
        )
        # 均值（x_t-1）用x_0和x_t线性表示，对应x_0和x_t的系数
        self.register_buffer(
            "posterior_mean_coef1",
            torch.sqrt(alphas_bar_prev) * self.betas / (1.0 - alphas_bar),
        )
        self.register_buffer(
            "posterior_mean_coef2",
            torch.sqrt(alphas) * (1.0 - alphas_bar_prev) / (1.0 - alphas_bar),
        )

    # 根据x_t去计算x_0
    # torch.sqrt(1. / alphas_bar - 1)
    # predict，给定x_t,t，噪声输出x_0
    def predict_xstart_from_eps(self, x_t, t, eps):
        return (
            extract(self.sqrt_recip_alphas_bar, t, x_t.shape) * x_t
            - extract(self.sqrt_recipm1_alphas_bar, t, x_t.shape) * eps
        )

    # 计算q(x_{t-1}|x_t,x_0)的均值和方差，式子都在上面已经定义好了
    # 训练时知道真实 x_0，可以直接计算后验 q。
    # 采样时用预测的原图代替 x_0，代入相同的后验均值公式。
    def q_mean_variance(self, x_0, x_t, t):
        posterior_mean = (
            extract(self.posterior_mean_coef1, t, x_t.shape) * x_0
            + extract(self.posterior_mean_coef2, t, x_t.shape) * x_t
        )
        posterior_log_var_clipped = extract(
            self.posterior_log_var_clipped, t, x_t.shape
        )
        return posterior_mean, posterior_log_var_clipped

    def p_mean_variance(self, x_t, t):
        model_log_var = {
            "fixedlarge": torch.log(
                torch.cat([self.posterior_var[1:2], self.betas[1:]])
            ),
            "fixedsmall": self.posterior_log_var_clipped,
        }[self.var_type]
        model_log_var = extract(model_log_var, t, x_t.shape)

        if self.mean_type != "epsilon":
            raise ValueError("仅支持 epsilon 噪声预测")
        # 1. 猜出当前图片 x_t 里的噪声 eps
        eps = self.model(x_t, t)
        # 2. 利用猜出的噪声，反解出预测的原图 x_0 (也就是 \hat{x}_0)
        x_0 = self.predict_xstart_from_eps(x_t, t, eps)
        model_mean, _ = self.q_mean_variance(x_0.clamp(-1, 1), x_t, t)
        return model_mean, model_log_var

    # 为什么要这样做，两种观点，问题。苏剑林博客
    # 算法2的关键步骤，推理
    def forward(self, x_T, process=False):
        x_t = x_T  # 起点
        if process:
            imgs = [torch.clip(x_t, -1, 1).cpu()]
        count_step = 1
        # tqdm 是一个进度条工具。reversed(range(T)) 代表严格按照 999, 998... 到 0 的顺序循环
        for time_step in tqdm(reversed(range(self.T)), desc="Inference"):
            # 建立一个全是当前 time_step 的批次矩阵喂给模型
            t = (
                x_t.new_ones(
                    [
                        x_T.shape[0],
                    ],
                    dtype=torch.long,
                )
                * time_step
            )
            mean, log_var = self.p_mean_variance(x_t, t)  # 计算方差和均值
            # 算法2的结果
            if time_step > 0:
                noise = torch.randn_like(x_t)
            else:
                noise = 0
            x_t = mean + torch.exp(0.5 * log_var) * noise  # 方差先log再exp
            # 需要展示过程时，每隔 50 步和最后一步各保留一帧。
            if process and (count_step % 50 == 0 or time_step == 0):
                imgs.append(torch.clip(x_t, -1, 1).cpu())
            count_step += 1
        x_0 = x_t
        if process:
            imgs = torch.stack(imgs, dim=1)
            return torch.clip(x_0, -1, 1), imgs
        else:
            return torch.clip(x_0, -1, 1)


class DDIM(GaussianDiffusionSampler):
    """与 DDPM 共用噪声调度和从预测噪声反解原图的公式。"""

    def __init__(
        self,
        model,
        beta_1,
        beta_T,
        T,
        img_size=32,
        mean_type="epsilon",
        var_type="fixedlarge",
        clip_denoised=True,
        ddim_eta=0.0,
    ):
        super().__init__(model, beta_1, beta_T, T, img_size, mean_type, var_type)
        if not 0 <= ddim_eta <= 1 or mean_type != "epsilon":
            raise ValueError("DDIM 要求 eta 在 [0, 1] 内，使用 epsilon 预测")
        self.clip_denoised = clip_denoised
        self.ddim_eta = ddim_eta
        # 在最前面填充 1，表示干净图像对应的累积系数。
        self.register_buffer(
            "alphas_bar_prev_whole",
            F.pad(torch.cumprod(1 - self.betas, 0), [1, 0], value=1),
        )

    def forward(self, x_T, sample_steps=20, process=False):
        """sample_steps 是实际去噪次数。默认 20 次对应原来的步长 50。"""
        if not 1 <= sample_steps <= self.T:
            raise ValueError("采样次数必须在 1 到 T 之间")
        x_t = x_T
        if process:
            imgs = [x_t.clamp(-1, 1).cpu()]
        # 例如 1000 → 950 → 900 → ... → 0，网络的时间索引从 0 开始。
        times = torch.linspace(self.T, 0, sample_steps + 1).round().long().tolist()
        for i, j in tqdm(zip(times, times[1:]), total=sample_steps, desc="DDIM"):
            t = x_t.new_full((len(x_t),), i, dtype=torch.long)
            alpha = self.alphas_bar_prev_whole[i].float()
            prev = self.alphas_bar_prev_whole[j].float()
            eps = self.model(x_t, t - 1)
            x_0 = self.predict_xstart_from_eps(x_t, t - 1, eps)
            if self.clip_denoised:
                x_0 = x_0.clamp(-1, 1)

            # 公式 12 给出标准差。方向项用方差，随机噪声乘标准差。
            sigma = self.ddim_eta * torch.sqrt(
                (1 - prev) / (1 - alpha) * (1 - alpha / prev)
            )
            # 保留指向当前脏图方向的成分
            direction = (1 - prev - sigma.square()).clamp_min(0).sqrt() * eps
            x_t = prev.sqrt() * x_0 + direction
            if self.ddim_eta and j:
                x_t = x_t + sigma * torch.randn_like(x_t)
            if process:
                imgs.append(x_t.clamp(-1, 1).cpu())
        result = x_t.clamp(-1, 1)
        return (result, torch.stack(imgs, dim=1)) if process else result
