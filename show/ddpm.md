# 从加噪到去噪，DDPM 和 DDIM 是怎么联系起来的？

生成模型的核心目标是模拟概率分布 $p_{data}$，从而能够采样得到任意图片。由于真实分布极其复杂，机器学习的思路是求一个**简单分布**（如 $X_T \sim \mathcal{N}(0, \mathbf{I})$）到**复杂分布** ($X_0$) 的映射。

通过学习得到一个参数化概率分布 $p_{\theta}(\mathbf{x})$，使其能够拟合真实数据分布 $p_{data}(\mathbf{x})$，此时仅需从简单分布采样即可满足生成需求。
* **VAE (Variational Auto-Encoder)**: 核心思想是先编码再解码
* **DDPM (Denoising Diffusion Probabilistic Models)**: 它是 VAE 的一种拓展，将映射过程分解为连续的**前向加噪**和**反向去噪**过程。

我的理解（参考李宏毅）：反向去噪过程是核心也是目标，但每一步去噪机器学习训练要有数据，这就需要加噪过程。**前向加噪过程是人定的，都是已知的**。

从 [DDPM 论文](https://arxiv.org/abs/2006.11239) 的 Figure 2 看，$q$ 一步步把图片变成噪声，$p_\theta$ 要沿相反方向把噪声还原成图片。下面先走一遍已知的方向。

$$
x_0 \xrightarrow{q} x_1 \xrightarrow{q} \cdots \xrightarrow{q} x_T,
\qquad
x_T \xrightarrow{p_\theta} \cdots \xrightarrow{p_\theta} x_1 \xrightarrow{p_\theta} x_0.
$$

## 前向加噪过程

### 为什么这样定义？

给一张清晰的图片 $x_0$，每一步保留上一张图的一部分，再加一点独立高斯噪声。先人为设定一串比较小的 $\beta_t$，记

$$
\alpha_t=1-\beta_t,\qquad
\bar\alpha_t=\prod_{i=1}^t\alpha_i,\qquad \bar\alpha_0=1.
$$

前向过程是一条马尔可夫链。知道了 $x_{t-1}$，生成 $x_t$ 时就用不到更早的图片。

$$
q(x_t\mid x_{t-1})=\mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t I).
$$

手稿旁边写了一个重采样的小例子。若 $X\sim\mathcal N(\mu,\sigma^2)$，令 $Y=aX+b$，把 $x=(y-b)/a$ 代回密度的指数项，有

$$
-\frac{(x-\mu)^2}{2\sigma^2}
=-\frac{(y-b-a\mu)^2}{2a^2\sigma^2}.
$$

所以 $Y\sim\mathcal N(a\mu+b,a^2\sigma^2)$。现在反过来，从标准正态里抽一个 $z_t$，就能把上面的条件分布写成

$$
x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{1-\alpha_t}\,z_t.
$$

### 能不能从原图直接跳到第 t 步？

把 $x_{t-1}$ 再展开一次。

$$
\begin{aligned}
x_t
&=\sqrt{\alpha_t}\left(\sqrt{\alpha_{t-1}}x_{t-2}
+\sqrt{1-\alpha_{t-1}}z_{t-1}\right)+\sqrt{1-\alpha_t}z_t\\
&=\sqrt{\alpha_t\alpha_{t-1}}x_{t-2}
+\underbrace{\sqrt{\alpha_t(1-\alpha_{t-1})}z_{t-1}}_{X_1}
+\underbrace{\sqrt{1-\alpha_t}z_t}_{X_2}.
\end{aligned}
$$

$X_1,X_2$ 独立、均值为零，方差系数相加正好是

$$
\alpha_t(1-\alpha_{t-1})+1-\alpha_t=1-\alpha_t\alpha_{t-1}.
$$

因此这两项合起来，分布上等价于 $\sqrt{1-\alpha_t\alpha_{t-1}}\,\epsilon$。继续往前代，用数学归纳法就得到

$$
\boxed{x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon},
\qquad \epsilon\sim\mathcal N(0,I).
$$

$$
q(x_t\mid x_0)=\mathcal N(\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I).
$$

> [!abstract] 手稿里的两条式子
> 第一条从 $x_{t-1}$ 加一步噪声，第二条从 $x_0$ 直接得到 $x_t$。两式中的噪声一般不同。$\bar\alpha_t$ 越接近零，原图留下的成分就越少。
>
> **意味着 $x_0$ 直接可以加噪得到 $x_t$，这是训练加噪，包括后面 DDIM 脱离马尔可夫链的基础。**

### 一个加噪的例子

在项目根目录运行 `python noise/learn.py`，对应 [讲稿中的加噪实验](../noise/learn.py)。

![CIFAR-10 汽车，从左上角原图到第 20 步](../noise/forward.png)

左上角是 [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) 测试集中的汽车（索引 6）。从左到右、从上到下看，后面 20 张都从这张原图直接算出来。

> [!example]  如何读图
> 沿用讲稿的演示设置，在 $0.02$ 到 $0.1$ 之间等距取 1000 个 $\beta$，只画前 20 步。为了观察同一处噪点如何变化，固定同一份 $\epsilon$。每帧符合相应的边缘分布，整组图并非每步独立抽噪声的 DDPM 轨迹。
>
> [训练配置](../constant.py) 的范围是 $10^{-4}$ 到 $0.02$。演示加噪更快，不能把图中第 20 步直接当作训练时的第 20 步。

## 反向去噪和变分下界优化

### 反向去噪单位工作

回头看开头那张图。现在只看其中一小段，输入 $x_t$ 和时间 $t$，希望得到 $x_{t-1}$。前向加噪的概率已知，反向的 $q(x_{t-1}\mid x_t)$ 却不好算，因为它还依赖真实的数据分布。

训练时我们手里多了一个条件，知道原图 $x_0$。因此可以先算出 $q(x_{t-1}\mid x_t,x_0)$，再用 $p_\theta(x_{t-1}\mid x_t)$ 去拟合。这里自然有两个问题。

- 为什么可以拿这个带 $x_0$ 的后验来训练？
- 明明要往回走一步，代码里怎么在算噪声的误差 $\|\epsilon-\epsilon_\theta(x_t,t)\|^2$？

## 变分确定损失函数

### 从最大似然到负对数似然的上界

根本目标是最大似然。希望从参数分布中得到真实样本的概率密度尽量大，等价于最小化 $D_{\mathrm{KL}}(p_{\rm data}\Vert p_\theta)$。困难在于中间所有的 $x_{1:T}$ 都要积分掉。

手稿里圈出了 Jensen。先乘除同一个前向分布，把积分改写成期望，再利用 $-\log$ 的凸性。

$$
\begin{aligned}
-\log p_\theta(x_0)
&=-\log\int p_\theta(x_{0:T})\,dx_{1:T}\\
&=-\log\mathbb E_{q(x_{1:T}\mid x_0)}
\left[\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]\\
&\leq\mathbb E_q\left[\log\frac{q(x_{1:T}\mid x_0)}{p_\theta(x_{0:T})}\right]\\
&=\mathbb E_q\left[-\log p(x_T)
-\sum_{t=1}^T\log\frac{p_\theta(x_{t-1}\mid x_t)}{q(x_t\mid x_{t-1})}\right].
\end{aligned}
$$

负对数似然得到上界，换回对数似然就是变分下界。接下来把 $t=1$ 单独拿出来。对 $t\ge2$，用贝叶斯公式把前向的条件概率倒过来。

$$
q(x_t\mid x_{t-1})
=q(x_t\mid x_{t-1},x_0)
=\frac{q(x_{t-1}\mid x_t,x_0)q(x_t\mid x_0)}
{q(x_{t-1}\mid x_0)}.
$$

第一步等号用到了马尔可夫性。代回去之后，手稿红笔标出的那些项可以前后消掉。

$$
q(x_1\mid x_0)\prod_{t=2}^T
\frac{q(x_t\mid x_0)}{q(x_{t-1}\mid x_0)}=q(x_T\mid x_0).
$$

于是要最小化的上界分成三部分。

$$
\begin{aligned}
L_{\rm vlb}&=\mathbb E_q\left[L_T+\sum_{t=2}^T L_{t-1}+L_0\right],\\
L_T&=D_{\rm KL}(q(x_T\mid x_0)\Vert p(x_T)),\\
L_{t-1}&=D_{\rm KL}(q(x_{t-1}\mid x_t,x_0)\Vert p_\theta(x_{t-1}\mid x_t)),\\
L_0&=-\log p_\theta(x_0\mid x_1).
\end{aligned}
$$

$L_T$ 在前向过程和先验固定时与网络无关。$L_0$ 对应最后一步还原图片。中间的 $L_{t-1}$ 就解释了为什么要算刚才那个带原图的后验。

### 把后验的均值和方差算出来

$$
q(x_{t-1}\mid x_t,x_0)
=\frac{q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}.
$$

右边三个分布都已知。代入高斯密度、对 $x_{t-1}$ 配方，得到 $\mathcal N(\tilde\mu_t,\tilde\beta_t I)$，其中

$$
\begin{aligned}
\tilde\beta_t&=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t,\\
\tilde\mu_t&=
\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t.
\end{aligned}
$$

这里先记住，均值是 $x_0$ 和 $x_t$ 的线性组合。再把一步加噪公式倒过来，

$$
x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon}{\sqrt{\bar\alpha_t}},
\qquad
\tilde\mu_t=\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\right).
$$

现在右边只剩下一个采样时不知道的量，$\epsilon$。用神经网络去猜它，就得到了 $\mu_\theta$。

### 为什么最后只需要预测噪声？

手稿旁边问了句「$p,q$ 均为 Gauss，为什么？」上面的后验是算出来的，反向模型的高斯形式是我们选定的。令 $p_\theta=\mathcal N(\mu_\theta,\sigma_t^2 I)$。讲稿引用的 DDPM 论文讨论了两种固定方差，$\sigma_t^2=\beta_t$ 或 $\tilde\beta_t$，分别对应代码的 `fixedlarge` 和 `fixedsmall`（$t>1$）。

先看讲稿里一维高斯之间的 KL 公式。

$$
D_{\rm KL}(\mathcal N(\mu_1,\sigma_1^2)\Vert\mathcal N(\mu_2,\sigma_2^2))
=\log\frac{\sigma_2}{\sigma_1}
+\frac{\sigma_1^2+(\mu_1-\mu_2)^2}{2\sigma_2^2}-\frac12.
$$

固定方差后，只有均值差与网络有关。把上面的两个均值相减，$x_t$ 抵消了。

$$
\begin{aligned}
L_{t-1}
&=\frac{1}{2\sigma_t^2}\|\tilde\mu_t-\mu_\theta\|^2+C_t\\
&=\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}
\|\epsilon-\epsilon_\theta(x_t,t)\|^2+C_t.
\end{aligned}
$$

训练算法进一步去掉随时间变化的权重，得到简化目标

$$
L_{\rm simple}=\mathbb E_{x_0,t,\epsilon}
\left\|\epsilon-\epsilon_\theta\left(
\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon,t\right)\right\|^2.
$$

这里的 $\epsilon$ 是前向时自己加进去的，天然就有了标签。

## 代码讲解算法细节

### Algorithm 1，模拟噪声

从训练集抽取 $x_0$，从 $\{1,\ldots,T\}$ 均匀抽取 $t$，再抽取 $\epsilon\sim\mathcal N(0,I)$。直接算 $x_t$，让网络猜噪声，最后对上面的平方误差做梯度下降。重复到训练结束。

- [GaussianDiffusionTrainer](../diffusion.py#L19) 为一个 batch 中的每张图分别抽时间步。公式里的 $1,\ldots,T$ 在代码里对应 $0,\ldots,T-1$。
- [TimeEmbedding](../model.py#L10) 把时间编码成条件信息，[UNet](../model.py#L166) 接收脏图和时间，输出与原图同形状的噪声。
- [train](../main.py#L77) 对损失取平均、反向传播、裁剪梯度、更新参数，再调用 [ema](../main.py#L54) 更新采样用的模型。

### Algorithm 2，反向采样

从 $x_T\sim\mathcal N(0,I)$ 开始，按 $T,T-1,\ldots,1$ 往回走。若 $t>1$，重新抽 $z\sim\mathcal N(0,I)$，最后一步取 $z=0$。

$$
x_{t-1}=\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{1-\alpha_t}{\sqrt{1-\bar\alpha_t}}
\epsilon_\theta(x_t,t)\right)+\sigma_t z.
$$

那为什么 [GaussianDiffusionSampler](../diffusion.py#L53) 里还要绕一下，先预测 $x_0$？

手稿上专门把这一段拆成两步。先用 `predict_xstart_from_eps` 反解原图，

$$
\hat x_0=\frac{1}{\sqrt{\bar\alpha_t}}x_t
-\sqrt{\frac1{\bar\alpha_t}-1}\,\epsilon_\theta(x_t,t).
$$

再用 `q_mean_variance`，把 $\hat x_0$ 和 $x_t$ 代入前面算出来的两个系数，得到 $\mu_\theta$。这就是手稿里写的「整个过程是线性的」。

> [!warning] ==AI 补充：这里的线性指固定时间步下的代数代换。代码会把预测的原图裁剪到 $[-1,1]$，只有裁剪没有改变数值时，才与直接代入算法 2 的均值完全相同。==

## DDIM 过程

### 先看两次推理

| 讲稿中的进度条 | 最后显示的用时 | 最后显示的速度 |
|---|---|---|
| 1000 次 | 00:44 | 22.60 it/s |
| 20 次 | 00:00 | 20.61 it/s |

每秒做的次数差不多，差得多的是总共做了多少次。手稿还记了一个特点，固定初始噪声时，确定性采样在不同步数下生成的样本可以有相近的语义。

### 苏剑林思路，训练依赖什么，采样依赖什么？

回想 DDPM 的推导路线。

$$
q(x_t\mid x_{t-1})\longrightarrow q(x_t\mid x_0)
\longrightarrow q(x_{t-1}\mid x_t,x_0)
\longrightarrow p_\theta(x_{t-1}\mid x_t).
$$

训练时直接从 $x_0$ 得到 $x_t$，损失函数依赖的是 $q(x_t\mid x_0)$。采样时用到的却是反向一步的分布。能不能保留前者，重新构造后者？

> [!definition] 手稿里的两套记号
> 苏剑林推导页用带横线的字母表示信号和噪声的**系数**。这里分别写成 $a_t=\sqrt{\bar\alpha_t}$ 和 $b_t=\sqrt{1-\bar\alpha_t}$。DDIM 论文式 (12) 截图中的 $\alpha_t$ 对应本文的累积量 $\bar\alpha_t$。手稿的 $\delta_t$ 对应式 (12) 的 $\sigma_t$。

要保证前后两个时刻的边缘分布相容，就要求

$$
\int q_\delta(x_{t-1}\mid x_t,x_0)\,q(x_t\mid x_0)\,dx_t
=q(x_{t-1}\mid x_0).
$$

假设条件分布为 $\mathcal N(kx_t+\tau x_0,\delta_t^2 I)$。再用一遍前面加噪时用过的办法，把它写成随机变量。

$$
\begin{aligned}
x_{t-1}&=kx_t+\tau x_0+\delta_t z_t\\
&=k(a_t x_0+b_t\epsilon)+\tau x_0+\delta_t z_t\\
&=(ka_t+\tau)x_0+kb_t\epsilon+\delta_t z_t.
\end{aligned}
$$

希望它与 $a_{t-1}x_0+b_{t-1}\epsilon'$ 同分布。$\epsilon,z_t$ 相互独立，比较均值和方差就有

$$
\begin{cases}
ka_t+\tau=a_{t-1},\\
k^2b_t^2+\delta_t^2=b_{t-1}^2.
\end{cases}
\qquad\Longrightarrow\qquad
\begin{cases}
k=\dfrac{\sqrt{b_{t-1}^2-\delta_t^2}}{b_t},\\
\tau=a_{t-1}-ka_t.
\end{cases}
$$

这里取正根，$\delta_t$ 还有选择余地。这样构造的反向条件显式依赖 $x_0$，所对应的前向过程一般不再是马尔可夫链。

### 用当前脏图预测原图

$$
\hat x_0=\frac{x_t-b_t\epsilon_\theta(x_t,t)}{a_t}.
$$

把原来均值里的 $x_0$ 换成 $\hat x_0$，再把 $k$ 代回去。

$$
\begin{aligned}
\mu_\theta
&=k(x_t-a_t\hat x_0)+a_{t-1}\hat x_0\\
&=\sqrt{b_{t-1}^2-\delta_t^2}\,\epsilon_\theta(x_t,t)+a_{t-1}\hat x_0\\
&=\frac{a_{t-1}}{a_t}(x_t-b_t\epsilon_\theta)
+\sqrt{b_{t-1}^2-\delta_t^2}\,\epsilon_\theta.
\end{aligned}
$$

这正是讲稿里接下来要看的 DDIM 论文式 (12)。把下一站写成 $s<t$，相邻一步时取 $s=t-1$。

$$
x_s=
\underbrace{\sqrt{\bar\alpha_s}
\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon_\theta(x_t,t)}
{\sqrt{\bar\alpha_t}}}_{\text{predicted }x_0\text{ contribution}}
+\underbrace{\sqrt{1-\bar\alpha_s-\sigma_{t\to s}^2}\,\epsilon_\theta(x_t,t)}_{\text{direction to }x_t}
+\underbrace{\sigma_{t\to s}z}_{\text{random noise}}.
$$

[DDIM.forward](../diffusion.py#L180) 中的三项依次对应预测原图的贡献、指向当前脏图的方向和新抽取的随机噪声。

### 为什么训练不变？

前向依旧能从 $x_0$ 直接到 $x_t$，网络做的事情依旧是预测这一步加进去的噪声。手稿从变分角度写成

$$
J_\delta=L_\gamma+C,\qquad
L_\gamma=\sum_{t=1}^T\gamma_t\,
\mathbb E\|\epsilon-\epsilon_\theta(x_t,t)\|^2.
$$

> [!warning] ==AI 补充：这里的变分关系针对正的噪声尺度。若各时间步的参数独立，每一项乘正权重并不改变它各自的最优解。本项目各步共用 U-Net，不能据此断言任意权重训练出的网络都相同。实际做法是复用已经按简化目标训练好的噪声网络。==

### 从确定性采样到连续时间

取 $\delta_t=0$，给定初始 $x_T$，反向每一步就都确定了。式 (12) 两边除以信号系数，移项得到

$$
\frac{x_{t-1}}{a_{t-1}}-\frac{x_t}{a_t}
=\left(\frac{b_{t-1}}{a_{t-1}}-\frac{b_t}{a_t}\right)\epsilon_\theta(x_t,t).
$$

把 $t-1$ 换成 $t-\Delta t$，记

$$
\bar x(t)=\frac{x_t}{\sqrt{\bar\alpha_t}},\qquad
\rho(t)=\sqrt{\frac{1-\bar\alpha_t}{\bar\alpha_t}},\qquad
x_t=\frac{\bar x(t)}{\sqrt{1+\rho(t)^2}}.
$$

于是 $\bar x(t-\Delta t)-\bar x(t)=[\rho(t-\Delta t)-\rho(t)]\epsilon_\theta(x_t,t)$。令 $\Delta t\to0$，就得到手稿最后一页的微分形式

$$
d\bar x(t)=\epsilon_\theta\left(\frac{\bar x(t)}{\sqrt{1+\rho(t)^2}},t\right)d\rho(t).
$$

> [!warning] ==AI 补充：手稿把连续时间变量也写作 $\sigma$，这里改用 $\rho$，避免与随机项的标准差混淆。$\bar\alpha_T\to0$ 时 $\rho(T)\to\infty$ 是极限说法。实际代码从有限的 $T$ 和标准高斯 $x_T$ 开始。==

### 跳步时怎样选方差？

手稿末尾的式 (16) 取 $t=\tau_i,\ s=\tau_{i-1}$，可写成

$$
\sigma_{t\to s}=\eta
\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}
\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}.
$$

- $\eta=0$ 时不再抽取额外噪声。
- $\eta=1$ 且 $s=t-1$ 时，$\sigma_{t\to s}^2=\tilde\beta_t$，对应 DDPM 的后验方差选择。手稿另列的 $\beta_t$ 是另一种固定方差。

> [!warning] ==AI 补充：手稿在列举取值时混用了标准差和方差。方向项中减的是 $\sigma^2$，随机噪声前乘的是 $\sigma$。项目的 DDPM 默认用 fixedlarge，因此不能直接把它与 $\eta=1$ 的结果画等号。==

## 运行

讲稿最后一张训练截图记录了 `50000/50000`、用时 `2:14:30`、`6.20 it/s`、`loss=0.023`。这里是进度条最后一次显示的损失。

从项目根目录运行，采样默认读取 `ddpm_cifar10_ema.pt`。对应 [训练入口](../main.py#L77) 和 [采样入口](../main.py#L186)。

```bash
# 加噪例子
python noise/learn.py

# 固定初始噪声，分别看跳步和逐步去噪
python main.py ddim --steps 20 --seed 42 --count 1 --process
python main.py ddpm --seed 42 --count 1 --process
```

## 参考文献与资料
**原论文：** [DDPM](https://arxiv.org/abs/2006.11239), [DDIM](https://arxiv.org/abs/2010.02502)
1. **一文解释 Diffusion Model (一) DDPM 理论推导** - 知乎
   [查看文章](https://zhuanlan.zhihu.com/p/565901160)
2. **Diffusion Model 详解：直观理解、数学原理、PyTorch 实现** - OpenMMLab
   [查看文章](https://zhuanlan.zhihu.com/p/638442430)
3. **一文带你看懂DDPM和DDIM（含原理简易推导，pytorch代码）** - Deja vu
   [查看文章](https://zhuanlan.zhihu.com/p/666552214)
4. **代码来源：** [pytorch-ddpm (GitHub)](https://github.com/w86763777/pytorch-ddpm)
   *注：与资料 3 的代码基本一致*
5. **CSDN：** DDPM：Denoising Diffusion Probabilistic Models 去噪扩散概率模型
6. **苏剑林博客：** 1，3，4（关于 DDIM 的深入推导）
7. **B站视频：** 李宏毅讲解 DDPM 视频系列
8. 深度学习部分：https://www.rethink.fun/ Rethink Fun 深度学习
