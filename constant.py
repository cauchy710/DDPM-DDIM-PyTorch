# 优化器
warmup = 5000
# 训练
batch_size_own = 64  # B=64，一次处理64张图片
num_workers = 0
lr = 2e-4
total_steps = 50000
grad_clip = 1
ema_decay = 0.9999
# 评估
sample_size = 64
sample_step = 1000
save_step = 5000
# unet模型
T = 1000  # 总时间步
ch = 64
ch_mult = [1, 2, 2, 2]
attn = [1]
num_res_blocks = 2
dropout = 0.1

# trainer，初始噪声方差和最终噪声方差
beta_1 = 1e-4
beta_T = 0.02

# sampler
img_size = 32  # 32*32
mean_type = "epsilon"
var_type = "fixedlarge"  # DDPM 反向采样使用 beta_t 作为方差
logdir = "./logs/DDPM_CIFAR10_EPS"  # 历史训练目录
ddim_steps = 20  # 每次预览执行 20 次去噪
