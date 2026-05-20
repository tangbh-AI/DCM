import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import copy
import time

# 设置随机种子，保证结果可复现
torch.manual_seed(42)
np.random.seed(42)


# ==========================================
# 1. 配置参数类 (Configuration)
# 参考论文 Section 4.1.2 及附录 Table B.2
# ==========================================
class Config:
    def __init__(self):
        # --- 物理问题设置 ---
        self.L = 2.0  # 空间域长度 [0, 2]
        self.T_final = 1.0  # 最终模拟时间

        # 参数范围 mu = (nu, a)
        self.nu_range = [0.05, 0.15]  # 高斯波宽度的范围
        self.a_range = [0.5, 1.0]  # 对流速度的范围

        # --- NSL 算法设置 ---
        # 优势：使用非常大的时间步长 (dt=0.25)，传统方法通常需要 dt < 0.01
        self.dt = 0.25
        self.num_steps = int(self.T_final / self.dt)  # 总共只需 4 步

        # --- 神经网络设置 (参考 Table B.2) ---
        # 输入维度 3: (x, nu, a)
        # 隐藏层结构: [40, 60, 80, 60, 40]
        self.hidden_layers = [40, 60, 80, 60, 40]

        # --- 训练超参数 ---
        self.n_collocation = 10000  # 每次迭代采样的空间点数 (Nc)
        self.epochs_init = 2500  # 初始条件拟合轮数
        self.epochs_step = 2500  # 每个时间步的拟合轮数
        # 论文建议 Adam 后接 LBFGS，为简化演示，这里仅使用 Adam
        self.lr = 5e-3

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


cfg = Config()


# ==========================================
# 2. 参数化神经网络模型 (Parametric Neural Network)
# ==========================================
class ParametricAdvectionNet(nn.Module):
    def __init__(self):
        super(ParametricAdvectionNet, self).__init__()

        # 输入维度 = 3 (空间 x, 参数 nu, 参数 a)
        input_dim = 3
        layers = []

        # 构建全连接层
        for h_dim in cfg.hidden_layers:
            layers.append(nn.Linear(input_dim, h_dim))
            layers.append(nn.Tanh())  # 论文使用 Tanh 作为激活函数
            input_dim = h_dim

        # 输出层 (u)
        layers.append(nn.Linear(input_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, nu, a):
        # 将空间坐标和物理参数拼接作为输入
        # x: [N, 1], nu: [N, 1], a: [N, 1] -> cat: [N, 3]
        inputs = torch.cat([x, nu, a], dim=1)
        return self.net(inputs)


# ==========================================
# 3. 物理辅助函数 (Physics Helpers)
# ==========================================

def exact_solution(t, x, nu, a):
    """
    1D 线性对流方程的精确解：u(t, x) = u0(x - at)
    其中 u0 是高斯脉冲。包含周期性边界条件。
    """
    # 1. 回溯特征线找到 t=0 时的位置
    # 使用取模运算 (%) 实现周期性边界条件
    x0 = (x - a * t) % cfg.L

    # 2. 计算高斯分布初始值
    # u0(x) = exp( - (x - 0.5)^2 / (2 * nu^2) )
    val = torch.exp(- (x0 - 0.5) ** 2 / (2 * nu ** 2))
    return val


def compute_characteristic_foot(x_next, a, dt):
    """
    计算特征线的脚点 (Lagrangian Step)。
    对于常速度 a，特征线是直线：X(t) = x - a(t_end - t)。
    我们要找从 t^{n+1} (位置 x_next) 回溯 dt 时间后，在 t^n 的位置。
    """
    # 回溯位置
    x_prev = x_next - a * dt
    # 应用周期性边界
    x_prev = x_prev % cfg.L
    return x_prev


def get_random_batch(n_samples, device):
    """
    在空间域和参数域内随机采样 (Meshless 特性)
    """
    x = torch.rand(n_samples, 1, device=device) * cfg.L
    nu = torch.rand(n_samples, 1, device=device) * (cfg.nu_range[1] - cfg.nu_range[0]) + cfg.nu_range[0]
    a = torch.rand(n_samples, 1, device=device) * (cfg.a_range[1] - cfg.a_range[0]) + cfg.a_range[0]
    return x, nu, a


# ==========================================
# 4. 核心算法流程 (Main Algorithm)
# ==========================================

def run_nsl():
    print(f"Start NSL Simulation on {cfg.device}...")

    # 初始化网络
    model = ParametricAdvectionNet().to(cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    # -------------------------------------------------------
    # Phase 1: 学习初始条件 (Fitting Initial Condition, t=0)
    # 对应论文 Algorithm 1, Step 3
    # -------------------------------------------------------
    print(f"\n>>> [Step 0] Learning Initial Condition (t=0)")
    start_t = time.time()

    for epoch in range(cfg.epochs_init):
        optimizer.zero_grad()

        # 1. 随机采样
        x, nu, a = get_random_batch(cfg.n_collocation, cfg.device)

        # 2. 计算精确的目标值 u0
        u_target = exact_solution(0, x, nu, a)

        # 3. 网络预测
        u_pred = model(x, nu, a)

        # 4. 反向传播
        loss = loss_fn(u_pred, u_target)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 500 == 0:
            print(f"    Epoch {epoch + 1}/{cfg.epochs_init}, Loss: {loss.item():.2e}")

    print(f"    Init Time: {time.time() - start_t:.2f}s")

    # -------------------------------------------------------
    # Phase 2: 时间步迭代 (Time Stepping, t=dt, 2dt, ...)
    # 对应论文 Algorithm 1, Step 4-11
    # -------------------------------------------------------
    current_time = 0.0

    for step in range(cfg.num_steps):
        next_time = current_time + cfg.dt
        print(f"\n>>> [Step {step + 1}/{cfg.num_steps}] Time {current_time:.2f} -> {next_time:.2f}")

        # [关键步骤]: 冻结上一时刻的模型 (model_prev)
        # 我们需要用 u^{n} 来计算目标值，它在当前步不应更新参数。
        model_prev = copy.deepcopy(model)
        model_prev.eval()

        step_start = time.time()

        for epoch in range(cfg.epochs_step):
            optimizer.zero_grad()

            # 1. 在当前时刻 t^{n+1} 采样点 x (Meshless)
            x_next, nu, a = get_random_batch(cfg.n_collocation, cfg.device)

            # 2. 半拉格朗日回溯：计算这些点在上一时刻 t^n 的位置 (特征线脚点)
            # \tilde{X} = characteristic_solver(x_next)
            x_prev = compute_characteristic_foot(x_next, a, cfg.dt)

            # 3. 计算目标值 (Label)
            # 目标值 = 上一时刻的模型在脚点处的输出
            # u_target = u^{n}(\tilde{X})
            with torch.no_grad():
                u_target = model_prev(x_prev, nu, a)

            # 4. 当前模型的预测值 u^{n+1}(x)
            u_pred = model(x_next, nu, a)

            # 5. 最小化损失 (Eq 3.3)
            # Loss = || u^{n+1}(x) - u^{n}(\tilde{X}) ||^2
            loss = loss_fn(u_pred, u_target)
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 500 == 0:
                print(f"    Epoch {epoch + 1}/{cfg.epochs_step}, Loss: {loss.item():.2e}")

        print(f"    Step Time: {time.time() - step_start:.2f}s")
        current_time = next_time

    return model


# ==========================================
# 5. 结果可视化 (Visualization)
# ==========================================
def plot_results(model):
    print("\n>>> Plotting Results (Reproducing Figure 4-like plots)...")
    model.eval()

    # 选取三组测试参数 (参考论文 Figure 4)
    # (波宽 nu, 速度 a)
    test_params = [
        (0.075, 0.55),
        (0.1, 0.75),
        (0.125, 0.95)
    ]

    # 生成绘图用的空间网格
    x_plot = torch.linspace(0, cfg.L, 200).reshape(-1, 1).to(cfg.device)
    x_np = x_plot.cpu().numpy()

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for i, (nu_val, a_val) in enumerate(test_params):
        ax = axes[i]

        # 构造参数张量
        nu_tensor = torch.full_like(x_plot, nu_val)
        a_tensor = torch.full_like(x_plot, a_val)

        # 1. 神经网络预测 (t = T_final)
        with torch.no_grad():
            u_pred = model(x_plot, nu_tensor, a_tensor).cpu().numpy()

        # 2. 精确解 (t = T_final)
        u_true = exact_solution(cfg.T_final, x_plot, nu_tensor, a_tensor).cpu().numpy()

        # 3. 初始条件 (t = 0) - 用于展示移动距离
        u_init = exact_solution(0, x_plot, nu_tensor, a_tensor).cpu().numpy()

        # 绘图
        ax.plot(x_np, u_init, 'g:', label='Initial (t=0)', alpha=0.5)
        ax.plot(x_np, u_true, 'k-', linewidth=2, label='Exact (t=1)')
        ax.plot(x_np, u_pred, 'r--', linewidth=2, label='NSL (Ours)')

        ax.set_title(f"Case {i + 1}: nu={nu_val}, a={a_val}")
        ax.set_xlabel("x")
        if i == 0: ax.set_ylabel("u")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    trained_model = run_nsl()
    plot_results(trained_model)