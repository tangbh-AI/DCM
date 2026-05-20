import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import copy
import time

# ==========================================
# 0. 全局设置
# ==========================================
# 论文指出 Vlasov 算例需要双精度 (Double Precision) 以捕捉细微结构
torch.set_default_dtype(torch.float64)
torch.manual_seed(42)
np.random.seed(42)


# ==========================================
# 1. 配置参数 (Configuration)
# ==========================================
class Config:
    def __init__(self):
        # --- 物理域 (x, v) ---
        self.x_min, self.x_max = 0.0, 2 * np.pi
        self.v_min, self.v_max = -6.0, 6.0
        self.L_x = self.x_max - self.x_min
        self.L_v = self.v_max - self.v_min

        # --- 时间设置 ---
        # 模拟到 t=4.5 (对应论文 Figure 8)
        self.T_final = 4.5
        # NSL 方法的核心优势: 使用巨大的时间步长 dt=1.5 (仅需3步)
        self.dt = 1.5
        self.num_steps = int(self.T_final / self.dt)

        # --- 特征线求解设置 ---
        # 训练时用于计算脚点的数值积分子步数
        self.ode_substeps_train = 5

        # --- 神经网络设置 ---
        # 输入: (x, v), 隐藏层: [40, 40, 40, 40, 40]
        self.hidden_layers = [60, 60, 60, 60, 60]

        # --- 训练超参数 ---
        self.n_collocation = 20000  # 采样点数
        self.epochs_init = 20000  # 初始条件训练轮数
        self.epochs_step = 20000  # 时间步迭代训练轮数
        self.lr = 1e-3

    @property
    def device(self):
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


cfg = Config()


# ==========================================
# 2. Vlasov 神经网络模型
# ==========================================
class VlasovNet(nn.Module):
    def __init__(self):
        super(VlasovNet, self).__init__()
        input_dim = 2
        layers = []
        for h_dim in cfg.hidden_layers:
            layers.append(nn.Linear(input_dim, h_dim))
            # Tanh 适合拟合光滑的分布函数
            layers.append(nn.Tanh())
            input_dim = h_dim
        layers.append(nn.Linear(input_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x, v):
        # 拼接 x 和 v: [Batch, 2]
        return self.net(torch.cat([x, v], dim=1))


# ==========================================
# 3. 物理与数值方法 (特征线求解)
# ==========================================

def exact_initial_condition(x, v):
    """
    论文中的初始条件:
    u0(x, v) = (1/sqrt(2pi)) * exp(-v^2/2) * (1 + 0.5cos(x))
    """
    term1 = (1.0 / np.sqrt(2 * np.pi)) * torch.exp(-0.5 * v ** 2)
    term2 = 1.0 + 0.5 * torch.cos(x)
    return term1 * term2


def apply_periodic_boundary(x, v):
    """应用周期性边界条件"""
    x = x % cfg.L_x
    v = (v - cfg.v_min) % cfg.L_v + cfg.v_min
    return x, v


def dynamics_ode(x, v):
    """
    Vlasov 方程的特征线 ODE (Hamiltonian dynamics):
    dx/dt = v
    dv/dt = sin(x)
    """
    dxdt = v
    dvdt = torch.sin(x)
    return dxdt, dvdt


def rk4_step(x, v, dt):
    """四阶龙格-库塔 (RK4) 单步积分"""
    k1_x, k1_v = dynamics_ode(x, v)
    k2_x, k2_v = dynamics_ode(x + 0.5 * dt * k1_x, v + 0.5 * dt * k1_v)
    k3_x, k3_v = dynamics_ode(x + 0.5 * dt * k2_x, v + 0.5 * dt * k2_v)
    k4_x, k4_v = dynamics_ode(x + dt * k3_x, v + dt * k3_v)

    x_new = x + (dt / 6.0) * (k1_x + 2 * k2_x + 2 * k3_x + k4_x)
    v_new = v + (dt / 6.0) * (k1_v + 2 * k2_v + 2 * k3_v + k4_v)
    return x_new, v_new


def solve_characteristic_backward(x_next, v_next, total_dt, n_substeps):
    """
    数值回溯特征线:
    从 t+dt 时刻回溯 total_dt 到 t 时刻，寻找脚点 (Foot)。
    """
    dt_sub = -total_dt / n_substeps  # 时间反向
    x_curr, v_curr = x_next, v_next

    for _ in range(n_substeps):
        x_curr, v_curr = rk4_step(x_curr, v_curr, dt_sub)

    x_foot, v_foot = apply_periodic_boundary(x_curr, v_curr)
    return x_foot, v_foot


def get_random_batch(n_samples, device):
    """在相空间随机采样"""
    x = torch.rand(n_samples, 1, device=device) * cfg.L_x + cfg.x_min
    v = torch.rand(n_samples, 1, device=device) * cfg.L_v + cfg.v_min
    return x, v


# ==========================================
# 4. NSL 训练主循环
# ==========================================

def run_vlasov_nsl():
    print(f"Start Vlasov Simulation on {cfg.device}...")

    model = VlasovNet().to(cfg.device)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr)
    loss_fn = nn.MSELoss()

    # ------------------------------------------------
    # Step 0: 学习初始条件 (t=0)
    # ------------------------------------------------
    print(f"\n>>> [Step 0] Learning Initial Condition")
    start_t = time.time()
    for epoch in range(cfg.epochs_init):
        optimizer.zero_grad()
        x, v = get_random_batch(cfg.n_collocation, cfg.device)
        u_target = exact_initial_condition(x, v)
        u_pred = model(x, v)
        loss = loss_fn(u_pred, u_target)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 500 == 0:
            print(f"    Epoch {epoch + 1}, Loss: {loss.item():.2e}")
    print(f"    Init Time: {time.time() - start_t:.2f}s")

    # 保存历史模型
    history = {0.0: copy.deepcopy(model).cpu()}

    # ------------------------------------------------
    # Step 1~N: 时间推进 (Iterative Steps)
    # ------------------------------------------------
    current_time = 0.0
    for step in range(cfg.num_steps):
        next_time = current_time + cfg.dt
        print(f"\n>>> [Step {step + 1}/{cfg.num_steps}] Time {current_time:.2f} -> {next_time:.2f}")

        # 冻结上一时刻模型作为 Teacher
        model_prev = copy.deepcopy(model)
        model_prev.eval()

        step_start = time.time()
        for epoch in range(cfg.epochs_step):
            optimizer.zero_grad()

            # 1. 采样 t^{n+1}
            x_next, v_next = get_random_batch(cfg.n_collocation, cfg.device)

            # 2. 核心步骤: 回溯特征线到 t^n
            with torch.no_grad():
                x_prev, v_prev = solve_characteristic_backward(
                    x_next, v_next, cfg.dt, cfg.ode_substeps_train
                )
                # 3. 计算目标值: u^n(X_foot)
                u_target = model_prev(x_prev, v_prev)

            # 4. 训练当前模型
            u_pred = model(x_next, v_next)
            loss = loss_fn(u_pred, u_target)
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 500 == 0:
                print(f"    Epoch {epoch + 1}, Loss: {loss.item():.2e}")

        print(f"    Step Time: {time.time() - step_start:.2f}s")
        current_time = next_time
        history[current_time] = copy.deepcopy(model).cpu()

    return history


# ==========================================
# 5. 可视化与误差分析
# ==========================================

def get_reference_solution(x, v, t):
    """
    计算参考解 (Ground Truth)。
    方法: 使用比训练时更高精度 (更多子步) 的积分器将网格点从 t 回溯到 0，
    直接读取初始条件。
    """
    if t == 0:
        return exact_initial_condition(x, v)

    # 使用极细的时间步长 (e.g. 0.01) 确保参考解的误差远小于神经网络误差
    fine_substeps = int(t * 100) + 10

    with torch.no_grad():
        x_0, v_0 = solve_characteristic_backward(x, v, t, n_substeps=fine_substeps)
        u_ref = exact_initial_condition(x_0, v_0)

    return u_ref


def plot_results_with_error(history):
    print("\n>>> Plotting Results (Solution & Absolute Error)...")

    # 准备绘图网格
    nx, nv = 200, 200
    x = np.linspace(cfg.x_min, cfg.x_max, nx)
    v = np.linspace(cfg.v_min, cfg.v_max, nv)
    X, V = np.meshgrid(x, v)

    x_tensor = torch.tensor(X.reshape(-1, 1), device='cpu')
    v_tensor = torch.tensor(V.reshape(-1, 1), device='cpu')

    times = sorted(history.keys())
    # 布局: 2行 x N列 (上排解，下排误差)
    fig, axes = plt.subplots(2, len(times), figsize=(4.0 * len(times), 7.5), dpi=100)

    # 处理只有一个时间步的特殊情况
    if len(times) == 1:
        axes = np.expand_dims(axes, axis=1)

    for i, t in enumerate(times):
        print(f"  Processing t={t:.1f}...")
        model = history[t]
        model.eval()

        # 1. 预测解
        with torch.no_grad():
            u_pred = model(x_tensor, v_tensor).numpy().reshape(nv, nx)

        # 2. 参考解
        with torch.no_grad():
            u_ref = get_reference_solution(x_tensor, v_tensor, t).numpy().reshape(nv, nx)

        # 3. 绝对误差
        abs_error = np.abs(u_pred - u_ref)

        # --- 绘图: 上排 (预测解) ---
        ax_top = axes[0, i]
        # 彩色填充: 预测解
        cf_sol = ax_top.contourf(X, V, u_pred, levels=50, cmap='jet')
        # 黑色线条: 参考解 (用于对比形状吻合度)
        ax_top.contour(X, V, u_ref, levels=10, colors='k', linewidths=0.5, alpha=0.5)

        ax_top.set_title(f"Prediction (t={t:.1f})")
        ax_top.set_xlabel("x")
        if i == 0: ax_top.set_ylabel("v")
        fig.colorbar(cf_sol, ax=ax_top, fraction=0.046, pad=0.04)

        # --- 绘图: 下排 (绝对误差) ---
        ax_bot = axes[1, i]
        # 使用 inferno 高亮误差区域
        cf_err = ax_bot.contourf(X, V, abs_error, levels=50, cmap='jet')

        max_err = np.max(abs_error)
        ax_bot.set_title(f"Abs Error (Max: {max_err:.1e})")
        ax_bot.set_xlabel("x")
        if i == 0: ax_bot.set_ylabel("v")
        fig.colorbar(cf_err, ax=ax_bot, fraction=0.046, pad=0.04)

    plt.suptitle("Neural Semi-Lagrangian Vlasov 1D1V\nTop: Solution (contours=Exact), Bottom: Absolute Error", y=1.02)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    history_models = run_vlasov_nsl()
    plot_results_with_error(history_models)