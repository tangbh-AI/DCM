import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import copy
import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from typing import List, Tuple, Callable

# ==========================================
# 全局配置（可在此处切换采样策略）
# ==========================================
USE_ADAPTIVE_SAMPLING = True           # True: 自适应采样, False: 均匀随机采样
ADAPTIVE_SIGMAS = (0.5, 10.0, 500.0)   # Algorithm 2 中的三个 sigma 值
ADAPTIVE_SAMPLES_PER_STAGE = 0.25      # 每阶段最多保留 Nc/4 个点
WEIGHT_THRESHOLD = 0.75                # 保留点的权重阈值

# ==========================================
# 1. 物理参数与域设置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

L = 2.0                                 # 物理域 [0, L] x [0, L]
N = 128                                 # 网格分辨率（用于有限元和可视化）
h = L / (N - 1)
dt = 0.002                              # 时间步长
D = 0.005                               # 扩散系数
T_end = 1.0
num_steps = int(T_end / dt)
T_end_tensor = torch.tensor(T_end)

# 训练超参数
epochs_pinn = 10000
epochs_init = 10000
epochs_ncm = 10000
epochs_sync = 1000
lr_p = 2e-5
lr_ncm = 2e-5

# Darcy 参数
kappa_x = 1.0
kappa_y = 10000.0
mu = 1.0

# Scale-PINN 松弛时间
tau_sc = 1.0

# 生成全网格点（用于可视化及有限元求解）
x = torch.linspace(0, L, N)
y = torch.linspace(0, L, N)
X, Y = torch.meshgrid(x, y, indexing='ij')
pts_full = torch.stack([X.flatten(), Y.flatten()], dim=1).to(device)

# ==========================================
# 2. 精确解与源项函数（基于 MMS）
# ==========================================
def exact_p(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.sin(torch.pi * x) * torch.sin(torch.pi * y)

def exact_u(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.sin(torch.pi * x) * torch.cos(torch.pi * y)

def exact_v(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return -torch.cos(torch.pi * x) * torch.sin(torch.pi * y)

def exact_c(t, x, y):
    t_tensor = torch.tensor(t, dtype=torch.float32) if isinstance(t, float) else t
    return torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y) + 2.0

def source_g(x, y):
    return torch.zeros_like(x)

def source_f_u(x, y):
    return exact_u(x, y) + (kappa_x / mu) * torch.pi * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)

def source_f_v(x, y):
    return exact_v(x, y) + (kappa_y / mu) * torch.pi * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)

def source_S(t, x, y):
    t_tensor = torch.tensor(t, dtype=torch.float32) if isinstance(t, float) else t
    c = exact_c(t_tensor, x, y)
    c_t = -torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
    c_x = -torch.pi * torch.exp(-t_tensor) * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)
    c_y = -torch.pi * torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)
    c_xx = -torch.pi**2 * torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
    c_yy = -torch.pi**2 * torch.exp(-t_tensor) * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
    u = exact_u(x, y)
    v = exact_v(x, y)
    return c_t + u * c_x + v * c_y - D * (c_xx + c_yy)

# ==========================================
# 3. 自适应采样模块（Algorithm 2）
# ==========================================
class AdaptiveSampler:
    """根据文献 Algorithm 2 生成自适应采样点"""
    def __init__(self, domain_bounds: List[Tuple[float, float]],
                 sigmas: Tuple[float, float, float] = (0.5, 10.0, 500.0),
                 stage_ratio: float = 0.25, weight_threshold: float = 0.75):
        """
        Args:
            domain_bounds: 各维度的范围，如 [(0, L), (0, L)]
            sigmas: 三个 sigma 参数
            stage_ratio: 每阶段最多保留的比例（相对于总点数 Nc）
            weight_threshold: 保留点的权重阈值
        """
        self.bounds = domain_bounds
        self.sigmas = sigmas
        self.stage_ratio = stage_ratio
        self.weight_threshold = weight_threshold

    def generate_points(self, Nc: int, f: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """
        生成 Nc 个采样点
        Args:
            Nc: 目标点数
            f: 函数，输入 (N, d) 坐标，输出 (N,) 权重因子（用于计算 ω = exp(-f²/(2σ²))）
        Returns:
            (Nc, d) 张量，采样点坐标
        """
        dim = len(self.bounds)
        selected = []
        max_stage_points = int(Nc * self.stage_ratio)

        for sigma in self.sigmas:
            # 1. 采样 10*Nc 个候选点
            candidates = []
            for d in range(dim):
                lo, hi = self.bounds[d]
                coord = torch.rand(10 * Nc, 1, device=device) * (hi - lo) + lo
                candidates.append(coord)
            candidates = torch.cat(candidates, dim=1)   # (10*Nc, dim)

            # 2. 计算权重
            f_vals = f(candidates)                      # (10*Nc,)
            weights = torch.exp(-f_vals**2 / (2 * sigma**2))

            # 3. 选择权重 > threshold 的点
            mask = weights > self.weight_threshold
            if mask.any():
                good_pts = candidates[mask]
                # 随机选择至多 max_stage_points 个
                n_keep = min(len(good_pts), max_stage_points)
                if n_keep > 0:
                    idx = torch.randperm(len(good_pts))[:n_keep]
                    selected.append(good_pts[idx])

        # 合并所有阶段选中的点
        if len(selected) == 0:
            selected_pts = torch.empty(0, dim, device=device)
        else:
            selected_pts = torch.cat(selected, dim=0)

        # 补充均匀采样至 Nc 个点
        if selected_pts.shape[0] < Nc:
            n_uniform = Nc - selected_pts.shape[0]
            uniform = torch.rand(n_uniform, dim, device=device)
            for d in range(dim):
                lo, hi = self.bounds[d]
                uniform[:, d] = uniform[:, d] * (hi - lo) + lo
            selected_pts = torch.cat([selected_pts, uniform], dim=0)

        return selected_pts[:Nc]   # 确保正好 Nc 个点


# ==========================================
# 4. 多尺度 PINN 网络定义
# ==========================================
class SubNet(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 30), nn.Tanh()
        )

    def forward(self, x):
        return self.net(self.k * x)


class MultiScalePINN(nn.Module):
    def __init__(self, scales=(1.0, 2.0, 5.0, 10.0)):
        super().__init__()
        self.subnets = nn.ModuleList([SubNet(k) for k in scales])
        self.combiner = nn.Sequential(
            nn.Linear(30 * len(scales), 128), nn.Tanh(),
            nn.Linear(128, 3)   # 输出 u, v, p
        )

    def forward(self, x):
        features = [subnet(x) for subnet in self.subnets]
        concat = torch.cat(features, dim=-1)
        return self.combiner(concat)


# ==========================================
# 5. 训练多尺度 PINN（流场求解）
# ==========================================
def train_multiscale_pinn(num_bc: int = 5000, num_f: int = 50000):
    """训练多尺度 PINN，返回训练好的网络"""
    net = MultiScalePINN(scales=(1.0, 2.0, 10.0, 20.0)).to(device)
    optimizer = optim.Adam(net.parameters(), lr=lr_p)

    # 边界点（固定为均匀采样）
    bc_x = torch.cat([torch.rand(num_bc) * L, torch.rand(num_bc) * L,
                      torch.zeros(num_bc), torch.ones(num_bc) * L]).to(device)
    bc_y = torch.cat([torch.zeros(num_bc), torch.ones(num_bc) * L,
                      torch.rand(num_bc) * L, torch.rand(num_bc) * L]).to(device)
    bc_pts = torch.stack([bc_x, bc_y], dim=1)

    # 内部点采样（根据配置选择均匀或自适应）
    if USE_ADAPTIVE_SAMPLING:
        # 基于精确解梯度的自适应采样
        def f_grad_exact(pts):
            x, y = pts[:, 0], pts[:, 1]
            # 计算精确解的梯度范数
            u = exact_u(x, y)
            v = exact_v(x, y)
            p = exact_p(x, y)
            # 用自动微分求梯度（这里用解析式更简单）
            du_dx = torch.pi * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
            du_dy = -torch.pi * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)
            dv_dx = torch.pi * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)
            dv_dy = -torch.pi * torch.cos(torch.pi * x) * torch.cos(torch.pi * y)
            dp_dx = torch.pi * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)
            dp_dy = torch.pi * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)
            grad_norm_sq = du_dx**2 + du_dy**2 + dv_dx**2 + dv_dy**2 + dp_dx**2 + dp_dy**2
            # 定义 f = 1/(grad_norm + eps)  使高梯度区权重高
            eps = 1e-8
            return 1.0 / (torch.sqrt(grad_norm_sq) + eps)

        sampler = AdaptiveSampler([(0, L), (0, L)], ADAPTIVE_SIGMAS, stage_ratio=ADAPTIVE_SAMPLES_PER_STAGE)
        f_pts = sampler.generate_points(num_f, f_grad_exact)
        print(f"Adaptive sampling for PINN: generated {len(f_pts)} internal points")
    else:
        f_pts = (torch.rand(num_f, 2) * L).to(device)
        print(f"Uniform sampling for PINN: generated {len(f_pts)} internal points")

    # Scale-PINN 缓存
    u_prev = v_prev = p_prev = None

    for epoch in range(epochs_pinn):
        optimizer.zero_grad()

        # 边界损失
        pred_bc = net(bc_pts)
        u_bc, v_bc, p_bc = pred_bc[:, 0:1], pred_bc[:, 1:2], pred_bc[:, 2:3]
        loss_bc = torch.mean((u_bc - exact_u(bc_x, bc_y).view(-1,1))**2 +
                             (v_bc - exact_v(bc_x, bc_y).view(-1,1))**2 +
                             (p_bc - exact_p(bc_x, bc_y).view(-1,1))**2)

        # 内部点残差
        f_pts.requires_grad = True
        pred_f = net(f_pts)
        u_f, v_f, p_f = pred_f[:, 0:1], pred_f[:, 1:2], pred_f[:, 2:3]

        du_dxy = torch.autograd.grad(u_f, f_pts, grad_outputs=torch.ones_like(u_f), create_graph=True)[0]
        dv_dxy = torch.autograd.grad(v_f, f_pts, grad_outputs=torch.ones_like(v_f), create_graph=True)[0]
        dp_dxy = torch.autograd.grad(p_f, f_pts, grad_outputs=torch.ones_like(p_f), create_graph=True)[0]

        du_dx, dv_dy = du_dxy[:, 0:1], dv_dxy[:, 1:2]
        dp_dx, dp_dy = dp_dxy[:, 0:1], dp_dxy[:, 1:2]

        fx, fy = f_pts[:, 0], f_pts[:, 1]
        res_mass = du_dx + dv_dy - source_g(fx, fy).view(-1,1)
        res_u = u_f + (kappa_x / mu) * dp_dx - source_f_u(fx, fy).view(-1,1)
        res_v = (mu / kappa_y) * v_f + dp_dy - (mu / kappa_y) * source_f_v(fx, fy).view(-1,1)

        # Scale-PINN 修正
        if u_prev is not None:
            S_u = (u_f - u_prev) / tau_sc
            S_v = (v_f - v_prev) / tau_sc
            S_p = (p_f - p_prev) / tau_sc
        else:
            S_u = S_v = S_p = 0.0

        loss_pde = torch.mean((res_mass + S_p)**2 + (res_u + S_u)**2 + (res_v + S_v)**2)

        loss = 10.0 * loss_bc + loss_pde
        loss.backward()
        optimizer.step()

        u_prev = u_f.detach()
        v_prev = v_f.detach()
        p_prev = p_f.detach()

        if (epoch+1) % 1000 == 0:
            print(f"Scale-PINN Epoch {epoch+1}/{epochs_pinn}, BC Loss: {loss_bc.item():.2e}, PDE Loss: {loss_pde.item():.2e}")

    return net


# ==========================================
# 6. 扩散矩阵构建（稀疏有限元）
# ==========================================
def build_diffusion_matrix_sparse(N, dt, D, h):
    size = N * N
    A = lil_matrix((size, size))
    coef = dt * D / (h**2)
    A.setdiag(1.0)
    for i in range(1, N-1):
        for j in range(1, N-1):
            row = i * N + j
            A[row, row] += 4 * coef
            A[row, row-1] = -coef
            A[row, row+1] = -coef
            A[row, row-N] = -coef
            A[row, row+N] = -coef
    return A.tocsr()


A_diff_sparse = build_diffusion_matrix_sparse(N, dt, D, h)


# ==========================================
# 7. NCM 网络定义
# ==========================================
class NCMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 100), nn.Tanh(),
            nn.Linear(100, 100), nn.Tanh(),
            nn.Linear(100, 100), nn.Softplus(),
            nn.Linear(100, 1), nn.Softplus()
        )

    def forward(self, x):
        return self.net(x)


# ==========================================
# 8. 辅助函数：网格梯度（有限差分）
# ==========================================
def compute_gradient_on_grid(c_grid, X, Y, h):
    """计算网格点上的梯度幅值（用于自适应采样）"""
    N = c_grid.shape[0]
    grad_x = np.zeros_like(c_grid)
    grad_y = np.zeros_like(c_grid)
    # 内部点中心差分
    grad_x[1:-1, 1:-1] = (c_grid[2:, 1:-1] - c_grid[:-2, 1:-1]) / (2 * h)
    grad_y[1:-1, 1:-1] = (c_grid[1:-1, 2:] - c_grid[1:-1, :-2]) / (2 * h)
    # 边界用一阶差分
    grad_x[0, :] = (c_grid[1, :] - c_grid[0, :]) / h
    grad_x[-1, :] = (c_grid[-1, :] - c_grid[-2, :]) / h
    grad_y[:, 0] = (c_grid[:, 1] - c_grid[:, 0]) / h
    grad_y[:, -1] = (c_grid[:, -1] - c_grid[:, -2]) / h
    grad_norm = np.sqrt(grad_x**2 + grad_y**2)
    return grad_norm


def sample_points_from_grid(grad_norm, Nc, domain_bounds):
    """根据网格点上的梯度幅值，进行加权随机采样，返回采样点坐标（网格点）"""
    flat_grad = grad_norm.flatten()
    probs = flat_grad / (flat_grad.sum() + 1e-12)
    # 避免概率为零的点
    probs = np.maximum(probs, 1e-12)
    probs /= probs.sum()
    idx = np.random.choice(len(flat_grad), size=Nc, p=probs, replace=False)
    # 将索引转换为网格坐标
    i = idx // N
    j = idx % N
    x_coords = domain_bounds[0][0] + i * h
    y_coords = domain_bounds[1][0] + j * h
    points = np.stack([x_coords, y_coords], axis=1)
    return torch.tensor(points, dtype=torch.float32, device=device)


# ==========================================
# 9. 主程序
# ==========================================
if __name__ == "__main__":
    print("\n阶段 1: 训练多尺度 PINN 求解流场 (u, v, p)...")
    pinn_net = train_multiscale_pinn(num_bc=5000, num_f=50000)
    pinn_net.eval()

    # 可视化流场
    print("\n阶段 2: 预测流场可视化...")
    with torch.no_grad():
        pred_grid = pinn_net(pts_full)
        u_pred = pred_grid[:, 0:1].reshape(N, N)
        v_pred = pred_grid[:, 1:2].reshape(N, N)
        p_pred = pred_grid[:, 2:3].reshape(N, N)

    u_ex = exact_u(pts_full[:,0], pts_full[:,1]).reshape(N, N).cpu().numpy()
    v_ex = exact_v(pts_full[:,0], pts_full[:,1]).reshape(N, N).cpu().numpy()
    u_pr = u_pred.cpu().numpy()
    v_pr = v_pred.cpu().numpy()
    X_np, Y_np = X.cpu().numpy(), Y.cpu().numpy()

    skip = 4
    fig_v, axes_v = plt.subplots(1, 3, figsize=(18,5))
    axes_v[0].quiver(X_np[::skip,::skip], Y_np[::skip,::skip],
                     u_ex[::skip,::skip], v_ex[::skip,::skip], color='b')
    axes_v[0].set_title("Exact Velocity Field (u, v)")
    axes_v[1].quiver(X_np[::skip,::skip], Y_np[::skip,::skip],
                     u_pr[::skip,::skip], v_pr[::skip,::skip], color='r')
    axes_v[1].set_title("Predicted Velocity via Multi‑Scale PINN")
    err_u = u_pr - u_ex
    err_v = v_pr - v_ex
    axes_v[2].quiver(X_np[::skip,::skip], Y_np[::skip,::skip],
                     err_u[::skip,::skip], err_v[::skip,::skip], color='g')
    axes_v[2].set_title("Velocity Field Error")
    plt.tight_layout()
    plt.show()

    # 提取速度场（用于后续 NCM）
    velocity_field = pred_grid[:, :2]   # (N*N, 2)

    # 初始化 NCM 网络
    net_c = NCMNet().to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=lr_ncm)

    print("\n阶段 3: 预训练浓度初始时刻 (t=0)...")
    C_exact0 = exact_c(0.0, X, Y).to(device)
    C_prev_flat = C_exact0.view(-1, 1)

    for epoch in range(epochs_init):
        optimizer_c.zero_grad()
        pred_c = net_c(pts_full)
        loss = torch.nn.functional.mse_loss(pred_c, C_prev_flat)
        loss.backward()
        optimizer_c.step()
        if (epoch+1) % 5000 == 0:
            print(f"Init Epoch {epoch+1}/{epochs_init}, Loss: {loss.item():.2e}")

    # 准备用于 NCM 训练的点集（根据采样策略选择）
    if USE_ADAPTIVE_SAMPLING:
        print("\n阶段 4: 使用自适应采样进行 NCM‑FEM 耦合时间推进...")
    else:
        print("\n阶段 4: 使用均匀采样进行 NCM‑FEM 耦合时间推进...")

    # 存储上一时刻浓度网格值
    C_prev = C_exact0.cpu().numpy()

    for step in range(1, num_steps + 1):
        current_time = step * dt

        # 克隆上一时刻网络
        net_c_prev = copy.deepcopy(net_c)
        for param in net_c_prev.parameters():
            param.requires_grad = False

        # 1) 对流特征线回溯（得到目标浓度）
        pts_dep = pts_full - velocity_field * dt   # 回溯点
        C_target = net_c_prev(pts_dep).detach()    # (N*N, 1)

        # 2) 确定本时间步的训练点集
        if USE_ADAPTIVE_SAMPLING:
            # 基于上一时刻浓度场的梯度进行自适应采样
            grad_norm = compute_gradient_on_grid(C_prev, X_np, Y_np, h)
            # 采样 Nc = 5000 个点（可调整）
            Nc_ncm = 5000
            train_pts = sample_points_from_grid(grad_norm, Nc_ncm, [(0, L), (0, L)])
        else:
            # 均匀采样：使用所有网格点（或随机子集，这里保留全部网格点）
            train_pts = pts_full
            Nc_ncm = train_pts.shape[0]

        # 3) NCM 训练（最小化目标）
        for epoch in range(epochs_ncm):
            optimizer_c.zero_grad()
            pred_c = net_c(train_pts)
            # 目标值需要对应到 train_pts 的坐标
            # 注意：C_target 是在所有网格点上的值，我们需要根据 train_pts 的位置插值得到目标值
            # 由于 train_pts 可能是网格点（自适应采样时就是网格点），我们可以直接取对应的值
            # 如果是均匀采样且使用了全部网格点，则可以直接取对应索引的值
            # 这里为了简洁，我们使用插值（双线性插值）获取任意点上的目标值
            # 但为了效率，我们采用最近邻或直接索引（因为 train_pts 都是网格点）
            # 我们实现一个简单的网格查询函数
            # 由于 train_pts 可能不是网格点（如果以后扩展），我们统一用插值
            # 为简化，我们使用 PyTorch 的 grid_sample 进行双线性插值
            # 首先将 C_target 重新整形为 (1,1,N,N)
            C_target_grid = C_target.view(N, N).unsqueeze(0).unsqueeze(0)
            # 将 train_pts 坐标归一化到 [-1,1] 范围
            norm_x = 2.0 * (train_pts[:,0] / L) - 1.0
            norm_y = 2.0 * (train_pts[:,1] / L) - 1.0
            grid = torch.stack([norm_x, norm_y], dim=1).view(1, -1, 1, 2)
            C_target_at_pts = torch.nn.functional.grid_sample(C_target_grid, grid, mode='bilinear', align_corners=True)
            C_target_at_pts = C_target_at_pts.view(-1, 1)
            # 计算损失
            loss_adv = torch.nn.functional.mse_loss(pred_c, C_target_at_pts)
            loss_adv.backward()
            optimizer_c.step()

        # 4) 有限元扩散 + 源项
        C_star_flat = net_c(pts_full).detach().cpu().numpy().flatten()
        S_np = source_S(current_time, pts_full[:,0], pts_full[:,1]).cpu().numpy()
        RHS = C_star_flat + dt * S_np
        C_new_np = spsolve(A_diff_sparse, RHS)
        C_new = torch.from_numpy(C_new_np).to(device, dtype=torch.float32).view(N, N)
        C_prev = C_new.cpu().numpy()   # 更新网格值

        # 5) 闭环同步（用有限元结果微调网络）
        C_new_flat = C_new.view(-1, 1)
        for epoch in range(epochs_sync):
            optimizer_c.zero_grad()
            pred_c = net_c(pts_full)
            loss_sync = torch.nn.functional.mse_loss(pred_c, C_new_flat)
            loss_sync.backward()
            optimizer_c.step()

        if step % 5 == 0 or step == num_steps:
            print(f"Step {step}/{num_steps}, Time = {current_time:.4f}, NCM Loss = {loss_adv.item():.2e}")

    # 最终结果可视化
    C_exact_final = exact_c(T_end_tensor, X, Y).cpu().numpy()
    C_pred_final = C_prev  # 已经是最新网格值
    Error_final = np.abs(C_exact_final - C_pred_final)

    l2_error = np.linalg.norm(C_exact_final - C_pred_final) / np.linalg.norm(C_exact_final)
    print(f"\n=====================================")
    print(f"Final Relative L2 Error of Concentration (c): {l2_error:.4%}")
    print(f"=====================================")

    # 绘制压力场和浓度场对比
    p_pr_grid = p_pred.cpu().numpy()
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    im0 = axes[0].pcolormesh(X_np, Y_np, p_pr_grid, shading='auto', cmap='coolwarm')
    axes[0].set_title('Predicted Pressure p(x,y)')
    fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].pcolormesh(X_np, Y_np, C_pred_final, shading='auto', cmap='viridis')
    axes[1].set_title(f'Predicted c (t={T_end})')
    fig.colorbar(im1, ax=axes[1])
    im2 = axes[2].pcolormesh(X_np, Y_np, C_exact_final, shading='auto', cmap='viridis')
    axes[2].set_title(f'Exact c (t={T_end})')
    fig.colorbar(im2, ax=axes[2])
    im3 = axes[3].pcolormesh(X_np, Y_np, Error_final, shading='auto', cmap='magma')
    axes[3].set_title('Absolute Error of c')
    fig.colorbar(im3, ax=axes[3])
    plt.tight_layout()
    plt.show()