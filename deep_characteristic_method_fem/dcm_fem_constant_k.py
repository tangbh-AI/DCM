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
USE_ADAPTIVE_SAMPLING = True  # True: 自适应采样, False: 均匀随机采样
ADAPTIVE_SIGMAS = (0.5, 10.0, 500.0)  # Algorithm 2 中的三个 sigma 值
ADAPTIVE_SAMPLES_PER_STAGE = 0.25  # 每阶段最多保留 Nc/4 个点
WEIGHT_THRESHOLD = 0.75  # 保留点的权重阈值

# ==========================================
# 1. 物理参数与域设置 (对应例1: 常系数多孔介质混溶驱动)
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

L = 1.0  # 物理域 [0, 1] x [0, 1]
N = 128  # 网格分辨率
h = L / (N - 1)
dt = 0.005  # 时间步长
D = 0.001  # 扩散系数
T_end = 1
num_steps = int(T_end / dt)

# 训练超参数
epochs_pinn = 30000  # 流场较为简单，可适当减少 epoch
epochs_init = 6000
epochs_ncm = 1000
epochs_sync = 500
lr_p = 5e-4  # PINN 学习率
lr_ncm = 1e-3

# Darcy 参数 (例1: 标量常数)
kappa = 0.1  # 常数渗透率
mu = 1.0  # 常数粘度 (解耦流场)
phi = 0.2  # 孔隙度

# 井模型参数 (高斯近似点源)
Q_well = 2.0  # 注入/产出强度
sigma_well = 0.05  # 井的半径范围 (高斯分布标准差)

# 生成全网格点（用于可视化及有限元求解）
x = torch.linspace(0, L, N)
y = torch.linspace(0, L, N)
X, Y = torch.meshgrid(x, y, indexing='ij')
pts_full = torch.stack([X.flatten(), Y.flatten()], dim=1).to(device)


# ==========================================
# 2. 物理源项函数 (注水井与采油井)
# ==========================================
def q_injection(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """注入井：位于左下角 (0,0)"""
    return (Q_well / (2 * torch.pi * sigma_well ** 2)) * torch.exp(-(x ** 2 + y ** 2) / (2 * sigma_well ** 2))


def q_production(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """产出井：位于右上角 (L,L)"""
    return (Q_well / (2 * torch.pi * sigma_well ** 2)) * torch.exp(
        -((x - L) ** 2 + (y - L) ** 2) / (2 * sigma_well ** 2))


def source_g(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """流体方程散度源项：散度 = 注入 - 产出"""
    return q_injection(x, y) - q_production(x, y)


# ==========================================
# 3. 自适应采样模块（Algorithm 2）
# ==========================================
class AdaptiveSampler:
    """根据文献 Algorithm 2 生成自适应采样点"""

    def __init__(self, domain_bounds: List[Tuple[float, float]],
                 sigmas: Tuple[float, float, float] = (0.5, 10.0, 500.0),
                 stage_ratio: float = 0.25, weight_threshold: float = 0.75):
        self.bounds = domain_bounds
        self.sigmas = sigmas
        self.stage_ratio = stage_ratio
        self.weight_threshold = weight_threshold

    def generate_points(self, Nc: int, f: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        dim = len(self.bounds)
        selected = []
        max_stage_points = int(Nc * self.stage_ratio)

        for sigma in self.sigmas:
            candidates = []
            for d in range(dim):
                lo, hi = self.bounds[d]
                coord = torch.rand(10 * Nc, 1, device=device) * (hi - lo) + lo
                candidates.append(coord)
            candidates = torch.cat(candidates, dim=1)

            f_vals = f(candidates)
            weights = torch.exp(-f_vals ** 2 / (2 * sigma ** 2))

            mask = weights > self.weight_threshold
            if mask.any():
                good_pts = candidates[mask]
                n_keep = min(len(good_pts), max_stage_points)
                if n_keep > 0:
                    idx = torch.randperm(len(good_pts))[:n_keep]
                    selected.append(good_pts[idx])

        if len(selected) == 0:
            selected_pts = torch.empty(0, dim, device=device)
        else:
            selected_pts = torch.cat(selected, dim=0)

        if selected_pts.shape[0] < Nc:
            n_uniform = Nc - selected_pts.shape[0]
            uniform = torch.rand(n_uniform, dim, device=device)
            for d in range(dim):
                lo, hi = self.bounds[d]
                uniform[:, d] = uniform[:, d] * (hi - lo) + lo
            selected_pts = torch.cat([selected_pts, uniform], dim=0)

        return selected_pts[:Nc]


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
            nn.Linear(128, 3)  # 输出 u, v, p
        )

    def forward(self, x):
        features = [subnet(x) for subnet in self.subnets]
        concat = torch.cat(features, dim=-1)
        return self.combiner(concat)


# ==========================================
# 5. 训练多尺度 PINN（无真解情况下的流场求解）
# ==========================================
def train_multiscale_pinn(num_bc: int = 2000, num_f: int = 15000):
    net = MultiScalePINN(scales=(1.0, 2.0, 5.0, 10.0)).to(device)
    optimizer = optim.Adam(net.parameters(), lr=lr_p)

    # 边界点：四周无穿透边界 (u*n = 0)
    bc_x_lr = torch.cat([torch.zeros(num_bc), torch.ones(num_bc) * L]).to(device)
    bc_y_lr = torch.cat([torch.rand(num_bc) * L, torch.rand(num_bc) * L]).to(device)
    pts_lr = torch.stack([bc_x_lr, bc_y_lr], dim=1)  # 左/右边界: x=0, x=L

    bc_x_tb = torch.cat([torch.rand(num_bc) * L, torch.rand(num_bc) * L]).to(device)
    bc_y_tb = torch.cat([torch.zeros(num_bc), torch.ones(num_bc) * L]).to(device)
    pts_tb = torch.stack([bc_x_tb, bc_y_tb], dim=1)  # 下/上边界: y=0, y=L

    pt_anchor = torch.tensor([[L, L]], device=device, dtype=torch.float32)  # 压力零点锚定

    if USE_ADAPTIVE_SAMPLING:
        # 基于源项幅值的自适应采样 (井附近梯度大，权重高)
        def f_source_weight(pts):
            val = torch.abs(source_g(pts[:, 0], pts[:, 1]))
            # 翻转逻辑：源项大的地方，f值小，exp(-f^2) 大，更容易被保留
            return 1.0 / (val + 1e-3)

        sampler = AdaptiveSampler([(0, L), (0, L)], ADAPTIVE_SIGMAS, stage_ratio=ADAPTIVE_SAMPLES_PER_STAGE)
        f_pts = sampler.generate_points(num_f, f_source_weight)
        print(f"Adaptive sampling for PINN: generated {len(f_pts)} internal points near wells.")
    else:
        f_pts = (torch.rand(num_f, 2) * L).to(device)
        print(f"Uniform sampling for PINN: generated {len(f_pts)} internal points")

    u_prev = v_prev = p_prev = None
    tau_sc = 1.0

    for epoch in range(epochs_pinn):
        optimizer.zero_grad()

        # 边界损失
        pred_lr = net(pts_lr)
        pred_tb = net(pts_tb)
        u_lr = pred_lr[:, 0:1]  # x=0, L 处 u = 0
        v_tb = pred_tb[:, 1:2]  # y=0, L 处 v = 0
        p_anchor_pred = net(pt_anchor)[:, 2:3]

        loss_bc = torch.mean(u_lr ** 2) + torch.mean(v_tb ** 2) + torch.mean(p_anchor_pred ** 2)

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

        # Darcy 模型：u = -(k/mu) * grad(p)
        res_mass = du_dx + dv_dy - source_g(fx, fy).view(-1, 1)
        res_u = u_f + (kappa / mu) * dp_dx
        res_v = v_f + (kappa / mu) * dp_dy

        # Scale-PINN 修正
        if u_prev is not None:
            S_u = (u_f - u_prev) / tau_sc
            S_v = (v_f - v_prev) / tau_sc
            S_p = (p_f - p_prev) / tau_sc
        else:
            S_u = S_v = S_p = 0.0

        loss_pde = torch.mean((res_mass + S_p) ** 2 + (res_u + S_u) ** 2 + (res_v + S_v) ** 2)

        loss = 10.0 * loss_bc + loss_pde
        loss.backward()
        optimizer.step()

        u_prev = u_f.detach()
        v_prev = v_f.detach()
        p_prev = p_f.detach()

        if (epoch + 1) % 1000 == 0:
            print(
                f"Scale-PINN Epoch {epoch + 1}/{epochs_pinn}, BC Loss: {loss_bc.item():.2e}, PDE Loss: {loss_pde.item():.2e}")

    return net


# ==========================================
# 6. 扩散矩阵构建（稀疏有限元/差分近似）
# ==========================================
def build_diffusion_matrix_sparse(N, dt, D, h):
    size = N * N
    A = lil_matrix((size, size))
    coef = dt * D / (h ** 2)
    A.setdiag(1.0)
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            row = i * N + j
            A[row, row] += 4 * coef
            A[row, row - 1] = -coef
            A[row, row + 1] = -coef
            A[row, row - N] = -coef
            A[row, row + N] = -coef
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
            nn.Linear(100, 1), nn.Softplus()  # 浓度通常为正
        )

    def forward(self, x):
        return self.net(x)


# ==========================================
# 8. 辅助函数：网格梯度
# ==========================================
def compute_gradient_on_grid(c_grid, h):
    N = c_grid.shape[0]
    grad_x = np.zeros_like(c_grid)
    grad_y = np.zeros_like(c_grid)
    grad_x[1:-1, 1:-1] = (c_grid[2:, 1:-1] - c_grid[:-2, 1:-1]) / (2 * h)
    grad_y[1:-1, 1:-1] = (c_grid[1:-1, 2:] - c_grid[1:-1, :-2]) / (2 * h)
    grad_norm = np.sqrt(grad_x ** 2 + grad_y ** 2)
    return grad_norm


def sample_points_from_grid(grad_norm, Nc, domain_bounds):
    flat_grad = grad_norm.flatten()
    probs = flat_grad / (flat_grad.sum() + 1e-12)
    probs = np.maximum(probs, 1e-12)
    probs /= probs.sum()
    idx = np.random.choice(len(flat_grad), size=Nc, p=probs, replace=False)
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
    pinn_net = train_multiscale_pinn(num_bc=2000, num_f=15000)
    pinn_net.eval()

    # 可视化流场 (去除真解对比)
    print("\n阶段 2: 预测流场可视化...")
    with torch.no_grad():
        pred_grid = pinn_net(pts_full)
        u_pred = pred_grid[:, 0:1].reshape(N, N)
        v_pred = pred_grid[:, 1:2].reshape(N, N)
        p_pred = pred_grid[:, 2:3].reshape(N, N)

    u_pr = u_pred.cpu().numpy()
    v_pr = v_pred.cpu().numpy()
    X_np, Y_np = X.cpu().numpy(), Y.cpu().numpy()

    skip = 6
    fig_flow, axes_flow = plt.subplots(1, 2, figsize=(12, 5))
    im_p = axes_flow[0].pcolormesh(X_np, Y_np, p_pred.cpu().numpy(), shading='auto', cmap='coolwarm')
    axes_flow[0].set_title("Predicted Pressure p(x,y)")
    fig_flow.colorbar(im_p, ax=axes_flow[0])

    axes_flow[1].quiver(X_np[::skip, ::skip], Y_np[::skip, ::skip],
                        u_pr[::skip, ::skip], v_pr[::skip, ::skip], color='r')
    axes_flow[1].set_title("Predicted Velocity Field (Multi-Scale PINN)")
    plt.tight_layout()
    plt.show()

    # 提取速度场（用于后续 NCM）
    velocity_field = pred_grid[:, :2]

    # 初始化 NCM 网络
    net_c = NCMNet().to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=lr_ncm)

    print("\n阶段 3: 预训练浓度初始时刻 (t=0) - 初始浓度全为0...")
    C_exact0 = torch.zeros(N * N, 1, device=device)
    for epoch in range(epochs_init):
        optimizer_c.zero_grad()
        pred_c = net_c(pts_full)
        loss = torch.nn.functional.mse_loss(pred_c, C_exact0)
        loss.backward()
        optimizer_c.step()
        if (epoch + 1) % 1000 == 0:
            print(f"Init Epoch {epoch + 1}/{epochs_init}, Loss: {loss.item():.2e}")

    if USE_ADAPTIVE_SAMPLING:
        print("\n阶段 4: 使用自适应采样进行 NCM‑FEM 耦合时间推进...")
    else:
        print("\n阶段 4: 使用均匀采样进行 NCM‑FEM 耦合时间推进...")

    C_prev = np.zeros((N, N))

    for step in range(1, num_steps + 1):
        current_time = step * dt

        net_c_prev = copy.deepcopy(net_c)
        for param in net_c_prev.parameters():
            param.requires_grad = False

        # 1) 对流特征线回溯（得到目标浓度）
        pts_dep = pts_full - velocity_field * dt
        # 边界截断，防止特征线越界
        pts_dep = torch.clamp(pts_dep, 0.0, L)
        C_target = net_c_prev(pts_dep).detach()

        # 2) 确定本时间步的训练点集
        if USE_ADAPTIVE_SAMPLING:
            grad_norm = compute_gradient_on_grid(C_prev, h)
            Nc_ncm = 5000
            train_pts = sample_points_from_grid(grad_norm, Nc_ncm, [(0, L), (0, L)])
        else:
            train_pts = pts_full
            Nc_ncm = train_pts.shape[0]

        # 3) NCM 训练
        for epoch in range(epochs_ncm):
            optimizer_c.zero_grad()
            pred_c = net_c(train_pts)

            C_target_grid = C_target.view(N, N).unsqueeze(0).unsqueeze(0)
            norm_x = 2.0 * (train_pts[:, 0] / L) - 1.0
            norm_y = 2.0 * (train_pts[:, 1] / L) - 1.0
            grid = torch.stack([norm_y, norm_x], dim=1).view(1, -1, 1, 2)  # 注意 grid_sample 的坐标顺序
            C_target_at_pts = torch.nn.functional.grid_sample(C_target_grid, grid, mode='bilinear', align_corners=True)
            C_target_at_pts = C_target_at_pts.view(-1, 1)

            loss_adv = torch.nn.functional.mse_loss(pred_c, C_target_at_pts)
            loss_adv.backward()
            optimizer_c.step()

        # 4) 有限元扩散 + 浓度源项 (仅计算注入井带来的示踪剂增长)
        C_star_flat = net_c(pts_full).detach().cpu().numpy().flatten()
        # 对于浓度方程的源项 S = q_inj * (1 - c)，表示只在注水处引入浓度为 1 的流体
        q_inj_np = q_injection(pts_full[:, 0], pts_full[:, 1]).cpu().numpy()
        S_c_np = q_inj_np * (1.0 - C_star_flat)

        RHS = C_star_flat + dt * S_c_np
        C_new_np = spsolve(A_diff_sparse, RHS)
        C_new = torch.from_numpy(C_new_np).to(device, dtype=torch.float32).view(N, N)
        C_prev = torch.clamp(C_new, 0.0, 1.0).cpu().numpy()  # 浓度物理截断在 [0, 1] 之间

        # 5) 闭环同步
        C_new_flat = torch.from_numpy(C_prev).to(device).view(-1, 1)
        for epoch in range(epochs_sync):
            optimizer_c.zero_grad()
            pred_c = net_c(pts_full)
            loss_sync = torch.nn.functional.mse_loss(pred_c, C_new_flat)
            loss_sync.backward()
            optimizer_c.step()

        if step % 10 == 0 or step == num_steps:
            print(f"Step {step}/{num_steps}, Time = {current_time:.4f}, NCM Loss = {loss_adv.item():.2e}")

    # 最终结果可视化
    C_pred_final = C_prev

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    im1 = axes[0].pcolormesh(X_np, Y_np, C_pred_final, shading='auto', cmap='viridis', vmin=0, vmax=1)
    axes[0].set_title(f'Predicted Concentration c (t={T_end})')
    fig.colorbar(im1, ax=axes[0])

    # 修复 streamplot 报错：将网格数据转为一维，同时转置需要绘制的 2D 数据矩阵
    x_1d = x.cpu().numpy()
    y_1d = y.cpu().numpy()

    # 注意：因为前面的 meshgrid 采用了 'ij' 索引，故这里的 2D 数据矩阵都需要转置 (.T)
    strm = axes[1].streamplot(x_1d, y_1d, u_pr.T, v_pr.T, color=C_pred_final.T, cmap='viridis', linewidth=1.5)
    axes[1].set_title("Flow Streamlines & Final Concentration")
    fig.colorbar(strm.lines, ax=axes[1])

    plt.tight_layout()
    plt.show()