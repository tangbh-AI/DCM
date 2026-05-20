# -*- coding: utf-8 -*-
"""
NSL + P2PINN for time-dependent Darcy coupled advection-diffusion MMS.

主要修改：
1) 浓度网络由普通 NCMNet 替换为带坐标/参数编码器的 P2PINNConcentration；
2) NCM 的每次非线性投影改为伪时间步进 PTS 训练：
       c_{m+1} = c_g + Δτ * (target - c_{m+1})
   即最小化
       || c_theta - c_g - Δτ * (target - c_theta) ||^2 / Δτ^2
   其中 target 是半拉格朗日回溯目标或隐式扩散后的网格目标；
3) 删除训练过程动态图与大量 print，统一使用 tqdm 进度条显示 loss 和当前相对误差；
4) 绘图精简：
   - Darcy PINN 训练完成后只绘制一次速度/压力场；
   - 浓度场只在 T/4、T/2、T 时刻绘制预测解、参考解和误差。
"""

import copy
from typing import Callable, List, Tuple

import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from tqdm.autonotebook import tqdm


# ==========================================================
# 0. 全局配置
# ==========================================================
torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ---------- 采样与绘图 ----------
USE_ADAPTIVE_SAMPLING = True
ADAPTIVE_SIGMAS = (1.0, 10.0, 100.0)
ADAPTIVE_SAMPLES_PER_STAGE = 0.45
WEIGHT_THRESHOLD = 0.75

ENABLE_PLOTS = True
FLOW_PLOT_TIME = 1.0
PLOT_SKIP = 5

# ---------- 物理与网格 ----------
L = 2.0
N = 100
h = L / (N - 1)

dt = 0.005
D = 0.005
T_end = 1.0
num_steps = int(round(T_end / dt))

# Darcy 参数
kappa_x = 1.0
kappa_y = 10000.0
mu = 1.0

# ---------- 训练超参数 ----------
# 说明：如果只是先调通程序，可将 N 改为 64，并将下面 epoch/inner 值减小。
epochs_pinn = 60000
num_bc_pinn = 10000
num_f_pinn = 50000
lr_p = 3.0e-4
EVAL_EVERY_PINN = 500

# P2PINN 浓度网络初始化
lr_c = 1e-3
Nc_init = N * N
PTS_INIT_STEPS = 6
PTS_INIT_INNER = 5000

# 每个真实时间步内的 P2PINN-PTS 投影训练
Nc_ncm = 30000
P2_BATCH_SIZE = 8192
PTS_ADV_STEPS = 4
PTS_ADV_INNER = 1000
PTS_SYNC_STEPS = 3
PTS_SYNC_INNER = 200
DELTA_TAU_ADV = 1.0
DELTA_TAU_SYNC = 1.0
BC_POINTS_C = 2048
BC_WEIGHT_C = 20.0
DIRECT_PROJ_WEIGHT = 0.05  # 设为 0 即为纯 PTS；小正数可加快拟合目标

# 绘图时刻：1/4、1/2 和最终时刻
PLOT_STEPS = sorted([max(1, round(0.25 * num_steps)),max(1, round(0.50 * num_steps)),num_steps])


# ==========================================================
# 1. 网格
# ==========================================================
x = torch.linspace(0.0, L, N, device=device)
y = torch.linspace(0.0, L, N, device=device)
X, Y = torch.meshgrid(x, y, indexing="ij")
pts_full = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1).to(device)

X_np = X.detach().cpu().numpy()
Y_np = Y.detach().cpu().numpy()

boundary_mask = np.zeros((N, N), dtype=bool)
boundary_mask[0, :] = True
boundary_mask[-1, :] = True
boundary_mask[:, 0] = True
boundary_mask[:, -1] = True
boundary_mask_flat = boundary_mask.reshape(-1)


# ==========================================================
# 2. MMS 解析解与源项
# ==========================================================
def _to_tensor_like_t(t, ref: torch.Tensor) -> torch.Tensor:
    return torch.as_tensor(t, dtype=ref.dtype, device=ref.device)


def amp_a(t, ref: torch.Tensor) -> torch.Tensor:
    t = _to_tensor_like_t(t, ref)
    return 1.0 + 0.35 * torch.sin(2.0 * torch.pi * t)


def damp_a_dt(t, ref: torch.Tensor) -> torch.Tensor:
    t = _to_tensor_like_t(t, ref)
    return 0.35 * 2.0 * torch.pi * torch.cos(2.0 * torch.pi * t)


def amp_b(t, ref: torch.Tensor) -> torch.Tensor:
    t = _to_tensor_like_t(t, ref)
    return torch.exp(-t) * (1.0 + 0.25 * torch.sin(2.0 * torch.pi * t))


def damp_b_dt(t, ref: torch.Tensor) -> torch.Tensor:
    t = _to_tensor_like_t(t, ref)
    exp_term = torch.exp(-t)
    return -exp_term * (1.0 + 0.25 * torch.sin(2.0 * torch.pi * t)) \
        + exp_term * (0.25 * 2.0 * torch.pi * torch.cos(2.0 * torch.pi * t))


def exact_p(t, x_, y_):
    a = amp_a(t, x_)
    return a * torch.sin(torch.pi * x_) * torch.sin(torch.pi * y_)


def exact_u(t, x_, y_):
    a = amp_a(t, x_)
    return a * torch.sin(torch.pi * x_) * torch.cos(torch.pi * y_)


def exact_v(t, x_, y_):
    a = amp_a(t, x_)
    return -a * torch.cos(torch.pi * x_) * torch.sin(torch.pi * y_)


def exact_c(t, x_, y_):
    b = amp_b(t, x_)
    return 2.0 + b * torch.sin(torch.pi * x_) * torch.sin(2.0 * torch.pi * y_)


def source_g(t, x_, y_):
    return torch.zeros_like(x_)


def source_f_u(t, x_, y_):
    a = amp_a(t, x_)
    u_ = a * torch.sin(torch.pi * x_) * torch.cos(torch.pi * y_)
    p_x = a * torch.pi * torch.cos(torch.pi * x_) * torch.sin(torch.pi * y_)
    return u_ + (kappa_x / mu) * p_x


def source_f_v(t, x_, y_):
    a = amp_a(t, x_)
    v_ = -a * torch.cos(torch.pi * x_) * torch.sin(torch.pi * y_)
    p_y = a * torch.pi * torch.sin(torch.pi * x_) * torch.cos(torch.pi * y_)
    return v_ + (kappa_y / mu) * p_y


def source_S(t, x_, y_):
    """S = c_t + u c_x + v c_y - D(c_xx + c_yy)."""
    b = amp_b(t, x_)
    b_t = damp_b_dt(t, x_)

    sx = torch.sin(torch.pi * x_)
    cx = torch.cos(torch.pi * x_)
    sy2 = torch.sin(2.0 * torch.pi * y_)
    cy2 = torch.cos(2.0 * torch.pi * y_)

    c_t = b_t * sx * sy2
    c_x = b * torch.pi * cx * sy2
    c_y = b * 2.0 * torch.pi * sx * cy2
    c_xx = -b * (torch.pi ** 2) * sx * sy2
    c_yy = -b * (2.0 * torch.pi) ** 2 * sx * sy2

    u_ = exact_u(t, x_, y_)
    v_ = exact_v(t, x_, y_)

    return c_t + u_ * c_x + v_ * c_y - D * (c_xx + c_yy)


# ==========================================================
# 3. 采样器
# ==========================================================
class AdaptiveSampler:
    def __init__(
        self,
        domain_bounds: List[Tuple[float, float]],
        sigmas: Tuple[float, float, float] = (1.0, 10.0, 100.0),
        stage_ratio: float = 0.25,
        weight_threshold: float = 0.75,
    ):
        self.bounds = domain_bounds
        self.sigmas = sigmas
        self.stage_ratio = stage_ratio
        self.weight_threshold = weight_threshold

    def generate_points(self, Nc: int, f: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        dim = len(self.bounds)
        selected = []
        max_stage_points = max(1, int(Nc * self.stage_ratio))

        for sigma in self.sigmas:
            candidates = []
            for d in range(dim):
                lo, hi = self.bounds[d]
                coord = torch.rand(10 * Nc, 1, device=device) * (hi - lo) + lo
                candidates.append(coord)
            candidates = torch.cat(candidates, dim=1)

            f_vals = f(candidates).reshape(-1)
            weights = torch.exp(-(f_vals ** 2) / (2.0 * sigma ** 2))
            mask = weights > self.weight_threshold

            if mask.any():
                good_pts = candidates[mask]
                n_keep = min(good_pts.shape[0], max_stage_points)
                if n_keep > 0:
                    idx = torch.randperm(good_pts.shape[0], device=device)[:n_keep]
                    selected.append(good_pts[idx])

        if len(selected) > 0:
            selected_pts = torch.cat(selected, dim=0)
        else:
            selected_pts = torch.empty(0, dim, device=device)

        if selected_pts.shape[0] < Nc:
            n_uniform = Nc - selected_pts.shape[0]
            uniform = torch.rand(n_uniform, dim, device=device)
            for d in range(dim):
                lo, hi = self.bounds[d]
                uniform[:, d] = uniform[:, d] * (hi - lo) + lo
            selected_pts = torch.cat([selected_pts, uniform], dim=0)

        return selected_pts[:Nc]


def sample_boundary_points(num_total: int) -> torch.Tensor:
    """在正方形边界上均匀随机采样。"""
    n_each = max(1, num_total // 4)
    x_bottom = torch.rand(n_each, 1, device=device) * L
    y_bottom = torch.zeros_like(x_bottom)

    x_top = torch.rand(n_each, 1, device=device) * L
    y_top = torch.ones_like(x_top) * L

    x_left = torch.zeros(n_each, 1, device=device)
    y_left = torch.rand(n_each, 1, device=device) * L

    x_right = torch.ones(n_each, 1, device=device) * L
    y_right = torch.rand(n_each, 1, device=device) * L

    pts = torch.cat([
        torch.cat([x_bottom, y_bottom], dim=1),
        torch.cat([x_top, y_top], dim=1),
        torch.cat([x_left, y_left], dim=1),
        torch.cat([x_right, y_right], dim=1),
    ], dim=0)
    return pts


def compute_gradient_on_grid(c_grid: np.ndarray, h_: float) -> np.ndarray:
    grad_x = np.zeros_like(c_grid)
    grad_y = np.zeros_like(c_grid)

    grad_x[1:-1, 1:-1] = (c_grid[2:, 1:-1] - c_grid[:-2, 1:-1]) / (2.0 * h_)
    grad_y[1:-1, 1:-1] = (c_grid[1:-1, 2:] - c_grid[1:-1, :-2]) / (2.0 * h_)

    grad_x[0, :] = (c_grid[1, :] - c_grid[0, :]) / h_
    grad_x[-1, :] = (c_grid[-1, :] - c_grid[-2, :]) / h_
    grad_y[:, 0] = (c_grid[:, 1] - c_grid[:, 0]) / h_
    grad_y[:, -1] = (c_grid[:, -1] - c_grid[:, -2]) / h_

    return np.sqrt(grad_x ** 2 + grad_y ** 2)


def sample_points_from_grid(grad_norm: np.ndarray, Nc: int, uniform_ratio: float = 0.2) -> torch.Tensor:
    """按浓度梯度自适应采样，并混入一部分均匀网格点。"""
    flat_grad = grad_norm.reshape(-1).astype(np.float64)
    Nc = min(Nc, flat_grad.size)
    n_uniform = int(round(Nc * uniform_ratio))
    n_adapt = Nc - n_uniform

    probs = flat_grad + 1.0e-12
    probs = probs / probs.sum()

    idx_adapt = np.random.choice(flat_grad.size, size=n_adapt, p=probs, replace=False)
    idx_uniform = np.random.choice(flat_grad.size, size=n_uniform, replace=False)
    idx = np.unique(np.concatenate([idx_adapt, idx_uniform]))

    # 如果 unique 后数量不足，补齐
    if idx.size < Nc:
        rest = np.setdiff1d(np.arange(flat_grad.size), idx, assume_unique=False)
        add = np.random.choice(rest, size=Nc - idx.size, replace=False)
        idx = np.concatenate([idx, add])

    idx = idx[:Nc]
    i = idx // N
    j = idx % N
    points = np.stack([i * h, j * h], axis=1)
    return torch.tensor(points, dtype=torch.float32, device=device)


# ==========================================================
# 4. Darcy 多尺度 PINN
# ==========================================================
class SubNet(nn.Module):
    def __init__(self, k: float):
        super().__init__()
        self.k = k
        self.net = nn.Sequential(
            nn.Linear(3, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 20), nn.Tanh(),
        )

    def forward(self, z):
        return self.net(self.k * z)


class MultiScalePINN(nn.Module):
    def __init__(self, scales=(1.0, 5.0, 10.0, 50.0, 200.0)):
        super().__init__()
        self.subnets = nn.ModuleList([SubNet(k) for k in scales])
        self.combiner = nn.Sequential(
            nn.Linear(20 * len(scales), 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 3)  # u, v, p
        )

    def forward(self, z):
        feats = [subnet(z) for subnet in self.subnets]
        return self.combiner(torch.cat(feats, dim=-1))


def relative_flow_error(net: nn.Module, t_scalar: float) -> float:
    with torch.no_grad():
        t_col = torch.full((pts_full.shape[0], 1), float(t_scalar), device=device)
        pred = net(torch.cat([t_col, pts_full], dim=1))
        u_ex = exact_u(t_scalar, pts_full[:, 0], pts_full[:, 1])
        v_ex = exact_v(t_scalar, pts_full[:, 0], pts_full[:, 1])
        p_ex = exact_p(t_scalar, pts_full[:, 0], pts_full[:, 1])
        exact = torch.stack([u_ex, v_ex, p_ex], dim=1)
        return (torch.linalg.norm(pred - exact) / torch.linalg.norm(exact)).item()


def train_multiscale_pinn(num_bc: int = 4000, num_f: int = 30000) -> nn.Module:
    net = MultiScalePINN().to(device)
    optimizer = optim.Adam(net.parameters(), lr=lr_p)

    # 边界点：随机采样 t + 空间边界
    bc_t = torch.rand(4 * num_bc, 1, device=device) * T_end
    bc_x = torch.cat([
        torch.rand(num_bc, device=device) * L,
        torch.rand(num_bc, device=device) * L,
        torch.zeros(num_bc, device=device),
        torch.ones(num_bc, device=device) * L,
    ]).unsqueeze(1)
    bc_y = torch.cat([
        torch.zeros(num_bc, device=device),
        torch.ones(num_bc, device=device) * L,
        torch.rand(num_bc, device=device) * L,
        torch.rand(num_bc, device=device) * L,
    ]).unsqueeze(1)
    bc_pts = torch.cat([bc_t, bc_x, bc_y], dim=1)

    # 内部点
    if USE_ADAPTIVE_SAMPLING:
        def f_grad_spatial(pts_xy):
            x_, y_ = pts_xy[:, 0], pts_xy[:, 1]
            du_dx = torch.pi * torch.cos(torch.pi * x_) * torch.cos(torch.pi * y_)
            du_dy = -torch.pi * torch.sin(torch.pi * x_) * torch.sin(torch.pi * y_)
            dv_dx = torch.pi * torch.sin(torch.pi * x_) * torch.sin(torch.pi * y_)
            dv_dy = -torch.pi * torch.cos(torch.pi * x_) * torch.cos(torch.pi * y_)
            dp_dx = torch.pi * torch.cos(torch.pi * x_) * torch.sin(torch.pi * y_)
            dp_dy = torch.pi * torch.sin(torch.pi * x_) * torch.cos(torch.pi * y_)
            grad_norm_sq = du_dx**2 + du_dy**2 + dv_dx**2 + dv_dy**2 + dp_dx**2 + dp_dy**2
            return 1.0 / (torch.sqrt(grad_norm_sq) + 1.0e-8)

        sampler = AdaptiveSampler(
            [(0.0, L), (0.0, L)],
            sigmas=ADAPTIVE_SIGMAS,
            stage_ratio=ADAPTIVE_SAMPLES_PER_STAGE,
            weight_threshold=WEIGHT_THRESHOLD,
        )
        f_xy = sampler.generate_points(num_f, f_grad_spatial)
        f_t = torch.rand(num_f, 1, device=device) * T_end
        f_pts_base = torch.cat([f_t, f_xy], dim=1)
    else:
        f_t = torch.rand(num_f, 1, device=device) * T_end
        f_xy = torch.rand(num_f, 2, device=device) * L
        f_pts_base = torch.cat([f_t, f_xy], dim=1)

    pbar = tqdm(range(epochs_pinn), desc="Stage 1/3 Darcy PINN", dynamic_ncols=True)
    last_rel = np.nan
    for epoch in pbar:
        optimizer.zero_grad(set_to_none=True)

        pred_bc = net(bc_pts)
        t_bc = bc_pts[:, 0]
        x_bc = bc_pts[:, 1]
        y_bc = bc_pts[:, 2]

        u_bc_ex = exact_u(t_bc, x_bc, y_bc).view(-1, 1)
        v_bc_ex = exact_v(t_bc, x_bc, y_bc).view(-1, 1)
        p_bc_ex = exact_p(t_bc, x_bc, y_bc).view(-1, 1)
        exact_bc = torch.cat([u_bc_ex, v_bc_ex, p_bc_ex], dim=1)
        loss_bc = F.mse_loss(pred_bc, exact_bc)

        f_pts = f_pts_base.detach().requires_grad_(True)
        pred_f = net(f_pts)
        u_f = pred_f[:, 0:1]
        v_f = pred_f[:, 1:2]
        p_f = pred_f[:, 2:3]

        grads_u = torch.autograd.grad(u_f, f_pts, grad_outputs=torch.ones_like(u_f), create_graph=True)[0]
        grads_v = torch.autograd.grad(v_f, f_pts, grad_outputs=torch.ones_like(v_f), create_graph=True)[0]
        grads_p = torch.autograd.grad(p_f, f_pts, grad_outputs=torch.ones_like(p_f), create_graph=True)[0]

        du_dx = grads_u[:, 1:2]
        dv_dy = grads_v[:, 2:3]
        dp_dx = grads_p[:, 1:2]
        dp_dy = grads_p[:, 2:3]

        t_f = f_pts[:, 0]
        x_f = f_pts[:, 1]
        y_f = f_pts[:, 2]

        res_mass = du_dx + dv_dy - source_g(t_f, x_f, y_f).view(-1, 1)
        res_u = u_f + (kappa_x / mu) * dp_dx - source_f_u(t_f, x_f, y_f).view(-1, 1)
        res_v = (mu / kappa_y) * v_f + dp_dy - (mu / kappa_y) * source_f_v(t_f, x_f, y_f).view(-1, 1)
        loss_pde = torch.mean(res_mass**2 + res_u**2 + res_v**2)

        loss = 10.0 * loss_bc + loss_pde
        loss.backward()
        optimizer.step()

        if (epoch + 1) % EVAL_EVERY_PINN == 0 or epoch == 0 or (epoch + 1) == epochs_pinn:
            last_rel = relative_flow_error(net, FLOW_PLOT_TIME)
            pbar.set_postfix({
                "loss": f"{loss.item():.2e}",
                "bc": f"{loss_bc.item():.2e}",
                "pde": f"{loss_pde.item():.2e}",
                "rel": f"{last_rel:.2e}",
            })

    return net


# ==========================================================
# 5. P2PINN 浓度网络
# ==========================================================
class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden: int = 64, depth: int = 2):
        super().__init__()
        layers = []
        d = in_dim
        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.Tanh()]
            d = hidden
        layers.append(nn.Linear(d, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x_):
        return self.net(x_)


class P2PINNConcentration(nn.Module):
    """
    P2PINN 风格浓度网络。

    坐标编码器：z_x = f_c(x, y)
    参数编码器：z_p = f_p(t/T, D/D_ref)
    解码器：c = f_m(z_x, z_p)

    当前单工况中参数向量取 [2*t/T_end - 1, D/0.01]。
    如果后续要做参数化 Darcy/扩散问题，可把 kappa_x, kappa_y, D 等扩展到 param_dim。
    """
    def __init__(self, coord_dim: int = 2, param_dim: int = 2, latent_dim: int = 32, hidden: int = 96):
        super().__init__()
        self.coord_encoder = MLP(coord_dim, latent_dim, hidden=hidden, depth=2)
        self.param_encoder = MLP(param_dim, latent_dim, hidden=hidden // 2, depth=2)
        self.decoder = nn.Sequential(
            nn.Linear(2 * latent_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 1),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            nn.init.zeros_(m.bias)

    def forward(self, coords: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
        coords_scaled = 2.0 * coords / L - 1.0

        if params.dim() == 1:
            params = params.view(1, -1)
        if params.shape[0] == 1 and coords.shape[0] > 1:
            params = params.expand(coords.shape[0], -1)

        zx = self.coord_encoder(coords_scaled)
        zp = self.param_encoder(params)
        return self.decoder(torch.cat([zx, zp], dim=-1))


def param_tensor(t_scalar: float) -> torch.Tensor:
    t_scaled = 2.0 * float(t_scalar) / max(T_end, 1.0e-12) - 1.0
    d_scaled = float(D) / 0.01
    return torch.tensor([[t_scaled, d_scaled]], dtype=torch.float32, device=device)


# ==========================================================
# 6. 扩散矩阵与边界
# ==========================================================
def build_diffusion_matrix_sparse(N_: int, dt_: float, D_: float, h_: float):
    size = N_ * N_
    A = lil_matrix((size, size))
    coef = dt_ * D_ / (h_ ** 2)

    A.setdiag(1.0)
    for i in range(1, N_ - 1):
        for j in range(1, N_ - 1):
            row = i * N_ + j
            A[row, row] += 4.0 * coef
            A[row, row - 1] = -coef
            A[row, row + 1] = -coef
            A[row, row - N_] = -coef
            A[row, row + N_] = -coef

    return A.tocsr()


A_diff_sparse = build_diffusion_matrix_sparse(N, dt, D, h)


def exact_boundary_values_flat(t_scalar: float) -> np.ndarray:
    return exact_c(t_scalar, X, Y).detach().cpu().numpy().reshape(-1)


def apply_dirichlet_rhs(RHS: np.ndarray, t_scalar: float) -> np.ndarray:
    out = RHS.copy()
    bvals = exact_boundary_values_flat(t_scalar)
    out[boundary_mask_flat] = bvals[boundary_mask_flat]
    return out


# ==========================================================
# 7. RK4 回溯特征线
# ==========================================================
@torch.no_grad()
def velocity_from_pinn(pinn_net: nn.Module, t_scalar: float, pts: torch.Tensor) -> torch.Tensor:
    t_col = torch.full((pts.shape[0], 1), float(t_scalar), dtype=pts.dtype, device=pts.device)
    uvp = pinn_net(torch.cat([t_col, pts], dim=1))
    return uvp[:, :2]


@torch.no_grad()
def rk4_backtrace(pinn_net: nn.Module, pts_now: torch.Tensor, t_now: float, dt_step: float) -> torch.Tensor:
    h_rk = -dt_step

    k1 = velocity_from_pinn(pinn_net, t_now, pts_now)
    p2 = (pts_now + 0.5 * h_rk * k1).clamp(0.0, L)

    k2 = velocity_from_pinn(pinn_net, t_now + 0.5 * h_rk, p2)
    p3 = (pts_now + 0.5 * h_rk * k2).clamp(0.0, L)

    k3 = velocity_from_pinn(pinn_net, t_now + 0.5 * h_rk, p3)
    p4 = (pts_now + h_rk * k3).clamp(0.0, L)

    k4 = velocity_from_pinn(pinn_net, t_now + h_rk, p4)

    pts_foot = pts_now + (h_rk / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return pts_foot.clamp(0.0, L)


# ==========================================================
# 8. P2PINN-PTS 训练例程
# ==========================================================
def train_p2pinn_projection(
    net: P2PINNConcentration,
    optimizer: optim.Optimizer,
    train_pts: torch.Tensor,
    target_values: torch.Tensor,
    physical_time: float,
    pseudo_steps: int,
    inner_epochs: int,
    delta_tau: float,
    desc: str = "P2PINN-PTS",
    batch_size: int = 8192,
    bc_points: int = 2048,
    bc_weight: float = 20.0,
    direct_weight: float = 0.05,
    show_bar: bool = False,
) -> float:
    """
    对稳态投影问题 c = target 使用隐式伪时间松弛：
        dc/dtau = target - c.
    每个伪时间步固定 g，并优化 theta：
        L_pts = || c_theta - c_g - Δτ(target - c_theta) ||^2 / Δτ^2.
    """
    train_pts = train_pts.detach()
    target_values = target_values.detach().view(-1, 1)
    n_train = train_pts.shape[0]
    p_cur = param_tensor(physical_time)

    iterator = range(pseudo_steps)
    if show_bar:
        iterator = tqdm(iterator, desc=desc, leave=False, dynamic_ncols=True)

    last_loss = np.nan
    for _ in iterator:
        frozen = copy.deepcopy(net).to(device)
        frozen.eval()
        for p in frozen.parameters():
            p.requires_grad_(False)

        for _inner in range(inner_epochs):
            if batch_size is not None and batch_size < n_train:
                idx = torch.randint(0, n_train, (batch_size,), device=device)
                xb = train_pts[idx]
                yb = target_values[idx]
            else:
                xb = train_pts
                yb = target_values

            optimizer.zero_grad(set_to_none=True)

            c_theta = net(xb, p_cur)
            with torch.no_grad():
                c_g = frozen(xb, p_cur)

            # N[c_theta] = target - c_theta，使稳态为 c=target
            pts_res = c_theta - c_g - delta_tau * (yb - c_theta)
            loss_pts = torch.mean(pts_res ** 2) / (delta_tau ** 2)

            loss_direct = F.mse_loss(c_theta, yb)

            bc_pts = sample_boundary_points(bc_points)
            bc_pred = net(bc_pts, p_cur)
            bc_exact = exact_c(physical_time, bc_pts[:, 0], bc_pts[:, 1]).view(-1, 1)
            loss_bc = F.mse_loss(bc_pred, bc_exact)

            loss = loss_pts + direct_weight * loss_direct + bc_weight * loss_bc
            loss.backward()
            optimizer.step()

            last_loss = float(loss.detach().cpu())

    return last_loss


def concentration_rel_error_from_net(net: P2PINNConcentration, t_scalar: float) -> Tuple[float, np.ndarray, np.ndarray]:
    with torch.no_grad():
        pred = net(pts_full, param_tensor(t_scalar)).reshape(N, N).detach().cpu().numpy()
        ref = exact_c(t_scalar, X, Y).detach().cpu().numpy()
    rel = np.linalg.norm(pred - ref) / np.linalg.norm(ref)
    return float(rel), pred, ref


# ==========================================================
# 9. 绘图函数
# ==========================================================
def plot_flow_after_training(pinn_net: nn.Module, t_scalar: float):
    if not ENABLE_PLOTS:
        return

    with torch.no_grad():
        t_col = torch.full((pts_full.shape[0], 1), float(t_scalar), device=device)
        pred = pinn_net(torch.cat([t_col, pts_full], dim=1))
        u_pred = pred[:, 0].reshape(N, N).detach().cpu().numpy()
        v_pred = pred[:, 1].reshape(N, N).detach().cpu().numpy()
        p_pred = pred[:, 2].reshape(N, N).detach().cpu().numpy()

        u_ex = exact_u(t_scalar, pts_full[:, 0], pts_full[:, 1]).reshape(N, N).detach().cpu().numpy()
        v_ex = exact_v(t_scalar, pts_full[:, 0], pts_full[:, 1]).reshape(N, N).detach().cpu().numpy()
        p_ex = exact_p(t_scalar, pts_full[:, 0], pts_full[:, 1]).reshape(N, N).detach().cpu().numpy()

    vel_err = np.sqrt((u_pred - u_ex) ** 2 + (v_pred - v_ex) ** 2)
    p_err = np.abs(p_pred - p_ex)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    axes[0, 0].quiver(X_np[::PLOT_SKIP, ::PLOT_SKIP], Y_np[::PLOT_SKIP, ::PLOT_SKIP],
                      u_ex[::PLOT_SKIP, ::PLOT_SKIP], v_ex[::PLOT_SKIP, ::PLOT_SKIP])
    axes[0, 0].set_title(f"Exact velocity, t={t_scalar:.3f}")

    axes[0, 1].quiver(X_np[::PLOT_SKIP, ::PLOT_SKIP], Y_np[::PLOT_SKIP, ::PLOT_SKIP],
                      u_pred[::PLOT_SKIP, ::PLOT_SKIP], v_pred[::PLOT_SKIP, ::PLOT_SKIP])
    axes[0, 1].set_title("PINN velocity")

    im02 = axes[0, 2].pcolormesh(X_np, Y_np, vel_err, shading="auto", cmap="magma")
    axes[0, 2].set_title("Velocity error norm")
    fig.colorbar(im02, ax=axes[0, 2])

    im10 = axes[1, 0].pcolormesh(X_np, Y_np, p_ex, shading="auto", cmap="coolwarm")
    axes[1, 0].set_title("Exact pressure")
    fig.colorbar(im10, ax=axes[1, 0])

    im11 = axes[1, 1].pcolormesh(X_np, Y_np, p_pred, shading="auto", cmap="coolwarm")
    axes[1, 1].set_title("PINN pressure")
    fig.colorbar(im11, ax=axes[1, 1])

    im12 = axes[1, 2].pcolormesh(X_np, Y_np, p_err, shading="auto", cmap="magma")
    axes[1, 2].set_title("Pressure absolute error")
    fig.colorbar(im12, ax=axes[1, 2])

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.001)


def plot_concentration_triplet(C_pred: np.ndarray, C_exact: np.ndarray, step: int, t_scalar: float):
    if not ENABLE_PLOTS:
        return

    err = np.abs(C_pred - C_exact)
    rel = np.linalg.norm(C_pred - C_exact) / np.linalg.norm(C_exact)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    im0 = axes[0].pcolormesh(X_np, Y_np, C_pred, shading="auto", cmap="viridis")
    axes[0].set_title(f"P2PINN c, step={step}, t={t_scalar:.3f}")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X_np, Y_np, C_exact, shading="auto", cmap="viridis")
    axes[1].set_title("Exact c")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].pcolormesh(X_np, Y_np, err, shading="auto", cmap="magma")
    axes[2].set_title(f"Abs error, Rel-L2={rel:.3e}")
    fig.colorbar(im2, ax=axes[2])

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")

    plt.tight_layout()
    plt.show(block=False)
    plt.pause(0.001)


# ==========================================================
# 10. 主程序
# ==========================================================
def main():
    # ------------------------------------------------------
    # 阶段 1：训练时变 Darcy 流场 PINN
    # ------------------------------------------------------
    pinn_net = train_multiscale_pinn(num_bc=num_bc_pinn, num_f=num_f_pinn)
    pinn_net.eval()

    plot_flow_after_training(pinn_net, FLOW_PLOT_TIME)

    # ------------------------------------------------------
    # 阶段 2：初始化 P2PINN 浓度网络
    # ------------------------------------------------------
    net_c = P2PINNConcentration().to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=lr_c)

    C0_flat = exact_c(0.0, pts_full[:, 0], pts_full[:, 1]).view(-1, 1).detach()

    init_pts = pts_full
    if Nc_init < pts_full.shape[0]:
        idx0 = torch.randperm(pts_full.shape[0], device=device)[:Nc_init]
        init_pts = pts_full[idx0]
        C0_train = C0_flat[idx0]
    else:
        C0_train = C0_flat

    pbar_init = tqdm(range(PTS_INIT_STEPS), desc="Stage 2/3 Init P2PINN", dynamic_ncols=True)
    for _ in pbar_init:
        init_loss = train_p2pinn_projection(
            net=net_c,
            optimizer=optimizer_c,
            train_pts=init_pts,
            target_values=C0_train,
            physical_time=0.0,
            pseudo_steps=1,
            inner_epochs=PTS_INIT_INNER,
            delta_tau=DELTA_TAU_SYNC,
            desc="init-pts",
            batch_size=P2_BATCH_SIZE,
            bc_points=BC_POINTS_C,
            bc_weight=BC_WEIGHT_C,
            direct_weight=DIRECT_PROJ_WEIGHT,
            show_bar=False,
        )
        rel0, _, _ = concentration_rel_error_from_net(net_c, 0.0)
        pbar_init.set_postfix({"loss": f"{init_loss:.2e}", "rel0": f"{rel0:.2e}"})

    rel0, C_prev, _ = concentration_rel_error_from_net(net_c, 0.0)

    # ------------------------------------------------------
    # 阶段 3：NSL + P2PINN-PTS + 隐式扩散推进浓度
    # ------------------------------------------------------
    time_pbar = tqdm(range(1, num_steps + 1), desc="Stage 3/3 Time marching", dynamic_ncols=True)
    final_rel = np.nan

    for step in time_pbar:
        current_time = step * dt
        previous_time = current_time - dt

        # 冻结上一时刻浓度网络，用于计算半拉格朗日足点目标
        net_c_prev = copy.deepcopy(net_c).to(device)
        net_c_prev.eval()
        for p in net_c_prev.parameters():
            p.requires_grad_(False)

        # 选训练点
        if USE_ADAPTIVE_SAMPLING:
            grad_norm = compute_gradient_on_grid(C_prev, h)
            train_pts = sample_points_from_grid(grad_norm, Nc_ncm, uniform_ratio=0.2)
        else:
            train_pts = pts_full

        # 1) 对流：RK4 回溯足点，直接在足点查询上一时刻 P2PINN
        with torch.no_grad():
            pts_dep = rk4_backtrace(pinn_net, train_pts, current_time, dt)
            adv_target = net_c_prev(pts_dep, param_tensor(previous_time)).detach()

        adv_loss = train_p2pinn_projection(
            net=net_c,
            optimizer=optimizer_c,
            train_pts=train_pts,
            target_values=adv_target,
            physical_time=current_time,
            pseudo_steps=PTS_ADV_STEPS,
            inner_epochs=PTS_ADV_INNER,
            delta_tau=DELTA_TAU_ADV,
            desc="adv-pts",
            batch_size=P2_BATCH_SIZE,
            bc_points=BC_POINTS_C,
            bc_weight=BC_WEIGHT_C,
            direct_weight=DIRECT_PROJ_WEIGHT,
            show_bar=False,
        )

        # 2) 扩散隐式步 + 源项 + Dirichlet 边界
        with torch.no_grad():
            C_star_flat = net_c(pts_full, param_tensor(current_time)).detach().cpu().numpy().reshape(-1)

        S_np = source_S(current_time, pts_full[:, 0], pts_full[:, 1]).detach().cpu().numpy().reshape(-1)
        RHS = C_star_flat + dt * S_np
        RHS = apply_dirichlet_rhs(RHS, current_time)

        C_new_np = spsolve(A_diff_sparse, RHS)
        C_new_flat = torch.tensor(C_new_np, dtype=torch.float32, device=device).view(-1, 1)

        # 3) 同步：用 P2PINN-PTS 将网络同步到扩散步结果
        sync_loss = train_p2pinn_projection(
            net=net_c,
            optimizer=optimizer_c,
            train_pts=pts_full,
            target_values=C_new_flat,
            physical_time=current_time,
            pseudo_steps=PTS_SYNC_STEPS,
            inner_epochs=PTS_SYNC_INNER,
            delta_tau=DELTA_TAU_SYNC,
            desc="sync-pts",
            batch_size=P2_BATCH_SIZE,
            bc_points=BC_POINTS_C,
            bc_weight=BC_WEIGHT_C,
            direct_weight=DIRECT_PROJ_WEIGHT,
            show_bar=False,
        )

        final_rel, C_pred_now, C_exact_now = concentration_rel_error_from_net(net_c, current_time)
        C_prev = C_pred_now

        time_pbar.set_postfix({
            "t": f"{current_time:.3f}",
            "relL2": f"{final_rel:.2e}",
            "adv": f"{adv_loss:.1e}",
            "sync": f"{sync_loss:.1e}",
        })

        if step in PLOT_STEPS:
            plot_concentration_triplet(C_pred_now, C_exact_now, step, current_time)

    # ------------------------------------------------------
    # 最终误差
    # ------------------------------------------------------
    final_rel, C_pred_final, C_exact_final = concentration_rel_error_from_net(net_c, T_end)
    print("\n=====================================")
    print(f"Final Relative L2 Error of Concentration c: {final_rel:.6e}")
    print("=====================================")

    if ENABLE_PLOTS:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
