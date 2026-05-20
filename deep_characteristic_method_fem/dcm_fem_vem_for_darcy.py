import os
import copy
import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from fealpy.mesh import QuadrangleMesh, PolygonMesh
from fealpy.functionspace import ConformingScalarVESpace2d
from fealpy.vem import (
    BilinearForm,
    LinearForm,
    ScalarDiffusionIntegrator,
    ScalarSourceIntegrator,
    DirichletBC,
)
from fealpy.solver import spsolve as fealpy_spsolve


# ============================================================
# 1. 可调参数配置
# ============================================================
@dataclass
class Config:
    # 物理区域 [0, L] × [0, L]
    L: float = 2.0
    N: int = 128  # 笛卡尔网格点数；VEM 使用 nx=ny=N-1 的结构四边形转 PolygonMesh

    # Darcy 参数
    mu: float = 1.0
    kappa_x: float = 1.0
    kappa_y: float = 10000.0  # 可取更大值；通过坐标拉伸后仍可稳定求解

    # 对流-扩散参数
    D: float = 5e-3
    dt: float = 5e-3
    T_end: float = 1

    # NCM 训练参数（默认值偏“可运行”；论文实验可适当调大）
    epochs_init: int = 10000
    epochs_adv: int = 2000
    epochs_sync: int = 250
    lr_ncm: float = 1e-3

    vis_every: int = 50
    output_dir: str = "./outputs_vem_ncm"
    make_interactive_plots: bool = False

    # 硬件配置
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


CFG = Config()


def _env_override(name, cast, default):
    """通过环境变量覆盖默认配置参数"""
    raw = os.getenv(name)
    return default if raw is None else cast(raw)


CFG.N = _env_override("VEM_NCM_N", int, CFG.N)
CFG.kappa_x = _env_override("VEM_NCM_KAPPA_X", float, CFG.kappa_x)
CFG.kappa_y = _env_override("VEM_NCM_KAPPA_Y", float, CFG.kappa_y)
CFG.D = _env_override("VEM_NCM_D", float, CFG.D)
CFG.dt = _env_override("VEM_NCM_DT", float, CFG.dt)
CFG.T_end = _env_override("VEM_NCM_TEND", float, CFG.T_end)
CFG.epochs_init = _env_override("VEM_NCM_EPOCHS_INIT", int, CFG.epochs_init)
CFG.epochs_adv = _env_override("VEM_NCM_EPOCHS_ADV", int, CFG.epochs_adv)
CFG.epochs_sync = _env_override("VEM_NCM_EPOCHS_SYNC", int, CFG.epochs_sync)
CFG.lr_ncm = _env_override("VEM_NCM_LR_NCM", float, CFG.lr_ncm)
CFG.vis_every = _env_override("VEM_NCM_VIS_EVERY", int, CFG.vis_every)
CFG.output_dir = os.getenv("VEM_NCM_OUTPUT_DIR", CFG.output_dir)
CFG.make_interactive_plots = bool(int(os.getenv("VEM_NCM_INTERACTIVE", "1" if CFG.make_interactive_plots else "0")))


# ============================================================
# 2. 设置随机种子与计算设备
# ============================================================
np.random.seed(CFG.seed)
torch.manual_seed(CFG.seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(CFG.seed)

device = torch.device(CFG.device)
os.makedirs(CFG.output_dir, exist_ok=True)
print(f"Using device: {device}")
print(f"Output directory: {os.path.abspath(CFG.output_dir)}")


# ============================================================
# 3. 与真实 Darcy 耦合一致的制造解（MMS 修正版）
#    说明：原始代码中的 (u, v, p) 是“带外力修正”的构造解，
#    并非真正的 u = -(K/mu)∇p。这里改成真正 Darcy 一致的制造解。
#
#    为避免 kappa_y 很大时速度过大，令压力幅值按 max(kappa_x/mu, kappa_y/mu)
#    缩放，使速度幅值仍为 O(1)，便于 NCM 时间推进。
# ============================================================
L = CFG.L
N = CFG.N
h = L / (N - 1)
ax = CFG.kappa_x / CFG.mu
ay = CFG.kappa_y / CFG.mu
num_steps = int(round(CFG.T_end / CFG.dt))

# 压力幅值自动缩放，使 max|u|, max|v| ~ O(1)
p_amp = L / (math.pi * max(ax, ay))


def exact_p_np(x, y):
    """精确压力场 (NumPy 版本)"""
    return p_amp * np.sin(np.pi * x / L) * np.sin(np.pi * y / L)


def exact_u_np(x, y):
    """精确 Darcy 速度 u 分量 (NumPy 版本)"""
    return -(ax) * p_amp * (np.pi / L) * np.cos(np.pi * x / L) * np.sin(np.pi * y / L)


def exact_v_np(x, y):
    """精确 Darcy 速度 v 分量 (NumPy 版本)"""
    return -(ay) * p_amp * (np.pi / L) * np.sin(np.pi * x / L) * np.cos(np.pi * y / L)


def exact_c_np(t, x, y):
    """精确浓度场 (NumPy 版本)"""
    return np.exp(-t) * np.cos(np.pi * x / L) * np.cos(np.pi * y / L) + 2.0


def exact_p_torch(x, y):
    """精确压力场 (PyTorch 版本)"""
    return p_amp * torch.sin(torch.pi * x / L) * torch.sin(torch.pi * y / L)


def exact_u_torch(x, y):
    """精确 Darcy 速度 u 分量 (PyTorch 版本)"""
    return -(ax) * p_amp * (torch.pi / L) * torch.cos(torch.pi * x / L) * torch.sin(torch.pi * y / L)


def exact_v_torch(x, y):
    """精确 Darcy 速度 v 分量 (PyTorch 版本)"""
    return -(ay) * p_amp * (torch.pi / L) * torch.sin(torch.pi * x / L) * torch.cos(torch.pi * y / L)


def exact_c_torch(t, x, y):
    """精确浓度场 (PyTorch 版本)"""
    if not torch.is_tensor(t):
        t = torch.tensor(t, dtype=torch.float32, device=x.device)
    return torch.exp(-t) * torch.cos(torch.pi * x / L) * torch.cos(torch.pi * y / L) + 2.0


def source_g_np(x, y):
    """压力方程右端项 g = -div((K/mu) grad p)"""
    return p_amp * (np.pi / L) ** 2 * (ax + ay) * np.sin(np.pi * x / L) * np.sin(np.pi * y / L)


def source_S_torch(t, x, y):
    """
    浓度方程右端项 S，满足：
        c_t + u c_x + v c_y - D Δc = S
    其中速度来自真实 Darcy 场。
    """
    if not torch.is_tensor(t):
        t = torch.tensor(t, dtype=torch.float32, device=x.device)
    exp_term = torch.exp(-t)
    cosx = torch.cos(torch.pi * x / L)
    cosy = torch.cos(torch.pi * y / L)
    sinx = torch.sin(torch.pi * x / L)
    siny = torch.sin(torch.pi * y / L)

    c_t = -exp_term * cosx * cosy
    c_x = -(torch.pi / L) * exp_term * sinx * cosy
    c_y = -(torch.pi / L) * exp_term * cosx * siny
    c_xx = -(torch.pi / L) ** 2 * exp_term * cosx * cosy
    c_yy = -(torch.pi / L) ** 2 * exp_term * cosx * cosy

    u = exact_u_torch(x, y)
    v = exact_v_torch(x, y)
    return c_t + u * c_x + v * c_y - CFG.D * (c_xx + c_yy)


# ============================================================
# 4. FEALPy + 真正 VEM：通过坐标拉伸把常系数各向异性 Darcy
#    精确转化为变换域上的各向同性 Poisson，再用 conforming scalar VEM 求解。
#
#    变换：x = sqrt(ax) * xi, y = sqrt(ay) * eta
#    原方程：-div(A grad p) = g, A = diag(ax, ay)
#    变为：  -Δ_{xi,eta} q = g_t,  q(xi,eta)=p(x,y)
# ============================================================
print("\n[Stage 1] Solving Darcy pressure by FEALPy conforming VEM...")

sx = math.sqrt(ax)
sy = math.sqrt(ay)
Lx_t = L / sx
Ly_t = L / sy


def q_exact_on_transformed(points):
    """变换域上的精确解 q"""
    xi = points[..., 0]
    eta = points[..., 1]
    x = sx * xi
    y = sy * eta
    return exact_p_np(x, y)


def rhs_on_transformed(points):
    """变换域上的右端项"""
    xi = points[..., 0]
    eta = points[..., 1]
    x = sx * xi
    y = sy * eta
    return source_g_np(x, y)


# 结构四边形网格 -> PolygonMesh，保证 FEALPy 的 VEM 空间可用，且物理网格仍与笛卡尔点一一对应
quad_mesh_t = QuadrangleMesh.from_box(box=[0.0, Lx_t, 0.0, Ly_t], nx=N - 1, ny=N - 1)
poly_mesh_t = PolygonMesh.from_mesh(quad_mesh_t)
ve_space = ConformingScalarVESpace2d(poly_mesh_t, p=1)

# 组装刚度矩阵
bform = BilinearForm(ve_space)
bform.add_integrator(ScalarDiffusionIntegrator(coef=1.0, q=4))
A_vem = bform.assembly()

# 组装右端向量
lform = LinearForm(ve_space)
lform.add_integrator(ScalarSourceIntegrator(rhs_on_transformed, q=4))
F_vem = lform.assembly()

# 施加 Dirichlet 边界条件
A_vem, F_vem = DirichletBC(ve_space, q_exact_on_transformed).apply(A_vem, F_vem)

# 求解线性系统
uh_t = ve_space.function()
uh_t[:] = fealpy_spsolve(A_vem, F_vem, "scipy")

# 计算压力相对误差
node_t = np.asarray(poly_mesh_t.node)
uh_np = np.asarray(uh_t)
p_exact_node = q_exact_on_transformed(node_t)
p_rel_err = np.linalg.norm(uh_np - p_exact_node) / np.linalg.norm(p_exact_node)
print(f"VEM pressure relative nodal L2 error: {p_rel_err:.4e}")

# 将变换域 VEM 解整理到规则物理网格中
xt_vals = np.unique(np.round(node_t[:, 0], 12))
yt_vals = np.unique(np.round(node_t[:, 1], 12))
assert len(xt_vals) == N and len(yt_vals) == N, "VEM 节点与目标笛卡尔网格不匹配。"

p_grid = np.zeros((N, N), dtype=np.float64)
for idx, (xi, eta) in enumerate(node_t):
    i = int(np.argmin(np.abs(xt_vals - xi)))
    j = int(np.argmin(np.abs(yt_vals - eta)))
    p_grid[i, j] = uh_np[idx]

# 物理坐标网格（与后续 NCM/FDM 部分兼容）
x = np.linspace(0.0, L, N)
y = np.linspace(0.0, L, N)
X, Y = np.meshgrid(x, y, indexing='ij')

# 由变换域数值压力恢复真实 Darcy 速度
# q_xi, q_eta 在变换域上求导；物理速度 u = -sx * q_xi, v = -sy * q_eta
h_xi = xt_vals[1] - xt_vals[0]
h_eta = yt_vals[1] - yt_vals[0]
q_xi, q_eta = np.gradient(p_grid, h_xi, h_eta, edge_order=2)

u_grid = -sx * q_xi
v_grid = -sy * q_eta
speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)

# 计算速度相对误差
u_exact_grid = exact_u_np(X, Y)
v_exact_grid = exact_v_np(X, Y)
vel_rel_err = np.sqrt(
    np.linalg.norm(u_grid - u_exact_grid) ** 2 + np.linalg.norm(v_grid - v_exact_grid) ** 2
) / np.sqrt(np.linalg.norm(u_exact_grid) ** 2 + np.linalg.norm(v_exact_grid) ** 2)
print(f"VEM velocity relative L2 error: {vel_rel_err:.4e}")


# ============================================================
# 5. 构造 NCM 所需张量与扩散矩阵
# ============================================================
print("\n[Stage 2] Preparing NCM solver and diffusion operator...")

pts_np = np.stack([X.ravel(), Y.ravel()], axis=1)
pts = torch.tensor(pts_np, dtype=torch.float32, device=device)
velocity_field = torch.tensor(
    np.stack([u_grid.ravel(), v_grid.ravel()], axis=1),
    dtype=torch.float32,
    device=device,
)


def build_diffusion_matrix_sparse(N, dt, D, h):
    """构建隐式扩散步的稀疏矩阵（五点差分）"""
    size = N * N
    A = lil_matrix((size, size), dtype=np.float64)
    coef = dt * D / (h ** 2)

    # 边界直接置单位矩阵，用于施加 Dirichlet 边界值
    for i in range(N):
        for j in range(N):
            row = i * N + j
            if i == 0 or i == N - 1 or j == 0 or j == N - 1:
                A[row, row] = 1.0
            else:
                A[row, row] = 1.0 + 4.0 * coef
                A[row, row - 1] = -coef
                A[row, row + 1] = -coef
                A[row, row - N] = -coef
                A[row, row + N] = -coef
    return A.tocsr()


A_diff_sparse = build_diffusion_matrix_sparse(N, CFG.dt, CFG.D, h)
boundary_mask = np.zeros((N, N), dtype=bool)
boundary_mask[0, :] = True
boundary_mask[-1, :] = True
boundary_mask[:, 0] = True
boundary_mask[:, -1] = True
boundary_mask_flat = boundary_mask.ravel()


# ============================================================
# 6. NCM 神经网络模型定义
# ============================================================
class NCMNet(nn.Module):
    """用于逼近浓度场的全连接神经网络"""
    def __init__(self, width=128, depth=4):
        super().__init__()
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


net_c = NCMNet().to(device)
optimizer_c = optim.Adam(net_c.parameters(), lr=CFG.lr_ncm)


# ============================================================
# 7. 初始条件预训练
# ============================================================
print("\n[Stage 3] Pretraining NCM at t = 0...")
C0_np = exact_c_np(0.0, X, Y).reshape(-1, 1)
C0_torch = torch.tensor(C0_np, dtype=torch.float32, device=device)

prebar = tqdm(range(CFG.epochs_init), desc="NCM init", ncols=110)
for epoch in prebar:
    optimizer_c.zero_grad()
    pred = net_c(pts)
    loss = torch.mean((pred - C0_torch) ** 2)
    loss.backward()
    optimizer_c.step()

    if (epoch + 1) % max(1, CFG.epochs_init // 20) == 0 or epoch == 0:
        prebar.set_postfix(init_mse=f"{loss.item():.3e}")


# ============================================================
# 8. 可视化工具函数
# ============================================================
def save_snapshot(step, current_time, p_grid, u_grid, v_grid, c_grid, outdir):
    """保存当前时刻的快照图像"""
    p_exact = exact_p_np(X, Y)
    c_exact = exact_c_np(current_time, X, Y)
    mid_j = N // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    im0 = axes[0, 0].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0, 0].set_title(f"Pressure p_h (VEM), t={current_time:.3f}")
    fig.colorbar(im0, ax=axes[0, 0])

    axes[0, 1].plot(x, p_grid[:, mid_j], label="VEM pressure")
    axes[0, 1].plot(x, p_exact[:, mid_j], "--", label="Exact pressure")
    axes[0, 1].set_title("Pressure centerline y = L/2")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    skip = max(1, N // 24)
    axes[0, 2].quiver(
        X[::skip, ::skip],
        Y[::skip, ::skip],
        u_grid[::skip, ::skip],
        v_grid[::skip, ::skip],
    )
    axes[0, 2].set_title("Darcy velocity field u_h")
    axes[0, 2].set_aspect("equal")

    im1 = axes[1, 0].pcolormesh(X, Y, np.sqrt(u_grid ** 2 + v_grid ** 2), shading="auto", cmap="viridis")
    axes[1, 0].set_title("Velocity magnitude |u_h|")
    fig.colorbar(im1, ax=axes[1, 0])

    im2 = axes[1, 1].pcolormesh(X, Y, c_grid, shading="auto", cmap="viridis")
    axes[1, 1].set_title(f"Concentration c_h, t={current_time:.3f}")
    fig.colorbar(im2, ax=axes[1, 1])

    axes[1, 2].plot(x, c_grid[:, mid_j], label="Predicted concentration")
    axes[1, 2].plot(x, c_exact[:, mid_j], "--", label="Exact concentration")
    axes[1, 2].set_title("Concentration centerline y = L/2")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    for axx in axes.ravel():
        axx.set_xlabel("x")
        axx.set_ylabel("y")

    plt.tight_layout()
    fname = os.path.join(outdir, f"snapshot_step_{step:05d}.png")
    plt.savefig(fname, dpi=180, bbox_inches="tight")
    if CFG.make_interactive_plots:
        plt.show(block=False)
        plt.pause(0.001)
    plt.close(fig)
    return fname


# 保存 t=0 的图像
with torch.no_grad():
    c0_pred = net_c(pts).detach().cpu().numpy().reshape(N, N)
save_snapshot(0, 0.0, p_grid, u_grid, v_grid, c0_pred, CFG.output_dir)


# ============================================================
# 9. NCM + 隐式扩散 时间推进
#    A. 神经特征线回溯（Semi-Lagrangian / NCM）
#    B. 稀疏线性系统做扩散 + 源项
#    C. 闭环同步回神经网络
# ============================================================
print("\n[Stage 4] Time marching by NCM + implicit diffusion...")

C_prev_np = exact_c_np(0.0, X, Y)
main_bar = tqdm(range(1, num_steps + 1), desc="Time stepping", ncols=125)

for step in main_bar:
    current_time = step * CFG.dt

    # --- A. 特征线回溯（对流步）---
    net_c_prev = copy.deepcopy(net_c).to(device)
    net_c_prev.eval()
    for p in net_c_prev.parameters():
        p.requires_grad = False

    pts_dep = pts - CFG.dt * velocity_field
    pts_dep[:, 0] = torch.clamp(pts_dep[:, 0], 0.0, L)
    pts_dep[:, 1] = torch.clamp(pts_dep[:, 1], 0.0, L)

    with torch.no_grad():
        C_target = net_c_prev(pts_dep)

    loss_adv_value = None
    for _ in range(CFG.epochs_adv):
        optimizer_c.zero_grad()
        pred_adv = net_c(pts)
        loss_adv = torch.mean((pred_adv - C_target) ** 2)
        loss_adv.backward()
        optimizer_c.step()
        loss_adv_value = loss_adv.item()

    with torch.no_grad():
        C_star_flat = net_c(pts).detach().cpu().numpy().reshape(-1)

    # --- B. 扩散 + 源项（隐式求解）---
    x_flat_t = pts[:, 0]
    y_flat_t = pts[:, 1]
    S_np = source_S_torch(current_time, x_flat_t, y_flat_t).detach().cpu().numpy()
    RHS = C_star_flat + CFG.dt * S_np

    # 物理一致地施加浓度 Dirichlet 边界（比原始代码更严格）
    C_bc = exact_c_np(current_time, X, Y).reshape(-1)
    RHS[boundary_mask_flat] = C_bc[boundary_mask_flat]

    C_new_flat = spsolve(A_diff_sparse, RHS)
    C_prev_np = C_new_flat.reshape(N, N)

    # --- C. 闭环同步（将更新后的浓度场回归神经网络）---
    C_new_torch = torch.tensor(C_new_flat.reshape(-1, 1), dtype=torch.float32, device=device)
    loss_sync_value = None
    for _ in range(CFG.epochs_sync):
        optimizer_c.zero_grad()
        pred_sync = net_c(pts)
        loss_sync = torch.mean((pred_sync - C_new_torch) ** 2)
        loss_sync.backward()
        optimizer_c.step()
        loss_sync_value = loss_sync.item()

    # 进度条信息
    if step == 1 or step % max(1, num_steps // 50) == 0 or step == num_steps:
        c_exact_now = exact_c_np(current_time, X, Y)
        c_rel_err_now = np.linalg.norm(C_prev_np - c_exact_now) / np.linalg.norm(c_exact_now)
        main_bar.set_postfix(
            t=f"{current_time:.3f}",
            adv=f"{loss_adv_value:.2e}",
            sync=f"{loss_sync_value:.2e}",
            cL2=f"{c_rel_err_now:.2e}",
        )

    # 周期可视化
    if step % CFG.vis_every == 0 or step == num_steps:
        save_snapshot(step, current_time, p_grid, u_grid, v_grid, C_prev_np, CFG.output_dir)


# ============================================================
# 10. 最终误差统计
# ============================================================
print("\n[Stage 5] Final error report...")
P_exact_np = exact_p_np(X, Y)
C_exact_np = exact_c_np(CFG.T_end, X, Y)

pressure_rel_l2 = np.linalg.norm(p_grid - P_exact_np) / np.linalg.norm(P_exact_np)
velocity_rel_l2 = np.sqrt(
    np.linalg.norm(u_grid - u_exact_grid) ** 2 + np.linalg.norm(v_grid - v_exact_grid) ** 2
) / np.sqrt(np.linalg.norm(u_exact_grid) ** 2 + np.linalg.norm(v_exact_grid) ** 2)
concentration_rel_l2 = np.linalg.norm(C_prev_np - C_exact_np) / np.linalg.norm(C_exact_np)

print("=" * 70)
print(f"Final relative L2 error of pressure      p : {pressure_rel_l2:.6e}")
print(f"Final relative L2 error of velocity   (u,v): {velocity_rel_l2:.6e}")
print(f"Final relative L2 error of concentration c : {concentration_rel_l2:.6e}")
print("=" * 70)
print("Snapshots saved to:")
print(os.path.abspath(CFG.output_dir))

# 最终汇总图
fig, axes = plt.subplots(1, 4, figsize=(22, 4.5))
im0 = axes[0].pcolormesh(X, Y, p_grid, shading='auto', cmap='coolwarm')
axes[0].set_title('VEM Pressure p_h')
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].pcolormesh(X, Y, speed_grid, shading='auto', cmap='viridis')
axes[1].set_title('Velocity magnitude |u_h|')
fig.colorbar(im1, ax=axes[1])

im2 = axes[2].pcolormesh(X, Y, C_prev_np, shading='auto', cmap='viridis')
axes[2].set_title(f'Predicted concentration c_h(T={CFG.T_end:.3f})')
fig.colorbar(im2, ax=axes[2])

im3 = axes[3].pcolormesh(X, Y, np.abs(C_prev_np - C_exact_np), shading='auto', cmap='magma')
axes[3].set_title('Absolute error of concentration')
fig.colorbar(im3, ax=axes[3])

for axx in axes:
    axx.set_xlabel('x')
    axx.set_ylabel('y')
plt.tight_layout()
final_png = os.path.join(CFG.output_dir, 'final_summary.png')
plt.savefig(final_png, dpi=180, bbox_inches='tight')
if CFG.make_interactive_plots:
    plt.show()
else:
    plt.close(fig)

print(f"Final summary figure: {os.path.abspath(final_png)}")
