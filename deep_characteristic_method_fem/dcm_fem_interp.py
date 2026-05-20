import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import time

# ==========================================
# 0. 全局参数与域设置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

L = 1.0  # 物理域 [0, 1] x [0, 1]
N = 64  # 网格分辨率 (N x N)
h = L / (N - 1)
dt = 0.005  # 时间步长
D = 0.0005  # 扩散系数 (较小的扩散系数以突显对流与指进效应)
T_end = 0.1  # 结束时间
num_steps = int(T_end / dt)
phi = 1.0  # 孔隙率

# 网络训练参数
pinn_epochs_init = 3000  # 初始时间步PINN训练代数
pinn_epochs_step = 400  # 后续时间步PINN微调代数
ncm_epochs = 500  # NCM 训练代数

# 源项与流体参数
Q_rate = 5.0  # 注采速率
sigma_q = 0.08  # 源项高斯核宽度
mu0, mu1 = 0.9, 1.3
alpha = (mu0 / mu1) ** 0.25

# 生成计算网格 (ij indexing: X对应dim 0, Y对应dim 1)
x = torch.linspace(0, L, N, device=device)
y = torch.linspace(0, L, N, device=device)
X, Y = torch.meshgrid(x, y, indexing='ij')
pts = torch.stack([X.flatten(), Y.flatten()], dim=1)


# ==========================================
# 1. 复杂场初始化 (渗透率 K, 粘度 mu, 源项 q)
# ==========================================
def generate_K_grid(N):
    """尝试使用 Perlin 噪声生成随机渗透率场，若无库则使用伪随机"""
    try:
        from perlin_noise import PerlinNoise
        noise = PerlinNoise(octaves=5, seed=2026)
        K_np = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                K_np[i, j] = noise([i / N, j / N])
        K_np = (K_np - K_np.min()) / (K_np.max() - K_np.min())
    except ImportError:
        print("未检测到 perlin_noise，使用三角函数合成随机渗透率场...")
        xx, yy = np.meshgrid(np.linspace(0, 1, N), np.linspace(0, 1, N), indexing='ij')
        K_np = np.sin(10 * xx) * np.cos(10 * yy) + np.sin(20 * xx ** 2 + 20 * yy ** 2)
        K_np = (K_np - K_np.min()) / (K_np.max() - K_np.min())

    # 将 K 映射到 [1.0, 10.0] 区间
    K_np = 1.0 + K_np * 9.0
    return torch.tensor(K_np, dtype=torch.float32, device=device)


K_grid = generate_K_grid(N)


def mu_viscosity(c):
    """浓度依赖的流体粘度"""
    c_clipped = torch.clamp(c, 0.0, 1.0)
    return mu0 * (alpha * c_clipped + (1.0 - c_clipped)) ** (-4)


def source_q(x, y):
    """计算总源项 q = q_I - q_P"""
    q_I = Q_rate * torch.exp(-((x - 0.0) ** 2 + (y - 0.0) ** 2) / (sigma_q ** 2))
    q_P = Q_rate * torch.exp(-((x - L) ** 2 + (y - L) ** 2) / (sigma_q ** 2))
    return q_I - q_P


def source_qI(x, y):
    """纯注入源项，用于特征线上的浓度增加"""
    return Q_rate * torch.exp(-((x - 0.0) ** 2 + (y - 0.0) ** 2) / (sigma_q ** 2))


def get_mesh_values(grid_data, x_coords, y_coords):
    """从网格数据中双线性插值获取任意坐标点的值"""
    x_norm = (x_coords / L) * 2.0 - 1.0
    y_norm = (y_coords / L) * 2.0 - 1.0
    # 注意 grid_sample 处理 ij 格式时，需要传入 (y_norm, x_norm)
    coords = torch.cat([y_norm, x_norm], dim=1).view(1, -1, 1, 2)
    val = torch.nn.functional.grid_sample(
        grid_data.view(1, 1, N, N), coords, align_corners=True, padding_mode='border'
    )
    return val.view(-1, 1)


# ==========================================
# 2. PINN 求解 Darcy 速度场 (含浓度耦合)
# ==========================================
class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x):
        return self.net(x)


pinn = PINN().to(device)
optimizer_pinn = optim.Adam(pinn.parameters(), lr=1e-3)


def train_pinn_step(epochs, C_prev_grid):
    """针对当前的粘度场训练 PINN 获取最新的速度场"""
    pinn.train()
    for epoch in range(epochs):
        optimizer_pinn.zero_grad()

        # 1. 域内 PDE Loss
        x_f = torch.rand(5000, 1, device=device, requires_grad=True) * L
        y_f = torch.rand(5000, 1, device=device, requires_grad=True) * L

        p_pred = pinn(torch.cat([x_f, y_f], dim=1))
        dpdx = torch.autograd.grad(p_pred.sum(), x_f, create_graph=True)[0]
        dpdy = torch.autograd.grad(p_pred.sum(), y_f, create_graph=True)[0]

        # 获取采样点处的 K 和 \mu
        with torch.no_grad():
            K_val = get_mesh_values(K_grid, x_f, y_f)
            C_val = get_mesh_values(C_prev_grid, x_f, y_f)
            mu_val = mu_viscosity(C_val)

        u_pred = - (K_val / mu_val) * dpdx
        v_pred = - (K_val / mu_val) * dpdy

        dudx = torch.autograd.grad(u_pred.sum(), x_f, create_graph=True)[0]
        dvdy = torch.autograd.grad(v_pred.sum(), y_f, create_graph=True)[0]

        q_val = source_q(x_f, y_f)
        loss_pde = torch.mean((dudx + dvdy - q_val) ** 2)

        # 2. Neumann 边界 Loss (封闭油藏四周流速为0 -> dp/dn = 0)
        x_bc = torch.cat([torch.rand(200, 1) * L, torch.rand(200, 1) * L, torch.zeros(200, 1), torch.ones(200, 1) * L],
                         dim=0).to(device)
        y_bc = torch.cat([torch.zeros(200, 1), torch.ones(200, 1) * L, torch.rand(200, 1) * L, torch.rand(200, 1) * L],
                         dim=0).to(device)
        x_bc.requires_grad_(True)
        y_bc.requires_grad_(True)

        p_bc = pinn(torch.cat([x_bc, y_bc], dim=1))
        dpdx_bc = torch.autograd.grad(p_bc.sum(), x_bc, create_graph=True)[0]
        dpdy_bc = torch.autograd.grad(p_bc.sum(), y_bc, create_graph=True)[0]

        # 法向导数简易组合 (四个边界)
        loss_bc = torch.mean(dpdy_bc[:200] ** 2) + torch.mean(dpdy_bc[200:400] ** 2) + \
                  torch.mean(dpdx_bc[400:600] ** 2) + torch.mean(dpdx_bc[600:] ** 2)

        # 防止压力整体漂移的正则项
        loss_anchor = torch.mean((pinn(torch.zeros(1, 2, device=device))) ** 2)

        loss = loss_pde + 10.0 * loss_bc + loss_anchor
        loss.backward()
        optimizer_pinn.step()


# ==========================================
# 3. 初始条件 & 构建扩散矩阵 (考虑 Neumann 边界)
# ==========================================
C_prev = torch.zeros((N, N), device=device)  # 初始纯溶剂(浓度0)


def build_diffusion_matrix_neumann(N, dt, D, h):
    """带有零诺依曼边界条件的隐式扩散矩阵"""
    size = N * N
    A = torch.zeros((size, size), device=device)
    coef = dt * D / (h ** 2)
    for i in range(N):
        for j in range(N):
            row = i * N + j
            # 处理边界：采用一阶偏导=0的诺依曼约束
            if i == 0:
                A[row, row] = 1.0
                A[row, row + N] = -1.0
            elif i == N - 1:
                A[row, row] = 1.0
                A[row, row - N] = -1.0
            elif j == 0:
                A[row, row] = 1.0
                A[row, row + 1] = -1.0
            elif j == N - 1:
                A[row, row] = 1.0
                A[row, row - 1] = -1.0
            else:
                A[row, row] = 1.0 + 4 * coef
                A[row, row - 1] = -coef
                A[row, row + 1] = -coef
                A[row, row - N] = -coef
                A[row, row + N] = -coef
    return A


A_diff = build_diffusion_matrix_neumann(N, dt, D, h)


# ==========================================
# 4. NCM 网络定义与耦合循环
# ==========================================
class NCMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1), nn.Sigmoid()  # Sigmoid 完美保证浓度在 [0,1]
        )

    def forward(self, x):
        return self.net(x)


ncm_net = NCMNet().to(device)
optimizer_ncm = optim.Adam(ncm_net.parameters(), lr=1e-3)

print("\n开始 PINN + NCM-FEM 耦合求解混溶驱替...")
start_time = time.time()

for step in range(1, num_steps + 1):
    current_time = step * dt

    # --- A. PINN 更新速度场 ---
    epochs = pinn_epochs_init if step == 1 else pinn_epochs_step
    train_pinn_step(epochs, C_prev)

    # 提取全网格速度场
    pts_grad = pts.clone().requires_grad_(True)
    p_mesh = pinn(pts_grad)
    dp_mesh = torch.autograd.grad(p_mesh.sum(), pts_grad)[0]

    with torch.no_grad():
        K_mesh = K_grid.flatten().unsqueeze(1)
        mu_mesh = mu_viscosity(C_prev).flatten().unsqueeze(1)
        U_pred_flat = - (K_mesh / mu_mesh) * dp_mesh[:, 0:1]
        V_pred_flat = - (K_mesh / mu_mesh) * dp_mesh[:, 1:2]

    # --- B. NCM 对流步骤 ---
    with torch.no_grad():
        # 1. 特征线回溯 (考虑孔隙率 phi)
        pts_dep = pts - torch.cat([U_pred_flat, V_pred_flat], dim=1) * (dt / phi)
        # 限制回溯点在物理域内
        pts_dep = torch.clamp(pts_dep, 0.0, L)

        # 2. 获取上一时刻的回溯点浓度
        C_dep = get_mesh_values(C_prev, pts_dep[:, 0:1], pts_dep[:, 1:2])

        # 3. 添加注入井源项带来的浓度增量: dC = dt * q_I * (C_inj - C) / phi, 这里设 C_inj=1.0
        qI_val = source_qI(pts_dep[:, 0:1], pts_dep[:, 1:2])
        C_target = C_dep + (dt / phi) * qI_val * (1.0 - C_dep)
        C_target = torch.clamp(C_target, 0.0, 1.0).detach()

    # 4. 训练 NCM 网络拟合
    ncm_net.train()
    for _ in range(ncm_epochs):
        optimizer_ncm.zero_grad()
        pred = ncm_net(pts)
        loss_ncm = torch.nn.functional.mse_loss(pred, C_target)
        loss_ncm.backward()
        optimizer_ncm.step()

    with torch.no_grad():
        C_star = ncm_net(pts).squeeze()

    # --- C. FEM 扩散步骤 ---
    # 解隐式矩阵方程 A * C_new = C_star
    C_new = torch.linalg.solve(A_diff, C_star)
    C_prev = C_new.view(N, N).clamp(0.0, 1.0)  # 物理量截断

    print(
        f"Step {step}/{num_steps} | Time: {current_time:.3f} | NCM Loss: {loss_ncm.item():.4e} | C_max: {C_prev.max().item():.3f}")

print(f"\n求解完成！总耗时: {time.time() - start_time:.2f} 秒")

# ==========================================
# 5. 结果绘图
# ==========================================
C_pred_np = C_prev.cpu().numpy()
K_np = K_grid.cpu().numpy()

# 整理速度场用于绘制流线
U_grid = U_pred_flat.view(N, N).cpu().numpy()
V_grid = V_pred_flat.view(N, N).cpu().numpy()
P_grid = p_mesh.view(N, N).detach().cpu().numpy()
X_np, Y_np = X.cpu().numpy(), Y.cpu().numpy()

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# 1. 渗透率场 K
im0 = axes[0].pcolormesh(X_np, Y_np, K_np, shading='auto', cmap='terrain')
axes[0].set_title('Permeability Field (K)')
axes[0].set_aspect('equal')
fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

# 2. 预测的压力场 P 与流线
im1 = axes[1].pcolormesh(X_np, Y_np, P_grid, shading='auto', cmap='coolwarm')
# 绘制流线，由于 ij indexing，需转置 (X, Y 坐标对应的 U, V)
axes[1].streamplot(X_np.T, Y_np.T, U_grid.T, V_grid.T, color='k', linewidth=0.8, density=1.2)
axes[1].set_title(f'Pressure & Streamlines (t={T_end})')
axes[1].set_aspect('equal')
fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

# 3. 预测的浓度场 C (展示指进效应)
im2 = axes[2].pcolormesh(X_np, Y_np, C_pred_np, shading='auto', cmap='viridis', vmin=0, vmax=1.0)
axes[2].set_title(f'PINN+NCM Predicted Concentration (t={T_end})')
axes[2].set_aspect('equal')
fig.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

plt.tight_layout()
plt.show()