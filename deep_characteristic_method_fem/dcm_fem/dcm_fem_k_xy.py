import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ==========================================
# 0. 全局参数与域设置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

L = 1.0  # 物理域 [0, 1] x [0, 1]
N = 64  # 网格分辨率 (N x N) - 适当调整以兼顾速度与精度
h = L / (N - 1)
dt = 0.005  # 时间步长
D = 0.01  # 扩散系数
T_end = 0.2  # 结束时间 (设定为0.2以防高斯核被吹出边界)
num_steps = int(T_end / dt)
nsl_epochs = 15000  # 每步 NSL 的训练代数
pinn_epochs = 50000

# 高斯初始条件参数
x0, y0 = 0.4, 0.4
sigma0 = 0.08

# 生成计算网格
x = torch.linspace(0, L, N)
y = torch.linspace(0, L, N)
X, Y = torch.meshgrid(x, y, indexing='ij')
pts = torch.stack([X.flatten(), Y.flatten()], dim=1).to(device)


# ==========================================
# 1. 制造解设置 (Darcy 方程)
# p = 0.1 * sin(pi*x) * cos(pi*y), K = 1 + x^2 + y^2
# ==========================================
def exact_p(x, y):
    return 0.1 * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)


def K_field(x, y):
    return 1.0 + x ** 2 + y ** 2


# 用于自动微分计算精确的源项 f = \nabla \cdot (-K \nabla p)
def compute_darcy_f_exact(x, y):
    x_g = x.clone().requires_grad_(True)
    y_g = y.clone().requires_grad_(True)
    p = exact_p(x_g, y_g)
    dpdx = torch.autograd.grad(p.sum(), x_g, create_graph=True)[0]
    dpdy = torch.autograd.grad(p.sum(), y_g, create_graph=True)[0]

    K = K_field(x_g, y_g)
    u = -K * dpdx
    v = -K * dpdy

    dudx = torch.autograd.grad(u.sum(), x_g)[0]
    dvdy = torch.autograd.grad(v.sum(), y_g)[0]
    f = dudx + dvdy
    return f.detach()


# ==========================================
# 2. PINN 求解 Darcy 速度场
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


print("开始训练 PINN 求解 Darcy 速度场...")
pinn = PINN().to(device)
optimizer_pinn = optim.Adam(pinn.parameters(), lr=5e-4)

# 采样训练点
N_f = 20000
x_f = torch.rand(N_f, 1, device=device)
y_f = torch.rand(N_f, 1, device=device)
f_exact = compute_darcy_f_exact(x_f, y_f)

# 边界点
x_bc = torch.cat([torch.rand(500, 1), torch.rand(500, 1), torch.zeros(500, 1), torch.ones(500, 1)], dim=0).to(device)
y_bc = torch.cat([torch.zeros(500, 1), torch.ones(500, 1), torch.rand(500, 1), torch.rand(500, 1)], dim=0).to(device)
p_bc_exact = exact_p(x_bc, y_bc)

# 训练 PINN
for epoch in range(pinn_epochs):
    optimizer_pinn.zero_grad()

    # PDE Loss
    x_f.requires_grad_(True)
    y_f.requires_grad_(True)
    p_pred = pinn(torch.cat([x_f, y_f], dim=1))

    dpdx = torch.autograd.grad(p_pred.sum(), x_f, create_graph=True)[0]
    dpdy = torch.autograd.grad(p_pred.sum(), y_f, create_graph=True)[0]
    K_val = K_field(x_f, y_f)
    u_pred = -K_val * dpdx
    v_pred = -K_val * dpdy

    dudx = torch.autograd.grad(u_pred.sum(), x_f, create_graph=True)[0]
    dvdy = torch.autograd.grad(v_pred.sum(), y_f, create_graph=True)[0]

    loss_pde = torch.mean((dudx + dvdy - f_exact) ** 2)

    # BC Loss
    p_bc_pred = pinn(torch.cat([x_bc, y_bc], dim=1))
    loss_bc = torch.mean((p_bc_pred - p_bc_exact) ** 2)

    loss = loss_pde + 10.0 * loss_bc
    loss.backward()
    optimizer_pinn.step()

    if epoch % 1000 == 0:
        print(f"PINN Epoch {epoch}, Loss: {loss.item():.4e}")

# 在网格上提取预测的非均匀速度场 u, v
pts_grad = pts.clone().requires_grad_(True)
p_mesh = pinn(pts_grad)
dp_mesh = torch.autograd.grad(p_mesh.sum(), pts_grad)[0]
K_mesh = K_field(pts_grad[:, 0:1], pts_grad[:, 1:2])
U_pred_flat = (-K_mesh * dp_mesh[:, 0:1]).detach()
V_pred_flat = (-K_mesh * dp_mesh[:, 1:2]).detach()

# 整理成 2D 网格状
U_grid = U_pred_flat.view(N, N)
V_grid = V_pred_flat.view(N, N)


# ==========================================
# 3. 初始条件 & 构建扩散矩阵
# ==========================================
def initial_condition(X_grid, Y_grid):
    return torch.exp(-((X_grid - x0) ** 2 + (Y_grid - y0) ** 2) / (sigma0 ** 2))


C0 = initial_condition(X, Y).to(device)


def build_diffusion_matrix(N, dt, D, h):
    size = N * N
    A = torch.eye(size, device=device)
    coef = dt * D / (h ** 2)
    for i in range(N):
        for j in range(N):
            row = i * N + j
            if 0 < i < N - 1 and 0 < j < N - 1:
                A[row, row] += 4 * coef
                A[row, row - 1] -= coef
                A[row, row + 1] -= coef
                A[row, row - N] -= coef
                A[row, row + N] -= coef
    return A


A_diff = build_diffusion_matrix(N, dt, D, h)

# ==========================================
# 4. 生成高分辨率纯有限差分参考解 (作为 Exact Solution)
# ==========================================
print("\n计算纯有限差分参考解...")

def solve_reference_fdm(N, dt, num_steps, C0, U, V, A, h):
    C = C0.clone()
    for step in range(num_steps):
        # 使用 Padding 处理边界
        C_pad = torch.nn.functional.pad(C.unsqueeze(0).unsqueeze(0), (1, 1, 1, 1), mode='replicate').squeeze()

        # 迎风格式求偏导数 (注意 meshgrid ij, dim 0 是 x, dim 1 是 y)
        dCdx_fwd = (C_pad[2:, 1:-1] - C) / h
        dCdx_bwd = (C - C_pad[:-2, 1:-1]) / h
        dCdy_fwd = (C_pad[1:-1, 2:] - C) / h
        dCdy_bwd = (C - C_pad[1:-1, :-2]) / h

        adv_x = torch.where(U > 0, U * dCdx_bwd, U * dCdx_fwd)
        adv_y = torch.where(V > 0, V * dCdy_bwd, V * dCdy_fwd)

        # 显式对流
        C_star = C - dt * (adv_x + adv_y)
        # 隐式扩散
        C = torch.linalg.solve(A, C_star.flatten()).view(N, N)
    return C

C_ref = solve_reference_fdm(N, dt, num_steps, C0, U_grid, V_grid, A_diff, h)

# ==========================================
# 5. NSL 神经网络定义与耦合求解
# ==========================================
class NSLNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Softplus(),
            nn.Linear(64, 1), nn.Softplus()  # 保证浓度非负
        )

    def forward(self, x):
        return self.net(x)


nsl_net = NSLNet().to(device)
optimizer_nsl = optim.Adam(nsl_net.parameters(), lr=2e-4)
C_prev = C0.clone()

print("\n开始 NSL-FEM 耦合求解对流-扩散...")
for step in range(1, num_steps + 1):
    current_time = step * dt

    # --- A. NSL 对流步骤 ---
    # 1. 沿变化的速度场反向追踪
    pts_dep = pts - torch.cat([U_pred_flat, V_pred_flat], dim=1) * dt

    # 2. 映射到 [-1, 1] 获取上一时刻的真实目标值
    x_norm = (pts_dep[:, 0] / L) * 2.0 - 1.0
    y_norm = (pts_dep[:, 1] / L) * 2.0 - 1.0
    # 注意 grid_sample 是 (x, y) 格式对应 (w, h)
    grid_coords = torch.stack((y_norm, x_norm), dim=-1).view(1, 1, N * N, 2)

    C_prev_tensor = C_prev.view(1, 1, N, N)
    C_target = torch.nn.functional.grid_sample(C_prev_tensor, grid_coords, align_corners=True, padding_mode='border')
    C_target = C_target.view(-1, 1).detach()

    # 3. 训练网络拟合对流操作
    for epoch in range(nsl_epochs):
        optimizer_nsl.zero_grad()
        pred = nsl_net(pts)
        loss = torch.nn.functional.mse_loss(pred, C_target)
        loss.backward()
        optimizer_nsl.step()

    C_star = nsl_net(pts).detach().squeeze()

    # --- B. FEM 扩散步骤 ---
    C_new = torch.linalg.solve(A_diff, C_star)
    C_prev = C_new.view(N, N)

    if step % 10 == 0 or step == num_steps:
        print(f"Step {step}/{num_steps} 完成, Time = {current_time:.3f}, NSL Loss = {loss.item():.6e}")

# ==========================================
# 6. 绘图与误差分析
# ==========================================
C_pred = C_prev
Error = torch.abs(C_ref - C_pred)

# 转换为 numpy 格式用于绘图
C_ref_np = C_ref.cpu().numpy()
C_pred_np = C_pred.cpu().numpy()
Error_np = Error.cpu().numpy()
X_np, Y_np = X.numpy(), Y.numpy()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. NSL-FEM 预测解
im0 = axes[0].pcolormesh(X_np, Y_np, C_pred_np, shading='auto', cmap='viridis')
axes[0].set_title(f'PINN+NSL-FEM Predicted (t={T_end})')
fig.colorbar(im0, ax=axes[0])

# 2. FDM 参考解
im1 = axes[1].pcolormesh(X_np, Y_np, C_ref_np, shading='auto', cmap='viridis')
axes[1].set_title(f'FDM Reference Solution (t={T_end})')
fig.colorbar(im1, ax=axes[1])

# 3. 绝对误差
im2 = axes[2].pcolormesh(X_np, Y_np, Error_np, shading='auto', cmap='magma')
axes[2].set_title(f'Absolute Error')
fig.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()