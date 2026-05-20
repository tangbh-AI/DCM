import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import copy
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import numpy as np

# ==========================================
# 1. 物理参数与域设置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

L = 2.0
N = 128
h = L / (N - 1)
dt = 0.001
D = 0.005
T_end = 0.2
num_steps = int(T_end / dt)

# 适度的 Epochs 保证运行效率和精度
epochs_pinn = 30000
epochs_init = 50000
epochs_ncm = 20000  # 对流拟合，若想加速可降至 100-200

lr_p = 2e-4
lr_ncm = 2e-4

# 极度各向异性的渗透率
kappa_x = 1.0
kappa_y = 10000.0
mu = 1.0

# 生成计算网格
x = torch.linspace(0, L, N)
y = torch.linspace(0, L, N)
X, Y = torch.meshgrid(x, y, indexing='ij')
pts = torch.stack([X.flatten(), Y.flatten()], dim=1).to(device)

# ==========================================
# 2. 构造无量纲化的解析解与源项
# ==========================================
# 为了解决梯度爆炸，我们让神经网络学习缩放后的压力 Q(x,y)
def exact_Q(x, y):
    return torch.sin(np.pi * x) * torch.sin(np.pi * y)

# 真实的物理压力
def exact_pressure(x, y):
    return exact_Q(x, y) / kappa_y

def exact_u(x, y): return torch.sin(np.pi * x)

def exact_v(x, y): return torch.sin(np.pi * y)

# 根据 u = -(kx/mu)*p_x + fx 推导 (注意代入 p = Q/kappa_y)
def f_x(x, y):
    return torch.sin(np.pi * x) + (kappa_x / (mu * kappa_y)) * np.pi * torch.cos(np.pi * x) * torch.sin(np.pi * y)

# 根据 v = -(ky/mu)*p_y + fy 推导
def f_y(x, y):
    return torch.sin(np.pi * y) + (1.0 / mu) * np.pi * torch.sin(np.pi * x) * torch.cos(np.pi * y)

def exact_concentration(x, y, t):
    return torch.exp(torch.tensor(-t)) * torch.sin(np.pi * x) * torch.sin(np.pi * y)

def source_term_S(x, y, t, D):
    c_val = exact_concentration(x, y, t)
    term = -1.0 + np.pi * (torch.cos(np.pi * x) + torch.cos(np.pi * y)) + 2 * D * (np.pi ** 2)
    return c_val * term

# ==========================================
# 3. PINN 求解 Darcy 压力场 (通过学习 Q)
# ==========================================
print("阶段 1: 使用 PINN 求解 Darcy 压力场 (残差归一化消除梯度爆炸)...")

class PressurePINN(nn.Module):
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

Q_net = PressurePINN().to(device)
optimizer_p = optim.Adam(Q_net.parameters(), lr=lr_p)

# 边界条件点
num_bc = 5000
bc_x = torch.cat([torch.rand(num_bc) * L, torch.rand(num_bc) * L, torch.zeros(num_bc), torch.ones(num_bc) * L]).to(
    device)
bc_y = torch.cat([torch.zeros(num_bc), torch.ones(num_bc) * L, torch.rand(num_bc) * L, torch.rand(num_bc) * L]).to(
    device)
bc_pts = torch.stack([bc_x, bc_y], dim=1)
# 注意：目标值直接使用归一化的 Q
bc_target = exact_Q(bc_x, bc_y).view(-1, 1)

num_f = 20000
f_pts = (torch.rand(num_f, 2) * L).to(device)

for epoch in range(epochs_pinn):
    optimizer_p.zero_grad()

    Q_bc_pred = Q_net(bc_pts)
    loss_bc = torch.nn.functional.mse_loss(Q_bc_pred, bc_target)

    f_pts.requires_grad = True
    Q_f_pred = Q_net(f_pts)
    dQ_dxy = torch.autograd.grad(Q_f_pred, f_pts, grad_outputs=torch.ones_like(Q_f_pred), create_graph=True)[0]
    dQ_dx, dQ_dy = dQ_dxy[:, 0:1], dQ_dxy[:, 1:2]

    dQ_dx_dxy = torch.autograd.grad(dQ_dx, f_pts, grad_outputs=torch.ones_like(dQ_dx), create_graph=True)[0]
    d2Q_dx2 = dQ_dx_dxy[:, 0:1]
    dQ_dy_dxy = torch.autograd.grad(dQ_dy, f_pts, grad_outputs=torch.ones_like(dQ_dy), create_graph=True)[0]
    d2Q_dy2 = dQ_dy_dxy[:, 1:2]

    # 【核心修复】：缩放后的 PDE，完全排除了 10000 这个常数造成的梯度爆炸
    pde_lhs = (kappa_x / (mu * kappa_y)) * d2Q_dx2 + (1.0 / mu) * d2Q_dy2
    pde_rhs = -(np.pi ** 2) * (kappa_x / (mu * kappa_y) + 1.0 / mu) * torch.sin(np.pi * f_pts[:, 0:1]) * torch.sin(
        np.pi * f_pts[:, 1:2])

    loss_pde = torch.mean((pde_lhs - pde_rhs) ** 2)
    loss_p = 10 * loss_bc + loss_pde  # BC 和 PDE 的 Loss 如今处在同一个健康的量级

    loss_p.backward()
    optimizer_p.step()

    if (epoch + 1) % 500 == 0:
        print(f"PINN Epoch {epoch + 1}/{epochs_pinn}, Loss BC: {loss_bc.item():.2e}, Loss PDE: {loss_pde.item():.2e}")

# ======= 提前绘制压力场结果 =======
print("\n绘制压力场 p 预测与对比图...")
with torch.no_grad():
    # 将网络输出的 Q 除以 kappa_y 恢复为物理压力 p
    p_pred_grid = (Q_net(pts) / kappa_y).cpu().numpy().reshape(N, N)
    p_exact_grid = exact_pressure(X, Y).numpy()
    p_err_grid = np.abs(p_pred_grid - p_exact_grid)

X_np, Y_np = X.numpy(), Y.numpy()
fig_p, axes_p = plt.subplots(1, 3, figsize=(16, 4))
im0 = axes_p[0].pcolormesh(X_np, Y_np, p_pred_grid, shading='auto', cmap='jet')
axes_p[0].set_title('PINN Predicted Pressure p')
fig_p.colorbar(im0, ax=axes_p[0])

im1 = axes_p[1].pcolormesh(X_np, Y_np, p_exact_grid, shading='auto', cmap='jet')
axes_p[1].set_title('Exact Pressure p')
fig_p.colorbar(im1, ax=axes_p[1])

im2 = axes_p[2].pcolormesh(X_np, Y_np, p_err_grid, shading='auto', cmap='magma')
axes_p[2].set_title('Absolute Error in p')
fig_p.colorbar(im2, ax=axes_p[2])
plt.tight_layout()
plt.show()

# ==========================================
# 4. 计算稳定的速度场
# ==========================================
print("\n阶段 2: 根据物理公式计算速度场 u, v...")
pts.requires_grad = True
Q_grid_pred = Q_net(pts)
dQ_dpts = torch.autograd.grad(Q_grid_pred, pts, grad_outputs=torch.ones_like(Q_grid_pred), create_graph=False)[0]

fx_val = f_x(pts[:, 0:1], pts[:, 1:2])
fy_val = f_y(pts[:, 0:1], pts[:, 1:2])

# 使用缩放后的导数求解速度，由于避开了乘 10000，速度场极其平滑稳定
u_pred = (- (kappa_x / (mu * kappa_y)) * dQ_dpts[:, 0:1] + fx_val).detach()
v_pred = (- (1.0 / mu) * dQ_dpts[:, 1:2] + fy_val).detach()
velocity_field = torch.cat([u_pred, v_pred], dim=1)
pts.requires_grad = False

# ==========================================
# 5. 准备浓度解析解与稀疏扩散矩阵
# ==========================================
C_prev = exact_concentration(X, Y, 0.0).to(device)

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

class NCMNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Softplus(),
            nn.Linear(64, 1)
        )

    def forward(self, x): return self.net(x)


net_c = NCMNet().to(device)
optimizer_c = optim.Adam(net_c.parameters(), lr=lr_ncm)

print("\n阶段 3: 预训练浓度初始时刻 (t=0)...")
C_prev_flat = C_prev.view(-1, 1).detach()
for epoch in range(epochs_init):
    optimizer_c.zero_grad()
    pred_c = net_c(pts)
    loss = torch.nn.functional.mse_loss(pred_c, C_prev_flat)
    loss.backward()
    optimizer_c.step()

# ==========================================
# 6. NCM-FEM 耦合求解
# ==========================================
print("\n阶段 4: 开始 NCM-FEM 耦合时间推进...")
for step in range(1, num_steps + 1):
    current_time = step * dt
    net_c_prev = copy.deepcopy(net_c)
    for param in net_c_prev.parameters():
        param.requires_grad = False

    # A. 对流步骤 (NCM)
    pts_dep = pts - velocity_field * dt
    S_val = source_term_S(pts[:, 0:1], pts[:, 1:2], current_time, D)
    C_target = net_c_prev(pts_dep).detach() + dt * S_val

    for epoch in range(epochs_ncm):
        optimizer_c.zero_grad()
        pred_c = net_c(pts)
        loss_adv = torch.nn.functional.mse_loss(pred_c, C_target)
        loss_adv.backward()
        optimizer_c.step()

    C_star_flat = net_c(pts).detach().cpu().numpy().flatten()

    # B. 扩散步骤 (FEM)
    C_new_np = spsolve(A_diff_sparse, C_star_flat)
    C_new = torch.from_numpy(C_new_np).to(device, dtype=torch.float32)

    # C. 闭环同步
    C_new_flat = C_new.view(-1, 1).detach()
    for epoch in range(100):
        optimizer_c.zero_grad()
        pred_c = net_c(pts)
        loss_sync = torch.nn.functional.mse_loss(pred_c, C_new_flat)
        loss_sync.backward()
        optimizer_c.step()

    if step % 10 == 0 or step == num_steps:
        print(f"Step {step}/{num_steps}, Time = {current_time:.3f}, NCM Loss = {loss_adv.item():.2e}")

# ==========================================
# 7. 浓度场绘图与分析
# ==========================================
print("\n绘制浓度场 C 结果...")
C_exact = exact_concentration(X, Y, T_end).to(device)
C_pred = C_new.view(N, N)
Error_c = torch.abs(C_exact - C_pred)

C_exact_np = C_exact.cpu().numpy()
C_pred_np = C_pred.cpu().numpy()
Error_c_np = Error_c.cpu().numpy()

fig_c, axes_c = plt.subplots(1, 3, figsize=(16, 4))
im1 = axes_c[0].pcolormesh(X_np, Y_np, C_pred_np, shading='auto', cmap='viridis')
axes_c[0].set_title(f'NCM-FEM Predicted C (t={T_end})')
fig_c.colorbar(im1, ax=axes_c[0])

im2 = axes_c[1].pcolormesh(X_np, Y_np, C_exact_np, shading='auto', cmap='viridis')
axes_c[1].set_title(f'Exact Solution C (t={T_end})')
fig_c.colorbar(im2, ax=axes_c[1])

im3 = axes_c[2].pcolormesh(X_np, Y_np, Error_c_np, shading='auto', cmap='magma')
axes_c[2].set_title(f'Absolute Error in C')
fig_c.colorbar(im3, ax=axes_c[2])

plt.tight_layout()
plt.show()