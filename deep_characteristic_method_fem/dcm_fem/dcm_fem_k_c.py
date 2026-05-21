import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import math

# ==========================================
# 1. 物理参数与域设置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

L = 1.0  # 物理域 [0, 1] x [0, 1]
N = 64  # 网格分辨率 (为加快演示调至 40, 可自行改回 100)
h = L / (N - 1)
dt = 0.002  # 时间步长
D = 0.01  # 扩散系数
T_end = 0.2  # 结束时间
num_steps = int(T_end / dt)

# 生成计算网格
x = torch.linspace(0, L, N, device=device)
y = torch.linspace(0, L, N, device=device)
X, Y = torch.meshgrid(x, y, indexing='ij')

X_flat = X.flatten().unsqueeze(1)
Y_flat = Y.flatten().unsqueeze(1)
pts = torch.cat([X_flat, Y_flat], dim=1)

# 边界掩码 (用于 PINN 边界条件和 FEM 边界处理)
bc_mask = (X_flat <= 1e-5) | (X_flat >= L - 1e-5) | (Y_flat <= 1e-5) | (Y_flat >= L - 1e-5)
bc_mask = bc_mask.squeeze()


# ==========================================
# 2. 制造解方法 (MMS) - 动态生成精确解和源项
# ==========================================
def get_mms_solutions(x_coords, y_coords, t, D_coeff):
    """通过自动求导生成满足方程的源项与精确解"""
    x_g = x_coords.clone().requires_grad_(True)
    y_g = y_coords.clone().requires_grad_(True)
    t_tensor = torch.tensor(-t, device=device)

    # 设定的精确浓度与精确压力
    c = torch.sin(math.pi * x_g) * torch.sin(math.pi * y_g) * torch.exp(t_tensor)
    p = torch.cos(math.pi * x_g) * torch.cos(math.pi * y_g) * torch.exp(t_tensor)

    # 渗透率 K 与浓度 c 耦合
    K = 1.0 + c ** 2

    # 求梯度的辅助函数
    def gradient(y_vals, x_vals):
        return torch.autograd.grad(y_vals, x_vals, grad_outputs=torch.ones_like(y_vals), create_graph=True)[0]

    p_x = gradient(p, x_g)
    p_y = gradient(p, y_g)

    # Darcy 速度
    u = -K * p_x
    v = -K * p_y

    u_x = gradient(u, x_g)
    v_y = gradient(v, y_g)

    # 压力方程源项
    f_p = u_x + v_y

    c_x = gradient(c, x_g)
    c_y = gradient(c, y_g)
    c_xx = gradient(c_x, x_g)
    c_yy = gradient(c_y, y_g)

    c_t = -c  # 对时间的偏导 (因为 e^{-t})

    # 对流扩散方程源项
    f_c = c_t + u * c_x + v * c_y - D_coeff * (c_xx + c_yy)

    return c.detach(), p.detach(), u.detach(), v.detach(), f_p.detach(), f_c.detach()


# 初始化 t=0 的浓度
C_prev, _, _, _, _, _ = get_mms_solutions(X_flat, Y_flat, 0.0, D)


# ==========================================
# 3. 扩散矩阵 (FEM/FDM 等效)
# ==========================================
def build_diffusion_matrix(N, dt, D, h):
    size = N * N
    A = torch.eye(size, device=device)
    coef = dt * D / (h ** 2)
    for i in range(N):
        for j in range(N):
            row = i * N + j
            if 0 < i < N - 1 and 0 < j < N - 1:  # 内部节点
                A[row, row] += 4 * coef
                A[row, row - 1] -= coef
                A[row, row + 1] -= coef
                A[row, row - N] -= coef
                A[row, row + N] -= coef
    return A


A_diff = build_diffusion_matrix(N, dt, D, h)


# ==========================================
# 4. 神经网络定义 (PINN & NSL)
# ==========================================
class BaseNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 1)
        )

    def forward(self, x, y=None):
        if y is not None:
            return self.net(torch.cat([x, y], dim=1))
        return self.net(x)


# 实例化并定义优化器
pinn = BaseNet().to(device)  # 求解压力场 p
nsl = BaseNet().to(device)  # 拟合对流操作
pinn_opt = optim.Adam(pinn.parameters(), lr=2e-4)
nsl_opt = optim.Adam(nsl.parameters(), lr=2e-4)

# ==========================================
# 5. 耦合时间迭代求解
# ==========================================
print("开始 PINN + NSL-FEM 耦合求解...")
for step in range(1, num_steps + 1):
    current_time = step * dt
    # 获取该时刻的真实解与源项
    c_ex, p_ex, u_ex, v_ex, f_p, f_c = get_mms_solutions(X_flat, Y_flat, current_time, D)

    # --- A. PINN 求解 Darcy 问题 (根据浓度求速度) ---
    epochs_pinn = 60000 if step == 1 else 20000  # 第一步需要多训一会建立基础，后续可微调
    for epoch in range(epochs_pinn):
        pinn_opt.zero_grad()
        x_g = X_flat.clone().requires_grad_(True)
        y_g = Y_flat.clone().requires_grad_(True)

        p_pred = pinn(x_g, y_g)
        p_x = torch.autograd.grad(p_pred, x_g, torch.ones_like(p_pred), create_graph=True)[0]
        p_y = torch.autograd.grad(p_pred, y_g, torch.ones_like(p_pred), create_graph=True)[0]

        # 核心耦合：K(C_prev)
        K_val = 1.0 + C_prev ** 2
        u_pred = -K_val * p_x
        v_pred = -K_val * p_y

        u_x = torch.autograd.grad(u_pred, x_g, torch.ones_like(u_pred), create_graph=True)[0]
        v_y = torch.autograd.grad(v_pred, y_g, torch.ones_like(v_pred), create_graph=True)[0]

        loss_pde = torch.nn.functional.mse_loss(u_x + v_y, f_p)
        # 使用精确解施加边界条件
        loss_bc = torch.nn.functional.mse_loss(p_pred[bc_mask], p_ex[bc_mask])

        loss_pinn = loss_pde + 100 * loss_bc
        loss_pinn.backward()
        pinn_opt.step()

    # 提取 PINN 预测的速度场
    u_val, v_val = u_pred.detach(), v_pred.detach()
    p_final_pred = p_pred.detach()

    # --- B. NSL 对流步骤 ---
    uv = torch.cat([u_val, v_val], dim=1)
    pts_dep = pts - uv * dt  # 动态速度场反向追踪

    x_norm = (pts_dep[:, 0] / L) * 2.0 - 1.0
    y_norm = (pts_dep[:, 1] / L) * 2.0 - 1.0
    grid_coords = torch.stack((y_norm, x_norm), dim=-1).view(1, 1, N * N, 2)

    C_prev_tensor = C_prev.view(1, 1, N, N)
    C_target = torch.nn.functional.grid_sample(C_prev_tensor, grid_coords, align_corners=True, padding_mode='border')
    C_target = C_target.view(-1, 1).detach()

    epochs_nsl = 50000 if step == 1 else 20000
    for epoch in range(epochs_nsl):
        nsl_opt.zero_grad()
        c_star_pred = nsl(pts)
        loss_nsl = torch.nn.functional.mse_loss(c_star_pred, C_target)
        loss_nsl.backward()
        nsl_opt.step()

    C_star = nsl(pts).detach()

    # --- C. FEM 扩散步骤 ---
    # 添加源项 f_c (MMS 带来的外部项)
    RHS = C_star + dt * f_c
    RHS[bc_mask] = 0.0  # Dirichlet 边界条件 (精确解在此处 C = 0)
    C_new = torch.linalg.solve(A_diff, RHS)

    C_prev = C_new

    print(f"Step {step}/{num_steps} 完成 | Time: {current_time:.2f} | "
          f"PINN Loss: {loss_pinn.item():.2e} | NSL Loss: {loss_nsl.item():.2e}")

# ==========================================
# 6. 绘图与误差分析 (浓度 & 压力)
# ==========================================
# 计算最终误差
Err_C = torch.abs(c_ex - C_prev).cpu().numpy().reshape(N, N)
Err_P = torch.abs(p_ex - p_final_pred).cpu().numpy().reshape(N, N)

C_ex_np = c_ex.cpu().numpy().reshape(N, N)
C_pr_np = C_prev.cpu().numpy().reshape(N, N)
P_ex_np = p_ex.cpu().numpy().reshape(N, N)
P_pr_np = p_final_pred.cpu().numpy().reshape(N, N)
X_np, Y_np = X.cpu().numpy(), Y.cpu().numpy()

fig, axes = plt.subplots(2, 3, figsize=(16, 9))

# 画浓度 C (Coupled NSL-FEM)
axes[0, 0].pcolormesh(X_np, Y_np, C_pr_np, shading='auto', cmap='viridis')
axes[0, 0].set_title(f'Predicted Concentration (t={T_end})')
axes[0, 1].pcolormesh(X_np, Y_np, C_ex_np, shading='auto', cmap='viridis')
axes[0, 1].set_title(f'Exact Concentration (t={T_end})')
im_ec = axes[0, 2].pcolormesh(X_np, Y_np, Err_C, shading='auto', cmap='magma')
axes[0, 2].set_title('Concentration Abs Error')
fig.colorbar(im_ec, ax=axes[0, 2])

# 画压力 P (PINN)
axes[1, 0].pcolormesh(X_np, Y_np, P_pr_np, shading='auto', cmap='coolwarm')
axes[1, 0].set_title(f'PINN Predicted Pressure (t={T_end})')
axes[1, 1].pcolormesh(X_np, Y_np, P_ex_np, shading='auto', cmap='coolwarm')
axes[1, 1].set_title(f'Exact Pressure (t={T_end})')
im_ep = axes[1, 2].pcolormesh(X_np, Y_np, Err_P, shading='auto', cmap='magma')
axes[1, 2].set_title('Pressure Abs Error')
fig.colorbar(im_ep, ax=axes[1, 2])

plt.tight_layout()
plt.show()