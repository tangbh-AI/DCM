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

L = 2.0  # 物理域 x
N = 400  # 网格分辨率 (N x N)
h = L / (N - 1)
dt = 0.002  # 时间步长
D = 0.01  # 扩散系数
T_end = 0.1  # 结束时间
num_steps = int(T_end / dt)

# 为了快速演示，调低了Epoch数。需要极高精度可适当调大
epochs_ncm = 15000
epochs_init = 60000
lr_ncm = 3e-4

# 渗透率张量主对角元素
kappa_x = 1.0
kappa_y = 10000.0
mu = 1.0

# 生成计算网格 ('ij' indexing 使得 X[i,j] 对应 x[i] 和 y[j])
x = np.linspace(0, L, N)
y = np.linspace(0, L, N)
X, Y = np.meshgrid(x, y, indexing='ij')

X_t = torch.tensor(X, dtype=torch.float32)
Y_t = torch.tensor(Y, dtype=torch.float32)
pts = torch.stack([X_t.flatten(), Y_t.flatten()], dim=1).to(device)


# ==========================================
# 2. 精确解与源项定义 (Method of Manufactured Solutions)
# ==========================================
def exact_p(X, Y):
    return np.sin(np.pi * X) * np.sin(np.pi * Y)


def exact_c(t, X, Y):
    return np.exp(-t) * np.cos(np.pi * X) * np.cos(np.pi * Y) + 2.0


def get_source_S(t, X, Y, D):
    # S = dc/dt + u*grad(c) - D*laplace(c)
    # 预先求得的解析偏导
    dc_dt = -np.exp(-t) * np.cos(np.pi * X) * np.cos(np.pi * Y)
    dc_dx = -np.pi * np.exp(-t) * np.sin(np.pi * X) * np.cos(np.pi * Y)
    dc_dy = -np.pi * np.exp(-t) * np.cos(np.pi * X) * np.sin(np.pi * Y)
    u_x = np.sin(np.pi * X) * np.cos(np.pi * Y)
    u_y = -np.cos(np.pi * X) * np.sin(np.pi * Y)
    laplace_c = -2 * (np.pi ** 2) * np.exp(-t) * np.cos(np.pi * X) * np.cos(np.pi * Y)

    return dc_dt + u_x * dc_dx + u_y * dc_dy - D * laplace_c


# ==========================================
# 3. 阶段 1: 使用有限差分法(FDM)求解Darcy压力场和速度场
# ==========================================
print("阶段 1: 使用有限差分法(FDM)求解高度各向异性的 Darcy 问题...")


def solve_darcy_fdm(N, h, kappa_x, kappa_y, X, Y):
    size = N * N
    A_p = lil_matrix((size, size))
    b_p = np.zeros(size)

    # -div(kappa/mu grad p) = -div(f) + g
    # 经过解析推导，我们的算例中 FDM 的右端项刚好为:
    rhs_analytic = -10001 * (np.pi ** 2) * np.sin(np.pi * X) * np.sin(np.pi * Y)

    for i in range(N):
        for j in range(N):
            row = i * N + j
            if i == 0 or i == N - 1 or j == 0 or j == N - 1:
                A_p[row, row] = 1.0
                b_p[row] = exact_p(x[i], y[j])  # Dirichlet 边界
            else:
                A_p[row, row] = -2 * kappa_x / h ** 2 - 2 * kappa_y / h ** 2
                A_p[row, row - N] = kappa_x / h ** 2
                A_p[row, row + N] = kappa_x / h ** 2
                A_p[row, row - 1] = kappa_y / h ** 2
                A_p[row, row + 1] = kappa_y / h ** 2
                b_p[row] = rhs_analytic[i, j]

    A_p = A_p.tocsr()
    p_flat = spsolve(A_p, b_p)
    return p_flat.reshape((N, N))


p_fdm = solve_darcy_fdm(N, h, kappa_x, kappa_y, X, Y)

# 计算压力梯度
dp_dx = np.zeros((N, N))
dp_dy = np.zeros((N, N))
dp_dx[1:-1, :] = (p_fdm[2:, :] - p_fdm[:-2, :]) / (2 * h)
dp_dx[0, :] = (p_fdm[1, :] - p_fdm[0, :]) / h
dp_dx[-1, :] = (p_fdm[-1, :] - p_fdm[-2, :]) / h
dp_dy[:, 1:-1] = (p_fdm[:, 2:] - p_fdm[:, :-2]) / (2 * h)
dp_dy[:, 0] = (p_fdm[:, 1] - p_fdm[:, 0]) / h
dp_dy[:, -1] = (p_fdm[:, -1] - p_fdm[:, -2]) / h

# 结合源项 f 计算速度场 u
f_x = np.sin(np.pi * X) * np.cos(np.pi * Y) + kappa_x * np.pi * np.cos(np.pi * X) * np.sin(np.pi * Y)
f_y = -np.cos(np.pi * X) * np.sin(np.pi * Y) + kappa_y * np.pi * np.sin(np.pi * X) * np.cos(np.pi * Y)

u_x = -kappa_x * dp_dx + f_x
u_y = -kappa_y * dp_dy + f_y

# 绘制 P 的参考解、预测解与误差
p_exact = exact_p(X, Y)
p_error = np.abs(p_exact - p_fdm)

fig_p, axes_p = plt.subplots(1, 3, figsize=(18, 5))
im0 = axes_p[0].pcolormesh(X, Y, p_exact, shading='auto', cmap='viridis')
axes_p[0].set_title('Exact Pressure p(x,y)')
fig_p.colorbar(im0, ax=axes_p[0])

im1 = axes_p[1].pcolormesh(X, Y, p_fdm, shading='auto', cmap='viridis')
axes_p[1].set_title('FDM Predicted p(x,y)')
fig_p.colorbar(im1, ax=axes_p[1])

im2 = axes_p[2].pcolormesh(X, Y, p_error, shading='auto', cmap='magma')
axes_p[2].set_title('Absolute Error of p')
fig_p.colorbar(im2, ax=axes_p[2])
plt.suptitle('Darcy Problem: FDM Pressure Solution BEFORE NCM Training')
plt.tight_layout()
plt.show()

# 转换速度场为 tensor
vel_field = torch.cat([
    torch.tensor(u_x.flatten()).unsqueeze(1).float(),
    torch.tensor(u_y.flatten()).unsqueeze(1).float()
], dim=1).to(device)


# ==========================================
# 4. 阶段 2: 初始化对流扩散问题的 NCM 与 FDM矩阵
# ==========================================
def build_diffusion_matrix_sparse(N, dt, D, h):
    size = N * N
    A = lil_matrix((size, size))
    coef = dt * D / (h ** 2)
    for i in range(N):
        for j in range(N):
            row = i * N + j
            if i == 0 or i == N - 1 or j == 0 or j == N - 1:
                A[row, row] = 1.0  # Dirichlet 边界
            else:
                A[row, row] = 1.0 + 4 * coef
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
            nn.Linear(2, 100), nn.Tanh(),
            nn.Linear(100, 100), nn.Tanh(),
            nn.Linear(100, 100), nn.Tanh(),
            nn.Linear(100, 1), nn.Softplus()  # 保证浓度预测 > 0
        )

    def forward(self, x):
        return self.net(x)


net_c = NCMNet().to(device)
optimizer_c = optim.Adam(net_c.parameters(), lr=lr_ncm)

# ==========================================
# 5. 阶段 3: 预训练初始时刻(t=0)
# ==========================================
print("\n阶段 3: 预训练初始浓度场(t=0)...")
C_prev_exact = exact_c(0.0, X, Y)
C_prev_flat = torch.tensor(C_prev_exact.flatten(), dtype=torch.float32).view(-1, 1).to(device)

for epoch in range(epochs_init):
    optimizer_c.zero_grad()
    pred_c = net_c(pts)
    loss = torch.nn.functional.mse_loss(pred_c, C_prev_flat)
    loss.backward()
    optimizer_c.step()
    if (epoch + 1) % 1000 == 0:
        print(f"Init Epoch {epoch + 1}/{epochs_init}, Loss: {loss.item():.2e}")

# ==========================================
# 6. 阶段 4: NCM-FEM 耦合时间推进
# ==========================================
print("\n阶段 4: 开始 NCM 时间推进...")
for step in range(1, num_steps + 1):
    current_time = step * dt
    net_c_prev = copy.deepcopy(net_c)
    for param in net_c_prev.parameters():
        param.requires_grad = False

    # A. 带有源项 S 的对流步骤 (Characteristics tracking + Source Term integration)
    pts_dep = pts - vel_field * dt
    S_np = get_source_S(current_time, X, Y, D)
    S_tensor = torch.tensor(S_np.flatten()).unsqueeze(1).float().to(device)

    C_target = net_c_prev(pts_dep).detach() + dt * S_tensor

    for epoch in range(epochs_ncm):
        optimizer_c.zero_grad()
        pred_c = net_c(pts)
        loss_adv = torch.nn.functional.mse_loss(pred_c, C_target)
        loss_adv.backward()
        optimizer_c.step()

    C_star_flat = net_c(pts).detach().cpu().numpy().flatten()

    # 强制加上严格的 Dirichlet 边界 (因为算子分裂后边界可能略偏)
    exact_c_now = exact_c(current_time, X, Y)
    for i in range(N):
        for j in range(N):
            if i == 0 or i == N - 1 or j == 0 or j == N - 1:
                C_star_flat[i * N + j] = exact_c_now[i, j]

    # B. 扩散步骤 (Scipy 稀疏求解隐式欧拉)
    C_new_np = spsolve(A_diff_sparse, C_star_flat)
    C_new = torch.from_numpy(C_new_np).to(device, dtype=torch.float32)

    # C. 闭环同步网络
    C_new_flat = C_new.view(-1, 1).detach()
    for epoch in range(100):
        optimizer_c.zero_grad()
        pred_c = net_c(pts)
        loss_sync = torch.nn.functional.mse_loss(pred_c, C_new_flat)
        loss_sync.backward()
        optimizer_c.step()

    if step % 5 == 0 or step == num_steps:
        print(f"Step {step}/{num_steps}, Time = {current_time:.3f}, NCM Adv Loss = {loss_adv.item():.2e}")

# ==========================================
# 7. 绘图与误差分析
# ==========================================
print("\n阶段 5: 计算L2误差并绘图...")
C_exact_end = exact_c(T_end, X, Y)
C_pred_end = net_c(pts).detach().cpu().numpy().reshape(N, N)
Error_c = np.abs(C_exact_end - C_pred_end)

# 计算相对 L2 误差
l2_error = np.sqrt(np.mean(Error_c ** 2)) / np.sqrt(np.mean(C_exact_end ** 2))
print(f"*** 浓度 C 的相对 L2 误差: {l2_error:.4e} ***")

fig_c, axes_c = plt.subplots(1, 3, figsize=(18, 5))
im0 = axes_c[0].pcolormesh(X, Y, C_exact_end, shading='auto', cmap='viridis', vmin=1.0, vmax=3.0)
axes_c[0].set_title(f'Exact Concentration c(x,y) at t={T_end}')
fig_c.colorbar(im0, ax=axes_c[0])

im1 = axes_c[1].pcolormesh(X, Y, C_pred_end, shading='auto', cmap='viridis', vmin=1.0, vmax=3.0)
axes_c[1].set_title(f'NCM Predicted c(x,y) at t={T_end}')
fig_c.colorbar(im1, ax=axes_c[1])

im2 = axes_c[2].pcolormesh(X, Y, Error_c, shading='auto', cmap='magma')
axes_c[2].set_title(f'Absolute Error of c')
fig_c.colorbar(im2, ax=axes_c[2])

plt.suptitle(f'Advection-Diffusion-Reaction Problem (L2 Error: {l2_error:.2e})')
plt.tight_layout()
plt.show()