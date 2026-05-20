import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import copy

# ==========================================
# 1. 物理参数与域设置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

L = 2.0  # 物理域 [0, 1] x [0, 1]
N = 64  # 网格分辨率 (N x N)
h = L / (N - 1)
dt = 0.002  # 时间步长
D = 0.005  # 扩散系数
T_end = 0.2  # 结束时间 (防波形移出边界)
num_steps = int(T_end / dt)
epochs = 50000  # 每个时间步拟合对流的 epoch 数量

# Darcy 各向异性速度场 \kappa = diag(1, 10^4) 导致的强对流
u0, v0 = 1.0, 5.0

# 高斯初始条件参数
x0, y0 = 0.2, 0.2
sigma0 = 0.08

# 生成计算网格
x = torch.linspace(0, L, N)
y = torch.linspace(0, L, N)
X, Y = torch.meshgrid(x, y, indexing='ij')
pts = torch.stack([X.flatten(), Y.flatten()], dim=1).to(device)


# ==========================================
# 2. 解析真解 (用于误差对比)
# ==========================================
def exact_solution(t, X_grid, Y_grid):
    sigma_t_sq = sigma0 ** 2 + 4 * D * t
    cx = x0 + u0 * t
    cy = y0 + v0 * t
    amp = (sigma0 ** 2) / sigma_t_sq
    return amp * torch.exp(-((X_grid - cx) ** 2 + (Y_grid - cy) ** 2) / sigma_t_sq)

C_prev = exact_solution(0.0, X, Y).to(device)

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
# 4. NSL 神经网络定义与初始时刻(t=0)训练
# ==========================================
class NSLNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Tanh(),
            nn.Linear(64, 64), nn.Softplus(),
            nn.Linear(64, 1), nn.Softplus()
        )

    def forward(self, x):
        return self.net(x)


net = NSLNet().to(device)
optimizer = optim.Adam(net.parameters(), lr=1e-3)

print("开始初始时刻 (t=0) 的神经网络预训练...")
C_prev_flat = C_prev.view(-1, 1).detach()
for epoch in range(50000):  # 初始循环训练初始时刻t=0的神经网络
    optimizer.zero_grad()
    pred = net(pts)
    loss = torch.nn.functional.mse_loss(pred, C_prev_flat)
    loss.backward()
    optimizer.step()
print(f"初始训练完成, Initial Loss = {loss.item():.6e}")

# ==========================================
# 5. 耦合时间迭代求解 (NSL + FEM)
# ==========================================
print(f"开始 NSL-FEM 耦合求解 (u={u0}, v={v0})...")
for step in range(1, num_steps + 1):
    current_time = step * dt

    # 复制保留上一时刻的神经网络 (对应于 c_0)，并冻结梯度
    net_prev = copy.deepcopy(net)
    for param in net_prev.parameters():
        param.requires_grad = False

    # --- A. NSL 对流步骤 ---
    # 1. 反向追踪特征线求出发点 X
    pts_dep = pts - torch.tensor([u0, v0], device=device) * dt

    # 2. 将出发点 X 代入到上一时刻的神经网络中，得到 c_0(X, t=0)
    C_target = net_prev(pts_dep).detach()

    # 3. 重新训练当前时刻网络，损失函数: || c_1(x, t=t1) - c_0(X, t=0) ||
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = net(pts)
        loss_adv = torch.nn.functional.mse_loss(pred, C_target)
        loss_adv.backward()
        optimizer.step()

    # 获取单纯经历对流后的浓度场 C_star
    C_star = net(pts).detach().squeeze()

    # --- B. FEM 扩散步骤 ---
    # 求解线性系统 A * C_new = C_star，计算纯空间域的扩散项
    C_new = torch.linalg.solve(A_diff, C_star)
    C_prev = C_new.view(N, N)

    # --- C. 闭环同步 (算子分裂法的关键) ---
    # 由于扩散是外部加入的，为保证下一时刻特征线追溯能获取到"含扩散"的完整前序状态
    # 用几步极快的回调训练让网络与 FEM 的结果重新对齐
    C_new_flat = C_new.view(-1, 1).detach()
    for epoch in range(50):
        optimizer.zero_grad()
        pred = net(pts)
        loss_sync = torch.nn.functional.mse_loss(pred, C_new_flat)
        loss_sync.backward()
        optimizer.step()

    if step % 10 == 0 or step == num_steps:
        print(
            f"Step {step}/{num_steps} 完成, Time = {current_time:.3f}, 对流Loss = {loss_adv.item():.6e}, 同步Loss = {loss_sync.item():.6e}")

# ==========================================
# 6. 绘图与误差分析
# ==========================================
C_exact = exact_solution(T_end, X.to(device), Y.to(device))
C_pred = C_prev
Error = torch.abs(C_exact - C_pred)

C_exact_np = C_exact.cpu().numpy()
C_pred_np = C_pred.cpu().numpy()
Error_np = Error.cpu().numpy()
X_np, Y_np = X.numpy(), Y.numpy()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

im0 = axes[0].pcolormesh(X_np, Y_np, C_pred_np, shading='auto', cmap='viridis')
axes[0].set_title(f'NSL-FEM Predicted (t={T_end})')
fig.colorbar(im0, ax=axes[0])

im1 = axes[1].pcolormesh(X_np, Y_np, C_exact_np, shading='auto', cmap='viridis')
axes[1].set_title(f'Exact Solution (t={T_end})')
fig.colorbar(im1, ax=axes[1])

im2 = axes[2].pcolormesh(X_np, Y_np, Error_np, shading='auto', cmap='magma')
axes[2].set_title(f'Absolute Error')
fig.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()