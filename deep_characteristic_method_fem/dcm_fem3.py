import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

# ==========================================
# 1. 物理参数与域设置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

L = 1.0  # 物理域 [0, 1] x [0, 1]
N = 100  # 网格分辨率 (N x N)
h = L / (N - 1)
dt = 0.005  # 时间步长
D = 0.01  # 扩散系数
T_end = 0.5  # 结束时间
num_steps = int(T_end / dt)
epochs = 30000

# Darcy 速度场 (假设由 Darcy 定律解析求出)
u0, v0 = 1.0, 1.0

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
    # 保持质量守恒的高斯衰减
    amp = (sigma0 ** 2) / sigma_t_sq
    return amp * torch.exp(-((X_grid - cx) ** 2 + (Y_grid - cy) ** 2) / sigma_t_sq)

C_prev = exact_solution(0.0, X, Y).to(device)

# ==========================================
# 3. 扩散矩阵 (FEM/FDM 等效)
# 对应隐式欧拉 (I - dt * D * Laplacian) c_new = c_star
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
# 4. NSL 神经网络定义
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

# ==========================================
# 5. 耦合时间迭代求解
# ==========================================
print("开始 NSL-FEM 耦合求解...")
for step in range(1, num_steps + 1):
    current_time = step * dt

    # --- A. NSL 对流步骤 ---
    # 1. 反向追踪特征线求出发点
    pts_dep = pts - torch.tensor([u0, v0], device=device) * dt

    # 2. 映射到 [-1, 1] 供 grid_sample 插值获取上一时刻的真实目标值
    x_norm = (pts_dep[:, 0] / L) * 2.0 - 1.0
    y_norm = (pts_dep[:, 1] / L) * 2.0 - 1.0
    grid_coords = torch.stack((y_norm, x_norm), dim=-1).view(1, 1, N * N, 2)

    C_prev_tensor = C_prev.view(1, 1, N, N)
    C_target = torch.nn.functional.grid_sample(C_prev_tensor, grid_coords, align_corners=True, padding_mode='border')
    C_target = C_target.view(-1, 1).detach()

    # 3. 训练网络拟合对流操作 (150 个 epochs，参考论文设定)
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = net(pts)
        loss = torch.nn.functional.mse_loss(pred, C_target)
        loss.backward()
        optimizer.step()

    # 对流后的浓度场
    C_star = net(pts).detach().squeeze()

    # --- B. FEM 扩散步骤 ---
    # 求解线性系统 A * C_new = C_star
    C_new = torch.linalg.solve(A_diff, C_star)
    C_prev = C_new.view(N, N)

    print(f"Step {step}/{num_steps} 完成, Time = {current_time:.3f}, Loss = {loss.item():.6e}")

# ==========================================
# 6. 绘图与误差分析
# ==========================================
C_exact = exact_solution(T_end, X.to(device), Y.to(device))
C_pred = C_prev
Error = torch.abs(C_exact - C_pred)

# 转换为 numpy 格式用于绘图
C_exact_np = C_exact.cpu().numpy()
C_pred_np = C_pred.cpu().numpy()
Error_np = Error.cpu().numpy()
X_np, Y_np = X.numpy(), Y.numpy()

fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# 1. 预测解
im0 = axes[0].pcolormesh(X_np, Y_np, C_pred_np, shading='auto', cmap='viridis')
axes[0].set_title(f'NSL-FEM Predicted (t={T_end})')
fig.colorbar(im0, ax=axes[0])

# 2. 真解
im1 = axes[1].pcolormesh(X_np, Y_np, C_exact_np, shading='auto', cmap='viridis')
axes[1].set_title(f'Exact Solution (t={T_end})')
fig.colorbar(im1, ax=axes[1])

# 3. 误差
im2 = axes[2].pcolormesh(X_np, Y_np, Error_np, shading='auto', cmap='magma')
axes[2].set_title(f'Absolute Error')
fig.colorbar(im2, ax=axes[2])

plt.tight_layout()
plt.show()