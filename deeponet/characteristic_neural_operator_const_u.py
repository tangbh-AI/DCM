import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import copy


# ==========================================
# 1. 网络结构定义 (DeepONet)
# ==========================================
class MLP(nn.Module):
    def __init__(self, in_dim, out_dim, hidden_layers=3, hidden_dim=128):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden_dim), nn.Tanh()]
        for _ in range(hidden_layers - 1):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.Tanh()])
        layers.append(nn.Linear(hidden_dim, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class DeepONet(nn.Module):
    def __init__(self, num_sensors, p=128):
        super().__init__()
        # Branch Net: 提取初始条件的特征
        self.branch = MLP(num_sensors, p, hidden_layers=3, hidden_dim=128)
        # Trunk Net: 提取空间坐标的特征
        self.trunk = MLP(2, p, hidden_layers=3, hidden_dim=128)

    def forward(self, u_sensors, x_colloc):
        """
        u_sensors: (batch_size, num_sensors) 初始条件在传感器位置的值
        x_colloc: (num_points, 2) 空间配置点
        返回: (batch_size, num_points) 预测的浓度值
        """
        B_out = self.branch(u_sensors)  # (batch_size, p)
        T_out = self.trunk(x_colloc)  # (num_points, p)

        # 内积输出
        out = torch.matmul(B_out, T_out.T)  # (batch_size, num_points)
        return out


# ==========================================
# 2. 数据与参数配置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# 物理参数
u_x, u_y = 0.5, 0.5  # 恒定对流速度场
dt = 0.005  # 时间步长
T_final = 0.2  # 最终模拟时间
N_steps = int(T_final / dt)

# DeepONet 传感器设置 (在空间 [0,1]x[0,1] 内均匀分布 10x10=100 个传感器)
grid_m = 10
s_x = np.linspace(0, 1, grid_m)
s_y = np.linspace(0, 1, grid_m)
S_X, S_Y = np.meshgrid(s_x, s_y)
sensors = np.stack([S_X.flatten(), S_Y.flatten()], axis=1)
sensors_tensor = torch.tensor(sensors, dtype=torch.float32).to(device)
num_sensors = sensors.shape[0]


# 解析解生成器
def generate_batch(batch_size, t_val):
    """随机构造解析解和对应的初始条件"""
    # 随机幅值和相位
    A = torch.rand(batch_size, 1).to(device) + 0.5  # (batch, 1) [0.5, 1.5]
    phi_x = torch.rand(batch_size, 1).to(device)  # (batch, 1) [0, 1]
    phi_y = torch.rand(batch_size, 1).to(device)  # (batch, 1) [0, 1]

    def c_exact(x_points, t):
        # x_points: (N, 2)
        x = x_points[:, 0:1].T  # (1, N)
        y = x_points[:, 1:2].T  # (1, N)
        # 解析解: c(x,y,t) = A * sin(2pi(x - u*t + phi_x)) * sin(2pi(y - u*t + phi_y))
        cx = torch.sin(2 * np.pi * (x - u_x * t + phi_x))
        cy = torch.sin(2 * np.pi * (y - u_y * t + phi_y))
        return A * cx * cy  # (batch, N)

    return c_exact


# ==========================================
# 3. 训练流程 (NCM 特征线时间步进思想)
# ==========================================
model = DeepONet(num_sensors).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

batch_size = 64
num_colloc = 1024  # 每次采样的空间配点数
epochs_per_step = 30000

print("开始利用 NCM 思想训练 DeepONet 特征线算子...")

for n in range(N_steps):
    t_n = n * dt
    t_next = (n + 1) * dt
    print(f"--- Training Time Step {n + 1}/{N_steps} (t = {t_next:.2f}) ---")

    # 按照文献 Algorithm 1 的思想：保留上一时刻的网络算子
    if n > 0:
        model_prev = copy.deepcopy(model)
        model_prev.eval()
        for param in model_prev.parameters():
            param.requires_grad = False

    for epoch in range(epochs_per_step):
        optimizer.zero_grad()

        # 1. 采样空间配置点 (扩大采样域以容纳回溯的足点，避免外推)
        x_colloc = torch.rand(num_colloc, 2, device=device) * 2.0 - 0.5  # [-0.5, 1.5]

        # 2. 构造一批随机初始条件 (Target function)
        c_exact_func = generate_batch(batch_size, 0.0)
        c0_sensors = c_exact_func(sensors_tensor, 0.0)  # Branch网络的输入: t=0的值

        # 3. 寻找特征线足点 (Departure points)
        # 利用特征线法，当前点 x_colloc 在上一时刻的位置
        X_foot = x_colloc[:, 0] - u_x * dt
        Y_foot = x_colloc[:, 1] - u_y * dt
        pts_foot = torch.stack([X_foot, Y_foot], dim=1)

        # 4. 计算 Target (上一个时间步算子的输出，或者初始场)
        with torch.no_grad():
            if n == 0:
                target = c_exact_func(pts_foot, 0.0)
            else:
                target = model_prev(c0_sensors, pts_foot)

        # 5. 计算 Prediction (当前时间步算子的输出)
        pred = model(c0_sensors, x_colloc)

        # 6. 计算 NCM 损失并优化
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 200 == 0:
            print(f"Step {n + 1}, Epoch {epoch + 1}/{epochs_per_step}, Loss: {loss.item():.6e}")

print("训练完成！开始进行验证...")

# ==========================================
# 4. 模型验证与可视化
# ==========================================
model.eval()

# 生成一个全新的测试算例
c_test_func = generate_batch(1, 0.0)
c0_sensors_test = c_test_func(sensors_tensor, 0.0)  # (1, num_sensors)

# 在 [0, 1] x [0, 1] 网格上进行预测
test_res = 100
x_test = np.linspace(0, 1, test_res)
y_test = np.linspace(0, 1, test_res)
X_test, Y_test = np.meshgrid(x_test, y_test)
test_pts = np.stack([X_test.flatten(), Y_test.flatten()], axis=1)
test_pts_tensor = torch.tensor(test_pts, dtype=torch.float32).to(device)

with torch.no_grad():
    # 预测最终时刻 T_final 的解
    pred_final = model(c0_sensors_test, test_pts_tensor)  # (1, 10000)
    pred_final_np = pred_final.cpu().numpy().reshape(test_res, test_res)

    # 获取精确解
    exact_final_tensor = c_test_func(test_pts_tensor, T_final)
    exact_final_np = exact_final_tensor.cpu().numpy().reshape(test_res, test_res)

# 计算相对 L2 误差
error_matrix = np.abs(pred_final_np - exact_final_np)
l2_error = np.linalg.norm(pred_final_np - exact_final_np) / np.linalg.norm(exact_final_np)
print(f"\n在 T = {T_final:.2f} 时刻，DeepONet + NCM 的相对 L2 误差为: {l2_error:.4%}")

# 可视化
plt.figure(figsize=(18, 5))

# 精确解
plt.subplot(1, 3, 1)
plt.pcolormesh(X_test, Y_test, exact_final_np, shading='auto', cmap='jet')
plt.colorbar()
plt.title(f"Exact Solution at T={T_final}")
plt.xlabel("x")
plt.ylabel("y")

# 预测解
plt.subplot(1, 3, 2)
plt.pcolormesh(X_test, Y_test, pred_final_np, shading='auto', cmap='jet')
plt.colorbar()
plt.title(f"DeepONet+NCM Prediction at T={T_final}")
plt.xlabel("x")
plt.ylabel("y")

# 误差图
plt.subplot(1, 3, 3)
plt.pcolormesh(X_test, Y_test, error_matrix, shading='auto', cmap='magma')
plt.colorbar()
plt.title("Absolute Error")
plt.xlabel("x")
plt.ylabel("y")

plt.tight_layout()
plt.show()