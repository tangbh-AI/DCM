import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import copy
import sympy as sp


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
        self.branch = MLP(num_sensors, p, hidden_layers=3, hidden_dim=128)
        self.trunk = MLP(2, p, hidden_layers=3, hidden_dim=128)

    def forward(self, u_sensors, x_colloc):
        B_out = self.branch(u_sensors)  # (batch_size, p)
        T_out = self.trunk(x_colloc)  # (num_points, p)
        out = torch.matmul(B_out, T_out.T)  # (batch_size, num_points)
        return out


# ==========================================
# 2. 利用 SymPy 符号化定义非均匀速度场和解析解
# ==========================================
print("正在使用 SymPy 生成符号解析解...")
x_sym, y_sym, t_sym, A_sym, phix_sym, phiy_sym = sp.symbols('x y t A phi_x phi_y')

# 定义空间变化的速度场 (以 (0.5, 0.5) 为中心的旋转涡旋场)
omega = 2.0  # 旋转角速度
cx, cy = 0.5, 0.5
u_x_sym = -omega * (y_sym - cy)
u_y_sym = omega * (x_sym - cx)

# 定义特征线反向追踪解析式 (绕中心逆向旋转 t 角度)
x0_sym = cx + (x_sym - cx) * sp.cos(omega * t_sym) + (y_sym - cy) * sp.sin(omega * t_sym)
y0_sym = cy - (x_sym - cx) * sp.sin(omega * t_sym) + (y_sym - cy) * sp.cos(omega * t_sym)

# 定义初始条件 c0(x,y)
c0_sym = A_sym * sp.sin(2 * sp.pi * (x_sym + phix_sym)) * sp.sin(2 * sp.pi * (y_sym + phiy_sym))

# 将足点代入初始条件，得到任意时刻的精确解 c(x,y,t)
c_exact_sym = c0_sym.subs({x_sym: x0_sym, y_sym: y0_sym})

# 使用 lambdify 转换为支持 PyTorch 张量运算的函数
u_x_func = sp.lambdify((x_sym, y_sym), u_x_sym, modules='torch')
u_y_func = sp.lambdify((x_sym, y_sym), u_y_sym, modules='torch')
c_exact_func_sympy = sp.lambdify((x_sym, y_sym, t_sym, A_sym, phix_sym, phiy_sym), c_exact_sym, modules='torch')

# ==========================================
# 3. 数据与参数配置
# ==========================================
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

dt = 0.05  # 时间步长
T_final = 0.2  # 最终模拟时间
N_steps = int(T_final / dt)

# 传感器设置
grid_m = 10
s_x = np.linspace(0, 1, grid_m)
s_y = np.linspace(0, 1, grid_m)
S_X, S_Y = np.meshgrid(s_x, s_y)
sensors = np.stack([S_X.flatten(), S_Y.flatten()], axis=1)
sensors_tensor = torch.tensor(sensors, dtype=torch.float32).to(device)
num_sensors = sensors.shape[0]


# 批处理解析解生成器
def generate_batch(batch_size, t_val):
    A = torch.rand(batch_size, 1).to(device) + 0.5
    phi_x = torch.rand(batch_size, 1).to(device)
    phi_y = torch.rand(batch_size, 1).to(device)

    def c_exact(x_points, t):
        xx = x_points[:, 0:1].T  # (1, N)
        yy = x_points[:, 1:2].T  # (1, N)
        # 利用 SymPy 生成的解析函数进行广播计算，输出 (batch, N)
        return c_exact_func_sympy(xx, yy, t, A, phi_x, phi_y)

    return c_exact


# ==========================================
# 4. RK4 龙格-库塔法追踪特征线足点
# ==========================================
def rk4_backtrack(x_pts, dt_val):
    """使用 RK4 求解 dX/dt = -u(X) 寻找上一时刻的特征线足点"""
    xx = x_pts[:, 0]
    yy = x_pts[:, 1]

    k1x = -u_x_func(xx, yy)
    k1y = -u_y_func(xx, yy)

    k2x = -u_x_func(xx + 0.5 * dt_val * k1x, yy + 0.5 * dt_val * k1y)
    k2y = -u_y_func(xx + 0.5 * dt_val * k1x, yy + 0.5 * dt_val * k1y)

    k3x = -u_x_func(xx + 0.5 * dt_val * k2x, yy + 0.5 * dt_val * k2y)
    k3y = -u_y_func(xx + 0.5 * dt_val * k2x, yy + 0.5 * dt_val * k2y)

    k4x = -u_x_func(xx + dt_val * k3x, yy + dt_val * k3y)
    k4y = -u_y_func(xx + dt_val * k3x, yy + dt_val * k3y)

    x_foot = xx + (dt_val / 6.0) * (k1x + 2 * k2x + 2 * k3x + k4x)
    y_foot = yy + (dt_val / 6.0) * (k1y + 2 * k2y + 2 * k3y + k4y)

    return torch.stack([x_foot, y_foot], dim=1)


# ==========================================
# 5. 训练流程 (NCM 特征线时间步进思想)
# ==========================================
model = DeepONet(num_sensors).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

batch_size = 64
num_colloc = 1024
epochs_per_step = 800

print("开始利用 NCM + RK4 思想训练 DeepONet 变速特征线算子...")

for n in range(N_steps):
    t_next = (n + 1) * dt
    print(f"\n--- Training Time Step {n + 1}/{N_steps} (t = {t_next:.2f}) ---")

    if n > 0:
        model_prev = copy.deepcopy(model)
        model_prev.eval()
        for param in model_prev.parameters():
            param.requires_grad = False

    for epoch in range(epochs_per_step):
        optimizer.zero_grad()

        # 1. 采样空间配置点 (扩大至 [-0.5, 1.5] 防止足点出界)
        x_colloc = torch.rand(num_colloc, 2, device=device) * 2.0 - 0.5

        # 2. 构造随机初始条件
        c_exact_func = generate_batch(batch_size, 0.0)
        c0_sensors = c_exact_func(sensors_tensor, 0.0)

        # 3. 利用 RK4 寻找非均匀速度场的特征线足点
        pts_foot = rk4_backtrack(x_colloc, dt)

        # 4. 计算 Target
        with torch.no_grad():
            if n == 0:
                target = c_exact_func(pts_foot, 0.0)
            else:
                target = model_prev(c0_sensors, pts_foot)

        # 5. 计算 Prediction
        pred = model(c0_sensors, x_colloc)

        # 6. 计算损失并优化
        loss = torch.nn.functional.mse_loss(pred, target)
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 200 == 0:
            print(f"Step {n + 1}, Epoch {epoch + 1}/{epochs_per_step}, Loss: {loss.item():.6e}")

print("\n训练完成！开始进行验证与可视化...")

# ==========================================
# 6. 模型验证与可视化
# ==========================================
model.eval()

# 生成全新测试用例
c_test_func = generate_batch(1, 0.0)
c0_sensors_test = c_test_func(sensors_tensor, 0.0)

test_res = 100
x_test = np.linspace(0, 1, test_res)
y_test = np.linspace(0, 1, test_res)
X_test, Y_test = np.meshgrid(x_test, y_test)
test_pts = np.stack([X_test.flatten(), Y_test.flatten()], axis=1)
test_pts_tensor = torch.tensor(test_pts, dtype=torch.float32).to(device)

with torch.no_grad():
    pred_final = model(c0_sensors_test, test_pts_tensor)
    pred_final_np = pred_final.cpu().numpy().reshape(test_res, test_res)

    exact_final_tensor = c_test_func(test_pts_tensor, T_final)
    exact_final_np = exact_final_tensor.cpu().numpy().reshape(test_res, test_res)

# 计算相对 L2 误差
error_matrix = np.abs(pred_final_np - exact_final_np)
l2_error = np.linalg.norm(pred_final_np - exact_final_np) / np.linalg.norm(exact_final_np)
print(f"在 T = {T_final:.2f} 时刻，空间变速度场下 DeepONet + NCM 的相对 L2 误差为: {l2_error:.4%}")

# 可视化
plt.figure(figsize=(18, 5))

plt.subplot(1, 3, 1)
plt.pcolormesh(X_test, Y_test, exact_final_np, shading='auto', cmap='jet')
plt.colorbar()
plt.title(f"Exact Solution at T={T_final}\n(SymPy Derived)")
plt.xlabel("x")
plt.ylabel("y")

plt.subplot(1, 3, 2)
plt.pcolormesh(X_test, Y_test, pred_final_np, shading='auto', cmap='jet')
plt.colorbar()
plt.title(f"Prediction at T={T_final}\n(DeepONet + NCM + RK4)")
plt.xlabel("x")
plt.ylabel("y")

plt.subplot(1, 3, 3)
plt.pcolormesh(X_test, Y_test, error_matrix, shading='auto', cmap='magma')
plt.colorbar()
plt.title("Absolute Error")
plt.xlabel("x")
plt.ylabel("y")

plt.tight_layout()
plt.show()