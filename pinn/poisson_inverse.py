import torch
import numpy as np
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm.autonotebook import tqdm
import os
import pandas as pd

os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

np.random.seed(1)
torch.manual_seed(3)

num_sample = 200
epochs = 1 # 增加训练轮数

data = pd.read_excel('data.xlsx')
x = torch.tensor(data['xi'].values, dtype=torch.float64)
y = torch.tensor(data['yi'].values, dtype=torch.float64)
u = torch.tensor(data['u(xi,yi)'].values, dtype=torch.float64)

# 创建网格点用于训练
x = x.reshape(-1, 1).to(device)
y = y.reshape(-1, 1).to(device)
u = u.reshape(-1, 1).to(device)

# 启用u的梯度计算

f = torch.pi ** 2 / 2 * (1 + x ** 2 + y ** 2) * torch.sin(torch.pi / 2 * x) * torch.cos(torch.pi / 2 * y) \
    - torch.pi * x * torch.cos(torch.pi / 2 * x) * torch.cos(torch.pi / 2 * y) \
    + torch.pi * y * torch.sin(torch.pi / 2 * x) * torch.sin(torch.pi / 2 * y)
f = f.detach().requires_grad_(True)

class PINN(nn.Module):
    def __init__(self, input_dim=2, output_dim=1):
        super(PINN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 100, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(100, 100, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(100, 64, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(64, output_dim, dtype=torch.float64),
            nn.Softplus()  # 确保k(x,y)为正
        )

    def forward(self, xy):
        return self.model(xy)

def finite_difference_u(x, y, u):
        # 将数据重新排列到网格上
    x_unique = torch.unique(x)
    y_unique = torch.unique(y)
    u_grid = u.reshape(len(x_unique), len(y_unique))

    # 计算有限差分
    u_x = torch.zeros_like(u)
    u_y = torch.zeros_like(u)
    u_xx = torch.zeros_like(u)
    u_yy = torch.zeros_like(u)

    # 这里需要根据您的网格结构实现有限差分
    # 由于不知道具体网格结构，这里提供框架
    return u_x, u_y, u_xx, u_yy

def compute_grad(x, y, u):
    # 拼接输入并启用梯度
    xy = torch.cat([x, y], dim=1)
    xy.requires_grad_(True)

    # 前向传播得到k(x,y)
    k = pinn(xy)

    # 计算k的一阶导数
    k_grad = torch.autograd.grad(k, xy, grad_outputs=torch.ones_like(k),
                                 create_graph=True, retain_graph=True)[0]
    k_x = k_grad[:, 0:1]
    k_y = k_grad[:, 1:2]

    # 计算u的一阶导数
    u_grad = torch.autograd.grad(u, xy, grad_outputs=torch.ones_like(u),
                                 create_graph=True, retain_graph=True)[0]
    u_x = u_grad[:, 0:1]
    u_y = u_grad[:, 1:2]

    # 计算u的二阶导数
    u_x_grad = torch.autograd.grad(u_x, xy, grad_outputs=torch.ones_like(u_x),
                                   create_graph=True, retain_graph=True)[0]
    u_xx = u_x_grad[:, 0:1]

    u_y_grad = torch.autograd.grad(u_y, xy, grad_outputs=torch.ones_like(u_y),
                                   create_graph=True, retain_graph=True)[0]
    u_yy = u_y_grad[:, 1:2]

    # 泊松方程残差: ∇·(k∇u) = f
    # 展开形式: k_x*u_x + k*u_xx + k_y*u_y + k*u_yy = f
    residual = (k_x * u_x + k * u_xx + k_y * u_y + k * u_yy) - f

    return residual


def loss_fn():
    residual = compute_grad(x, y, u)
    loss_physics = torch.mean(residual ** 2)
    loss_physics.requires_grad_(True)
    return loss_physics


# 初始化模型并移动到设备
pinn = PINN().to(device)
optimizer = optim.Adam(pinn.parameters(), lr=0.001)  # 调整学习率

losses = []

print("开始训练...")
for epoch in tqdm(range(epochs)):
    optimizer.zero_grad()
    loss = loss_fn()
    loss.backward()
    optimizer.step()
    losses.append(loss.detach().item())

    if epoch % 100 == 0:
        print(f'Epoch {epoch}, Loss: {loss.item():.6f}')

# 使用LBFGS进行精细优化（可选）
try:
    lbfgs_optimizer = optim.LBFGS(pinn.parameters(), lr=0.1, max_iter=1000)


    def closure():
        lbfgs_optimizer.zero_grad()
        loss = loss_fn()
        loss.backward()
        return loss


    lbfgs_optimizer.step(closure)
    print("LBFGS优化完成")
except:
    print("LBFGS优化失败，继续使用Adam结果")

# 创建测试网格
with torch.no_grad():
    x_test = torch.linspace(-1, 1, 100, dtype=torch.float64, device=device)
    y_test = torch.linspace(-1, 1, 100, dtype=torch.float64, device=device)
    X_test, Y_test = torch.meshgrid(x_test, y_test, indexing='xy')
    X_test_flat = X_test.reshape(-1, 1)
    Y_test_flat = Y_test.reshape(-1, 1)
    xy_test = torch.cat([X_test_flat, Y_test_flat], dim=1)

    # 预测参数k
    k_pred = pinn(xy_test).detach().cpu().numpy().reshape(100, 100)

# 绘制损失曲线
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.semilogy(losses, 'b-', linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss')

# 绘制预测的k(x,y)
plt.subplot(1, 2, 2)
contour = plt.contourf(X_test.cpu(), Y_test.cpu(), k_pred, 100)
plt.xlabel('x')
plt.ylabel('y')
plt.title('Predicted k(x,y)')
plt.colorbar(contour)
plt.tight_layout()
plt.show()

print("训练完成！")