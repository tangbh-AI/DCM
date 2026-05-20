import torch
import numpy as np
import torch.optim as optim
import torch.nn as nn
import matplotlib.pyplot as plt
from tqdm.autonotebook import tqdm

# 设置设备
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

np.random.seed(1)
torch.manual_seed(3)

num_sample = 200
epochs = 20000
x = np.random.uniform(-1, 1, size=(num_sample, 1))
y = np.random.uniform(-1, 1, size=(num_sample, 1))
x = torch.Tensor(x).to(torch.float64).to(device)
y = torch.Tensor(y).to(torch.float64).to(device)

# 创建网格点用于训练
X, Y = torch.meshgrid(x.flatten(), y.flatten(), indexing='xy')
X = X.reshape(-1, 1).to(device)
Y = Y.reshape(-1, 1).to(device)

q = - (10 * torch.pi**2 + 16) * torch.sin(torch.pi * X) * torch.sin(3*torch.pi * Y)


class PINN(nn.Module):
    def __init__(self, input_dim=2, output_dim=1):
        super(PINN, self).__init__()
        self.model = nn.Sequential(
            nn.Linear(input_dim, 128, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(128, 128, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(128, 64, dtype=torch.float64),
            nn.Tanh(),
            nn.Linear(64, output_dim, dtype=torch.float64),
        )

    def forward(self, xy):
        return self.model(xy)

def compute_grad(x, y):
    xy = torch.cat([x, y], dim=1)
    xy.requires_grad = True

    u = pinn(xy)

    # 计算一阶导数
    u_grad = torch.autograd.grad(u, xy, grad_outputs=torch.ones_like(u),
                                 create_graph=True, retain_graph=True)[0]
    u_x = u_grad[:, 0:1]
    u_y = u_grad[:, 1:2]

    # 计算二阶导数
    u_x_grad = torch.autograd.grad(u_x, xy, grad_outputs=torch.ones_like(u_x),
                                   create_graph=True, retain_graph=True)[0]
    u_xx = u_x_grad[:, 0:1]

    u_y_grad = torch.autograd.grad(u_y, xy, grad_outputs=torch.ones_like(u_y),
                                   create_graph=True, retain_graph=True)[0]
    u_yy = u_y_grad[:, 1:2]

    # 亥姆霍兹方程残差: -u_xx - u_yy - k^2 * u = f
    residual = -u_xx - u_yy - 16 * u - q

    return residual

def loss_fn():
    residual = compute_grad(X, Y)
    loss_physics = torch.mean(residual ** 2)

    # 边界条件
    # 左边界 (x = -1)
    y_left = torch.linspace(-1, 1, num_sample, dtype=torch.float64, device=device).reshape(-1, 1)
    x_left = torch.full_like(y_left, -1)
    xy_left = torch.cat([x_left, y_left], dim=1)
    u_left = pinn(xy_left)

    # 右边界 (x = 1)
    y_right = torch.linspace(-1, 1, num_sample, dtype=torch.float64, device=device).reshape(-1, 1)
    x_right = torch.full_like(y_right, 1)
    xy_right = torch.cat([x_right, y_right], dim=1)
    u_right = pinn(xy_right)

    # 上边界 (y = 1)
    x_up = torch.linspace(-1, 1, num_sample, dtype=torch.float64, device=device).reshape(-1, 1)
    y_up = torch.full_like(x_up, 1)
    xy_up = torch.cat([x_up, y_up], dim=1)
    u_up = pinn(xy_up)

    # 下边界 (y = -1)
    x_down = torch.linspace(-1, 1, num_sample, dtype=torch.float64, device=device).reshape(-1, 1)
    y_down = torch.full_like(x_down, -1)
    xy_down = torch.cat([x_down, y_down], dim=1)
    u_down = pinn(xy_down)

    # 狄利克雷边界条件 (u=0在边界上)
    loss_bc = torch.mean(u_left ** 2) + torch.mean(u_right ** 2) + torch.mean(u_up ** 2) + torch.mean(u_down ** 2)

    loss_all = loss_physics + loss_bc

    return loss_all

# 初始化模型并移动到设备
pinn = PINN().to(device)
optimizer = optim.Adam(pinn.parameters(), lr=0.0002)

losses = []

for epoch in tqdm(range(epochs)):
    loss = loss_fn()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    losses.append(loss.detach().item())

# 使用LBFGS进行精细优化
lbfgs_optimizer = optim.LBFGS(pinn.parameters(), lr=0.1, max_iter=1000)

def closure():
    loss = loss_fn()
    lbfgs_optimizer.zero_grad()
    loss.backward()
    return loss

lbfgs_optimizer.step(closure)

# 创建测试网格
x_test = torch.linspace(-1, 1, 100, dtype=torch.float64, device=device)
y_test = torch.linspace(-1, 1, 100, dtype=torch.float64, device=device)
X_test, Y_test = torch.meshgrid(x_test, y_test, indexing='xy')
X_test_flat = X_test.reshape(-1, 1)
Y_test_flat = Y_test.reshape(-1, 1)
xy_test = torch.cat([X_test_flat, Y_test_flat], dim=1)

# 预测和真实解
u_pred = pinn(xy_test).detach().cpu().numpy().reshape(100,100)
u_true = -(((torch.pi**2 + 9*torch.pi**2 + 16)/(torch.pi**2 + 9*torch.pi**2 - 16))*torch.sin(torch.pi*X_test_flat.cpu()).numpy()*torch.sin(3*torch.pi*Y_test_flat.cpu()).numpy()).reshape(100,100)

error = u_true - u_pred
max_error = np.max(np.abs(error))
L2_error = np.sqrt(np.sum(error ** 2)) / np.sqrt(np.sum(u_true**2))
print('Max error:', max_error)
print('L2 relative error:', L2_error)

plt.figure()
plt.plot(losses,'b-',linewidth=2)
plt.xlabel('iteration')
plt.show()

plt.figure()
plt.contourf(X_test.cpu(), Y_test.cpu(), u_pred, 100, cmap='jet')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Prediction solution')
plt.colorbar()

plt.figure()
plt.contourf(X_test.cpu(), Y_test.cpu(), u_true, 100, cmap='jet')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Exact solution')
plt.colorbar()

plt.figure()
plt.contourf(X_test.cpu(), Y_test.cpu(), np.abs(error), 100, cmap='jet')
plt.xlabel('x')
plt.ylabel('y')
plt.title('Absolut Error')
plt.colorbar()

plt.show()