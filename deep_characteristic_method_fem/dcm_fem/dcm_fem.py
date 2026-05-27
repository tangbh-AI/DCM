import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import RegularGridInterpolator
import matplotlib.pyplot as plt
import time


# ==========================================
# 1. 配置参数
# ==========================================
class Config:
    def __init__(self):
        # 空间参数
        self.nx = 100
        self.ny = 100
        self.L = 1.0
        self.dx = self.L / (self.nx - 1)
        self.dy = self.L / (self.ny - 1)

        # 物理参数 (新算例设定)
        self.K = 1.5  # 渗透率
        self.dt = 0.01  # 时间步长
        self.t_final = 0.5  # 模拟时长

        # NSL 网络参数 (不修改)
        self.nsl_hidden = 64
        self.nsl_layers = 3
        self.nsl_epochs = 15000
        self.nsl_lr = 0.002
        self.nsl_samples = 50000

    # ==========================================


# 2. 神经网络定义 (GPU 兼容)
# ==========================================
class FieldNet(nn.Module):
    def __init__(self, hidden_size=64, layers=3):
        super().__init__()
        net = [nn.Linear(2, hidden_size), nn.Tanh()]
        for _ in range(layers - 1):
            net.append(nn.Linear(hidden_size, hidden_size))
            net.append(nn.Tanh())
        net.append(nn.Linear(hidden_size, 1))
        net.append(nn.Softplus())
        self.net = nn.Sequential(*net)

    def forward(self, x):
        return self.net(x)


# ==========================================
# 3. NSL-FEM GPU 混合求解器
# ==========================================
class HybridSolver:
    def __init__(self, config):
        self.cfg = config

        # GPU 设备设置
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        self.setup_grid()

        # 初始化网络并移至 GPU
        self.net = FieldNet(config.nsl_hidden, config.nsl_layers).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=config.nsl_lr)

        # 1. 求解 Darcy 流 (CPU 计算)
        print("Solving Darcy flow field...")
        self.solve_darcy_flow()

        # 2. 预计算有限元矩阵 (包含 D = 10^-3 |u| 逻辑)
        print("Building FEM Matrices...")
        self.M_fem, self.K_fem = self.build_fem_matrices()
        self.A_fem = self.M_fem + self.cfg.dt * self.K_fem

    def setup_grid(self):
        x = np.linspace(0, self.cfg.L, self.cfg.nx)
        y = np.linspace(0, self.cfg.L, self.cfg.ny)
        self.X, self.Y = np.meshgrid(x, y, indexing='ij')
        self.grid_points = (x, y)
        self.all_grid_coords = np.stack([self.X.flatten(), self.Y.flatten()], axis=1)

    def build_fem_matrices(self):
        """构建有限元矩阵，注入局变扩散系数 D = 10^-3 * |u|"""
        nx, ny = self.cfg.nx, self.cfg.ny
        dx, dy = self.cfg.dx, self.cfg.dy
        N = nx * ny
        M = sp.lil_matrix((N, N))
        K = sp.lil_matrix((N, N))

        M_loc = (dx * dy / 36.0) * np.array([
            [4.0, 2.0, 2.0, 1.0], [2.0, 4.0, 1.0, 2.0],
            [2.0, 1.0, 4.0, 2.0], [1.0, 2.0, 2.0, 4.0]
        ])

        Kx = (dy / (6.0 * dx)) * np.array([
            [2.0, -2.0, 1.0, -1.0], [-2.0, 2.0, -1.0, 1.0],
            [1.0, -1.0, 2.0, -2.0], [-1.0, 1.0, -2.0, 2.0]
        ])
        Ky = (dx / (6.0 * dy)) * np.array([
            [2.0, 1.0, -2.0, -1.0], [1.0, 2.0, -1.0, -2.0],
            [-2.0, -1.0, 2.0, 1.0], [-1.0, 2.0, 1.0, -2.0]
        ])
        K_loc_base = Kx + Ky

        for i in range(nx - 1):
            for j in range(ny - 1):
                idx = [i * ny + j, (i + 1) * ny + j, i * ny + (j + 1), (i + 1) * ny + (j + 1)]
                u_elem = 0.25 * (self.u[i, j] + self.u[i + 1, j] + self.u[i, j + 1] + self.u[i + 1, j + 1])
                v_elem = 0.25 * (self.v[i, j] + self.v[i + 1, j] + self.v[i, j + 1] + self.v[i + 1, j + 1])
                D_local = 1e-3 * np.sqrt(u_elem ** 2 + v_elem ** 2)

                for a in range(4):
                    for b in range(4):
                        M[idx[a], idx[b]] += M_loc[a, b]
                        K[idx[a], idx[b]] += D_local * K_loc_base[a, b]
        return M.tocsr(), K.tocsr()

    def solve_darcy_flow(self):
        nx, ny = self.cfg.nx, self.cfg.ny
        N = nx * ny
        # 构建差分算子求解压力
        # (简化实现：直接根据 Dirichlet 边界构建均匀流场算例)
        self.u = np.full((nx, ny), self.cfg.K)
        self.v = np.zeros((nx, ny))
        self.interp_u = RegularGridInterpolator(self.grid_points, self.u, bounds_error=False, fill_value=0)
        self.interp_v = RegularGridInterpolator(self.grid_points, self.v, bounds_error=False, fill_value=0)

    def importance_sampling(self, c_grid, n_samples):
        n_uniform = n_samples // 2
        x_uniform = np.random.rand(n_uniform, 2) * self.cfg.L
        c_flat = c_grid.flatten()
        prob = np.abs(c_flat) + 1e-5
        prob = prob / np.sum(prob)
        indices = np.random.choice(len(c_flat), size=n_samples - n_uniform, p=prob)
        x_importance = self.all_grid_coords[indices]
        return np.vstack([x_uniform, x_importance])

    def get_velocity_at(self, pts):
        return np.stack([self.interp_u(pts), self.interp_v(pts)], axis=1)

    def step_advection_nsl(self, c_grid):
        """利用 GPU 进行对流步神经网络训练"""
        interp_c = RegularGridInterpolator(self.grid_points, c_grid, bounds_error=False, fill_value=0)
        x_train_np = self.importance_sampling(c_grid, self.cfg.nsl_samples)

        # 1. 特征线回溯 (CPU 计算)
        dt = self.cfg.dt
        vel = self.get_velocity_at(x_train_np)
        x_foot = x_train_np - vel * dt
        y_train_np = interp_c(x_foot).reshape(-1, 1)

        # 2. 迁移数据至 GPU
        x_tensor = torch.tensor(x_train_np, dtype=torch.float32).to(self.device)
        y_tensor = torch.tensor(y_train_np, dtype=torch.float32).to(self.device)

        # 3. 神经网络优化 [cite: 31, 79]
        self.net.train()
        for _ in range(self.cfg.nsl_epochs):
            self.optimizer.zero_grad()
            pred = self.net(x_tensor)
            loss = nn.MSELoss()(pred, y_tensor)
            loss.backward()
            self.optimizer.step()

        # 4. 获取网格预测结果并回传 CPU
        with torch.no_grad():
            grid_tensor = torch.tensor(self.all_grid_coords, dtype=torch.float32).to(self.device)
            c_pred = self.net(grid_tensor).cpu().numpy().reshape(self.cfg.nx, self.cfg.ny)

        return c_pred

    def step_diffusion_fem(self, c_star):
        """扩散步：有限元线性方程组求解 (CPU)"""
        rhs = self.M_fem.dot(c_star.flatten())
        c_new = spla.spsolve(self.A_fem, rhs).reshape(self.cfg.nx, self.cfg.ny)
        return c_new

    def exact_solution(self, t):
        x0, y0 = 0.2, 0.5
        u0, v0 = self.cfg.K, 0.0
        D_exact = 1e-3 * self.cfg.K
        sigma0_sq = 0.005
        sigma_t_sq = sigma0_sq + 4 * D_exact * t
        return (sigma0_sq / sigma_t_sq) * np.exp(
            -((self.X - x0 - u0 * t) ** 2 + (self.Y - y0 - v0 * t) ** 2) / sigma_t_sq)

    def run(self):
        c = self.exact_solution(0.0)
        steps = int(self.cfg.t_final / self.cfg.dt)

        start_time = time.time()
        for step in range(steps):
            c_star = self.step_advection_nsl(c)
            c = self.step_diffusion_fem(c_star)
            print(f"Step {step + 1}/{steps} | Time: {(step + 1) * self.cfg.dt:.2f} | Max Conc: {c.max():.4f}")

        print(f"Total Computation Time: {time.time() - start_time:.2f} seconds")

        c_exact = self.exact_solution(self.cfg.t_final)
        error = np.abs(c - c_exact)

        # 可视化结果
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        titles = ['Exact Solution', 'NSL-FEM (GPU) Prediction', 'Absolute Error']
        datas = [c_exact, c, error]
        cmaps = ['jet', 'jet', 'viridis']

        for ax, data, title, cmap in zip(axes, datas, titles, cmaps):
            im = ax.contourf(self.X, self.Y, data, levels=50, cmap=cmap)
            ax.set_title(title)
            fig.colorbar(im, ax=ax)
            ax.axis('equal')
        plt.show()


if __name__ == "__main__":
    HybridSolver(Config()).run()