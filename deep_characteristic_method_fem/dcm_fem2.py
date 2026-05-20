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
        # 自动检测设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")

        # 空间参数
        self.nx = 100
        self.ny = 100
        self.L = 1.0
        self.dx = self.L / (self.nx - 1)
        self.dy = self.L / (self.ny - 1)

        # 物理参数
        self.K = 1.0
        self.D = 0.005
        self.dt = 0.005
        self.t_final = 0.5

        # NSL 网络参数
        self.nsl_hidden = 64
        self.nsl_layers = 5
        self.nsl_epochs = 10000
        self.nsl_lr = 0.002
        self.nsl_samples = 50000

    # ==========================================


# 2. 神经网络定义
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
# 3. NSL-FEM 求解器
# ==========================================
class HybridSolver:
    def __init__(self, config):
        self.cfg = config
        self.setup_grid()

        # --- 修改1: 模型移动到 GPU ---
        self.net = FieldNet(config.nsl_hidden, config.nsl_layers).to(self.cfg.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=config.nsl_lr)
        self.criterion = nn.MSELoss()  # 损失函数

        print("Building FEM Matrices...")
        self.M_fem, self.K_fem = self.build_fem_matrices()
        self.A_fem = self.M_fem + self.cfg.dt * self.cfg.D * self.K_fem

    def setup_grid(self):
        x = np.linspace(0, self.cfg.L, self.cfg.nx)
        y = np.linspace(0, self.cfg.L, self.cfg.ny)
        self.X, self.Y = np.meshgrid(x, y, indexing='ij')
        self.grid_points = (x, y)
        self.all_grid_coords = np.stack([self.X.flatten(), self.Y.flatten()], axis=1)

    def build_fdm_laplacian(self):
        nx, ny = self.cfg.nx, self.cfg.ny
        N = nx * ny
        main_diag = -4.0 * np.ones(N)
        off_diag_x = np.ones(N - ny)
        off_diag_y = np.ones(N - 1)
        row_ends = np.arange(N - 1)
        mask = (row_ends + 1) % ny == 0
        off_diag_y[mask] = 0.0

        diags = [main_diag, off_diag_y, off_diag_y, off_diag_x, off_diag_x]
        offsets = [0, -1, 1, -ny, ny]
        L = sp.diags(diags, offsets, shape=(N, N), format='lil')
        return L / (self.cfg.dx ** 2)

    def build_fem_matrices(self):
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
            [-2.0, -1.0, 2.0, 1.0], [-1.0, -2.0, 1.0, 2.0]
        ])
        K_loc = Kx + Ky

        for i in range(nx - 1):
            for j in range(ny - 1):
                n0, n1, n2, n3 = i * ny + j, (i + 1) * ny + j, i * ny + (j + 1), (i + 1) * ny + (j + 1)
                idx = [n0, n1, n2, n3]
                for a in range(4):
                    for b in range(4):
                        M[idx[a], idx[b]] += M_loc[a, b]
                        K[idx[a], idx[b]] += K_loc[a, b]
        return M.tocsr(), K.tocsr()

    def solve_darcy_flow(self):
        nx, ny = self.cfg.nx, self.cfg.ny
        N = nx * ny
        L = self.build_fdm_laplacian()
        rhs = np.zeros(N)
        idx_left = np.arange(ny)
        idx_right = np.arange((nx - 1) * ny, N)
        L[idx_left, :] = 0
        L[idx_left, idx_left] = 1.0
        rhs[idx_left] = 1.0
        L[idx_right, :] = 0
        L[idx_right, idx_right] = 1.0
        rhs[idx_right] = 0.0

        p = spla.spsolve(L.tocsr(), rhs).reshape(nx, ny)
        grad_p_x, grad_p_y = np.gradient(p, self.cfg.dx, self.cfg.dy, edge_order=2)
        self.u = -self.cfg.K * grad_p_x
        self.v = -self.cfg.K * grad_p_y
        self.interp_u = RegularGridInterpolator(self.grid_points, self.u, bounds_error=False, fill_value=0)
        self.interp_v = RegularGridInterpolator(self.grid_points, self.v, bounds_error=False, fill_value=0)

    def importance_sampling(self, c_grid, n_samples):
        n_uniform = n_samples // 2
        x_uniform = np.random.rand(n_uniform, 2) * self.cfg.L
        c_flat = c_grid.flatten()
        prob = np.abs(c_flat) + 1e-5
        prob /= np.sum(prob)
        indices = np.random.choice(len(c_flat), size=n_samples - n_uniform, p=prob)
        x_importance = self.all_grid_coords[indices]
        noise = (np.random.rand(*x_importance.shape) - 0.5) * self.cfg.dx
        x_importance = np.clip(x_importance + noise, 0, self.cfg.L)
        return np.vstack([x_uniform, x_importance])

    def get_velocity_at(self, pts):
        vel_x = self.interp_u(pts)
        vel_y = self.interp_v(pts)
        return np.stack([vel_x, vel_y], axis=1)

    def step_advection_nsl(self, c_grid):
        """NSL 网络拟合平流 (训练在 GPU 上进行)"""
        interp_c = RegularGridInterpolator(self.grid_points, c_grid, bounds_error=False, fill_value=0)
        x_train_np = self.importance_sampling(c_grid, self.cfg.nsl_samples)

        dt = self.cfg.dt
        k1 = -self.get_velocity_at(x_train_np)
        k2 = -self.get_velocity_at(x_train_np + 0.5 * dt * k1)
        k3 = -self.get_velocity_at(x_train_np + 0.5 * dt * k2)
        k4 = -self.get_velocity_at(x_train_np + dt * k3)
        x_foot = x_train_np + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
        y_train_np = interp_c(x_foot).reshape(-1, 1)

        # --- 修改2: 张量移至 GPU ---
        x_tensor = torch.tensor(x_train_np, dtype=torch.float32).to(self.cfg.device)
        y_tensor = torch.tensor(y_train_np, dtype=torch.float32).to(self.cfg.device)

        self.net.train()
        for _ in range(self.cfg.nsl_epochs):
            self.optimizer.zero_grad()
            pred = self.net(x_tensor)
            loss = self.criterion(pred, y_tensor)
            loss.backward()
            self.optimizer.step()

        # --- 修改3: 推理并转回 CPU ---
        with torch.no_grad():
            grid_tensor = torch.tensor(self.all_grid_coords, dtype=torch.float32).to(self.cfg.device)
            c_pred = self.net(grid_tensor).cpu().numpy().reshape(self.cfg.nx, self.cfg.ny)

        return c_pred

    def step_diffusion_fem(self, c_star):
        rhs = self.M_fem.dot(c_star.flatten())
        c_new = spla.spsolve(self.A_fem, rhs).reshape(self.cfg.nx, self.cfg.ny)
        return c_new

    def exact_solution(self, t):
        x0, y0 = 0.25, 0.5
        sigma0_sq = 0.005
        u0, v0 = 1.0, 0.0
        sigma_t_sq = sigma0_sq + 4 * self.cfg.D * t
        amplitude = sigma0_sq / sigma_t_sq
        exact = amplitude * np.exp(-((self.X - x0 - u0 * t) ** 2 + (self.Y - y0 - v0 * t) ** 2) / sigma_t_sq)
        return exact

    def run(self):
        self.solve_darcy_flow()
        c = self.exact_solution(0.0)
        steps = int(self.cfg.t_final / self.cfg.dt)

        start_time = time.time()
        for step in range(steps):
            c_star = self.step_advection_nsl(c)
            c = self.step_diffusion_fem(c_star)
            print(f"Step {step + 1}/{steps} | Max C: {c.max():.4f}")

        print(f"Total Simulation Time: {time.time() - start_time:.2f}s")

        # 绘图部分保持不变...
        self.plot_results(c)

    def plot_results(self, c):
        c_exact = self.exact_solution(self.cfg.t_final)
        error = np.abs(c - c_exact)
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        im0 = axes[0].contourf(self.X, self.Y, c_exact, levels=50, cmap='jet')
        axes[0].set_title('Exact')
        im1 = axes[1].contourf(self.X, self.Y, c, levels=50, cmap='jet')
        axes[1].set_title('NSL-FEM (GPU)')
        im2 = axes[2].contourf(self.X, self.Y, error, levels=50, cmap='viridis')
        axes[2].set_title('Error')
        fig.colorbar(im0, ax=axes[2])
        plt.show()


if __name__ == "__main__":
    config = Config()
    solver = HybridSolver(config)
    solver.run()