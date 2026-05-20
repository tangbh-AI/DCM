import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm

# =========================================================
# 1. 设备配置与网络定义
# =========================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

epoch1 = 60000
epoch2 = 60000

class SimpleNet(nn.Module):
    def __init__(self, in_dim, out_dim=1, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, out_dim)
        )

    def forward(self, x):
        return self.net(x)


def gradients(u, x):
    return torch.autograd.grad(u.sum(), x, create_graph=True, retain_graph=True)[0]


# =========================================================
# 2. Darcy PINN
# =========================================================
def train_darcy_pinn(epochs=epoch1):
    p_net = SimpleNet(in_dim=2).to(device)
    optimizer = torch.optim.Adam(p_net.parameters(), lr=1e-3)

    for _ in tqdm(range(epochs), desc="Training Darcy PINN"):
        optimizer.zero_grad()

        xy = torch.rand(2000, 2, device=device, requires_grad=True)
        p = p_net(xy)

        grad_p = gradients(p, xy)
        p_x = grad_p[:, 0:1]
        p_y = grad_p[:, 1:2]

        p_xx = gradients(p_x, xy)[:, 0:1]
        p_yy = gradients(p_y, xy)[:, 1:2]

        loss_pde = torch.mean((p_xx + p_yy) ** 2)

        # BC
        xy_b0 = torch.rand(100, 2, device=device)
        xy_b0[:, 0] = 0.0
        xy_b1 = torch.rand(100, 2, device=device)
        xy_b1[:, 0] = 1.0

        loss_bc = (
            torch.mean((p_net(xy_b0) - 1.0) ** 2)
            + torch.mean(p_net(xy_b1) ** 2)
        )

        loss = loss_pde + 10 * loss_bc
        loss.backward()
        optimizer.step()

    return p_net


# =========================================================
# 3. Advection-Diffusion PINN
# =========================================================
def train_ad_pinn(p_net, D, t_max, epochs=epoch2):
    c_net = SimpleNet(in_dim=3).to(device)
    optimizer = torch.optim.Adam(c_net.parameters(), lr=1e-3)

    x0, y0, sigma2 = 0.3, 0.5, 0.01

    for _ in tqdm(range(epochs), desc="Training AD PINN"):
        optimizer.zero_grad()

        # ---------- FIXED PART ----------
        xyt = torch.rand(3000, 3, device=device)
        xyt[:, 2] *= t_max
        xyt.requires_grad_(True)
        # --------------------------------

        c = c_net(xyt)

        grad_c = gradients(c, xyt)
        c_x, c_y, c_t = grad_c[:, 0:1], grad_c[:, 1:2], grad_c[:, 2:3]

        c_xx = gradients(c_x, xyt)[:, 0:1]
        c_yy = gradients(c_y, xyt)[:, 1:2]

        # Darcy velocity
        xy_fixed = xyt[:, 0:2].detach().clone().requires_grad_(True)
        p_fixed = p_net(xy_fixed)

        grad_p = gradients(p_fixed, xy_fixed)
        u_x, u_y = -grad_p[:, 0:1], -grad_p[:, 1:2]

        res = c_t + (u_x * c_x + u_y * c_y) - D * (c_xx + c_yy)
        loss_pde = torch.mean(res ** 2)

        # Initial condition
        xy_t0 = torch.rand(1000, 3, device=device)
        xy_t0[:, 2] = 0.0

        c_pred0 = c_net(xy_t0)
        c_true0 = torch.exp(
            -((xy_t0[:, 0:1] - x0) ** 2 + (xy_t0[:, 1:2] - y0) ** 2) / sigma2
        )

        loss_ic = torch.mean((c_pred0 - c_true0) ** 2)

        loss = loss_pde + 20 * loss_ic
        loss.backward()
        optimizer.step()

    return c_net


# =========================================================
# 4. Main
# =========================================================
if __name__ == "__main__":
    D = 0.001
    dt = 0.1
    n_steps = 5
    T_END = dt * n_steps

    p_net = train_darcy_pinn(epochs=epoch1)
    c_net = train_ad_pinn(p_net, D, T_END, epochs=epoch2)

    # Visualization
    N = 100
    x = torch.linspace(0, 1, N)
    y = torch.linspace(0, 1, N)
    xx, yy = torch.meshgrid(x, y, indexing="ij")

    t = torch.ones_like(xx.reshape(-1, 1)) * T_END
    pts = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1), t], dim=1).to(device)

    with torch.no_grad():
        pred = c_net(pts).reshape(N, N).cpu()

        x0, y0, sigma2 = 0.3, 0.5, 0.01
        denom = sigma2 + 4 * D * T_END

        exact = (sigma2 / denom) * torch.exp(
            -((xx - x0 - T_END) ** 2 + (yy - y0) ** 2) / denom
        )

        err = torch.abs(pred - exact)

    plt.figure(figsize=(18, 5))

    plt.subplot(1, 3, 1)
    plt.title("PINN")
    plt.imshow(pred.T, origin="lower", extent=(0, 1, 0, 1))
    plt.colorbar()

    plt.subplot(1, 3, 2)
    plt.title("Exact")
    plt.imshow(exact.T, origin="lower", extent=(0, 1, 0, 1))
    plt.colorbar()

    plt.subplot(1, 3, 3)
    plt.title("Error")
    plt.imshow(err.T, origin="lower", extent=(0, 1, 0, 1))
    plt.colorbar()

    plt.tight_layout()
    plt.show()
