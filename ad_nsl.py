# nsl_advection_diffusion_2d_adaptive.py
import math
import copy
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


# -----------------------------
# Analytic solution
# -----------------------------
def c_exact_torch(xy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """xy: (N,2), return (N,)"""
    x = xy[:, 0]
    y = xy[:, 1]
    # 根据用户提供的解析解公式
    return torch.exp(x + y - (1 + 0.02 * torch.pi ** 2) * t) * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


# Given constants
U_VEC = torch.tensor([1.0, 1.0])
D_COEF = 0.01


@dataclass
class Config:
    T: float = 0.1
    dt: float = 0.01
    Nc: int = 100000  # Collocation points per step [cite: 315]
    init_epochs: int = 5000  # Initialization epochs [cite: 315]
    inner_epochs: int = 500  # Epochs per time step [cite: 315]
    lr: float = 1e-3

    # Adaptive Sampling Config
    adaptive_ratio: float = 0.3  # 30% points are resampled based on error
    feature_ratio: float = 0.2  # 20% points are forced in non-zero regions

    depth: int = 4
    width: int = 64
    use_average: bool = True
    seed: int = 42
    use_float64: bool = True
    grid_n: int = 150


# -----------------------------
# Model & Sampling
# -----------------------------
class MLPDirichlet(nn.Module):
    def __init__(self, depth=4, width=64):
        super().__init__()
        act = nn.Tanh()
        layers = []
        for i in range(depth):
            layers.append(nn.Linear(2 if i == 0 else width, width))
            layers.append(act)
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        x, y = xy[:, 0:1], xy[:, 1:2]
        phi = x * (1.0 - x) * y * (1.0 - y)  # Strong Dirichlet BC
        return phi * self.net(xy)


def sample_mixed(N: int, model: nn.Module, device, dtype, t=None, prev_model=None):
    """
    自适应采样逻辑：
    1. 随机采样一部分点 (Random)
    2. 在解的主要区域增加采样 (Feature-based)
    3. 在误差（残差）较大的区域增加采样 (Error-based)
    """
    cfg = Config()
    N_rand = int(N * (1 - cfg.adaptive_ratio - cfg.feature_ratio))
    N_feat = int(N * cfg.feature_ratio)
    N_adapt = N - N_rand - N_feat

    # 1. Random points
    xy_rand = torch.rand(N_rand, 2, device=device, dtype=dtype)

    # 2. Feature-based: Focus on center where sin(pi*x)sin(pi*y) is large
    # 这里通过对高斯分布采样并映射到[0,1]模拟对重要区域的关注
    xy_feat = 0.5 + 0.2 * torch.randn(N_feat, 2, device=device, dtype=dtype)
    xy_feat = torch.clamp(xy_feat, 0.0, 1.0)

    # 3. Adaptive error-based sampling
    if prev_model is not None:
        # 预采样一批点寻找高误差区
        x_test = torch.rand(N * 2, 2, device=device, dtype=dtype)
        with torch.no_grad():
            target = nsl_target_from_prev(prev_model, x_test, cfg.dt, U_VEC, D_COEF, cfg.use_average)
            pred = model(x_test)
            err = torch.abs(pred - target).squeeze()
            idx = torch.topk(err, N_adapt).indices
            xy_adapt = x_test[idx]
    else:
        xy_adapt = torch.rand(N_adapt, 2, device=device, dtype=dtype)

    return torch.cat([xy_rand, xy_feat, xy_adapt], dim=0)


@torch.no_grad()
def eval_dirichlet_extension(model: nn.Module, xy: torch.Tensor) -> torch.Tensor:
    mask = (xy[:, 0] >= 0) & (xy[:, 0] <= 1) & (xy[:, 1] >= 0) & (xy[:, 1] <= 1)
    out = torch.zeros(xy.shape[0], 1, device=xy.device, dtype=xy.dtype)
    if mask.any():
        out[mask] = model(xy[mask])
    return out


def nsl_target_from_prev(prev_model, xk, dt, u_vec, D, use_average):
    """NSL target solving backwards characteristics [cite: 159, 162]"""
    d = 2
    x_adv = xk - u_vec.to(xk.device, xk.dtype) * dt
    delta = math.sqrt(2.0 * d * D * dt)  # Diffusion feet [cite: 668]
    shifts = torch.tensor([[delta, 0], [-delta, 0], [0, delta], [0, -delta]],
                          device=xk.device, dtype=xk.dtype)
    vals = []
    for s in shifts:
        vals.append(eval_dirichlet_extension(prev_model, x_adv + s))
    target = torch.stack(vals).sum(0)
    return target / 4.0 if use_average else target


# -----------------------------
# Training Loops
# -----------------------------
def train_fit_initial(model, cfg, c_scale, device, dtype):
    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    t0 = torch.tensor(0.0, device=device, dtype=dtype)
    for ep in range(1, cfg.init_epochs + 1):
        x = torch.rand(cfg.Nc, 2, device=device, dtype=dtype)
        y = (c_exact_torch(x, t0) / c_scale).reshape(-1, 1)
        loss = torch.mean((model(x) - y) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 500 == 0: print(f"[init] ep {ep}, loss {loss.item():.2e}")
    return model


def train_one_timestep(prev_model, cfg, t_next, device, dtype):
    new_model = copy.deepcopy(prev_model)
    opt = optim.Adam(new_model.parameters(), lr=cfg.lr)
    for ep in range(1, cfg.inner_epochs + 1):
        # 使用自适应采样 [cite: 282]
        x = sample_mixed(cfg.Nc, new_model, device, dtype, t_next, prev_model)
        target = nsl_target_from_prev(prev_model, x, cfg.dt, U_VEC, D_COEF, cfg.use_average)
        loss = torch.mean((new_model(x) - target) ** 2)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if ep % 100 == 0: print(f"  [step] ep {ep}, loss {loss.item():.2e}")
    return new_model


# -----------------------------
# Main Execution
# -----------------------------
def main():
    cfg = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if cfg.use_float64 else torch.float32
    torch.manual_seed(cfg.seed)

    c_scale = 1.0  # 为简化取1，或使用您的compute_c_scale
    model = MLPDirichlet(cfg.depth, cfg.width).to(device, dtype)

    print("Training Initial Condition...")
    model = train_fit_initial(model, cfg, c_scale, device, dtype)

    t, nsteps = 0.0, int(cfg.T / cfg.dt)
    for n in range(nsteps):
        print(f"\nStep {n + 1}/{nsteps}, t={t + cfg.dt:.3f}")
        model = train_one_timestep(model, cfg, t + cfg.dt, device, dtype)
        t += cfg.dt

    # Plotting Result
    n_grid = cfg.grid_n
    x_lin = torch.linspace(0, 1, n_grid, device=device, dtype=dtype)
    X, Y = torch.meshgrid(x_lin, x_lin, indexing='ij')
    xy_grid = torch.stack([X.flatten(), Y.flatten()], dim=1)

    exact = (c_exact_torch(xy_grid, torch.tensor(t)).cpu().view(n_grid, n_grid))
    pred = model(xy_grid).detach().cpu().view(n_grid, n_grid)

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    im0 = ax[0].imshow(exact, extent=[0, 1, 0, 1], origin='lower')
    ax[0].set_title("Exact")
    im1 = ax[1].imshow(pred, extent=[0, 1, 0, 1], origin='lower')
    ax[1].set_title("NSL Pred (Adaptive)")
    im2 = ax[2].imshow(torch.abs(exact - pred), extent=[0, 1, 0, 1], origin='lower')
    ax[2].set_title("Abs Error")
    plt.colorbar(im0, ax=ax[0])
    plt.colorbar(im1, ax=ax[1])
    plt.colorbar(im2, ax=ax[2])
    plt.show()


if __name__ == "__main__":
    main()