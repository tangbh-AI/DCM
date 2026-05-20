# nsl_advection_diffusion_2d_periodic.py
# NSL time marching for 2D advection-diffusion on [0,1]^2 with Periodic BCs
# Visualization: live heatmaps + error curves + optional GIF export

import math
import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt


# -----------------------------
# Periodic Analytic solution
# -----------------------------
def c_exact_torch(xy: torch.Tensor, t: torch.Tensor, u_vec: torch.Tensor, D: float) -> torch.Tensor:
    """
    Periodic analytic solution: Decaying traveling sine wave.
    c(x,y,t) = exp(-Sigma * D * t) * sin(2pi(x - ux*t)) * sin(2pi(y - uy*t))
    Sigma for sin(2pi*x) is (2pi)^2. Since 2D, total decay rate is 2 * (2pi)^2 * D.
    """
    x = xy[:, 0]
    y = xy[:, 1]

    # Advection shift (Lagrangian frame)
    x_shift = x - u_vec[0] * t
    y_shift = y - u_vec[1] * t

    # Diffusion decay
    # Eigenvalue for sin(k*x) is k^2. Here k=2pi.
    # 2D Laplacian eigenvalue = (2pi)^2 + (2pi)^2 = 8 * pi^2
    decay_rate = 8.0 * (torch.pi ** 2) * D

    amp = torch.exp(-decay_rate * t)

    # Use 2*pi for periodicity on [0,1]
    val = amp * torch.sin(2 * torch.pi * x_shift) * torch.sin(2 * torch.pi * y_shift)
    return val


# Given constants
U_VEC = torch.tensor([1.0, 1.0])  # Convection velocity
D_COEF = 0.002  # Reduced D slightly so the wave doesn't vanish too fast


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    # time
    T: float = 0.5  # Simulate longer to see the wave move
    dt: float = 0.05

    # training
    Nc: int = 100000  # Number of collocation points
    init_epochs: int = 20000
    inner_epochs: int = 20000
    lr: float = 1e-3

    # network
    depth: int = 4
    width: int = 64

    # diffusion aggregation:
    use_average: bool = True

    # numerics
    seed: int = 42
    use_float64: bool = True

    # visualization
    grid_n: int = 200  # grid resolution for heatmaps
    plot_every: int = 1  # update live plot every N steps
    make_gif: bool = False  # set True to export a GIF
    gif_path: str = "nsl_periodic.gif"
    gif_fps: int = 5


# -----------------------------
# Network (Standard MLP, no boundary forcing)
# -----------------------------
class MLPBase(nn.Module):
    def __init__(self, depth=4, width=128):
        super().__init__()
        # Tanh is smooth and good for physics
        act = nn.Tanh()
        layers = []
        in_dim = 2
        for i in range(depth):
            layers.append(nn.Linear(in_dim if i == 0 else width, width))
            layers.append(act)
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        # Standard MLP. No Dirichlet mask.
        # Note: We rely on the training data wrapping (modulo) to learn periodicity.
        # Alternatively, one could use Fourier feature inputs [sin(2pi x), cos(2pi x)...]
        # to enforce hard periodicity, but standard MLP works fine with NSL.
        return self.net(xy)


# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sample_xy(N: int, device, dtype) -> torch.Tensor:
    return torch.rand(N, 2, device=device, dtype=dtype)


@torch.no_grad()
def compute_c_scale(device, dtype) -> float:
    """Scale to avoid overflow."""
    # For sine waves, max amplitude starts at 1.0 and decays.
    # We can just return 1.0 or compute it dynamically.
    return 1.0


@torch.no_grad()
def nsl_target_from_prev(prev_model: nn.Module,
                         xk: torch.Tensor,
                         dt: float,
                         u_vec: torch.Tensor,
                         D: float,
                         use_average: bool) -> torch.Tensor:
    """
    2D advection-diffusion NSL target with PERIODIC BCs.
    """
    d = 2
    # 1. Advection step
    x_adv = xk - u_vec.to(xk.device, xk.dtype) * dt

    # 2. Diffusion step (feet)
    delta = math.sqrt(2.0 * d * D * dt)
    shifts = torch.tensor([[+delta, 0.0],
                           [-delta, 0.0],
                           [0.0, +delta],
                           [0.0, -delta]], device=xk.device, dtype=xk.dtype)

    vals = []
    for s in shifts:
        xi = x_adv + s

        # --- CRITICAL CHANGE FOR PERIODIC BC ---
        # Wrap coordinates modulo 1.0
        # If xi = 1.05 -> 0.05; if xi = -0.05 -> 0.95
        xi_wrapped = torch.remainder(xi, 1.0)
        # ---------------------------------------

        vals.append(prev_model(xi_wrapped))  # (Nc,1)

    target = torch.stack(vals, dim=0).sum(dim=0)

    if use_average:
        target = target / (2 * d)
    return target


def train_fit_initial(model: nn.Module,
                      cfg: Config,
                      c_scale: float,
                      device,
                      dtype) -> nn.Module:
    """Fit c(x,0)."""
    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    t0 = torch.tensor(0.0, device=device, dtype=dtype)
    u_vec_t = U_VEC.to(device, dtype)

    print("Fitting initial condition...")
    for ep in range(1, cfg.init_epochs + 1):
        x = sample_xy(cfg.Nc, device, dtype)
        y = (c_exact_torch(x, t0, u_vec_t, D_COEF) / c_scale).reshape(-1, 1)
        pred = model(x)
        loss = torch.mean((pred - y) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 500 == 0 or ep == 1:
            print(f"[init] epoch {ep:5d}/{cfg.init_epochs}  loss={loss.item():.3e}")
    return model


def train_one_timestep(prev_model: nn.Module,
                       cfg: Config,
                       dt: float,
                       u_vec: torch.Tensor,
                       D: float,
                       device,
                       dtype) -> nn.Module:
    """Warm-start from prev_model and fit NSL target for next time level."""
    new_model = copy.deepcopy(prev_model)
    opt = optim.Adam(new_model.parameters(), lr=cfg.lr)

    for ep in range(1, cfg.inner_epochs + 1):
        x = sample_xy(cfg.Nc, device, dtype)

        # Calculate target using periodic wrapping
        target = nsl_target_from_prev(prev_model, x, dt, u_vec, D, cfg.use_average)

        pred = new_model(x)
        loss = torch.mean((pred - target) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()

    # Just print final loss of the step to keep log clean
    print(f"  [step-train] final loss={loss.item():.3e}")
    return new_model


@torch.no_grad()
def eval_on_grid(model: nn.Module,
                 t: float,
                 c_scale: float,
                 grid_n: int,
                 device,
                 dtype):
    """Return (exact, pred, abs_err)."""
    xs = torch.linspace(0.0, 1.0, grid_n, device=device, dtype=dtype)
    ys = torch.linspace(0.0, 1.0, grid_n, device=device, dtype=dtype)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

    tt = torch.tensor(t, device=device, dtype=dtype)
    u_vec_t = U_VEC.to(device, dtype)

    exact = (c_exact_torch(xy, tt, u_vec_t, D_COEF) / c_scale).reshape(grid_n, grid_n)
    pred = model(xy).reshape(grid_n, grid_n)
    err = torch.abs(pred - exact)
    return exact.cpu().numpy(), pred.cpu().numpy(), err.cpu().numpy()


@torch.no_grad()
def eval_errors(model: nn.Module, t: float, c_scale: float, device, dtype, grid_n: int = 121):
    exact, pred, _ = eval_on_grid(model, t, c_scale, grid_n, device, dtype)
    diff = pred - exact
    l2 = float(np.sqrt(np.mean(diff ** 2)))
    linf = float(np.max(np.abs(diff)))
    return l2, linf


# -----------------------------
# Visualization helpers
# -----------------------------
def init_live_fig(grid_n: int):
    plt.ion()
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    extent = [0, 1, 0, 1]

    im0 = axes[0].imshow(np.zeros((grid_n, grid_n)), origin="lower", extent=extent, cmap='viridis')
    axes[0].set_title("Exact")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(np.zeros((grid_n, grid_n)), origin="lower", extent=extent, cmap='viridis')
    axes[1].set_title("NSL Pred")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(np.zeros((grid_n, grid_n)), origin="lower", extent=extent, cmap='inferno')
    axes[2].set_title("Error")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig, (im0, im1, im2)


def update_live_fig(fig, ims, exact, pred, err, t: float):
    im0, im1, im2 = ims

    im0.set_data(exact)
    im1.set_data(pred)
    im2.set_data(err)

    # Fixed scale mostly for exact/pred to see the wave moving
    # Or auto-scale. Let's use auto-scale but symmetric for wave.
    v_max = max(np.max(np.abs(exact)), np.max(np.abs(pred)), 0.1)

    im0.set_clim(-v_max, v_max)
    im1.set_clim(-v_max, v_max)
    im2.set_clim(0, np.max(err))

    fig.suptitle(f"Time t = {t:.3f} (Periodic BC)", y=1.02)
    fig.canvas.draw()
    fig.canvas.flush_events()


# -----------------------------
# Main
# -----------------------------
def main():
    cfg = Config()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float64 if cfg.use_float64 else torch.float32
    set_seed(cfg.seed)

    nsteps = int(round(cfg.T / cfg.dt))
    print(f"=== NSL 2D Advection-Diffusion (Periodic BC) ===")
    print(f"device={device}, dtype={dtype}")
    print(f"T={cfg.T}, dt={cfg.dt}, steps={nsteps}, Nc={cfg.Nc}")

    c_scale = 1.0

    # model - Note: Using MLPBase instead of MLPDirichlet
    model = MLPBase(depth=cfg.depth, width=cfg.width).to(device=device, dtype=dtype)

    # fit initial condition
    model = train_fit_initial(model, cfg, c_scale, device, dtype)

    # live figure
    fig_live, ims_live = init_live_fig(cfg.grid_n)

    # record for error curve
    times = [0.0]
    l2s, linfs = [], []
    l2, linf = eval_errors(model, 0.0, c_scale, device, dtype)
    l2s.append(l2)
    linfs.append(linf)

    frames = []

    # initial plots
    exact, pred, err = eval_on_grid(model, 0.0, c_scale, cfg.grid_n, device, dtype)
    update_live_fig(fig_live, ims_live, exact, pred, err, 0.0)
    if cfg.make_gif:
        frames.append((exact, pred, err, 0.0))

    # time marching
    t = 0.0
    u_vec_dev = U_VEC.to(device, dtype)

    for n in range(nsteps):
        print(f"\n--- Step {n + 1}/{nsteps}: t={t:.3f} -> {t + cfg.dt:.3f} ---")
        model = train_one_timestep(model, cfg, cfg.dt, u_vec_dev, D_COEF, device, dtype)
        t += cfg.dt

        l2, linf = eval_errors(model, t, c_scale, device, dtype)
        times.append(t)
        l2s.append(l2)
        linfs.append(linf)
        print(f"[eval] L2={l2:.3e}  Linf={linf:.3e}")

        if (n + 1) % cfg.plot_every == 0 or (n + 1) == nsteps:
            exact, pred, err = eval_on_grid(model, t, c_scale, cfg.grid_n, device, dtype)
            update_live_fig(fig_live, ims_live, exact, pred, err, t)
            if cfg.make_gif:
                frames.append((exact, pred, err, t))

    plt.ioff()

    # error curves
    plt.figure()
    plt.semilogy(times, l2s, label="L2 error")
    plt.semilogy(times, linfs, label="Linf error")
    plt.xlabel("t")
    plt.ylabel("Error")
    plt.legend()
    plt.title("NSL Periodic BC Errors")
    plt.tight_layout()
    plt.show()

    # optional GIF export
    if cfg.make_gif and len(frames) > 1:
        try:
            import matplotlib.animation as animation
            from matplotlib.animation import PillowWriter
            print("Generating GIF...")

            fig_gif, axes_gif = plt.subplots(1, 3, figsize=(14, 4))
            imA = axes_gif[0].imshow(frames[0][0], origin="lower", extent=[0, 1, 0, 1], cmap='viridis')
            axes_gif[0].set_title("Exact")
            imB = axes_gif[1].imshow(frames[0][1], origin="lower", extent=[0, 1, 0, 1], cmap='viridis')
            axes_gif[1].set_title("NSL Pred")
            imC = axes_gif[2].imshow(frames[0][2], origin="lower", extent=[0, 1, 0, 1], cmap='inferno')
            axes_gif[2].set_title("Error")

            def animate(i):
                e, p, er, tt = frames[i]
                v_max = max(np.max(np.abs(e)), np.max(np.abs(p)), 0.1)
                imA.set_data(e)
                imA.set_clim(-v_max, v_max)
                imB.set_data(p)
                imB.set_clim(-v_max, v_max)
                imC.set_data(er)
                imC.set_clim(0, np.max(er))
                fig_gif.suptitle(f"t = {tt:.3f}", y=1.02)
                return [imA, imB, imC]

            ani = animation.FuncAnimation(fig_gif, animate, frames=len(frames), interval=200, blit=False)
            writer = PillowWriter(fps=cfg.gif_fps)
            ani.save(cfg.gif_path, writer=writer)
            print(f"[gif] saved to: {cfg.gif_path}")
            plt.close(fig_gif)
        except Exception as e:
            print(f"[gif] skipped: {e}")


if __name__ == "__main__":
    main()