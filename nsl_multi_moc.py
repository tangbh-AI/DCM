# nsl_advection_diffusion_2d_visual.py
# NSL time marching for 2D advection-diffusion on [0,1]^2 with 2d diffusion feet (d=2 -> 4 feet)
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
# Analytic solution (your testcase)
# -----------------------------
def c_exact_torch(xy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """xy: (N,2), return (N,)"""
    x = xy[:, 0]
    y = xy[:, 1]
    return torch.exp(1 * x + 1 * y - (1 + 0.02 * torch.pi**2) * t) * torch.sin(torch.pi * x) * torch.sin(torch.pi * y)


# Given constants (use your u=(1,1), D=0.01)
U_VEC = torch.tensor([1.0, 1.0])
D_COEF = 0.01


# -----------------------------
# Config
# -----------------------------
@dataclass
class Config:
    # time
    T: float = 0.1
    dt: float = 0.01

    # training
    Nc: int = 150000
    init_epochs: int = 10000
    inner_epochs: int = 5000
    lr: float = 1e-3

    # network
    depth: int = 4
    width: int = 64

    # diffusion aggregation:
    # True: average over 2d feet (more common, stable)
    # False: pure sum over 2d feet (matches “sum” objective literally)
    use_average: bool = True

    # numerics
    seed: int = 42
    use_float64: bool = True

    # visualization
    grid_n: int = 200          # grid resolution for heatmaps
    plot_every: int = 1        # update live plot every N steps
    make_gif: bool = False     # set True to export a GIF at end (needs pillow)
    gif_path: str = "nsl_demo.gif"
    gif_fps: int = 5

# -----------------------------
# Network with strong Dirichlet BC c=0 on boundary
# output = phi(x,y) * NN(x,y), phi=x(1-x)y(1-y)
# -----------------------------
class MLPDirichlet(nn.Module):
    def __init__(self, depth=4, width=128):
        super().__init__()
        act = nn.Tanh()
        layers = []
        in_dim = 2
        for i in range(depth):
            layers.append(nn.Linear(in_dim if i == 0 else width, width))
            layers.append(act)
        layers.append(nn.Linear(width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        phi = x * (1.0 - x) * y * (1.0 - y)
        return phi * self.net(xy)


# -----------------------------
# Utilities
# -----------------------------
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def sample_xy(N: int, device, dtype) -> torch.Tensor:
    return torch.rand(N, 2, device=device, dtype=dtype)

def inside_unit_square(xy: torch.Tensor) -> torch.Tensor:
    x = xy[:, 0]
    y = xy[:, 1]
    return (x >= 0.0) & (x <= 1.0) & (y >= 0.0) & (y <= 1.0)

@torch.no_grad()
def eval_dirichlet_extension(model: nn.Module, xy: torch.Tensor) -> torch.Tensor:
    """Outside domain -> 0 (Dirichlet extension). Return (N,1)."""
    mask = inside_unit_square(xy)
    out = torch.zeros(xy.shape[0], 1, device=xy.device, dtype=xy.dtype)
    if mask.any():
        out[mask] = model(xy[mask])
    return out

@torch.no_grad()
def compute_c_scale(device, dtype) -> float:
    """Scale to avoid overflow: approximate max |c(x,0)| on a fine grid."""
    grid_n = 401
    xs = torch.linspace(0.0, 1.0, grid_n, device=device, dtype=dtype)
    ys = torch.linspace(0.0, 1.0, grid_n, device=device, dtype=dtype)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    c0 = c_exact_torch(xy, t=torch.tensor(0.0, device=device, dtype=dtype))
    cmax = torch.max(torch.abs(c0)).item()
    return max(cmax, 1.0)

@torch.no_grad()
def nsl_target_from_prev(prev_model: nn.Module,
                        xk: torch.Tensor,
                        dt: float,
                        u_vec: torch.Tensor,
                        D: float,
                        use_average: bool) -> torch.Tensor:
    """
    2D advection-diffusion NSL target:
      x_adv = xk - u*dt
      x_i = x_adv + sqrt(2 d D dt) v_i, v_i in {+e1,-e1,+e2,-e2}
      target = sum_i prev_model(x_i)  (or average if use_average)
    """
    d = 2
    x_adv = xk - u_vec.to(xk.device, xk.dtype) * dt
    delta = math.sqrt(2.0 * d * D * dt)
    shifts = torch.tensor([[+delta, 0.0],
                           [-delta, 0.0],
                           [0.0, +delta],
                           [0.0, -delta]], device=xk.device, dtype=xk.dtype)

    vals = []
    for s in shifts:
        xi = x_adv + s
        vals.append(eval_dirichlet_extension(prev_model, xi))  # (Nc,1)
    target = torch.stack(vals, dim=0).sum(dim=0)              # (Nc,1)

    if use_average:
        target = target / (2 * d)
    return target

def train_fit_initial(model: nn.Module,
                      cfg: Config,
                      c_scale: float,
                      device,
                      dtype) -> nn.Module:
    """Fit c(x,0) (scaled)."""
    opt = optim.Adam(model.parameters(), lr=cfg.lr)
    t0 = torch.tensor(0.0, device=device, dtype=dtype)

    for ep in range(1, cfg.init_epochs + 1):
        x = sample_xy(cfg.Nc, device, dtype)
        y = (c_exact_torch(x, t0) / c_scale).reshape(-1, 1)
        pred = model(x)
        loss = torch.mean((pred - y) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 200 == 0 or ep == 1:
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
        target = nsl_target_from_prev(prev_model, x, dt, u_vec, D, cfg.use_average)
        pred = new_model(x)
        loss = torch.mean((pred - target) ** 2)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if ep % 200 == 0 or ep == 1:
            print(f"  [step-train] epoch {ep:5d}/{cfg.inner_epochs}  loss={loss.item():.3e}")

    return new_model

@torch.no_grad()
def eval_on_grid(model: nn.Module,
                 t: float,
                 c_scale: float,
                 grid_n: int,
                 device,
                 dtype):
    """Return (exact, pred, abs_err) on grid as numpy arrays of shape (grid_n,grid_n)."""
    xs = torch.linspace(0.0, 1.0, grid_n, device=device, dtype=dtype)
    ys = torch.linspace(0.0, 1.0, grid_n, device=device, dtype=dtype)
    X, Y = torch.meshgrid(xs, ys, indexing="ij")
    xy = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)

    tt = torch.tensor(t, device=device, dtype=dtype)
    exact = (c_exact_torch(xy, tt) / c_scale).reshape(grid_n, grid_n)
    pred = model(xy).reshape(grid_n, grid_n)
    err = torch.abs(pred - exact)
    return exact.cpu().numpy(), pred.cpu().numpy(), err.cpu().numpy()

@torch.no_grad()
def eval_errors(model: nn.Module,
                t: float,
                c_scale: float,
                device,
                dtype,
                grid_n: int = 121):
    """Compute L2 and Linf on a grid."""
    exact, pred, _ = eval_on_grid(model, t, c_scale, grid_n, device, dtype)
    diff = pred - exact
    l2 = float(np.sqrt(np.mean(diff**2)))
    linf = float(np.max(np.abs(diff)))
    return l2, linf


# -----------------------------
# Visualization helpers
# -----------------------------
def init_live_fig(grid_n: int):
    plt.ion()
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    im0 = axes[0].imshow(np.zeros((grid_n, grid_n)), origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    axes[0].set_title("Exact (scaled)")
    plt.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)

    im1 = axes[1].imshow(np.zeros((grid_n, grid_n)), origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    axes[1].set_title("NSL pred (scaled)")
    plt.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)

    im2 = axes[2].imshow(np.zeros((grid_n, grid_n)), origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    axes[2].set_title("|pred-exact| (scaled)")
    plt.colorbar(im2, ax=axes[2], fraction=0.046, pad=0.04)

    fig.tight_layout()
    return fig, (im0, im1, im2)

def update_live_fig(fig, ims, exact, pred, err, t: float):
    im0, im1, im2 = ims
    im0.set_data(exact)
    im1.set_data(pred)
    im2.set_data(err)

    # autoscale each frame (you也可以改成固定vmin/vmax)
    im0.set_clim(vmin=float(np.min(exact)), vmax=float(np.max(exact)))
    im1.set_clim(vmin=float(np.min(pred)),  vmax=float(np.max(pred)))
    im2.set_clim(vmin=float(np.min(err)),   vmax=float(np.max(err)))

    fig.suptitle(f"t = {t:.3f}", y=1.02)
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
    print(f"device={device}, dtype={dtype}")
    print(f"T={cfg.T}, dt={cfg.dt}, steps={nsteps}, Nc={cfg.Nc}")
    print(f"use_average={cfg.use_average} (False => sum over 2d feet)")

    # scale to avoid overflow/ill-conditioning
    c_scale = compute_c_scale(device, dtype)
    # c_scale = 1
    print(f"c_scale ≈ max|c(x,0)| = {c_scale:.3e}")

    # model
    model = MLPDirichlet(depth=cfg.depth, width=cfg.width).to(device=device, dtype=dtype)

    # fit initial condition
    model = train_fit_initial(model, cfg, c_scale, device, dtype)

    # live figure
    fig_live, ims_live = init_live_fig(cfg.grid_n)

    # record for error curve
    times = [0.0]
    l2s, linfs = [], []
    l2, linf = eval_errors(model, 0.0, c_scale, device, dtype)
    l2s.append(l2); linfs.append(linf)
    print(f"[eval] t=0.000  L2={l2:.3e}  Linf={linf:.3e}")

    # optional frames for gif
    frames = []  # list of (exact, pred, err, t)

    # initial plots
    exact, pred, err = eval_on_grid(model, 0.0, c_scale, cfg.grid_n, device, dtype)
    update_live_fig(fig_live, ims_live, exact, pred, err, 0.0)
    if cfg.make_gif:
        frames.append((exact, pred, err, 0.0))

    # time marching
    t = 0.0
    for n in range(nsteps):
        print(f"\n=== NSL step {n+1}/{nsteps}: t={t:.3f} -> {t+cfg.dt:.3f} ===")
        model = train_one_timestep(model, cfg, cfg.dt, U_VEC, D_COEF, device, dtype)
        t += cfg.dt

        l2, linf = eval_errors(model, t, c_scale, device, dtype)
        times.append(t)
        l2s.append(l2)
        linfs.append(linf)
        print(f"[eval] t={t:.3f}  L2={l2:.3e}  Linf={linf:.3e}")

        if (n + 1) % cfg.plot_every == 0 or (n + 1) == nsteps:
            exact, pred, err = eval_on_grid(model, t, c_scale, cfg.grid_n, device, dtype)
            update_live_fig(fig_live, ims_live, exact, pred, err, t)
            if cfg.make_gif:
                frames.append((exact, pred, err, t))

    plt.ioff()

    # error curves
    plt.figure()
    plt.semilogy(times, l2s, label="L2 error (scaled)")
    plt.semilogy(times, linfs, label="Linf error (scaled)")
    plt.xlabel("t")
    plt.ylabel("error")
    plt.legend()
    plt.title("NSL errors vs analytic solution (scaled)")
    plt.tight_layout()
    plt.show()

    # final comparison in a separate figure (static)
    exact, pred, err = eval_on_grid(model, t, c_scale, cfg.grid_n, device, dtype)
    fig2, axes2 = plt.subplots(1, 3, figsize=(13, 4))
    im0 = axes2[0].imshow(exact, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    axes2[0].set_title(f"Exact (t={t:.3f})")
    plt.colorbar(im0, ax=axes2[0], fraction=0.046, pad=0.04)

    im1 = axes2[1].imshow(pred, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    axes2[1].set_title("NSL pred")
    plt.colorbar(im1, ax=axes2[1], fraction=0.046, pad=0.04)

    im2 = axes2[2].imshow(err, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
    axes2[2].set_title("|error|")
    plt.colorbar(im2, ax=axes2[2], fraction=0.046, pad=0.04)

    fig2.tight_layout()
    plt.show()

    # optional GIF export
    if cfg.make_gif and len(frames) > 1:
        try:
            import matplotlib.animation as animation
            from matplotlib.animation import PillowWriter

            fig_gif, axes_gif = plt.subplots(1, 3, figsize=(13, 4))
            ims = []
            for j, title in enumerate(["Exact (scaled)", "NSL pred (scaled)", "|pred-exact| (scaled)"]):
                axes_gif[j].set_title(title)

            # initialize with first frame
            e0, p0, er0, t0 = frames[0]
            imA = axes_gif[0].imshow(e0, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
            imB = axes_gif[1].imshow(p0, origin="lower", extent=[0, 1, 0, 1], aspect="equal")
            imC = axes_gif[2].imshow(er0, origin="lower", extent=[0, 1, 0, 1], aspect="equal")

            for ax in axes_gif:
                ax.set_xlabel("x")
                ax.set_ylabel("y")

            fig_gif.tight_layout()

            def animate(i):
                e, p, er, tt = frames[i]
                imA.set_data(e);  imA.set_clim(vmin=float(np.min(e)),  vmax=float(np.max(e)))
                imB.set_data(p);  imB.set_clim(vmin=float(np.min(p)),  vmax=float(np.max(p)))
                imC.set_data(er); imC.set_clim(vmin=float(np.min(er)), vmax=float(np.max(er)))
                fig_gif.suptitle(f"t = {tt:.3f}", y=1.02)
                return [imA, imB, imC]

            ani = animation.FuncAnimation(fig_gif, animate, frames=len(frames), interval=250, blit=False)
            writer = PillowWriter(fps=cfg.gif_fps)
            ani.save(cfg.gif_path, writer=writer)
            print(f"[gif] saved to: {cfg.gif_path}")
            plt.close(fig_gif)
        except Exception as e:
            print(f"[gif] skipped (need pillow / animation support). Reason: {e}")


if __name__ == "__main__":
    main()
