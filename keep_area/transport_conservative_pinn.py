#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Conservative PINN verification for the 2-D pure transport equation

    c_t + u c_x + v c_y = 0,          (x,y) in the unit disk
    u(x,y) = -omega*y,
    v(x,y) =  omega*x.

The velocity is divergence-free and tangent to the unit-circle boundary.
The exact flow map is a rigid rotation, so det(d Phi / d X) = 1 exactly.

Models
------
vanilla
    Standard scalar PINN: PDE residual + initial condition.

soft_noj
    Scalar PINN + generic Lagrangian flow-map network, using trajectory and
    characteristic-invariance losses, but NO Jacobian-area penalty.  This is
    an ablation model used to isolate the contribution of area conservation.

soft
    Same as soft_noj, plus L_J = ||det(dPhi/dX)-1||^2.

hard
    Scalar PINN + an exactly area-preserving flow-map architecture built as a
    composition of three shears.  No Jacobian penalty is needed.

Presets
-------
auto
    CPU -> cpu preset, CUDA -> high preset.
cpu
    Validated moderate CPU experiment.
high
    Larger research run intended for a GPU / long local run.
quick
    Smoke test only.

Examples
--------
# Automatically choose CPU/GPU-appropriate preset
python transport_conservative_pinn_v2.py

# High-strength experiment
python transport_conservative_pinn_v2.py --preset high --device cuda

# Override individual settings
python transport_conservative_pinn_v2.py --preset cpu --epochs 3000 --n-f 2048
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn


# =============================================================================
# Utilities
# =============================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_dtype(name: str) -> torch.dtype:
    if name == "float64":
        return torch.float64
    if name == "float32":
        return torch.float32
    raise ValueError(name)


def mse(x: torch.Tensor) -> torch.Tensor:
    return torch.mean(x * x)


def grad_scalar(
    y: torch.Tensor,
    x: torch.Tensor,
    create_graph: bool = True,
) -> torch.Tensor:
    return torch.autograd.grad(
        y,
        x,
        grad_outputs=torch.ones_like(y),
        create_graph=create_graph,
        retain_graph=True,
        only_inputs=True,
    )[0]


def sample_disk(
    n: int,
    device: torch.device,
    dtype: torch.dtype,
    radius: float = 1.0,
) -> torch.Tensor:
    """Uniform Monte-Carlo points in a disk."""
    r = radius * torch.sqrt(torch.rand(n, 1, device=device, dtype=dtype))
    th = 2.0 * math.pi * torch.rand(n, 1, device=device, dtype=dtype)
    return torch.cat([r * torch.cos(th), r * torch.sin(th)], dim=1)


# =============================================================================
# Problem definition
# =============================================================================


@dataclass
class Problem:
    omega: float = 1.0
    T: float = math.pi / 2.0
    gaussian_beta: float = 60.0
    center_x: float = 0.35
    center_y: float = 0.0

    def velocity(self, xy: torch.Tensor) -> torch.Tensor:
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        return torch.cat([-self.omega * y, self.omega * x], dim=1)

    def c0(self, xy: torch.Tensor) -> torch.Tensor:
        dx = xy[:, 0:1] - self.center_x
        dy = xy[:, 1:2] - self.center_y
        return torch.exp(-self.gaussian_beta * (dx * dx + dy * dy))

    def exact_flow(self, X: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        th = self.omega * t
        c = torch.cos(th)
        s = torch.sin(th)
        X1 = X[:, 0:1]
        X2 = X[:, 1:2]
        x = c * X1 - s * X2
        y = s * X1 + c * X2
        return torch.cat([x, y], dim=1)

    def exact_scalar(self, xy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # c(x,t) = c0(Phi^{-1}(x,t)).
        th = self.omega * t
        c = torch.cos(th)
        s = torch.sin(th)
        x = xy[:, 0:1]
        y = xy[:, 1:2]
        X = c * x + s * y
        Y = -s * x + c * y
        return self.c0(torch.cat([X, Y], dim=1))


# =============================================================================
# Networks
# =============================================================================


class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, width: int, depth: int):
        super().__init__()
        dims = [in_dim] + [width] * depth + [out_dim]
        layers: List[nn.Module] = []
        for i in range(len(dims) - 2):
            linear = nn.Linear(dims[i], dims[i + 1])
            nn.init.xavier_normal_(linear.weight)
            nn.init.zeros_(linear.bias)
            layers.extend([linear, nn.Tanh()])
        linear = nn.Linear(dims[-2], dims[-1])
        nn.init.xavier_normal_(linear.weight)
        nn.init.zeros_(linear.bias)
        layers.append(linear)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ScalarPINN(nn.Module):
    """Eulerian scalar field c_theta(x,y,t)."""

    def __init__(self, T: float, width: int = 64, depth: int = 4):
        super().__init__()
        self.T = T
        self.mlp = MLP(3, 1, width, depth)

    def forward(self, xy: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(torch.cat([xy, t / self.T], dim=1))


class SoftFlowMap(nn.Module):
    """Generic map Phi(X,t)=X+t*N(X,t); Phi(X,0)=X is exact."""

    def __init__(self, T: float, width: int = 64, depth: int = 4):
        super().__init__()
        self.T = T
        self.mlp = MLP(3, 2, width, depth)

    def forward(self, X: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        z = torch.cat([X, t / self.T], dim=1)
        return X + t * self.mlp(z)


class HardAreaPreservingFlowMap(nn.Module):
    r"""
    Exactly area-preserving composition of three shears:

        x1 = X + t f(Y,t)
        y1 = Y + t g(x1,t)
        x2 = x1 + t h(y1,t)

    Every fixed-time shear has determinant 1.  Therefore the composition has
    det(dPhi/dX)=1 in exact arithmetic; the t factor also gives Phi(X,0)=X.
    """

    def __init__(self, T: float, width: int = 32, depth: int = 3):
        super().__init__()
        self.T = T
        self.f = MLP(2, 1, width, depth)
        self.g = MLP(2, 1, width, depth)
        self.h = MLP(2, 1, width, depth)

    def forward(self, X: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tau = t / self.T
        X0 = X[:, 0:1]
        Y0 = X[:, 1:2]

        fx = self.f(torch.cat([Y0, tau], dim=1))
        x1 = X0 + t * fx

        gy = self.g(torch.cat([x1, tau], dim=1))
        y1 = Y0 + t * gy

        hx = self.h(torch.cat([y1, tau], dim=1))
        x2 = x1 + t * hx
        return torch.cat([x2, y1], dim=1)


# =============================================================================
# Differential residuals
# =============================================================================


def transport_residual(
    scalar: ScalarPINN,
    problem: Problem,
    xy: torch.Tensor,
    t: torch.Tensor,
) -> torch.Tensor:
    xy = xy.requires_grad_(True)
    t = t.requires_grad_(True)
    c = scalar(xy, t)
    dc_dxy = grad_scalar(c, xy, create_graph=True)
    dc_dt = grad_scalar(c, t, create_graph=True)
    vel = problem.velocity(xy)
    return dc_dt + torch.sum(vel * dc_dxy, dim=1, keepdim=True)


def flow_differentials(
    flow: nn.Module,
    X: torch.Tensor,
    t: torch.Tensor,
    create_graph: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    X = X.requires_grad_(True)
    t = t.requires_grad_(True)
    Phi = flow(X, t)

    dphi1_dX = grad_scalar(Phi[:, 0:1], X, create_graph)
    dphi2_dX = grad_scalar(Phi[:, 1:2], X, create_graph)
    dphi1_dt = grad_scalar(Phi[:, 0:1], t, create_graph)
    dphi2_dt = grad_scalar(Phi[:, 1:2], t, create_graph)

    J = (
        dphi1_dX[:, 0:1] * dphi2_dX[:, 1:2]
        - dphi1_dX[:, 1:2] * dphi2_dX[:, 0:1]
    )
    Phi_t = torch.cat([dphi1_dt, dphi2_dt], dim=1)
    return Phi, Phi_t, J


# =============================================================================
# Training
# =============================================================================


@dataclass
class TrainConfig:
    epochs: int
    n_f: int
    n_ic: int
    n_lag: int
    lr: float
    lambda_ic: float
    lambda_traj: float
    lambda_lag: float
    lambda_j: float
    print_every: int
    grad_clip: float


def train_one(
    mode: str,
    problem: Problem,
    cfg: TrainConfig,
    device: torch.device,
    dtype: torch.dtype,
    width: int,
    depth: int,
    seed: int,
) -> Tuple[ScalarPINN, Optional[nn.Module], Dict[str, List[float]]]:
    # The same seed gives soft and soft_noj identical initialization/sampling,
    # making their Jacobian-penalty ablation especially clean.
    set_seed(seed)
    scalar = ScalarPINN(problem.T, width, depth).to(device=device, dtype=dtype)

    flow: Optional[nn.Module] = None
    if mode in ("soft_noj", "soft"):
        flow = SoftFlowMap(problem.T, width, depth).to(device=device, dtype=dtype)
    elif mode == "hard":
        flow = HardAreaPreservingFlowMap(
            problem.T,
            max(16, width // 2),
            max(2, depth - 1),
        ).to(device=device, dtype=dtype)
    elif mode != "vanilla":
        raise ValueError(f"Unknown mode: {mode}")

    params = list(scalar.parameters())
    if flow is not None:
        params += list(flow.parameters())
    opt = torch.optim.Adam(params, lr=cfg.lr)

    hist: Dict[str, List[float]] = {
        k: [] for k in ["total", "pde", "ic", "traj", "lag", "jac"]
    }
    t_start = time.time()

    for ep in range(1, cfg.epochs + 1):
        opt.zero_grad(set_to_none=True)

        # Eulerian PDE points, resampled every epoch.
        xy_f = sample_disk(cfg.n_f, device, dtype)
        t_f = problem.T * torch.rand(cfg.n_f, 1, device=device, dtype=dtype)
        L_pde = mse(transport_residual(scalar, problem, xy_f, t_f))

        # Initial condition points.
        xy0 = sample_disk(cfg.n_ic, device, dtype)
        t0 = torch.zeros(cfg.n_ic, 1, device=device, dtype=dtype)
        L_ic = mse(scalar(xy0, t0) - problem.c0(xy0))

        L_traj = torch.zeros((), device=device, dtype=dtype)
        L_lag = torch.zeros((), device=device, dtype=dtype)
        L_j = torch.zeros((), device=device, dtype=dtype)

        if flow is not None:
            X = sample_disk(cfg.n_lag, device, dtype).requires_grad_(True)
            t_lag = (
                problem.T
                * torch.rand(cfg.n_lag, 1, device=device, dtype=dtype)
            ).requires_grad_(True)

            Phi, Phi_t, J = flow_differentials(flow, X, t_lag, True)
            L_traj = mse(Phi_t - problem.velocity(Phi))
            L_lag = mse(scalar(Phi, t_lag) - problem.c0(X))

            if mode == "soft":
                L_j = mse(J - 1.0)

        loss = (
            L_pde
            + cfg.lambda_ic * L_ic
            + cfg.lambda_traj * L_traj
            + cfg.lambda_lag * L_lag
            + cfg.lambda_j * L_j
        )
        loss.backward()

        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
        opt.step()

        values = {
            "total": loss,
            "pde": L_pde,
            "ic": L_ic,
            "traj": L_traj,
            "lag": L_lag,
            "jac": L_j,
        }
        for key, value in values.items():
            hist[key].append(float(value.detach().cpu()))

        if ep == 1 or ep % cfg.print_every == 0 or ep == cfg.epochs:
            msg = (
                f"[{mode:8s}] epoch {ep:6d}/{cfg.epochs} "
                f"loss={hist['total'][-1]:.3e} "
                f"pde={hist['pde'][-1]:.3e} "
                f"ic={hist['ic'][-1]:.3e}"
            )
            if flow is not None:
                msg += (
                    f" traj={hist['traj'][-1]:.3e}"
                    f" lag={hist['lag'][-1]:.3e}"
                )
                if mode == "soft":
                    msg += f" J={hist['jac'][-1]:.3e}"
            msg += f" elapsed={time.time() - t_start:.1f}s"
            print(msg, flush=True)

    return scalar, flow, hist


# =============================================================================
# Evaluation
# =============================================================================


def scalar_metrics(
    scalar: ScalarPINN,
    problem: Problem,
    device: torch.device,
    dtype: torch.dtype,
    n_eval: int,
    n_pde_eval: int,
) -> Dict[str, float]:
    scalar.eval()

    with torch.no_grad():
        xy = sample_disk(n_eval, device, dtype)
        tT = torch.full((n_eval, 1), problem.T, device=device, dtype=dtype)
        t0 = torch.zeros((n_eval, 1), device=device, dtype=dtype)

        pred = scalar(xy, tT)
        exact = problem.exact_scalar(xy, tT)
        diff = pred - exact

        rel_l2 = torch.linalg.norm(diff) / torch.linalg.norm(exact)
        max_abs = torch.max(torch.abs(diff))

        pred_mass_T = torch.mean(pred)
        exact_mass_T = torch.mean(exact)
        pred_mass_0 = torch.mean(scalar(xy, t0))
        mass_rel_exact = torch.abs(pred_mass_T - exact_mass_T) / (
            torch.abs(exact_mass_T) + 1e-12
        )
        mass_drift = torch.abs(pred_mass_T - pred_mass_0) / (
            torch.abs(pred_mass_0) + 1e-12
        )

    # PDE residual requires AD; keep this sample count separately controllable.
    xy_r = sample_disk(n_pde_eval, device, dtype)
    tr = problem.T * torch.rand(n_pde_eval, 1, device=device, dtype=dtype)
    r = transport_residual(scalar, problem, xy_r, tr)
    pde_rms = torch.sqrt(torch.mean(r.detach() ** 2))

    return {
        "scalar_rel_l2": float(rel_l2.cpu()),
        "scalar_max_abs": float(max_abs.cpu()),
        "pde_rms": float(pde_rms.cpu()),
        "mass_rel_exact": float(mass_rel_exact.cpu()),
        "mass_drift": float(mass_drift.cpu()),
    }


def finite_cell_area_metrics(
    flow: nn.Module,
    problem: Problem,
    device: torch.device,
    dtype: torch.dtype,
    n_nodes: int = 17,
    extent: float = 0.70,
) -> Tuple[float, float]:
    """Straight-sided quadrilateral area drift at t=T."""
    xs = torch.linspace(-extent, extent, n_nodes, device=device, dtype=dtype)
    ys = torch.linspace(-extent, extent, n_nodes, device=device, dtype=dtype)
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    pts = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    t = torch.full((pts.shape[0], 1), problem.T, device=device, dtype=dtype)

    with torch.no_grad():
        q = flow(pts, t).reshape(n_nodes, n_nodes, 2).cpu().numpy()

    h = 2.0 * extent / (n_nodes - 1)
    A0 = h * h
    drifts: List[float] = []

    for j in range(n_nodes - 1):
        for i in range(n_nodes - 1):
            poly = np.array(
                [q[j, i], q[j, i + 1], q[j + 1, i + 1], q[j + 1, i]]
            )
            x = poly[:, 0]
            y = poly[:, 1]
            area = 0.5 * abs(
                np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))
            )
            drifts.append(abs(area / A0 - 1.0))

    d = np.asarray(drifts)
    return float(d.mean()), float(d.max())


def flow_metrics(
    flow: nn.Module,
    problem: Problem,
    device: torch.device,
    dtype: torch.dtype,
    n_eval: int,
    area_nodes: int,
) -> Dict[str, float]:
    flow.eval()

    X = sample_disk(n_eval, device, dtype).requires_grad_(True)
    t = (problem.T * torch.rand(n_eval, 1, device=device, dtype=dtype)).requires_grad_(
        True
    )

    Phi, Phi_t, J = flow_differentials(flow, X, t, create_graph=False)
    with torch.no_grad():
        exact_phi = problem.exact_flow(X, t)
        flow_rel_l2 = torch.linalg.norm(Phi - exact_phi) / torch.linalg.norm(exact_phi)
        traj_rms = torch.sqrt(torch.mean((Phi_t - problem.velocity(Phi)) ** 2))
        jac_abs = torch.abs(J - 1.0)

    area_mean, area_max = finite_cell_area_metrics(
        flow, problem, device, dtype, n_nodes=area_nodes
    )

    return {
        "flow_rel_l2": float(flow_rel_l2.cpu()),
        "traj_rms": float(traj_rms.cpu()),
        "jac_mean_abs": float(torch.mean(jac_abs).cpu()),
        "jac_max_abs": float(torch.max(jac_abs).cpu()),
        "cell_area_mean_abs": area_mean,
        "cell_area_max_abs": area_max,
    }


# =============================================================================
# Plots
# =============================================================================


def plot_history(hist: Dict[str, List[float]], mode: str, outdir: Path) -> None:
    plt.figure(figsize=(7, 5))
    for key in ["total", "pde", "ic", "traj", "lag", "jac"]:
        arr = np.asarray(hist[key])
        if np.any(arr > 0):
            plt.semilogy(np.maximum(arr, 1e-20), label=key)
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.title(f"Training losses: {mode}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(outdir / f"loss_{mode}.png", dpi=180)
    plt.close()


def plot_scalar(
    scalar: ScalarPINN,
    problem: Problem,
    mode: str,
    outdir: Path,
    device: torch.device,
    dtype: torch.dtype,
    n: int,
) -> None:
    xs = np.linspace(-1.0, 1.0, n)
    ys = np.linspace(-1.0, 1.0, n)
    Xg, Yg = np.meshgrid(xs, ys)
    mask = Xg**2 + Yg**2 <= 1.0

    xy = torch.tensor(
        np.stack([Xg.ravel(), Yg.ravel()], axis=1),
        device=device,
        dtype=dtype,
    )
    t = torch.full((xy.shape[0], 1), problem.T, device=device, dtype=dtype)

    with torch.no_grad():
        pred = scalar(xy, t).cpu().numpy().reshape(n, n)
        exact = problem.exact_scalar(xy, t).cpu().numpy().reshape(n, n)

    err = np.abs(pred - exact)
    pred[~mask] = np.nan
    exact[~mask] = np.nan
    err[~mask] = np.nan
    vmax = np.nanmax(exact)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    axes[0].imshow(exact, origin="lower", extent=[-1, 1, -1, 1], vmin=0, vmax=vmax)
    im1 = axes[1].imshow(
        pred, origin="lower", extent=[-1, 1, -1, 1], vmin=0, vmax=vmax
    )
    im2 = axes[2].imshow(err, origin="lower", extent=[-1, 1, -1, 1])

    axes[0].set_title("Exact c(x,T)")
    axes[1].set_title(f"{mode}: predicted")
    axes[2].set_title("Absolute error")
    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.colorbar(im1, ax=axes[:2], shrink=0.82)
    fig.colorbar(im2, ax=axes[2], shrink=0.82)
    fig.suptitle(f"Pure transport at T={problem.T:.3f}")
    fig.subplots_adjust(wspace=0.28, top=0.86, right=0.94)
    fig.savefig(outdir / f"scalar_{mode}.png", dpi=180)
    plt.close(fig)


def plot_mesh(
    flow: nn.Module,
    problem: Problem,
    mode: str,
    outdir: Path,
    device: torch.device,
    dtype: torch.dtype,
    n_lines: int = 11,
    n_points: int = 121,
    extent: float = 0.70,
) -> None:
    vals = np.linspace(-extent, extent, n_lines)
    s = np.linspace(-extent, extent, n_points)
    plt.figure(figsize=(6, 6))

    for fixed in vals:
        for orientation in (0, 1):
            if orientation == 0:
                pts_np = np.stack([s, np.full_like(s, fixed)], axis=1)
            else:
                pts_np = np.stack([np.full_like(s, fixed), s], axis=1)

            pts = torch.tensor(pts_np, device=device, dtype=dtype)
            t = torch.full((n_points, 1), problem.T, device=device, dtype=dtype)
            with torch.no_grad():
                pred = flow(pts, t).cpu().numpy()
                exact = problem.exact_flow(pts, t).cpu().numpy()

            plt.plot(exact[:, 0], exact[:, 1], "--", linewidth=0.8, alpha=0.55)
            plt.plot(pred[:, 0], pred[:, 1], linewidth=1.0)

    th = np.linspace(0, 2 * np.pi, 400)
    plt.plot(np.cos(th), np.sin(th), linewidth=1.0)
    plt.axis("equal")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Material mesh at T: {mode}\nsolid=predicted, dashed=exact")
    plt.tight_layout()
    plt.savefig(outdir / f"mesh_{mode}.png", dpi=180)
    plt.close()


# =============================================================================
# Presets / CLI
# =============================================================================


PRESETS = {
    # Small execution check only.
    "quick": {
        "epochs": 100,
        "n_f": 256,
        "n_ic": 128,
        "n_lag": 128,
        "width": 48,
        "depth": 3,
        "n_eval": 2000,
        "n_pde_eval": 1000,
        "n_flow_eval": 1000,
        "plot_n": 101,
        "area_nodes": 17,
    },
    # This is the configuration validated in the CPU environment here.
    "cpu": {
        "epochs": 1500,
        "n_f": 1024,
        "n_ic": 512,
        "n_lag": 512,
        "width": 64,
        "depth": 4,
        "n_eval": 5000,
        "n_pde_eval": 2000,
        "n_flow_eval": 2000,
        "plot_n": 151,
        "area_nodes": 17,
    },
    # Stronger than the original 3000 / 2048 / 512 / 1024 setup.
    # Intended for CUDA or a longer local CPU run.
    "high": {
        "epochs": 5000,
        "n_f": 4096,
        "n_ic": 1024,
        "n_lag": 2048,
        "width": 96,
        "depth": 5,
        "n_eval": 30000,
        "n_pde_eval": 10000,
        "n_flow_eval": 10000,
        "plot_n": 201,
        "area_nodes": 33,
    },
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Conservative PINN for 2-D pure transport"
    )
    p.add_argument(
        "--models",
        nargs="+",
        choices=["vanilla", "soft_noj", "soft", "hard"],
        default=["vanilla", "soft_noj", "soft", "hard"],
    )
    p.add_argument("--preset", choices=["auto", "quick", "cpu", "high"], default="auto")

    # None means: take value from the selected preset.
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--n-f", type=int, default=None)
    p.add_argument("--n-ic", type=int, default=None)
    p.add_argument("--n-lag", type=int, default=None)
    p.add_argument("--width", type=int, default=None)
    p.add_argument("--depth", type=int, default=None)
    p.add_argument("--n-eval", type=int, default=None)
    p.add_argument("--n-pde-eval", type=int, default=None)
    p.add_argument("--n-flow-eval", type=int, default=None)
    p.add_argument("--plot-n", type=int, default=None)
    p.add_argument("--area-nodes", type=int, default=None)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda-ic", type=float, default=10.0)
    p.add_argument("--lambda-traj", type=float, default=1.0)
    p.add_argument("--lambda-lag", type=float, default=2.0)
    p.add_argument("--lambda-j", type=float, default=1.0)
    p.add_argument("--grad-clip", type=float, default=10.0)
    p.add_argument("--T", type=float, default=math.pi / 2.0)
    p.add_argument("--omega", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--print-every", type=int, default=250)
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--outdir", type=str, default="results_transport_pinn_v2")
    return p.parse_args()


def choose_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested but CUDA is unavailable")
        return torch.device("cuda")
    if name == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def apply_preset(args: argparse.Namespace, device: torch.device) -> argparse.Namespace:
    preset_name = args.preset
    if preset_name == "auto":
        preset_name = "high" if device.type == "cuda" else "cpu"
    preset = PRESETS[preset_name]

    mapping = {
        "epochs": "epochs",
        "n_f": "n_f",
        "n_ic": "n_ic",
        "n_lag": "n_lag",
        "width": "width",
        "depth": "depth",
        "n_eval": "n_eval",
        "n_pde_eval": "n_pde_eval",
        "n_flow_eval": "n_flow_eval",
        "plot_n": "plot_n",
        "area_nodes": "area_nodes",
    }
    for attr, key in mapping.items():
        if getattr(args, attr) is None:
            setattr(args, attr, preset[key])

    args.resolved_preset = preset_name
    return args


# =============================================================================
# Main
# =============================================================================


def main() -> None:
    args = parse_args()
    dtype = select_dtype(args.dtype)
    device = choose_device(args.device)
    args = apply_preset(args, device)

    set_seed(args.seed)
    problem = Problem(omega=args.omega, T=args.T)
    cfg = TrainConfig(
        epochs=args.epochs,
        n_f=args.n_f,
        n_ic=args.n_ic,
        n_lag=args.n_lag,
        lr=args.lr,
        lambda_ic=args.lambda_ic,
        lambda_traj=args.lambda_traj,
        lambda_lag=args.lambda_lag,
        lambda_j=args.lambda_j,
        print_every=args.print_every,
        grad_clip=args.grad_clip,
    )

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 88)
    print("2-D pure transport: conservative PINN verification v2")
    print(
        f"device={device}, dtype={dtype}, preset={args.resolved_preset}, "
        f"T={problem.T:.6f}, omega={problem.omega}"
    )
    print(f"models={args.models}")
    print(
        f"epochs={args.epochs}, n_f={args.n_f}, n_ic={args.n_ic}, "
        f"n_lag={args.n_lag}, width={args.width}, depth={args.depth}"
    )
    print(
        f"eval: scalar={args.n_eval}, pde={args.n_pde_eval}, "
        f"flow={args.n_flow_eval}, area_nodes={args.area_nodes}"
    )
    print("=" * 88)

    all_metrics: Dict[str, Dict[str, float]] = {}

    for mode in args.models:
        # Use the same base seed across models.  In particular soft_noj and soft
        # then start from identical scalar/flow parameters and identical sample
        # sequences; their only intended difference is the J penalty.
        scalar, flow, hist = train_one(
            mode,
            problem,
            cfg,
            device,
            dtype,
            args.width,
            args.depth,
            args.seed,
        )

        metrics = scalar_metrics(
            scalar,
            problem,
            device,
            dtype,
            n_eval=args.n_eval,
            n_pde_eval=args.n_pde_eval,
        )
        if flow is not None:
            metrics.update(
                flow_metrics(
                    flow,
                    problem,
                    device,
                    dtype,
                    n_eval=args.n_flow_eval,
                    area_nodes=args.area_nodes,
                )
            )
        all_metrics[mode] = metrics

        plot_history(hist, mode, outdir)
        plot_scalar(
            scalar,
            problem,
            mode,
            outdir,
            device,
            dtype,
            n=args.plot_n,
        )
        if flow is not None:
            plot_mesh(flow, problem, mode, outdir, device, dtype)

        torch.save(scalar.state_dict(), outdir / f"scalar_{mode}.pt")
        if flow is not None:
            torch.save(flow.state_dict(), outdir / f"flow_{mode}.pt")

    metric_names: List[str] = []
    for mode in args.models:
        for key in all_metrics[mode].keys():
            if key not in metric_names:
                metric_names.append(key)

    with open(outdir / "metrics.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["model"] + metric_names)
        for mode in args.models:
            writer.writerow(
                [mode] + [all_metrics[mode].get(k, "") for k in metric_names]
            )

    # Save the resolved run parameters too.
    with open(outdir / "run_config.txt", "w", encoding="utf-8") as f:
        for key, value in sorted(vars(args).items()):
            f.write(f"{key}={value}\n")

    print("\n" + "=" * 88)
    print("Final metrics")
    print("=" * 88)
    for mode in args.models:
        print(f"\n[{mode}]")
        for key, val in all_metrics[mode].items():
            print(f"  {key:24s}: {val:.6e}")

    print(f"\nSaved results to: {outdir.resolve()}")


if __name__ == "__main__":
    main()
