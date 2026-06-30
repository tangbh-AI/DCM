"""
compare_p_u.py

Comparative numerical experiment: Multi-Scale PINN + AD vs mVEM for Darcy flow,
both followed by identical DCM (Deep Characteristic Method) + VEM
concentration transport.

Compares two Darcy solvers under anisotropic permeability K = diag(kx, ky):

  Method A (Multi-Scale PINN + AD):
    MultiScalePINN learns (u, v, p) simultaneously via PDE residuals
    with Scale-PINN sequential correction  →  DCM+VEM for concentration.

  Method B (mVEM):
    Mixed VEM simultaneously solves for p and u  →  DCM+VEM for concentration.

Manufactured solution satisfies the true Darcy law u = -(K/mu) grad(p).
The concentration transport (DCM + VEM diffusion) is identical for both methods.

Dependencies: numpy, scipy, matplotlib, torch, tqdm (optional)
"""

from __future__ import annotations

import os
import sys
import copy
import math
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.sparse.linalg import factorized

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Add DCM root to sys.path
_dcm_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _dcm_root)

# ---- Model library imports ------------------------------------------------
from model.neural_network import MultiScalePINN, ScalePINNWrapper, NCMNet
from model.fem.vem_core import make_quad_mesh, build_mesh_data, MeshData, integral_polygon
from model.fem.mvem_solver import (
    ProblemData,
    DarcyResult,
    solve_darcy_mixed_vem,
    projected_velocity_at_cell_centers,
    cell_center_sampler,
    departure_points_rk4,
)
from model.fem.vem_concentration import (
    assemble_scalar_vem,
    concentration_error,
    ScalarVEM,
)

# ---- Optional progress bar --------------------------------------------------
try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []


# ==========================================================================
# 1. Configuration
# ==========================================================================

@dataclass
class ExpConfig:
    """Experiment configuration for Multi-Scale PINN+AD vs mVEM comparison."""

    # Domain
    L: float = 1.0
    nx: int = 20          # mesh elements per direction (quad mesh)
    ny: int = 20

    # Darcy parameters — moderate anisotropy for quick testing
    kappa_x: float = 1.0
    kappa_y: float = 10000.0
    mu: float = 1.0

    # Transport parameters
    D: float = 1e-2        # diffusion coefficient
    dt: float = 0.01       # time step
    T_end: float = 1     # final simulation time
    phi: float = 1.0        # porosity

    # Multi-Scale PINN (Method A) — train (u,v,p) simultaneously
    pinn_scales: Tuple[float, ...] = (2.0, 8.0, 32.0, 100.0)
    pinn_sub_hidden: int = 32
    pinn_sub_output: int = 30
    pinn_combiner_hidden: int = 128
    pinn_epochs: int = 20000
    pinn_lr: float = 5e-4
    pinn_interior_pts: int = 20000
    pinn_boundary_pts: int = 1600      # 200 per side
    pinn_tau_sc: float = 0.8          # Scale-PINN relaxation time

    # DCM network (shared by both methods for concentration transport)
    dcm_hidden: int = 100
    dcm_depth: int = 4
    dcm_lr: float = 5e-4
    dcm_epochs_init: int = 20000
    dcm_epochs_adv: int = 15000
    dcm_epochs_sync: int = 200

    # Output
    output_dir: str = "outputs/compare_p_u"
    seed: int = 42

    # Hardware
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


# ==========================================================================
# 2. Manufactured solution
# ==========================================================================
# Exact solution satisfying:
#   u = -(kappa_x/mu) * dp/dx
#   v = -(kappa_y/mu) * dp/dy
#   div(u) = f
# on domain [0, L]^2.

def exact_p_np(x, y, cfg: ExpConfig):
    """Exact pressure p(x,y)."""
    return np.sin(np.pi * x / cfg.L) * np.sin(np.pi * y / cfg.L)


def exact_u_np(x, y, cfg: ExpConfig):
    """Exact Darcy velocity u-component."""
    return -(cfg.kappa_x / cfg.mu) * (np.pi / cfg.L) * \
           np.cos(np.pi * x / cfg.L) * np.sin(np.pi * y / cfg.L)


def exact_v_np(x, y, cfg: ExpConfig):
    """Exact Darcy velocity v-component."""
    return -(cfg.kappa_y / cfg.mu) * (np.pi / cfg.L) * \
           np.sin(np.pi * x / cfg.L) * np.cos(np.pi * y / cfg.L)


def exact_c_np(t, x, y, cfg: ExpConfig):
    """Exact concentration c(x,y,t)."""
    return np.exp(-t) * np.cos(np.pi * x / cfg.L) * np.cos(np.pi * y / cfg.L) + 2.0


def source_f_np(x, y, cfg: ExpConfig):
    """Darcy source: f = -div((K/mu) grad p)."""
    return (np.pi / cfg.L) ** 2 * (cfg.kappa_x / cfg.mu + cfg.kappa_y / cfg.mu) * \
           np.sin(np.pi * x / cfg.L) * np.sin(np.pi * y / cfg.L)


def source_S_np(t, x, y, cfg: ExpConfig):
    """
    Transport source: c_t + u·∇c - D·Δc = S
    with u, v being the exact Darcy velocities.
    """
    L = cfg.L; D = cfg.D
    exp_t = np.exp(-t)
    cosx = np.cos(np.pi * x / L); cosy = np.cos(np.pi * y / L)
    sinx = np.sin(np.pi * x / L); siny = np.sin(np.pi * y / L)

    c_t = -exp_t * cosx * cosy
    c_x = -(np.pi / L) * exp_t * sinx * cosy
    c_y = -(np.pi / L) * exp_t * cosx * siny
    c_xx = -(np.pi / L) ** 2 * exp_t * cosx * cosy
    c_yy = -(np.pi / L) ** 2 * exp_t * cosx * cosy

    u = exact_u_np(x, y, cfg)
    v = exact_v_np(x, y, cfg)
    return c_t + u * c_x + v * c_y - D * (c_xx + c_yy)


# ==========================================================================
# 3. Mesh construction
# ==========================================================================

def build_mesh(cfg: ExpConfig) -> MeshData:
    """Build the shared structured quad mesh for both methods."""
    node, elem = make_quad_mesh(cfg.nx, cfg.ny, L=cfg.L)
    return build_mesh_data(node, elem)


# ==========================================================================
# 4. Method A: Multi-Scale PINN for (u, v, p) simultaneously
# ==========================================================================

def _generate_pinn_training_points(cfg: ExpConfig, device: torch.device):
    """Generate interior and boundary training points for Multi-Scale PINN."""
    L = cfg.L
    rng = np.random.RandomState(cfg.seed)

    # Interior: uniform random
    interior_np = rng.rand(cfg.pinn_interior_pts, 2).astype(np.float32) * L
    interior = torch.from_numpy(interior_np).to(device)

    # Boundary points — all four sides
    pts_per_side = cfg.pinn_boundary_pts // 4
    ones = np.ones(pts_per_side, dtype=np.float32)
    rand = rng.rand(pts_per_side).astype(np.float32) * L

    bc_np = np.vstack([
        np.column_stack([rand, np.zeros(pts_per_side, dtype=np.float32)]),    # y=0 (bottom)
        np.column_stack([rand, ones * L]),                                    # y=L (top)
        np.column_stack([np.zeros(pts_per_side, dtype=np.float32), rand]),    # x=0 (left)
        np.column_stack([ones * L, rand]),                                    # x=L (right)
    ])
    bc = torch.from_numpy(bc_np).to(device)

    # Exact (u, v, p) on boundary
    bc_u = torch.from_numpy(
        exact_u_np(bc_np[:, 0], bc_np[:, 1], cfg).astype(np.float32)
    ).view(-1, 1).to(device)
    bc_v = torch.from_numpy(
        exact_v_np(bc_np[:, 0], bc_np[:, 1], cfg).astype(np.float32)
    ).view(-1, 1).to(device)
    bc_p = torch.from_numpy(
        exact_p_np(bc_np[:, 0], bc_np[:, 1], cfg).astype(np.float32)
    ).view(-1, 1).to(device)

    # Pre-compute source f on interior points
    f_interior = torch.from_numpy(
        source_f_np(interior_np[:, 0], interior_np[:, 1], cfg).astype(np.float32)
    ).view(-1, 1).to(device)

    return interior, bc, bc_u, bc_v, bc_p, f_interior


def train_multiscale_pinn(cfg: ExpConfig, device: torch.device):
    """
    Train a MultiScalePINN to learn (u, v, p) simultaneously.

    The network directly outputs (u, v, p). Loss consists of:
      - BC loss: MSE(u, v, p) on boundary points vs exact solution
      - PDE loss: Darcy momentum + continuity residuals on interior points
      - Scale-PINN sequential correction for training stability

    Returns
    -------
    pinn : MultiScalePINN (trained, in eval mode)
    wrapper : ScalePINNWrapper
    loss_history : list of (epoch, bc_loss, pde_loss)
    """
    pinn = MultiScalePINN(
        scales=cfg.pinn_scales,
        sub_hidden=cfg.pinn_sub_hidden,
        sub_output=cfg.pinn_sub_output,
        combiner_hidden=cfg.pinn_combiner_hidden,
        n_outputs=3,  # (u, v, p)
    ).to(device)

    wrapper = ScalePINNWrapper(pinn, tau=cfg.pinn_tau_sc)
    optimizer = optim.Adam(pinn.parameters(), lr=cfg.pinn_lr)

    interior, bc, bc_u, bc_v, bc_p, f_interior = \
        _generate_pinn_training_points(cfg, device)

    kx_over_mu = cfg.kappa_x / cfg.mu
    ky_over_mu = cfg.kappa_y / cfg.mu

    loss_history = []
    n_params = pinn.get_num_parameters()

    print(f"  Training Multi-Scale PINN ({cfg.pinn_epochs} epochs, lr={cfg.pinn_lr})...")
    print(f"    Scales: {cfg.pinn_scales}, Params: {n_params}")
    print(f"    Interior: {interior.shape[0]}, Boundary: {bc.shape[0]}")
    print(f"    Darcy: kx={cfg.kappa_x}, ky={cfg.kappa_y}, mu={cfg.mu}")

    for epoch in tqdm(range(cfg.pinn_epochs), desc="  PINN training"):
        optimizer.zero_grad()

        # ---- Boundary loss — supervise (u, v, p) on all boundaries ----
        pred_bc = pinn(bc)
        u_bc_pred, v_bc_pred, p_bc_pred = \
            pred_bc[:, 0:1], pred_bc[:, 1:2], pred_bc[:, 2:3]
        loss_bc = (
            torch.mean((u_bc_pred - bc_u) ** 2) +
            torch.mean((v_bc_pred - bc_v) ** 2) +
            torch.mean((p_bc_pred - bc_p) ** 2)
        )

        # ---- PDE residual on interior ----
        interior_clone = interior.clone().detach().requires_grad_(True)
        pred_f = pinn(interior_clone)
        u_f, v_f, p_f = pred_f[:, 0:1], pred_f[:, 1:2], pred_f[:, 2:3]

        # Compute derivatives via AD
        du_dxy = torch.autograd.grad(
            u_f, interior_clone,
            grad_outputs=torch.ones_like(u_f), create_graph=True,
        )[0]
        dv_dxy = torch.autograd.grad(
            v_f, interior_clone,
            grad_outputs=torch.ones_like(v_f), create_graph=True,
        )[0]
        dp_dxy = torch.autograd.grad(
            p_f, interior_clone,
            grad_outputs=torch.ones_like(p_f), create_graph=True,
        )[0]

        du_dx, dv_dy = du_dxy[:, 0:1], dv_dxy[:, 1:2]
        dp_dx, dp_dy = dp_dxy[:, 0:1], dp_dxy[:, 1:2]

        # Darcy momentum: u + (K/mu) * grad(p) = 0
        res_u = u_f + kx_over_mu * dp_dx
        res_v = v_f + ky_over_mu * dp_dy
        # Continuity: div(u) = f
        res_mass = du_dx + dv_dy - f_interior

        # Scale-PINN sequential correction
        S_u, S_v, S_p = wrapper.compute_correction(u_f, v_f, p_f)

        loss_pde = torch.mean(
            (res_u + S_u) ** 2 +
            (res_v + S_v) ** 2 +
            (res_mass + S_p) ** 2
        )

        loss = 10.0 * loss_bc + loss_pde
        loss.backward()
        optimizer.step()

        # Update Scale-PINN previous values
        wrapper.update_previous(u_f, v_f, p_f)

        if (epoch + 1) % max(1, cfg.pinn_epochs // 20) == 0 or epoch == 0:
            loss_history.append((epoch + 1, float(loss_bc.detach()), float(loss_pde.detach())))

    pinn.eval()
    return pinn, wrapper, loss_history


def evaluate_pinn_fields(
    pinn: MultiScalePINN,
    points_np: np.ndarray,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluate MultiScalePINN at arbitrary points to get (u, v, p).

    Returns
    -------
    u_vals : ndarray (N,)
    v_vals : ndarray (N,)
    p_vals : ndarray (N,)
    """
    points_t = torch.from_numpy(points_np.astype(np.float32)).to(device)
    with torch.no_grad():
        pred = pinn(points_t)
    u_vals = pred[:, 0].cpu().numpy().reshape(-1)
    v_vals = pred[:, 1].cpu().numpy().reshape(-1)
    p_vals = pred[:, 2].cpu().numpy().reshape(-1)
    return u_vals, v_vals, p_vals


# ==========================================================================
# 5. Method B:  Mixed VEM for Darcy (p and u simultaneously)
# ==========================================================================

def build_mvem_problem(cfg: ExpConfig) -> ProblemData:
    """Construct a ProblemData for the manufactured Darcy solution."""

    K_const = np.array([[cfg.kappa_x, 0.0], [0.0, cfg.kappa_y]])
    K_inv_const = np.linalg.inv(K_const)

    def K_fun(pts):
        pts = np.atleast_2d(pts)
        return np.broadcast_to(K_const, (pts.shape[0], 2, 2)).copy()

    def K_inv_fun(pts):
        pts = np.atleast_2d(pts)
        return np.broadcast_to(K_inv_const, (pts.shape[0], 2, 2)).copy()

    def div_u(pts):
        pts = np.atleast_2d(pts)
        return source_f_np(pts[:, 0], pts[:, 1], cfg)

    def g_f(pts):
        # Homogeneous: g_f = 0 → K^{-1}u + grad p = 0
        return np.zeros((np.atleast_2d(pts).shape[0], 2))

    def boundary_flux(pts):
        pts = np.atleast_2d(pts)
        u_vals = np.column_stack([
            exact_u_np(pts[:, 0], pts[:, 1], cfg),
            exact_v_np(pts[:, 0], pts[:, 1], cfg),
        ])
        x, y = pts[:, 0], pts[:, 1]
        out = np.zeros(pts.shape[0])
        tol = cfg.L * 1e-12
        out[np.abs(x) <= tol] = -u_vals[np.abs(x) <= tol, 0]
        out[np.abs(x - cfg.L) <= tol] = u_vals[np.abs(x - cfg.L) <= tol, 0]
        out[np.abs(y) <= tol] = -u_vals[np.abs(y) <= tol, 1]
        out[np.abs(y - cfg.L) <= tol] = u_vals[np.abs(y - cfg.L) <= tol, 1]
        return out

    pde = ProblemData(
        K_fun=K_fun,
        K_inv_fun=K_inv_fun,
        div_u=div_u,
        g_f=g_f,
        boundary_flux=boundary_flux,
        c_initial=lambda pts: exact_c_np(0.0, pts[:, 0], pts[:, 1], cfg),
        c_inlet=lambda pts, t: exact_c_np(t, pts[:, 0], pts[:, 1], cfg),
        c_source=lambda pts, t: source_S_np(t, pts[:, 0], pts[:, 1], cfg),
        source_is_zero=False,
        phi=cfg.phi,
        d_m=cfg.D,
        L=cfg.L,
    )
    # Attach exact solutions for error checking
    pde.u_exact = lambda pts: np.column_stack([
        exact_u_np(pts[:, 0], pts[:, 1], cfg),
        exact_v_np(pts[:, 0], pts[:, 1], cfg),
    ])
    pde.p_exact = lambda pts: exact_p_np(pts[:, 0], pts[:, 1], cfg)
    return pde


def solve_darcy_mvem_wrapper(mesh: MeshData, pde: ProblemData):
    """Wrapper: solve mVEM Darcy and return velocity interpolator + cell-center velocity."""
    print("  Solving Darcy flow with mixed VEM ...")
    result = solve_darcy_mixed_vem(mesh, pde, verbose=True)

    u_cell = projected_velocity_at_cell_centers(result)
    speed = np.linalg.norm(u_cell, axis=1)
    umax = float(np.max(speed)) if speed.size else 1e-14
    print(f"    max |u_cell| = {umax:.6e}")

    vel_interp = cell_center_sampler(mesh, u_cell)
    return result, u_cell, vel_interp


# ==========================================================================
# 6. Shared DCM (Deep Characteristic Method) + VEM transport solver
# ==========================================================================

def run_dcm_transport(
    cfg: ExpConfig,
    mesh: MeshData,
    vel_interpolator: Callable[[np.ndarray], np.ndarray],
    device: torch.device,
    label: str = "",
) -> Dict:
    """
    Run DCM (Deep Characteristic Method) + VEM concentration transport.

    This solver is IDENTICAL for both Method A and Method B.
    """
    L = cfg.L; phi = cfg.phi; D = cfg.D
    dt = cfg.dt; T_end = cfg.T_end

    # Assemble VEM matrices
    scalar = assemble_scalar_vem(mesh, D)

    # Implicit system: (phi*M + dt*K) * C_new = phi*M * C_char + dt * F
    A_mat = phi * scalar.M + dt * scalar.K
    solve_system = factorized(A_mat.tocsc())

    # Create DCM network
    torch.manual_seed(cfg.seed)
    dcm_net = NCMNet(
        hidden_size=cfg.dcm_hidden,
        depth=cfg.dcm_depth,
        use_softplus_output=True,
    ).to(device)
    dcm_optimizer = optim.Adam(dcm_net.parameters(), lr=cfg.dcm_lr)

    dof_pts_np = mesh.node.copy()
    dof_pts_t = torch.from_numpy(dof_pts_np.astype(np.float32)).to(device)

    # Pre-train DCM network on initial concentration
    print(f"  [{label}] Pre-training DCM network on t=0 concentration ...")
    C0_np = exact_c_np(0.0, dof_pts_np[:, 0], dof_pts_np[:, 1], cfg).reshape(-1, 1)
    C0_t = torch.from_numpy(C0_np.astype(np.float32)).to(device)

    dcm_net.train()
    for _ in tqdm(range(cfg.dcm_epochs_init), desc=f"  [{label}] DCM init"):
        dcm_optimizer.zero_grad()
        pred = dcm_net(dof_pts_t)
        loss = torch.mean((pred - C0_t) ** 2)
        loss.backward()
        dcm_optimizer.step()

    dcm_net.eval()
    with torch.no_grad():
        C_current = dcm_net(dof_pts_t).detach().cpu().numpy().reshape(-1)

    # Time stepping
    nsteps = max(1, int(round(T_end / dt)))
    actual_dt = T_end / nsteps
    mass_history = []

    for n in tqdm(range(1, nsteps + 1), desc=f"  [{label}] DCM transport"):
        t_np1 = n * actual_dt

        # A. Characteristic tracing (RK4)
        dep = departure_points_rk4(dof_pts_np, vel_interpolator, actual_dt, phi, L)

        # B. DCM advection step
        dcm_frozen = copy.deepcopy(dcm_net)
        dcm_frozen.eval()
        for p in dcm_frozen.parameters():
            p.requires_grad = False

        dep_t = torch.from_numpy(dep.astype(np.float32)).to(device)
        with torch.no_grad():
            C_target = dcm_frozen(dep_t).detach()

        dcm_net.train()
        for _ in range(cfg.dcm_epochs_adv):
            dcm_optimizer.zero_grad()
            pred = dcm_net(dof_pts_t)
            loss = torch.mean((pred - C_target) ** 2)
            loss.backward()
            dcm_optimizer.step()

        dcm_net.eval()
        with torch.no_grad():
            C_char = dcm_net(dof_pts_t).detach().cpu().numpy().reshape(-1)

        # C. VEM diffusion step
        F_load = np.zeros(mesh.node.shape[0])
        for iel, ids in enumerate(mesh.elem):
            poly = mesh.node[np.array(ids, dtype=int)]
            val = float(integral_polygon(
                lambda pts, tn=t_np1: source_S_np(tn, pts[:, 0], pts[:, 1], cfg), poly
            ))
            for vid in ids:
                F_load[vid] += val / len(ids)

        rhs = phi * (scalar.M @ C_char) + actual_dt * F_load

        # Dirichlet BC
        boundary_nodes = _boundary_node_mask(mesh, L)
        gD = exact_c_np(t_np1, dof_pts_np[boundary_nodes, 0],
                        dof_pts_np[boundary_nodes, 1], cfg)
        rhs[boundary_nodes] = gD

        C_new = solve_system(rhs)
        C_new = np.clip(C_new, 0.0, 3.0)
        C_current = C_new.copy()

        # D. Synchronization
        C_new_t = torch.from_numpy(C_new.astype(np.float32).reshape(-1, 1)).to(device)
        dcm_net.train()
        for _ in range(cfg.dcm_epochs_sync):
            dcm_optimizer.zero_grad()
            pred = dcm_net(dof_pts_t)
            loss = torch.mean((pred - C_new_t) ** 2)
            loss.backward()
            dcm_optimizer.step()

        dcm_net.eval()

        # Mass tracking
        mass = float(np.sum(scalar.M.diagonal() * C_current))
        mass_history.append((t_np1, mass, float(np.max(C_current))))

    C_exact = exact_c_np(T_end, dof_pts_np[:, 0], dof_pts_np[:, 1], cfg)

    return {
        "C_final": C_current,
        "C_exact_final": C_exact,
        "mass_history": np.array(mass_history),
        "nsteps": nsteps,
        "dt": actual_dt,
        "dcm_net": dcm_net,
    }


def _boundary_node_mask(mesh: MeshData, L: float) -> np.ndarray:
    """Return bool mask for nodes on the domain boundary."""
    tol = L * 1e-12
    x, y = mesh.node[:, 0], mesh.node[:, 1]
    return (np.abs(x) <= tol) | (np.abs(x - L) <= tol) | \
           (np.abs(y) <= tol) | (np.abs(y - L) <= tol)


# ==========================================================================
# 7. Error computation & comparison
# ==========================================================================

def compute_all_errors(
    cfg: ExpConfig,
    mesh: MeshData,
    # Method A results from MultiScalePINN
    pinn: MultiScalePINN,
    device: torch.device,
    # Method B results
    darcy_B: DarcyResult,
    # Transport results
    C_A: np.ndarray,
    C_B: np.ndarray,
    C_exact: np.ndarray,
    scalar_vem: ScalarVEM,
):
    """Compute pressure, velocity, and concentration errors for both methods."""

    # --- Method A: MultiScalePINN (u, v, p) at cell centers ---
    u_A_cell, v_A_cell, p_A_cell = evaluate_pinn_fields(
        pinn, mesh.centroid, device
    )

    # --- Method B: mVEM pressure & velocity at cell centers ---
    p_B_cell = darcy_B.ph.copy()
    u_B_cell = projected_velocity_at_cell_centers(darcy_B)

    # --- Pressure errors (after mean removal for fair comparison) ---
    p_A_mean = np.sum(p_A_cell * mesh.area) / np.sum(mesh.area)
    p_B_mean = np.sum(p_B_cell * mesh.area) / np.sum(mesh.area)
    p_A_corrected = p_A_cell - p_A_mean
    p_B_corrected = p_B_cell - p_B_mean

    def _l2_p(p_vals):
        diff = p_vals - exact_p_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)
        return math.sqrt(float(np.sum(mesh.area * diff * diff)))

    def _l2_u(u_vals, v_vals):
        u_ex = exact_u_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)
        v_ex = exact_v_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)
        ue = u_vals - u_ex; ve = v_vals - v_ex
        return math.sqrt(float(np.sum(mesh.area * (ue*ue + ve*ve))))

    p_A_L2 = _l2_p(p_A_corrected)
    p_B_L2 = _l2_p(p_B_corrected)
    u_A_L2 = _l2_u(u_A_cell, v_A_cell)
    u_B_L2 = _l2_u(u_B_cell[:, 0], u_B_cell[:, 1])

    # Relative errors
    u_ex_norm = math.sqrt(float(np.sum(
        mesh.area * (
            exact_u_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)**2 +
            exact_v_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)**2
        )
    )))
    p_ex_norm = math.sqrt(float(np.sum(
        mesh.area * exact_p_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)**2
    )))
    p_A_rel = p_A_L2 / max(p_ex_norm, 1e-14)
    p_B_rel = p_B_L2 / max(p_ex_norm, 1e-14)
    u_A_rel = u_A_L2 / max(u_ex_norm, 1e-14)
    u_B_rel = u_B_L2 / max(u_ex_norm, 1e-14)

    # Concentration errors (mass-matrix weighted)
    c_A_err = concentration_error(mesh, scalar_vem, C_A, C_exact)
    c_B_err = concentration_error(mesh, scalar_vem, C_B, C_exact)

    return {
        "A": {"p_L2": p_A_L2, "p_rel": p_A_rel,
              "u_L2": u_A_L2, "u_rel": u_A_rel,
              "c_L2": c_A_err["C_L2"], "c_Linf": c_A_err["C_Linf"],
              "p_cell": p_A_cell, "u_cell": u_A_cell, "v_cell": v_A_cell},
        "B": {"p_L2": p_B_L2, "p_rel": p_B_rel,
              "u_L2": u_B_L2, "u_rel": u_B_rel,
              "c_L2": c_B_err["C_L2"], "c_Linf": c_B_err["C_Linf"],
              "p_cell": p_B_cell, "u_cell": u_B_cell[:, 0], "v_cell": u_B_cell[:, 1]},
    }


def print_comparison_table(errors: dict, cfg: ExpConfig, mesh: MeshData):
    """Print a formatted error comparison table."""
    print()
    print("=" * 72)
    print("                     ERROR COMPARISON REPORT")
    print("=" * 72)
    print(f"  Mesh: {cfg.nx}x{cfg.ny}  ({len(mesh.elem)} quad elements, h ~ {cfg.L/cfg.nx:.4f})")
    print(f"  Darcy:  k_x={cfg.kappa_x}, k_y={cfg.kappa_y}, mu={cfg.mu}")
    print(f"  Transport: D={cfg.D}, dt={cfg.dt}, T_end={cfg.T_end}")
    print("-" * 72)
    print(f"  {'':<24s} {'Method A (MultiScalePINN+AD)':>22s}  {'Method B (mVEM)':>16s}")
    print("-" * 72)
    for label, key_a, key_b, fmt in [
        ("Pressure L2 (cell)", "p_L2", "p_L2", "{:.4e}"),
        ("Pressure rel L2", "p_rel", "p_rel", "{:.4e}"),
        ("Velocity L2 (cell)", "u_L2", "u_L2", "{:.4e}"),
        ("Velocity rel L2", "u_rel", "u_rel", "{:.4e}"),
        ("Concentration L2 (mass)", "c_L2", "c_L2", "{:.4e}"),
        ("Concentration Linf", "c_Linf", "c_Linf", "{:.4e}"),
    ]:
        va = fmt.format(errors["A"][key_a])
        vb = fmt.format(errors["B"][key_b])
        print(f"  {label:<24s} {va:>22s}  {vb:>16s}")
    print("=" * 72)
    print()


# ==========================================================================
# 8. Visualization
# ==========================================================================

def _make_output_dir(cfg: ExpConfig) -> str:
    os.makedirs(cfg.output_dir, exist_ok=True)
    return cfg.output_dir


def _cell_to_node(cell_data: np.ndarray, mesh: MeshData) -> np.ndarray:
    """
    Interpolate cell-centered data to mesh nodes by averaging adjacent cells.
    Falls back to LinearNDInterpolator for unstructured meshes.
    """
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    lin = LinearNDInterpolator(mesh.centroid, cell_data, fill_value=np.nan)
    near = NearestNDInterpolator(mesh.centroid, cell_data)
    node_vals = lin(mesh.node[:, 0], mesh.node[:, 1])
    bad = ~np.isfinite(node_vals)
    if np.any(bad):
        node_vals[bad] = near(mesh.node[bad, 0], mesh.node[bad, 1])
    return node_vals


def plot_pressure_comparison(mesh: MeshData, errors: dict, cfg: ExpConfig):
    """Figure 1: Pressure — exact, PINN, mVEM, error."""
    p_exact = exact_p_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)
    p_A = errors["A"]["p_cell"]
    p_B = errors["B"]["p_cell"]

    # Interpolate cell-centered data to nodes for tripcolor
    p_exact_node = _cell_to_node(p_exact, mesh)
    p_A_node = _cell_to_node(p_A, mesh)
    p_B_node = _cell_to_node(p_B, mesh)
    diff_node = _cell_to_node(np.abs(p_A - p_B), mesh)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    titles = ["Exact Pressure p", "MultiScalePINN (Method A)",
              "mVEM Pressure (Method B)", "|p_A - p_B|"]
    datas = [p_exact_node, p_A_node, p_B_node, diff_node]
    cmaps = ["coolwarm", "coolwarm", "coolwarm", "magma"]

    for ax, data, title, cmap in zip(axes, datas, titles, cmaps):
        trip = ax.tripcolor(mesh.node[:, 0], mesh.node[:, 1],
                            data, shading="gouraud", cmap=cmap)
        ax.set_title(title)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_xlim(0, cfg.L); ax.set_ylim(0, cfg.L)
        ax.set_aspect("equal")
        fig.colorbar(trip, ax=ax)

    fig.suptitle(f"Pressure Comparison (kx={cfg.kappa_x}, ky={cfg.kappa_y})",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, "fig1_pressure_comparison.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_velocity_comparison(mesh: MeshData, errors: dict, cfg: ExpConfig):
    """Figure 2: Velocity quiver + magnitude comparison."""
    u_ex = exact_u_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)
    v_ex = exact_v_np(mesh.centroid[:, 0], mesh.centroid[:, 1], cfg)
    u_A = errors["A"]["u_cell"]; v_A = errors["A"]["v_cell"]
    u_B = errors["B"]["u_cell"]; v_B = errors["B"]["v_cell"]

    spd_ex = _cell_to_node(np.sqrt(u_ex**2 + v_ex**2), mesh)
    spd_A = _cell_to_node(np.sqrt(u_A**2 + v_A**2), mesh)
    spd_B = _cell_to_node(np.sqrt(u_B**2 + v_B**2), mesh)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    skip = max(1, len(mesh.centroid) // 400)

    for ax, uu, vv, spd_node, title in [
        (axes[0], u_ex, v_ex, spd_ex, "Exact Velocity"),
        (axes[1], u_A, v_A, spd_A, "MultiScalePINN+AD (Method A)"),
        (axes[2], u_B, v_B, spd_B, "mVEM Velocity (Method B)"),
    ]:
        trip = ax.tripcolor(mesh.node[:, 0], mesh.node[:, 1],
                            spd_node, shading="gouraud", cmap="viridis")
        ax.quiver(mesh.centroid[::skip, 0], mesh.centroid[::skip, 1],
                  uu[::skip], vv[::skip], color="white", alpha=0.7,
                  scale=20, width=0.003)
        ax.set_title(title)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_xlim(0, cfg.L); ax.set_ylim(0, cfg.L)
        ax.set_aspect("equal")
        fig.colorbar(trip, ax=ax, label="|u|")

    fig.suptitle("Velocity Field Comparison", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, "fig2_velocity_comparison.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_concentration_comparison(mesh: MeshData, C_A: np.ndarray,
                                  C_B: np.ndarray, C_exact: np.ndarray,
                                  cfg: ExpConfig):
    """Figure 3: Final concentration comparison (nodal data)."""
    diff_AB = C_A - C_B
    vmax_abs = max(float(np.max(np.abs(diff_AB))), 1e-10)

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    datasets = [
        (C_A, "DCM+VEM (Method A: MultiScalePINN)", "viridis"),
        (C_B, "DCM+VEM (Method B: mVEM)", "viridis"),
        (C_exact, "Exact Concentration", "viridis"),
    ]

    for i, (data, title, cmap) in enumerate(datasets):
        trip = axes[i].tripcolor(mesh.node[:, 0], mesh.node[:, 1],
                                 data, shading="gouraud", cmap=cmap, vmin=0.0)
        axes[i].set_title(title)
        axes[i].set_xlabel("x"); axes[i].set_ylabel("y")
        axes[i].set_xlim(0, cfg.L); axes[i].set_ylim(0, cfg.L)
        axes[i].set_aspect("equal")
        fig.colorbar(trip, ax=axes[i])

    im3 = axes[3].tripcolor(mesh.node[:, 0], mesh.node[:, 1], diff_AB,
                            shading="gouraud", cmap="coolwarm",
                            vmin=-vmax_abs, vmax=vmax_abs)
    axes[3].set_title("Difference (A - B)")
    axes[3].set_xlabel("x"); axes[3].set_ylabel("y")
    axes[3].set_xlim(0, cfg.L); axes[3].set_ylim(0, cfg.L)
    axes[3].set_aspect("equal")
    fig.colorbar(im3, ax=axes[3])

    fig.suptitle(f"Concentration at t={cfg.T_end}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, "fig3_concentration_comparison.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_pinn_training(loss_history: list, cfg: ExpConfig):
    """Figure 4: MultiScalePINN training loss history."""
    epochs = [r[0] for r in loss_history]
    bc_loss = [r[1] for r in loss_history]
    pde_loss = [r[2] for r in loss_history]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.semilogy(epochs, bc_loss, "b-", alpha=0.7, label="BC Loss")
    ax.semilogy(epochs, pde_loss, "r-", alpha=0.7, label="PDE Loss")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss (log scale)")
    ax.set_title("Multi-Scale PINN Training History")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, "fig4_pinn_training.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def plot_mass_history(mass_A: np.ndarray, mass_B: np.ndarray, cfg: ExpConfig):
    """Figure 5: Total mass over time for both methods."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(mass_A[:, 0], mass_A[:, 1], "b-", alpha=0.8,
            label="Method A (MultiScalePINN+AD)")
    ax.plot(mass_B[:, 0], mass_B[:, 1], "r--", alpha=0.8,
            label="Method B (mVEM)")
    ax.set_xlabel("Time t"); ax.set_ylabel("Total Mass")
    ax.set_title("Mass Conservation")
    ax.legend(); ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, "fig5_mass_history.png")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ==========================================================================
# 9. Main experiment driver
# ==========================================================================

def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def main():
    cfg = ExpConfig()
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    _make_output_dir(cfg)

    print("=" * 72)
    print("  COMPARISON EXPERIMENT")
    print("  Multi-Scale PINN+AD (Method A)  vs  mVEM (Method B)")
    print("  for Darcy Flow (u, v, p)")
    print("  Shared DCM+VEM concentration transport")
    print("=" * 72)
    print(f"\n  Configuration:")
    print(f"    Domain:    L={cfg.L}, mesh {cfg.nx}x{cfg.ny}")
    print(f"    Darcy:     kx={cfg.kappa_x}, ky={cfg.kappa_y}, mu={cfg.mu}")
    print(f"    Transport: D={cfg.D}, dt={cfg.dt}, T_end={cfg.T_end}")
    print(f"    PINN:      scales={cfg.pinn_scales}, epochs={cfg.pinn_epochs}")
    print(f"    Device:    {device}")
    print(f"    Output:    {cfg.output_dir}")

    # ---- Build shared mesh ----
    print("\n[1/5] Building mesh ...")
    mesh = build_mesh(cfg)
    h_mean = math.sqrt(np.mean(mesh.area))
    print(f"  {len(mesh.elem)} quad elements, {mesh.node.shape[0]} nodes, "
          f"h = {h_mean:.4f}")

    # ---- Method A: Multi-Scale PINN ----
    print("\n[2/5] Method A: Multi-Scale PINN for (u, v, p)")
    t0 = time.time()
    pinn, wrapper, loss_history = train_multiscale_pinn(cfg, device)
    u_A_cell, v_A_cell, p_A_cell = evaluate_pinn_fields(
        pinn, mesh.centroid, device
    )
    u_A_speed = np.sqrt(u_A_cell**2 + v_A_cell**2)
    print(f"  PINN training completed in {time.time()-t0:.1f}s")
    print(f"  max |u_PINN| = {float(np.max(u_A_speed)):.6e}")

    vel_interp_A = cell_center_sampler(
        mesh, np.column_stack([u_A_cell, v_A_cell])
    )

    # ---- Method B: mVEM ----
    print("\n[3/5] Method B: Mixed VEM for Darcy (p and u)")
    t0 = time.time()
    pde_mvem = build_mvem_problem(cfg)
    darcy_B, u_cell_B, vel_interp_B = solve_darcy_mvem_wrapper(mesh, pde_mvem)
    print(f"  mVEM solve completed in {time.time()-t0:.1f}s")

    # ---- Shared DCM transport ----
    print("\n[4/5] Shared DCM+VEM concentration transport")
    t0_A = time.time()
    trans_A = run_dcm_transport(cfg, mesh, vel_interp_A, device, label="A")
    print(f"  Method A transport: {time.time()-t0_A:.1f}s")

    t0_B = time.time()
    trans_B = run_dcm_transport(cfg, mesh, vel_interp_B, device, label="B")
    print(f"  Method B transport: {time.time()-t0_B:.1f}s")

    # ---- Error comparison ----
    print("\n[5/5] Error comparison & visualization")
    scalar_vem = assemble_scalar_vem(mesh, cfg.D)

    errors = compute_all_errors(
        cfg, mesh, pinn, device,
        darcy_B,
        trans_A["C_final"], trans_B["C_final"],
        trans_A["C_exact_final"], scalar_vem,
    )
    print_comparison_table(errors, cfg, mesh)

    # ---- Plots ----
    plot_pressure_comparison(mesh, errors, cfg)
    plot_velocity_comparison(mesh, errors, cfg)
    plot_concentration_comparison(
        mesh, trans_A["C_final"], trans_B["C_final"],
        trans_A["C_exact_final"], cfg,
    )
    plot_pinn_training(loss_history, cfg)
    plot_mass_history(trans_A["mass_history"], trans_B["mass_history"], cfg)

    # ---- Save numerical results ----
    import json
    results_json = {
        "config": {
            "L": cfg.L, "nx": cfg.nx, "ny": cfg.ny,
            "kappa_x": cfg.kappa_x, "kappa_y": cfg.kappa_y, "mu": cfg.mu,
            "D": cfg.D, "dt": cfg.dt, "T_end": cfg.T_end,
            "pinn_scales": list(cfg.pinn_scales),
            "pinn_epochs": cfg.pinn_epochs, "pinn_lr": cfg.pinn_lr,
            "device": str(device),
        },
        "errors_A": {"p_L2": errors["A"]["p_L2"], "p_rel": errors["A"]["p_rel"],
                     "u_L2": errors["A"]["u_L2"], "u_rel": errors["A"]["u_rel"],
                     "c_L2": errors["A"]["c_L2"], "c_Linf": errors["A"]["c_Linf"]},
        "errors_B": {"p_L2": errors["B"]["p_L2"], "p_rel": errors["B"]["p_rel"],
                     "u_L2": errors["B"]["u_L2"], "u_rel": errors["B"]["u_rel"],
                     "c_L2": errors["B"]["c_L2"], "c_Linf": errors["B"]["c_Linf"]},
    }
    json_path = os.path.join(cfg.output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(results_json, f, indent=2, default=str)
    print(f"\n  Results saved: {json_path}")
    print(f"  All outputs in: {os.path.abspath(cfg.output_dir)}")
    print("\nExperiment complete.")


if __name__ == "__main__":
    main()
