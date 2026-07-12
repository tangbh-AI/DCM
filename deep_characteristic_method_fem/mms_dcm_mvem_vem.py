"""
DCM (Deep Characteristic Method) + mixed VEM Darcy + scalar VEM concentration
with MMS (Method of Manufactured Solutions) exact solution.

PDE system (MMS):
  Darcy:   u + (K/μ)∇p = f        (body force f = (f_u, f_v))
           ∇·u = 0                 (divergence-free)
  Transport: ∂c/∂t + u·∇c - D∇²c = S(t,x,y)   (MMS source)

Exact solutions:
  p(x,y)   = sin(πx)·sin(πy)
  u(x,y)   = sin(πx)·cos(πy)
  v(x,y)   = -cos(πx)·sin(πy)
  c(t,x,y) = exp(-t)·cos(πx)·cos(πy) + 2.0

Domain: [0, L]², L = 2.0
BCs: no-flux (u·n = 0, ∇c·n = 0) — consistent with exact solutions.

Method:
  - Mixed VEM (lowest-order) for Darcy flow
  - VEM + characteristic method (RK4) for concentration transport
  - MLP neural network (PyTorch, Adam) to represent concentration field
  - Neural synchronization after each time step

Based on dcm_mvem_vem_mlp.py, with mathematical model from dcm_fem_multi_pinn_adptive.py

Dependencies: numpy, scipy, matplotlib, torch, fealpy.
"""

from __future__ import annotations

import os
import copy
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional, Dict, List, Tuple

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, coo_matrix, bmat
from scipy.sparse.linalg import spsolve as _spsolve_fallback

# Prefer PARDISO (Intel MKL) over SuperLU for large sparse solves — 2-5x faster
try:
    import pypardiso
    _SPARSE_SOLVER = "pardiso"
    def _spsolve(A, b):
        return pypardiso.spsolve(A, b)
except ImportError:
    _SPARSE_SOLVER = "superlu"
    def _spsolve(A, b):
        return _spsolve_fallback(A, b)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

import torch
import torch.nn as nn

from fealpy.mesh import QuadrangleMesh, PolygonMesh
from fealpy.functionspace import ConformingScalarVESpace2d
from fealpy.vem import LinearForm, ScalarSourceIntegrator

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Avoid MKL duplicate lib error on macOS
# ============================================================
# 1. Configuration
# ============================================================
@dataclass
class Config:
    """Master configuration for DCM-MLP MMS simulation."""

    # --- Domain ---
    L: float = 2.0

    # --- Mesh (h = L/(N-1)) ---
    N: int = 128

    # --- Time ---
    T_end: float = 1.0
    dt: float = 2e-3

    # --- Physical parameters (MMS) ---
    phi: float = 1.0              # porosity (φ=1 for MMS PDE)
    kappa_x: float = 1.0          # permeability x-direction
    kappa_y: float = 1.0          # permeability y-direction
    mu: float = 1.0               # fluid viscosity (constant)
    D: float = 0.005              # molecular diffusion coefficient

    # --- MLP parameters ---
    mlp_hidden_width: int = 128
    mlp_depth: int = 4
    mlp_activation: str = "tanh"
    mlp_lr: float = 5e-4
    mlp_epochs_init: int = 60000
    mlp_epochs_adv: int = 25000
    mlp_epochs_sync: int = 800
    mlp_predict_batch: int = 32768

    # --- Ablation switches ---
    sync_enabled: bool = True     # Neural synchronization on/off
    use_rk4: bool = True          # RK4 vs first-order Euler for characteristics

    # --- VEM parameters ---
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # --- Mixed VEM Darcy parameters ---
    mvem_stab_scale: float = 1.0
    mvem_source_quad_order: int = 3

    # --- Output ---
    vis_every: int = 500
    error_every: int = 20
    save_figures: bool = True
    output_dir: str = "outputs/mms_default"
    figure_dpi: int = 120

    # --- Reproducibility ---
    seed: int = 42


# ============================================================
# 2. Exact solutions and MMS source functions
# ============================================================
def exact_p(x, y):
    """Exact pressure: p(x,y) = sin(πx) sin(πy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def exact_u(x, y):
    """Exact x-velocity: u(x,y) = sin(πx) cos(πy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.sin(np.pi * x) * np.cos(np.pi * y)


def exact_v(x, y):
    """Exact y-velocity: v(x,y) = -cos(πx) sin(πy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return -np.cos(np.pi * x) * np.sin(np.pi * y)


def exact_c(t, x, y):
    """Exact concentration: c(t,x,y) = exp(-t) cos(πx) cos(πy) + 2.0."""
    t_val = float(t)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y) + 2.0


def source_f_u(x, y, cfg: Config):
    """MMS body force for u-equation: f_u = u + (κ_x/μ) ∂p/∂x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (exact_u(x, y)
            + (cfg.kappa_x / cfg.mu) * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y))


def source_f_v(x, y, cfg: Config):
    """MMS body force for v-equation: f_v = v + (κ_y/μ) ∂p/∂y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (exact_v(x, y)
            + (cfg.kappa_y / cfg.mu) * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y))


def source_g(x, y):
    """Mass source: g = ∇·u = 0 (divergence-free)."""
    return np.zeros_like(np.asarray(x, dtype=float))


def source_S(t, x, y, cfg: Config):
    """MMS source for concentration equation: S = c_t + u·∇c - D∇²c."""
    t_val = float(t)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    c_t = -np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y)
    c_x = -np.pi * np.exp(-t_val) * np.sin(np.pi * x) * np.cos(np.pi * y)
    c_y = -np.pi * np.exp(-t_val) * np.cos(np.pi * x) * np.sin(np.pi * y)
    c_xx = -np.pi**2 * np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y)
    c_yy = -np.pi**2 * np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y)

    u_val = exact_u(x, y)
    v_val = exact_v(x, y)

    return c_t + u_val * c_x + v_val * c_y - cfg.D * (c_xx + c_yy)


# ============================================================
# 3. Mesh helpers
# ============================================================
def make_polygon_mesh_from_box(box, nx: int, ny: int):
    quad_mesh = QuadrangleMesh.from_box(box=box, nx=nx, ny=ny)
    return PolygonMesh.from_mesh(quad_mesh)


def to_numpy(a):
    if isinstance(a, np.ndarray):
        return a
    if hasattr(a, "detach") and callable(getattr(a, "detach")):
        try:
            return a.detach().cpu().numpy()
        except Exception:
            pass
    try:
        return np.asarray(a)
    except Exception:
        return np.array(a)


def get_cell_to_dof(space):
    try:
        c2d, loc = space.cell_to_dof()
    except Exception:
        c2d, loc = space.cell2dof, space.cell2dofLocation
    return to_numpy(c2d).astype(np.int64), to_numpy(loc).astype(np.int64)


def split_cell_dofs(space):
    c2d, loc = get_cell_to_dof(space)
    return np.split(c2d, loc[1:-1])


def get_mesh_nodes(mesh):
    try:
        return to_numpy(mesh.entity("node"))
    except Exception:
        return to_numpy(mesh.node)


def get_cell_measures(mesh, space=None):
    if space is not None and hasattr(space, "cellmeasure"):
        return to_numpy(space.cellmeasure).astype(float)
    try:
        return to_numpy(mesh.entity_measure("cell")).astype(float)
    except Exception as exc:
        raise RuntimeError("Cannot get cell measures from the FEALPy mesh.") from exc


def get_cell_barycenters(mesh):
    try:
        return to_numpy(mesh.entity_barycenter("cell")).astype(float)
    except Exception:
        nodes = get_mesh_nodes(mesh)
        try:
            cell, loc = mesh.entity("cell")
            cell = to_numpy(cell).astype(np.int64)
            loc = to_numpy(loc).astype(np.int64)
            cells = np.split(cell, loc[1:-1])
            return np.array([nodes[c].mean(axis=0) for c in cells])
        except Exception as exc:
            raise RuntimeError("Cannot compute cell barycenters.") from exc


def dof_points(space):
    if hasattr(space, "interpolation_points"):
        return to_numpy(space.interpolation_points()).astype(float)
    return get_mesh_nodes(space.mesh).astype(float)


def grid_values_from_points(points, values, N: int, L: float):
    points = np.asarray(points)
    values = np.asarray(values).reshape(-1)
    grid = np.zeros((N, N), dtype=float)
    xs = np.linspace(0.0, L, N)
    ys = np.linspace(0.0, L, N)
    for k, (px, py) in enumerate(points):
        i = int(np.argmin(np.abs(xs - px)))
        j = int(np.argmin(np.abs(ys - py)))
        grid[i, j] = values[k]
    return grid


def sample_grid_bilinear(field, points, L: float):
    field = np.asarray(field)
    points = np.asarray(points, dtype=float)
    original_shape = points.shape[:-1]
    pts = points.reshape(-1, 2)
    N0, N1 = field.shape
    assert N0 == N1, "Only square grids are supported."
    Ng = N0
    hx = L / (Ng - 1)
    xp = np.clip(pts[:, 0], 0.0, L) / hx
    yp = np.clip(pts[:, 1], 0.0, L) / hx
    i0 = np.floor(xp).astype(int)
    j0 = np.floor(yp).astype(int)
    i0 = np.clip(i0, 0, Ng - 2)
    j0 = np.clip(j0, 0, Ng - 2)
    i1 = i0 + 1
    j1 = j0 + 1
    tx = xp - i0
    ty = yp - j0
    v00 = field[i0, j0]
    v10 = field[i1, j0]
    v01 = field[i0, j1]
    v11 = field[i1, j1]
    vals = ((1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 +
            (1.0 - tx) * ty * v01 + tx * ty * v11)
    return vals.reshape(original_shape)


# ============================================================
# 4. VEM matrix assembly
# ============================================================
def assemble_vem_mass_matrix(space, mass_stab_scale: float = 1.0) -> csr_matrix:
    gdof = space.number_of_global_dofs()
    cdofs_list = split_cell_dofs(space)
    cell_area = get_cell_measures(space.mesh, space)
    M = lil_matrix((gdof, gdof), dtype=np.float64)
    for icell, dofs in enumerate(cdofs_list):
        PI0 = to_numpy(space.PI0[icell]).astype(float)
        SM = to_numpy(space.SM[icell]).astype(float)
        stab = to_numpy(space.stab[icell]).astype(float)
        MK = PI0.T @ SM @ PI0
        if mass_stab_scale != 0.0:
            MK = MK + mass_stab_scale * cell_area[icell] * stab
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                M[a_global, b_global] += MK[a_local, b_local]
    return M.tocsr()


def assemble_vem_diffusion_matrix(space, cell_diffusion=None) -> csr_matrix:
    gdof = space.number_of_global_dofs()
    cdofs_list = split_cell_dofs(space)
    nc = len(cdofs_list)
    if cell_diffusion is None:
        cell_diffusion = np.ones(nc, dtype=float)
    else:
        cell_diffusion = np.asarray(cell_diffusion, dtype=float).reshape(nc)
    Kmat = lil_matrix((gdof, gdof), dtype=np.float64)
    for icell, dofs in enumerate(cdofs_list):
        PI1 = to_numpy(space.PI1[icell]).astype(float)
        SS = to_numpy(space.SS[icell]).astype(float)
        stab = to_numpy(space.stab[icell]).astype(float)
        KK = PI1.T @ SS @ PI1 + stab
        KK = cell_diffusion[icell] * KK
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                Kmat[a_global, b_global] += KK[a_local, b_local]
    return Kmat.tocsr()


def assemble_vem_source_vector(space, source_fun, q: int = 4):
    lform = LinearForm(space)
    lform.add_integrator(ScalarSourceIntegrator(source_fun, q=q))
    return to_numpy(lform.assembly()).astype(float)


# ============================================================
# 5. Mixed VEM Darcy solver (adapted for MMS)
# ============================================================
class MixedDarcyVEMSolver:
    """Lowest-order mixed VEM for the Darcy subsystem with MMS body forces.

    Solves:  u + (K/μ)∇p = f   (body force)
             ∇·u = 0            (divergence-free)

    with no-flux BCs (u·n = 0) on boundary.
    Mobility λ = K/μ is constant (K = I, μ = 1 → λ = 1).
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.N = int(cfg.N)
        self.nx = self.N - 1
        self.ny = self.N - 1
        self.L = float(cfg.L)
        self.h = self.L / (self.N - 1)
        self.area = self.h * self.h
        self.num_cells = self.nx * self.ny
        self.stab_scale = float(getattr(cfg, "mvem_stab_scale", 1.0))
        self.source_quad_order = int(getattr(cfg, "mvem_source_quad_order", 3))

        # Constant mobility λ = K/μ = 1.0
        self.mobility = cfg.kappa_x / cfg.mu  # isotropic, κ_x = κ_y

        xc = (np.arange(self.nx, dtype=float) + 0.5) * self.h
        yc = (np.arange(self.ny, dtype=float) + 0.5) * self.h
        Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
        self.cell_bc = np.stack([Xc.ravel(), Yc.ravel()], axis=1)
        self.cell_area = np.full(self.num_cells, self.area, dtype=float)

        self.x = np.linspace(0.0, self.L, self.N)
        self.y = np.linspace(0.0, self.L, self.N)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")

        self._build_edges_and_cell_connectivity()
        self._precompute_local_mvem_geometry()

        # Assemble divergence matrix
        self.B = self._assemble_divergence_matrix()
        self.B_free = self.B[:, self.free_edges].tocsr()

        # Source: g = 0 (divergence-free)
        self.source_vec = np.zeros(self.num_cells, dtype=float)

    def cell_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def vertical_edge_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def horizontal_edge_id(self, i: int, j: int) -> int:
        return self.num_vertical_edges + i * (self.ny + 1) + j

    def _build_edges_and_cell_connectivity(self):
        self.num_vertical_edges = (self.nx + 1) * self.ny
        self.num_horizontal_edges = self.nx * (self.ny + 1)
        self.num_edges = self.num_vertical_edges + self.num_horizontal_edges
        self.edge_is_boundary = np.zeros(self.num_edges, dtype=bool)
        self.edge_length = np.full(self.num_edges, self.h, dtype=float)
        for j in range(self.ny):
            self.edge_is_boundary[self.vertical_edge_id(0, j)] = True
            self.edge_is_boundary[self.vertical_edge_id(self.nx, j)] = True
        for i in range(self.nx):
            self.edge_is_boundary[self.horizontal_edge_id(i, 0)] = True
            self.edge_is_boundary[self.horizontal_edge_id(i, self.ny)] = True
        self.free_edges = np.where(~self.edge_is_boundary)[0]
        self.num_free_edges = int(self.free_edges.size)
        cell_edges = np.zeros((self.num_cells, 4), dtype=np.int64)
        cell_signs = np.zeros((self.num_cells, 4), dtype=float)
        for i in range(self.nx):
            for j in range(self.ny):
                c = self.cell_id(i, j)
                cell_edges[c, :] = [
                    self.vertical_edge_id(i, j), self.vertical_edge_id(i + 1, j),
                    self.horizontal_edge_id(i, j), self.horizontal_edge_id(i, j + 1),
                ]
                cell_signs[c, :] = [-1.0, 1.0, -1.0, 1.0]
        self.cell_edges = cell_edges
        self.cell_signs = cell_signs

    def _precompute_local_mvem_geometry(self):
        h = self.h
        area = self.area
        outward_normals = np.array(
            [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]], dtype=float)
        midpoint_offsets = np.array(
            [[-0.5 * h, 0.0], [0.5 * h, 0.0], [0.0, -0.5 * h], [0.0, 0.5 * h]], dtype=float)
        D = midpoint_offsets
        Nmat = h * outward_normals
        self.local_consistency = (D @ D.T) / area
        P = (Nmat @ D.T) / area
        I = np.eye(4, dtype=float)
        kernel = I - P
        self.local_stabilization = kernel.T @ kernel
        self.local_D = D

    def _assemble_divergence_matrix(self) -> csr_matrix:
        B = lil_matrix((self.num_cells, self.num_edges), dtype=np.float64)
        for c in range(self.num_cells):
            for loc, e in enumerate(self.cell_edges[c]):
                B[c, e] += self.cell_signs[c, loc]
        return B.tocsr()

    def _assemble_flux_mass_matrix(self) -> csr_matrix:
        """Flux mass matrix with constant mobility λ = K/μ."""
        A = lil_matrix((self.num_edges, self.num_edges), dtype=np.float64)
        inv_lam = 1.0 / self.mobility
        base_cons = self.local_consistency
        base_stab = self.local_stabilization
        A_loc_out = inv_lam * (base_cons + self.stab_scale * base_stab)
        for c in range(self.num_cells):
            edges = self.cell_edges[c]
            signs = self.cell_signs[c]
            for a in range(4):
                ea = edges[a]
                sa = signs[a]
                for b in range(4):
                    eb = edges[b]
                    sb = signs[b]
                    A[ea, eb] += sa * A_loc_out[a, b] * sb
        return A.tocsr()

    def _assemble_body_force_rhs(self) -> np.ndarray:
        """Assemble RHS vector from body force f = (f_u, f_v).

        For each cell: ∫_K f · φ_i dx ≈ (|K|/2) * f_component(x_c)
        where φ_i is the i-th RT0 basis function.

        Returns:
            rhs: (num_edges,) array, body force contribution.
        """
        rhs = np.zeros(self.num_edges, dtype=float)
        xc = self.cell_bc[:, 0]
        yc = self.cell_bc[:, 1]
        f_u_vals = source_f_u(xc, yc, self.cfg)
        f_v_vals = source_f_v(xc, yc, self.cfg)
        half_area = 0.5 * self.area

        # 在 __init__ 中 self.local_D 已经存储了 D 矩阵 (4,2)
        # D = [[-h/2, 0], [h/2, 0], [0, -h/2], [0, h/2]]

        for c in range(self.num_cells):
            fu = f_u_vals[c]
            fv = f_v_vals[c]
            f_center = np.array([fu, fv])             # (2,)
            rhs_local = self.local_D @ f_center       # (4,)  → 正确的局部贡献
            edges = self.cell_edges[c]
            signs = self.cell_signs[c]
            for loc in range(4):
                e = edges[loc]
                rhs[e] += signs[loc] * rhs_local[loc]

        return rhs

    def _cell_velocity_from_fluxes(self, flux_all: np.ndarray):
        vel = np.zeros((self.num_cells, 2), dtype=float)
        for c in range(self.num_cells):
            f_out = self.cell_signs[c] * flux_all[self.cell_edges[c]]
            vel[c, :] = self.local_D.T @ f_out / self.area
        return vel[:, 0].reshape(self.nx, self.ny), vel[:, 1].reshape(self.nx, self.ny)

    def _cell_to_node_average(self, cell_field: np.ndarray) -> np.ndarray:
        nodal = np.zeros((self.N, self.N), dtype=float)
        counts = np.zeros((self.N, self.N), dtype=float)
        field = np.asarray(cell_field, dtype=float).reshape(self.nx, self.ny)
        for i in range(self.nx):
            for j in range(self.ny):
                val = field[i, j]
                nodal[i, j] += val; nodal[i + 1, j] += val
                nodal[i, j + 1] += val; nodal[i + 1, j + 1] += val
                counts[i, j] += 1.0; counts[i + 1, j] += 1.0
                counts[i, j + 1] += 1.0; counts[i + 1, j + 1] += 1.0
        return nodal / np.maximum(counts, 1.0)

    def solve(self):
        """Solve Darcy system for the MMS problem (no concentration dependence).

        Returns:
            Dict with p_grid, u_grid, v_grid, and diagnostic fields.
        """
        A = self._assemble_flux_mass_matrix()
        body_force_rhs = self._assemble_body_force_rhs()

        # Extract free-edge submatrices
        A_free = A[self.free_edges][:, self.free_edges].tocsr()
        B_free = self.B_free
        rhs_flux = body_force_rhs[self.free_edges]

        # No mean pressure constraint (exact p has zero mean)
        zero_ep = csr_matrix((self.num_free_edges, self.num_cells), dtype=float)
        zero_pe = csr_matrix((self.num_cells, self.num_free_edges), dtype=float)
        zero_pp = csr_matrix((self.num_cells, self.num_cells), dtype=float)

        system = bmat([
            [A_free, -B_free.T],
            [B_free, zero_pp],
        ], format="csr")

        rhs = np.concatenate([
            rhs_flux,
            self.source_vec,
        ])

        sol = _spsolve(system, rhs)
        flux_free = sol[:self.num_free_edges]
        p_cell = sol[self.num_free_edges:]

        flux_all = np.zeros(self.num_edges, dtype=float)
        flux_all[self.free_edges] = flux_free

        u_cell, v_cell = self._cell_velocity_from_fluxes(flux_all)
        p_grid = self._cell_to_node_average(p_cell.reshape(self.nx, self.ny))
        u_grid = self._cell_to_node_average(u_cell)
        v_grid = self._cell_to_node_average(v_cell)

        # Enforce no-flux BCs on boundary nodes
        u_grid[0, :] = 0.0; u_grid[-1, :] = 0.0
        v_grid[:, 0] = 0.0; v_grid[:, -1] = 0.0

        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)
        return {
            "p_grid": p_grid, "p_cell": p_cell.reshape(self.nx, self.ny),
            "u_grid": u_grid, "v_grid": v_grid,
            "u_cell": u_cell, "v_cell": v_cell,
            "flux_edge": flux_all, "speed_grid": speed_grid,
            "X": self.X, "Y": self.Y,
            "x": self.x, "y": self.y,
        }


# Alias for backward compatibility
DarcyNeumannVEMSolver = MixedDarcyVEMSolver


# ============================================================
# 6. VEM Characteristic Diffusion Solver (adapted for MMS)
# ============================================================
class VEMCharacteristicDiffusionSolver:
    """Characteristic tracing + VEM diffusion for MMS concentration."""

    def __init__(self, space, cfg: Config, u_grid, v_grid,
                 mass_stab_scale=1.0, source_quad_order=4):
        self.space = space
        self.mesh = space.mesh
        self.cfg = cfg
        self.dt = cfg.dt
        self.L = cfg.L
        self.porosity = cfg.phi
        self.u_grid = u_grid
        self.v_grid = v_grid
        self.diffusion_coef = cfg.D
        self.source_quad_order = source_quad_order
        self.points = dof_points(space)

        cell_bc = get_cell_barycenters(self.mesh)
        cell_diffusion = np.full(cell_bc.shape[0], self.diffusion_coef, dtype=float)

        print("  Assembling VEM mass matrix...")
        self.M = assemble_vem_mass_matrix(space, mass_stab_scale=mass_stab_scale)
        print("  Assembling VEM diffusion matrix...")
        self.K = assemble_vem_diffusion_matrix(space, cell_diffusion=cell_diffusion)
        self.A_base = self.porosity * self.M + self.dt * self.K

    def update_velocity(self, u_grid, v_grid):
        self.u_grid = u_grid
        self.v_grid = v_grid

    def _transport_velocity_at(self, points):
        pts = np.asarray(points, dtype=np.float64)
        u = sample_grid_bilinear(self.u_grid, pts, self.L) / self.porosity
        v = sample_grid_bilinear(self.v_grid, pts, self.L) / self.porosity
        return np.stack([u, v], axis=1)

    def departure_points_rk4(self):
        """RK4 characteristic departure points."""
        x0 = self.points.copy()
        dt = self.dt
        k1 = self._transport_velocity_at(x0)
        k2 = self._transport_velocity_at(x0 - 0.5 * dt * k1)
        k3 = self._transport_velocity_at(x0 - 0.5 * dt * k2)
        k4 = self._transport_velocity_at(x0 - dt * k3)
        dep = x0 - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def departure_points_euler(self):
        """First-order Euler characteristic departure points."""
        x0 = self.points.copy()
        dt = self.dt
        b = self._transport_velocity_at(x0)
        dep = x0 - dt * b
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def departure_points(self):
        """Dispatch to RK4 or Euler based on config."""
        if self.cfg.use_rk4:
            return self.departure_points_rk4()
        else:
            return self.departure_points_euler()

    def step(self, c_char_dof, source_fun):
        F = assemble_vem_source_vector(self.space, source_fun, q=self.source_quad_order)
        rhs = self.porosity * (self.M @ c_char_dof.reshape(-1)) + self.dt * F
        return _spsolve(self.A_base, rhs)


# ============================================================
# 7. MLP Neural Network (PyTorch)
# ============================================================
class MLPNet:
    """
    MLP neural network for concentration field c(x,y), trained by Adam.

    Architecture:
        Input(2) -> Linear(2, W) -> Act -> [Linear(W, W) -> Act] * (D-1)
                 -> Linear(W, 1)

    Separate epoch budgets for:
      - fit_init():    initial condition fitting (most epochs)
      - fit_advection():  advection step fitting
      - fit_sync():    synchronization step fitting (fewest epochs)
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.input_dim = 2
        self.hidden_width = cfg.mlp_hidden_width
        self.depth = cfg.mlp_depth
        self.lr = cfg.mlp_lr
        self.epochs_init = cfg.mlp_epochs_init
        self.epochs_adv = cfg.mlp_epochs_adv
        self.epochs_sync = cfg.mlp_epochs_sync
        self.predict_batch = cfg.mlp_predict_batch

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  MLP device: {self.device}")

        act_map = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
        }
        act_name = str(cfg.mlp_activation).lower()
        if act_name not in act_map:
            raise ValueError(
                f"Unsupported MLP activation '{cfg.mlp_activation}'. "
                "Use tanh, relu, or sigmoid."
            )

        layers = [nn.Linear(2, self.hidden_width), act_map[act_name]()]
        for _ in range(self.depth - 1):
            layers.append(nn.Linear(self.hidden_width, self.hidden_width))
            layers.append(act_map[act_name]())
        layers.append(nn.Linear(self.hidden_width, 1))
        # No activation at output — physical clipping done externally

        self.net = nn.Sequential(*layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.mse = nn.MSELoss()

    def _to_tensor(self, x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)

    def predict(self, points, batch_size=None):
        self.net.eval()
        pts_in = np.asarray(points, dtype=np.float32)
        original_shape = pts_in.shape[:-1]
        pts = pts_in.reshape(-1, 2)

        if batch_size is None:
            batch_size = self.predict_batch
        if batch_size is None or pts.shape[0] <= batch_size:
            with torch.no_grad():
                out = self.net(self._to_tensor(pts)).cpu().numpy()
            return out.reshape(original_shape)

        out = np.empty((pts.shape[0], 1), dtype=np.float32)
        for start in range(0, pts.shape[0], batch_size):
            stop = min(start + batch_size, pts.shape[0])
            with torch.no_grad():
                out[start:stop] = self.net(self._to_tensor(pts[start:stop])).cpu().numpy()
        return out.reshape(original_shape)

    def _train_epochs(self, points, values, epochs, desc="Training"):
        self.net.train()
        pts_t = self._to_tensor(points)
        val_t = self._to_tensor(values).reshape(-1, 1)

        pbar = tqdm(range(epochs), desc=desc, leave=False)
        final_loss = 0.0
        for _ in pbar:
            self.optimizer.zero_grad()
            pred = self.net(pts_t)
            loss = self.mse(pred, val_t)
            loss.backward()
            self.optimizer.step()
            final_loss = float(loss.item())
            pbar.set_postfix(loss=f"{final_loss:.3e}")
        return final_loss

    def fit_init(self, points, values):
        """Initial condition fitting."""
        return self._train_epochs(points, values, self.epochs_init, "MLP init")

    def fit_advection(self, points, values):
        """Advection step fitting."""
        return self._train_epochs(points, values, self.epochs_adv, "MLP adv")

    def fit_sync(self, points, values):
        """Synchronization step fitting."""
        return self._train_epochs(points, values, self.epochs_sync, "MLP sync")

    def deepcopy(self):
        """Create a frozen copy of the model with identical weights."""
        new_net = MLPNet(self.cfg)
        new_net.net.load_state_dict(copy.deepcopy(self.net.state_dict()))
        return new_net


# ============================================================
# 8. Error metrics and visualization
# ============================================================
def compute_mms_error(c_num_grid, t, X, Y, M_vem, cfg):
    """Compute error metrics against MMS exact solution."""
    c_ex_grid = exact_c(t, X, Y)
    c_ex_flat = np.asarray(c_ex_grid, dtype=float).reshape(-1)
    num = np.asarray(c_num_grid, dtype=float).reshape(-1)
    diff = num - c_ex_flat
    l2 = math.sqrt(max(float(diff @ (M_vem @ diff)), 0.0))
    ref_l2 = math.sqrt(max(float(c_ex_flat @ (M_vem @ c_ex_flat)), 0.0))
    rel_l2 = l2 / (ref_l2 + 1e-14)
    linf = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff ** 2)))
    return {
        "l2": l2, "rel_l2": rel_l2, "linf": linf, "rms": rms,
        "c_ex_grid": c_ex_grid,
    }


def save_snapshot(step, current_time, p_grid, u_grid, v_grid, c_grid,
                  X, Y, x, cfg, output_dir):
    N = cfg.N
    mid_j = N // 2

    # === 计算精确浓度与误差 ===
    c_ex_grid = exact_c(current_time, X, Y)          # 精确解
    err_grid = c_grid - c_ex_grid                    # 误差场

    # === 修改布局：3行4列，增加高度 ===
    fig, axes = plt.subplots(3, 4, figsize=(23, 16))  # 原(2,4,23,10) → (3,4,23,16)

    # ---------- 以下原8个子图保持不变 ----------
    im0 = axes[0, 1].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0, 1].set_title(f"Mixed VEM Pressure p_h, t={current_time:.3f}")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0, 1])

    # Exact pressure
    p_ex = exact_p(X, Y)
    im0e = axes[0, 0].pcolormesh(X, Y, p_ex, shading="auto", cmap="coolwarm")
    axes[0, 0].set_title("Exact Pressure p(x,y)")
    axes[0, 0].set_aspect("equal")
    fig.colorbar(im0e, ax=axes[0, 0])

    axes[0, 2].contour(X, Y, p_grid, levels=20)
    axes[0, 2].set_title("Pressure contours")
    axes[0, 2].set_aspect("equal")

    skip = max(1, N // 24)
    axes[0, 3].quiver(X[::skip, ::skip], Y[::skip, ::skip],
                       u_grid[::skip, ::skip], v_grid[::skip, ::skip])
    axes[0, 3].set_title("Mixed VEM velocity u_h")
    axes[0, 3].set_aspect("equal")

    im1 = axes[1, 0].pcolormesh(X, Y, np.sqrt(u_grid**2 + v_grid**2),
                                 shading="auto", cmap="viridis")
    axes[1, 0].set_title("Velocity magnitude |u_h|")
    axes[1, 0].set_aspect("equal")
    fig.colorbar(im1, ax=axes[1, 0])

    im2 = axes[1, 1].pcolormesh(X, Y, c_grid, shading="auto", cmap="viridis",
                                 vmin=1.0, vmax=3.0)
    axes[1, 1].set_title(f"DCM concentration c_h, t={current_time:.3f}")
    axes[1, 1].set_aspect("equal")
    fig.colorbar(im2, ax=axes[1, 1])

    axes[1, 2].plot(x, c_grid[:, mid_j], label="DCM")
    axes[1, 2].plot(x, exact_c(current_time, X[:, mid_j], Y[:, mid_j]),
                    "--", label="Exact")
    axes[1, 2].set_ylim(0.5, 3.5)
    axes[1, 2].set_title("Centerline y = L/2")
    axes[1, 2].legend(); axes[1, 2].grid(True, alpha=0.3)

    axes[1, 3].contour(X, Y, c_grid, levels=20)
    axes[1, 3].set_title("Concentration contours")
    axes[1, 3].set_aspect("equal")

    # ---------- 新增：第三行误差对比图 ----------
    # (2,0): 精确浓度
    im_ex = axes[2, 0].pcolormesh(X, Y, c_ex_grid, shading="auto", cmap="viridis",
                                   vmin=1.0, vmax=3.0)
    axes[2, 0].set_title("Exact concentration c_exact")
    axes[2, 0].set_aspect("equal")
    fig.colorbar(im_ex, ax=axes[2, 0])

    # (2,1): 数值浓度（便于并列比较）
    im_num = axes[2, 1].pcolormesh(X, Y, c_grid, shading="auto", cmap="viridis",
                                    vmin=1.0, vmax=3.0)
    axes[2, 1].set_title("Predicted concentration c_h")
    axes[2, 1].set_aspect("equal")
    fig.colorbar(im_num, ax=axes[2, 1])

    # (2,2): 误差场
    vmax_err = np.max(np.abs(err_grid))
    im_err = axes[2, 2].pcolormesh(X, Y, err_grid, shading="auto",
                                    cmap="coolwarm", vmin=-vmax_err, vmax=vmax_err)
    axes[2, 2].set_title(f"Error c_h - c_exact")
    axes[2, 2].set_aspect("equal")
    fig.colorbar(im_err, ax=axes[2, 2])

    # (2,3): 误差分布直方图
    axes[2, 3].hist(err_grid.ravel(), bins=50, color="gray", edgecolor="black", alpha=0.7)
    axes[2, 3].axvline(x=0.0, color="red", linestyle="--", linewidth=1.5)
    axes[2, 3].set_title("Error histogram")
    axes[2, 3].set_xlabel("Error value")
    axes[2, 3].set_ylabel("Frequency")
    axes[2, 3].grid(True, alpha=0.3)

    # ---------- 公共标注 ----------
    for axx in axes.ravel():
        axx.set_xlabel("x"); axx.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"snapshot_step_{step:06d}.png"),
                dpi=cfg.figure_dpi, bbox_inches="tight")
    plt.close(fig)

def save_error_history(error_history, output_dir):
    if not error_history:
        return
    csv_path = os.path.join(output_dir, "error_history.csv")
    keys = ["step", "time", "l2", "rel_l2", "linf", "rms"]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in error_history:
            f.write(",".join(str(row[k]) for k in keys) + "\n")

    t_arr = np.array([row["time"] for row in error_history], dtype=float)
    l2 = np.array([row["l2"] for row in error_history], dtype=float)
    rel_l2 = np.array([row["rel_l2"] for row in error_history], dtype=float)
    linf = np.array([row["linf"] for row in error_history], dtype=float)

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.0))
    ax.semilogy(t_arr, l2, label="L2 error")
    ax.semilogy(t_arr, rel_l2, label="Relative L2 error")
    ax.semilogy(t_arr, linf, label="Linf error")
    ax.set_xlabel("time"); ax.set_ylabel("error")
    ax.set_title("Error history: DCM vs MMS exact solution")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "error_history.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 9. Main simulation runner
# ============================================================

def run_simulation(cfg: Config):
    """Run a DCM-MLP MMS simulation with the given configuration.

    Returns:
        Dict with 'final_metrics', 'error_history', 'c_final', 'wall_time', etc.
    """
    os.makedirs(cfg.output_dir, exist_ok=True)
    np.random.seed(cfg.seed)
    print(f"  Sparse solver: {_SPARSE_SOLVER}")

    L = cfg.L
    N = cfg.N
    num_steps = int(round(cfg.T_end / cfg.dt))
    wall_start = time.perf_counter()
    training_times: List[Dict[str, float]] = []

    # --- Build VEM space ---
    print("\n[Stage 1] Building VEM space for concentration...")
    mesh_c = make_polygon_mesh_from_box(box=[0.0, L, 0.0, L], nx=N - 1, ny=N - 1)
    space_c = ConformingScalarVESpace2d(mesh_c, p=cfg.vem_order)
    c_dof_pts = dof_points(space_c)

    # --- Build Darcy solver ---
    print("\n[Stage 2] Building mixed VEM Darcy solver (MMS body force)...")
    darcy_solver = MixedDarcyVEMSolver(cfg)

    x = np.linspace(0.0, L, N)
    y = np.linspace(0.0, L, N)
    X, Y = np.meshgrid(x, y, indexing="ij")

    # Initial Darcy solve
    darcy = darcy_solver.solve()
    p_grid = darcy["p_grid"]
    u_grid = darcy["u_grid"]
    v_grid = darcy["v_grid"]
    speed_grid = darcy["speed_grid"]

    # --- Build VEM concentration solver ---
    print("\n[Stage 3] Building VEM characteristic-diffusion solver...")
    vem_c_solver = VEMCharacteristicDiffusionSolver(
        space=space_c, cfg=cfg, u_grid=u_grid, v_grid=v_grid,
        mass_stab_scale=cfg.mass_stab_scale,
        source_quad_order=cfg.vem_quad_order)

    # Mass lumping vector for mass computation
    mass_vec_c = assemble_vem_source_vector(
        space_c, lambda pts: np.ones(pts.shape[:-1], dtype=float), q=cfg.vem_quad_order)

    # --- MLP neural model ---
    print(f"\n[Stage 4] Preparing MLP neural model...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)

    neural = MLPNet(cfg)
    print(f"  MLP width={cfg.mlp_hidden_width}, depth={cfg.mlp_depth}, "
          f"activation={cfg.mlp_activation}, lr={cfg.mlp_lr}")

    # --- Initial condition ---
    print("\n[Stage 5] Fitting initial concentration (t=0)...")
    C0_exact = exact_c(0.0, c_dof_pts[:, 0], c_dof_pts[:, 1])
    C0_dof_np = C0_exact.reshape(-1, 1).astype(np.float32)

    t0 = time.perf_counter()
    loss_init = neural.fit_init(c_dof_pts, C0_dof_np)
    t1 = time.perf_counter()
    training_times.append({"step": 0, "phase": "init", "time": t1 - t0, "loss": loss_init})
    print(f"  Init fit loss: {loss_init:.3e}, time: {t1 - t0:.3f}s")

    C_prev_dof = C0_exact.reshape(-1).astype(np.float64)
    C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, N, L)
    c0_grid = neural.predict(pts_grid_np).reshape(N, N)

    save_snapshot(0, 0.0, p_grid, u_grid, v_grid, c0_grid, X, Y, x, cfg, cfg.output_dir)

    # --- Time stepping ---
    print(f"\n[Stage 6] Time stepping ({num_steps} steps, dt={cfg.dt}, "
          f"sync={cfg.sync_enabled}, rk4={cfg.use_rk4})...")
    main_bar = tqdm(range(1, num_steps + 1), desc="Time stepping", ncols=145)

    error_history: List[Dict] = []

    for step in main_bar:
        current_time = step * cfg.dt

        # A. Update Darcy velocity (constant mobility for MMS — solve once is enough,
        #    but we re-solve for consistency with the general framework)
        darcy = darcy_solver.solve()
        p_grid = darcy["p_grid"]
        u_grid = darcy["u_grid"]
        v_grid = darcy["v_grid"]
        speed_grid = darcy["speed_grid"]
        vem_c_solver.update_velocity(u_grid, v_grid)

        # B. Characteristic tracing
        neural_prev = neural.deepcopy()
        dep_np = vem_c_solver.departure_points()
        C_char_target = neural_prev.predict(dep_np).reshape(-1, 1)

        t0 = time.perf_counter()
        loss_adv = neural.fit_advection(c_dof_pts, C_char_target)
        t1 = time.perf_counter()
        training_times.append({"step": step, "phase": "adv", "time": t1 - t0, "loss": loss_adv})

        C_char_dof = neural.predict(c_dof_pts).reshape(-1)

        # C. MMS source term
        def source_mms(points):
            return source_S(current_time, points[..., 0], points[..., 1], cfg)

        # D. VEM diffusion solve
        C_new_dof = vem_c_solver.step(c_char_dof=C_char_dof, source_fun=source_mms)
        C_prev_dof = C_new_dof.reshape(-1)
        C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, N, L)

        # E. Neural synchronization (configurable)
        if cfg.sync_enabled:
            t0 = time.perf_counter()
            loss_sync = neural.fit_sync(c_dof_pts, C_prev_dof.reshape(-1, 1))
            t1 = time.perf_counter()
            training_times.append({"step": step, "phase": "sync", "time": t1 - t0, "loss": loss_sync})
        else:
            loss_sync = 0.0

        # F. Error against exact solution
        latest_metrics = None
        if step == 1 or step % max(1, cfg.error_every) == 0 or step == num_steps:
            latest_metrics = compute_mms_error(C_prev_grid, current_time, X, Y,
                                               vem_c_solver.M, cfg)
            latest_metrics.update({"step": step, "time": current_time})
            error_history.append(latest_metrics)

        # Progress bar
        if step == 1 or step % max(1, num_steps // 50) == 0 or step == num_steps:
            mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
            postfix = dict(t=f"{current_time:.3f}", adv=f"{loss_adv:.2e}",
                           sync=f"{loss_sync:.2e}", cmin=f"{C_prev_grid.min():.3f}",
                           cmax=f"{C_prev_grid.max():.3f}", mass=f"{mass_c:.3e}")
            if latest_metrics is not None:
                postfix.update(l2=f"{latest_metrics['l2']:.2e}",
                               rel=f"{latest_metrics['rel_l2']:.2e}",
                               linf=f"{latest_metrics['linf']:.2e}")
            main_bar.set_postfix(**postfix)

        # Snapshots
        if step % cfg.vis_every == 0 or step == num_steps:
            save_snapshot(step, current_time, p_grid, u_grid, v_grid, C_prev_grid,
                          X, Y, x, cfg, cfg.output_dir)

    wall_end = time.perf_counter()
    wall_time = wall_end - wall_start

    # --- Final diagnostics ---
    print(f"\n[Stage 7] Final diagnostics...")
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)

    total_train_time = sum(d["time"] for d in training_times)
    print("=" * 80)
    print(f"Configuration: model=MLP, sync={cfg.sync_enabled}, rk4={cfg.use_rk4}")
    print(f"  N={cfg.N}, dt={cfg.dt}, T={cfg.T_end}, L={cfg.L}")
    print(f"  Wall time: {wall_time:.2f}s, Total training time: {total_train_time:.2f}s")

    # Final error
    final_metrics = compute_mms_error(C_prev_grid, cfg.T_end, X, Y, vem_c_solver.M, cfg)
    print(f"  L2 error: {final_metrics['l2']:.6e}")
    print(f"  Relative L2 error: {final_metrics['rel_l2']:.6e}")
    print(f"  Linf error: {final_metrics['linf']:.6e}")
    print(f"  Grid RMS error: {final_metrics['rms']:.6e}")

    # Darcy velocity error
    u_ex_grid = exact_u(X, Y)
    v_ex_grid = exact_v(X, Y)
    u_err = np.sqrt(np.mean((darcy["u_grid"] - u_ex_grid)**2))
    v_err = np.sqrt(np.mean((darcy["v_grid"] - v_ex_grid)**2))
    print(f"  Darcy u RMS error: {u_err:.6e}")
    print(f"  Darcy v RMS error: {v_err:.6e}")

    save_error_history(error_history, cfg.output_dir)
    print("=" * 80)

    # Final snapshots
    save_snapshot(num_steps, cfg.T_end, p_grid, u_grid, v_grid, C_prev_grid,
                  X, Y, x, cfg, cfg.output_dir)

    return {
        "final_metrics": final_metrics,
        "error_history": error_history,
        "c_final": C_prev_grid,
        "wall_time": wall_time,
        "training_times": training_times,
        "config": cfg,
    }


# ============================================================
# 10. Simplified verification script
# ============================================================
def run_verification():
    """Run a simplified (low-resolution, short time) test to verify correctness."""
    print("=" * 80)
    print("MMS DCM + Mixed VEM + VEM + MLP — Verification Run")
    print("=" * 80)

    cfg = Config()

    # --- Mesh (coarse for fast verification) ---
    cfg.N = 100
    cfg.L = 2.0

    # --- Time (short simulation) ---
    cfg.T_end = 1
    cfg.dt = 0.005

    # --- Physics (MMS) ---
    cfg.phi = 1.0
    cfg.kappa_x = 1.0
    cfg.kappa_y = 1.0
    cfg.mu = 1.0
    cfg.D = 0.005

    # --- MLP (reduced epochs for fast test) ---
    cfg.mlp_hidden_width = 64
    cfg.mlp_depth = 3
    cfg.mlp_activation = "tanh"
    cfg.mlp_lr = 5e-4
    cfg.mlp_epochs_init = 30000
    cfg.mlp_epochs_adv = 12000
    cfg.mlp_epochs_sync = 300
    cfg.mlp_predict_batch = 8192

    # --- Switches ---
    cfg.sync_enabled = True
    cfg.use_rk4 = True

    # --- Output ---
    cfg.output_dir = "outputs/mms_verification"
    cfg.vis_every = 20
    cfg.error_every = 5
    cfg.figure_dpi = 100
    cfg.seed = 42

    # Print config summary
    num_steps = int(round(cfg.T_end / cfg.dt))
    print(f"  Domain: [{0}, {cfg.L}]^2, N = {cfg.N}")
    print(f"  Time: T={cfg.T_end}, dt={cfg.dt}, steps={num_steps}")
    print(f"  Physics: φ={cfg.phi}, κ=({cfg.kappa_x},{cfg.kappa_y}), μ={cfg.mu}, D={cfg.D}")
    print(f"  MLP: width={cfg.mlp_hidden_width}, depth={cfg.mlp_depth}, "
          f"lr={cfg.mlp_lr}")
    print(f"  Training epochs: init={cfg.mlp_epochs_init}, "
          f"adv={cfg.mlp_epochs_adv}, sync={cfg.mlp_epochs_sync}")
    print()

    try:
        result = run_simulation(cfg)
        fm = result["final_metrics"]
        print(f"\n{'='*80}")
        print(f"VERIFICATION COMPLETE")
        print(f"  Final L2 error:       {fm['l2']:.6e}")
        print(f"  Final relative L2:    {fm['rel_l2']:.6e}")
        print(f"  Final Linf error:     {fm['linf']:.6e}")
        print(f"  Wall time:            {result['wall_time']:.1f}s")
        print(f"{'='*80}")

        # Sanity checks
        assert fm["rel_l2"] < 1.0, f"Relative L2 error {fm['rel_l2']:.4e} is unreasonably large"
        print("\n✓ All sanity checks passed — code runs without errors.")

        return result

    except Exception as e:
        print(f"\n✗ VERIFICATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        raise


# ============================================================
# 11. __main__ block
# ============================================================
if __name__ == "__main__":
    run_verification()
