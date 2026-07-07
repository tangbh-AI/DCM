"""
dcm_mvem_vem_mlp.py

DCM (Deep Characteristic Method) + mixed VEM Darcy + scalar VEM concentration
for miscible displacement with Gaussian injection/production wells.

Uses an **MLP (Multilayer Perceptron)** neural network (PyTorch, Adam optimizer)
to represent the concentration field. The DCM evaluates the frozen network at
RK4 departure points instead of interpolating nodal values.

Problem setup (from numerical_test/common.py):
  - Domain: [0, 1]^2, no-flux BCs everywhere
  - Darcy flow: u = -(K/mu(c))*grad(p), div(u) = q_I - q_P
  - Transport: phi * dc/dt + u*grad(c) - div(d_m * grad(c)) = (c_inj - c) * q_I
  - Permeability: K(x,y) = max(exp(-((y-0.5-0.1*sin(10*x))/0.1)^2), 0.01)
  - Viscosity: quarter-power mixing rule mu(c)
  - Wells: Gaussian injector at (0.25, 0.25), producer at (0.75, 0.75)

MLP architecture:
  - width x depth hidden layers, Tanh activation
  - Adam optimizer with configurable learning rate
  - Separate epoch counts for init / advection / sync fitting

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
from scipy.linalg import cho_factor, cho_solve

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


# ============================================================
# 1. Configuration
# ============================================================
@dataclass
class Config:
    """Master configuration for DCM-MLP simulation."""

    # --- Domain ---
    L: float = 1.0

    # --- Mesh (h = L/(N-1)) ---
    N: int = 128

    # --- Time ---
    T_end: float = 1.0
    dt: float = 1e-3

    # --- Physical parameters ---
    phi: float = 0.2
    kappa: float = 1.0
    d_m: float = 1e-2
    mu0: float = 0.9
    mu1: float = 1.3

    # --- Wells ---
    sigma: float = 0.05
    Q: float = 0.1
    inj_x: float = 0.25
    inj_y: float = 0.25
    prod_x: float = 0.75
    prod_y: float = 0.75
    c_inj: float = 1.0

    # --- Permeability field ---
    permeability_floor: float = 0.01
    permeability_channel_amp: float = 0.1
    permeability_channel_width: float = 0.1
    permeability_channel_freq: float = 10.0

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
    sync_enabled: bool = True       # Neural synchronization on/off
    use_rk4: bool = True            # RK4 vs first-order Euler for characteristics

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
    make_interactive_plots: bool = False
    output_dir: str = "outputs/mlp_default"
    figure_dpi: int = 120

    # --- Reference solver ---
    compare_reference: bool = True

    # --- Reproducibility ---
    seed: int = 42


# ============================================================
# 2. Physical parameter functions
# ============================================================
def permeability_np(points, cfg: Config):
    """Variable permeability: K(x,y) = max(exp(-((y-0.5-0.1sin(10x))/0.1)^2), 0.01)."""
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    centerline = 0.5 + cfg.permeability_channel_amp * np.sin(cfg.permeability_channel_freq * x)
    raw = np.exp(-((y - centerline) / cfg.permeability_channel_width) ** 2)
    return cfg.kappa * np.maximum(raw, cfg.permeability_floor)


def _gaussian_normalization(x0: float, y0: float, sigma: float) -> float:
    s2 = math.sqrt(2.0) * sigma
    factor = math.sqrt(math.pi / 2.0) * sigma
    ix = factor * (math.erf((1.0 - x0) / s2) + math.erf(x0 / s2))
    iy = factor * (math.erf((1.0 - y0) / s2) + math.erf(y0 / s2))
    return ix * iy


def make_gaussian_well(x0: float, y0: float, sigma: float, Q: float) -> Callable:
    norm = _gaussian_normalization(x0, y0, sigma)
    def well(points):
        x = np.asarray(points)[..., 0]
        y = np.asarray(points)[..., 1]
        r2 = (x - x0) ** 2 + (y - y0) ** 2
        return Q * np.exp(-r2 / (2.0 * sigma ** 2)) / norm
    return well


def mu_np(c, cfg: Config):
    """Quarter-power mixing rule for viscosity."""
    c = np.asarray(c, dtype=float)
    ratio = (cfg.mu0 / cfg.mu1) ** 0.25
    return cfg.mu0 * (ratio * c + (1.0 - c)) ** (-4.0)


def mobility_np(c, permeability, cfg: Config):
    """Mobility lambda(c,x) = K(x) / mu(c)."""
    return np.asarray(permeability, dtype=float) / mu_np(c, cfg)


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
# 5. Mixed VEM Darcy solver
# ============================================================
class MixedDarcyVEMSolver:
    """Lowest-order mixed VEM for the Darcy subsystem."""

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

        xc = (np.arange(self.nx, dtype=float) + 0.5) * self.h
        yc = (np.arange(self.ny, dtype=float) + 0.5) * self.h
        Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
        self.cell_bc = np.stack([Xc.ravel(), Yc.ravel()], axis=1)
        self.cell_area = np.full(self.num_cells, self.area, dtype=float)
        self.K_cell = permeability_np(self.cell_bc, cfg)

        self.x = np.linspace(0.0, self.L, self.N)
        self.y = np.linspace(0.0, self.L, self.N)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.grid_points = np.stack([self.X, self.Y], axis=-1)
        self.K_grid = permeability_np(self.grid_points, cfg)

        self._build_edges_and_cell_connectivity()
        self._precompute_local_mvem_geometry()

        qI = make_gaussian_well(cfg.inj_x, cfg.inj_y, cfg.sigma, cfg.Q)
        qP = make_gaussian_well(cfg.prod_x, cfg.prod_y, cfg.sigma, cfg.Q)
        self.source_fun = lambda pts: np.asarray(qI(pts)) - np.asarray(qP(pts))

        self.B = self._assemble_divergence_matrix()
        self.B_free = self.B[:, self.free_edges].tocsr()
        self.pressure_mean_vec = self.cell_area.copy()
        self.source_vec = self._integrate_cell_source(self.source_fun)

        total_source = float(np.sum(self.source_vec))
        if abs(total_source) > 1e-13:
            self.source_vec -= total_source / float(np.sum(self.cell_area)) * self.cell_area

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

    def _integrate_cell_source(self, source_fun) -> np.ndarray:
        q = max(1, int(self.source_quad_order))
        gp, gw = np.polynomial.legendre.leggauss(q)
        detJ = 0.25 * self.h * self.h
        values = np.zeros(self.num_cells, dtype=float)
        x0_all = np.repeat(np.arange(self.nx, dtype=float), self.ny) * self.h
        y0_all = np.tile(np.arange(self.ny, dtype=float), self.nx) * self.h
        for a, xi in enumerate(gp):
            xq = x0_all + 0.5 * (xi + 1.0) * self.h
            wx = gw[a]
            for b, eta in enumerate(gp):
                yq = y0_all + 0.5 * (eta + 1.0) * self.h
                pts = np.stack([xq, yq], axis=1)
                values += wx * gw[b] * detJ * np.asarray(source_fun(pts), dtype=float).reshape(-1)
        return values

    def _assemble_flux_mass_matrix(self, lambda_cell: np.ndarray) -> csr_matrix:
        A = lil_matrix((self.num_edges, self.num_edges), dtype=np.float64)
        base_cons = self.local_consistency
        base_stab = self.local_stabilization
        for c in range(self.num_cells):
            lam = max(float(lambda_cell[c]), 1e-14)
            inv_lam = 1.0 / lam
            A_loc_out = inv_lam * (base_cons + self.stab_scale * base_stab)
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

    def solve(self, c_grid: np.ndarray):
        c_cell = sample_grid_bilinear(c_grid, self.cell_bc, self.cfg.L)
        c_cell = np.clip(c_cell, 0.0, 1.0)
        lambda_cell = mobility_np(c_cell, self.K_cell, self.cfg)

        A = self._assemble_flux_mass_matrix(lambda_cell)
        A_free = A[self.free_edges][:, self.free_edges].tocsr()
        B_free = self.B_free
        m_col = csr_matrix(self.pressure_mean_vec.reshape(-1, 1))
        m_row = csr_matrix(self.pressure_mean_vec.reshape(1, -1))

        zero_ep = csr_matrix((self.num_free_edges, self.num_cells), dtype=float)
        zero_pe = csr_matrix((self.num_cells, self.num_free_edges), dtype=float)
        zero_pp = csr_matrix((self.num_cells, self.num_cells), dtype=float)
        zero_e1 = csr_matrix((self.num_free_edges, 1), dtype=float)
        zero_1e = csr_matrix((1, self.num_free_edges), dtype=float)
        zero_11 = csr_matrix((1, 1), dtype=float)

        system = bmat([
            [A_free, -B_free.T, zero_e1],
            [B_free, zero_pp, m_col],
            [zero_1e, m_row, zero_11],
        ], format="csr")
        rhs = np.concatenate([
            np.zeros(self.num_free_edges, dtype=float),
            self.source_vec,
            np.array([0.0], dtype=float),
        ])
        sol = _spsolve(system, rhs)
        flux_free = sol[:self.num_free_edges]
        p_cell = sol[self.num_free_edges:self.num_free_edges + self.num_cells]

        flux_all = np.zeros(self.num_edges, dtype=float)
        flux_all[self.free_edges] = flux_free

        u_cell, v_cell = self._cell_velocity_from_fluxes(flux_all)
        p_grid = self._cell_to_node_average(p_cell.reshape(self.nx, self.ny))
        u_grid = self._cell_to_node_average(u_cell)
        v_grid = self._cell_to_node_average(v_cell)

        u_grid[0, :] = 0.0; u_grid[-1, :] = 0.0
        v_grid[:, 0] = 0.0; v_grid[:, -1] = 0.0

        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)
        return {
            "p_grid": p_grid, "p_cell": p_cell.reshape(self.nx, self.ny),
            "u_grid": u_grid, "v_grid": v_grid,
            "u_cell": u_cell, "v_cell": v_cell,
            "flux_edge": flux_all, "speed_grid": speed_grid,
            "K_grid": self.K_grid, "X": self.X, "Y": self.Y,
            "x": self.x, "y": self.y,
        }


# Alias for backward compatibility
DarcyNeumannVEMSolver = MixedDarcyVEMSolver


# ============================================================
# 6. VEM Characteristic Diffusion Solver
# ============================================================
class VEMCharacteristicDiffusionSolver:
    """Characteristic tracing + VEM diffusion for concentration."""

    def __init__(self, space, cfg: Config, u_grid, v_grid,
                 diffusion_func, mass_stab_scale=1.0, source_quad_order=4):
        self.space = space
        self.mesh = space.mesh
        self.cfg = cfg
        self.dt = cfg.dt
        self.L = cfg.L
        self.porosity = cfg.phi
        self.u_grid = u_grid
        self.v_grid = v_grid
        self.diffusion_func = diffusion_func
        self.source_quad_order = source_quad_order
        self.points = dof_points(space)

        cell_bc = get_cell_barycenters(self.mesh)
        u_cell = sample_grid_bilinear(u_grid, cell_bc, cfg.L)
        v_cell = sample_grid_bilinear(v_grid, cell_bc, cfg.L)
        cell_diffusion = diffusion_func(cell_bc, u_cell, v_cell)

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
# 7. Traditional reference solver: Q1 FEM
# ============================================================
def q1_shape_and_grad_ref(xi: float, eta: float):
    Nvals = 0.25 * np.array([
        (1.0 - xi) * (1.0 - eta), (1.0 + xi) * (1.0 - eta),
        (1.0 + xi) * (1.0 + eta), (1.0 - xi) * (1.0 + eta),
    ], dtype=float)
    dN_dxi = 0.25 * np.array([
        -(1.0 - eta), (1.0 - eta), (1.0 + eta), -(1.0 + eta),
    ], dtype=float)
    dN_deta = 0.25 * np.array([
        -(1.0 - xi), -(1.0 + xi), (1.0 + xi), (1.0 - xi),
    ], dtype=float)
    return Nvals, dN_dxi, dN_deta


class Q1FEMCharacteristicSolver:
    """Traditional reference: characteristic tracing + bilinear Q1 FEM."""

    def __init__(self, cfg: Config, u_grid, v_grid):
        self.cfg = cfg
        self.N = cfg.N
        self.L = cfg.L
        self.dt = cfg.dt
        self.porosity = cfg.phi
        self.h = cfg.L / (cfg.N - 1)
        self.u_grid = u_grid
        self.v_grid = v_grid

        x = np.linspace(0.0, cfg.L, cfg.N)
        y = np.linspace(0.0, cfg.L, cfg.N)
        X, Y = np.meshgrid(x, y, indexing="ij")
        self.points = np.stack([X.ravel(), Y.ravel()], axis=1)

        print("  Assembling Q1 FEM mass and diffusion matrices...")
        self.M, self.K = self._assemble_mass_and_diffusion()
        self.A = cfg.phi * self.M + cfg.dt * self.K
        self.ones = np.ones(cfg.N * cfg.N, dtype=float)

        print("  Precomputing Q1 FEM source quadrature...")
        self.src_rows, self.src_weights, self.src_points = self._precompute_source_quadrature()

    def node_id(self, i: int, j: int) -> int:
        return i * self.N + j

    def _local_q1_matrices(self):
        h = self.h
        detJ = h * h / 4.0
        invJ_factor = 2.0 / h
        gp = [-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
        Mloc = np.zeros((4, 4), dtype=float)
        Kloc = np.zeros((4, 4), dtype=float)
        for xi in gp:
            for eta in gp:
                Nvals, dN_dxi, dN_deta = q1_shape_and_grad_ref(xi, eta)
                grads = np.stack([dN_dxi * invJ_factor, dN_deta * invJ_factor], axis=1)
                Mloc += detJ * np.outer(Nvals, Nvals)
                Kloc += detJ * self.cfg.d_m * (grads @ grads.T)
        return Mloc, Kloc

    def _assemble_mass_and_diffusion(self):
        ndof = self.N * self.N
        Mloc, Kloc = self._local_q1_matrices()
        rows, cols, mdata, kdata = [], [], [], []
        for i in range(self.N - 1):
            for j in range(self.N - 1):
                dofs = [self.node_id(i, j), self.node_id(i + 1, j),
                        self.node_id(i + 1, j + 1), self.node_id(i, j + 1)]
                for a in range(4):
                    for b in range(4):
                        rows.append(dofs[a]); cols.append(dofs[b])
                        mdata.append(Mloc[a, b]); kdata.append(Kloc[a, b])
        M = coo_matrix((mdata, (rows, cols)), shape=(ndof, ndof), dtype=float).tocsr()
        K = coo_matrix((kdata, (rows, cols)), shape=(ndof, ndof), dtype=float).tocsr()
        return M, K

    def update_velocity(self, u_grid, v_grid):
        self.u_grid = u_grid
        self.v_grid = v_grid

    def _transport_velocity_at(self, points):
        pts = np.asarray(points, dtype=np.float64)
        u = sample_grid_bilinear(self.u_grid, pts, self.L) / self.porosity
        v = sample_grid_bilinear(self.v_grid, pts, self.L) / self.porosity
        return np.stack([u, v], axis=1)

    def departure_points_rk4(self):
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
        x0 = self.points.copy()
        dt = self.dt
        b = self._transport_velocity_at(x0)
        dep = x0 - dt * b
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def departure_points(self):
        if self.cfg.use_rk4:
            return self.departure_points_rk4()
        else:
            return self.departure_points_euler()

    def _precompute_source_quadrature(self):
        h = self.h
        detJ = h * h / 4.0
        gp = [-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]
        rows, weights, pts_list = [], [], []
        for i in range(self.N - 1):
            for j in range(self.N - 1):
                dofs = [self.node_id(i, j), self.node_id(i + 1, j),
                        self.node_id(i + 1, j + 1), self.node_id(i, j + 1)]
                coords = np.array([
                    [i * h, j * h], [(i + 1) * h, j * h],
                    [(i + 1) * h, (j + 1) * h], [i * h, (j + 1) * h],
                ], dtype=float)
                for xi in gp:
                    for eta in gp:
                        Nvals, _, _ = q1_shape_and_grad_ref(xi, eta)
                        pt = Nvals @ coords
                        for a in range(4):
                            rows.append(dofs[a])
                            weights.append(detJ * Nvals[a])
                            pts_list.append((float(pt[0]), float(pt[1])))
        return (np.asarray(rows, dtype=np.int64),
                np.asarray(weights, dtype=float),
                np.asarray(pts_list, dtype=float))

    def assemble_source_vector(self, source_fun):
        b = np.zeros(self.N * self.N, dtype=float)
        svals = np.asarray(source_fun(self.src_points), dtype=float).reshape(-1)
        np.add.at(b, self.src_rows, self.src_weights * svals)
        return b

    def mass(self, c_grid):
        c_vec = np.asarray(c_grid, dtype=float).reshape(-1)
        return self.porosity * float(self.ones @ (self.M @ c_vec))

    def step(self, c_prev_grid):
        dep = self.departure_points()
        c_char_vec = sample_grid_bilinear(c_prev_grid, dep, self.L).reshape(-1)
        c_char_grid = c_char_vec.reshape(self.N, self.N)

        def source_current(points):
            pts = np.asarray(points, dtype=float)
            shape = pts.shape[:-1]
            c_eval = sample_grid_bilinear(c_char_grid, pts.reshape(-1, 2), self.L).reshape(shape)
            qI = make_gaussian_well(self.cfg.inj_x, self.cfg.inj_y,
                                    self.cfg.sigma, self.cfg.Q)
            return (self.cfg.c_inj - c_eval) * qI(pts)

        F = self.assemble_source_vector(source_current)
        rhs = self.porosity * (self.M @ c_char_vec) + self.dt * F
        c_new_vec = _spsolve(self.A, rhs)
        c_new_grid = c_new_vec.reshape(self.N, self.N)
        return c_new_grid, c_char_grid


# ============================================================
# 8. MLP Neural Network (PyTorch)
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
# 9. Error metrics and visualization
# ============================================================
def compute_error_metrics(c_num_grid, c_ref_grid, M_ref, phi, mass_num, mass_ref):
    num = np.asarray(c_num_grid, dtype=float).reshape(-1)
    ref = np.asarray(c_ref_grid, dtype=float).reshape(-1)
    diff = num - ref
    l2 = math.sqrt(max(float(diff @ (M_ref @ diff)), 0.0))
    ref_l2 = math.sqrt(max(float(ref @ (M_ref @ ref)), 0.0))
    rel_l2 = l2 / (ref_l2 + 1e-14)
    linf = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff ** 2)))
    return {
        "l2": l2, "rel_l2": rel_l2, "linf": linf, "rms": rms,
        "mass_num": float(mass_num), "mass_ref": float(mass_ref),
        "mass_abs_err": abs(float(mass_num) - float(mass_ref)),
        "mass_rel_err": abs(float(mass_num) - float(mass_ref)) / (abs(float(mass_ref)) + 1e-14),
    }


def save_permeability_plot(X, Y, K_grid, output_dir):
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.5))
    im = ax.pcolormesh(X, Y, K_grid, shading="auto", cmap="viridis")
    ax.set_title("Variable permeability K(x, y)")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "permeability_K.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_snapshot(step, current_time, p_grid, u_grid, v_grid, c_grid, K_grid,
                  X, Y, x, cfg, output_dir):
    N = cfg.N
    mid_j = N // 2
    fig, axes = plt.subplots(2, 4, figsize=(23, 10))

    imK = axes[0, 0].pcolormesh(X, Y, K_grid, shading="auto", cmap="viridis")
    axes[0, 0].set_title("Permeability K(x,y)"); axes[0, 0].set_aspect("equal")
    fig.colorbar(imK, ax=axes[0, 0])

    im0 = axes[0, 1].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0, 1].set_title(f"Pressure p_h, t={current_time:.3f}")
    axes[0, 1].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5, label="Injector")
    axes[0, 1].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5, label="Producer")
    axes[0, 1].legend(loc="best"); axes[0, 1].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0, 1])

    axes[0, 2].contour(X, Y, p_grid, levels=20)
    axes[0, 2].set_title("Pressure contours"); axes[0, 2].set_aspect("equal")

    skip = max(1, N // 24)
    axes[0, 3].quiver(X[::skip, ::skip], Y[::skip, ::skip],
                       u_grid[::skip, ::skip], v_grid[::skip, ::skip])
    axes[0, 3].set_title("Darcy velocity field u_h"); axes[0, 3].set_aspect("equal")

    im1 = axes[1, 0].pcolormesh(X, Y, np.sqrt(u_grid**2 + v_grid**2),
                                 shading="auto", cmap="viridis")
    axes[1, 0].set_title("Velocity magnitude |u_h|"); axes[1, 0].set_aspect("equal")
    fig.colorbar(im1, ax=axes[1, 0])

    im2 = axes[1, 1].pcolormesh(X, Y, c_grid, shading="auto", cmap="viridis",
                                 vmin=0.0, vmax=1.0)
    axes[1, 1].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5)
    axes[1, 1].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5)
    axes[1, 1].set_title(f"DCM concentration c_h, t={current_time:.3f}")
    axes[1, 1].set_aspect("equal")
    fig.colorbar(im2, ax=axes[1, 1])

    axes[1, 2].plot(x, c_grid[:, mid_j], label="DCM concentration")
    axes[1, 2].set_ylim(-0.05, 1.05)
    axes[1, 2].set_title("Centerline y = L/2"); axes[1, 2].legend(); axes[1, 2].grid(True, alpha=0.3)

    axes[1, 3].contour(X, Y, c_grid, levels=20)
    axes[1, 3].set_title("Concentration contours"); axes[1, 3].set_aspect("equal")

    for axx in axes.ravel():
        axx.set_xlabel("x"); axx.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"snapshot_step_{step:06d}.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_comparison_snapshot(step, current_time, c_num_grid, c_ref_grid, X, Y, x,
                             metrics, output_dir):
    diff = c_num_grid - c_ref_grid
    mid_j = c_num_grid.shape[0] // 2

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))

    im0 = axes[0].pcolormesh(X, Y, c_num_grid, shading="auto", cmap="viridis",
                              vmin=0.0, vmax=1.0)
    axes[0].set_title("DCM c"); axes[0].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X, Y, c_ref_grid, shading="auto", cmap="viridis",
                              vmin=0.0, vmax=1.0)
    axes[1].set_title("Reference: characteristic + Q1 FEM"); axes[1].set_aspect("equal")
    fig.colorbar(im1, ax=axes[1])

    vmax = max(float(np.max(np.abs(diff))), 1e-14)
    im2 = axes[2].pcolormesh(X, Y, diff, shading="auto", cmap="coolwarm",
                              vmin=-vmax, vmax=vmax)
    axes[2].set_title(f"Difference, t={current_time:.3f}\n"
                      f"L2={metrics['l2']:.3e}, rel={metrics['rel_l2']:.3e}")
    axes[2].set_aspect("equal")
    fig.colorbar(im2, ax=axes[2])

    axes[3].plot(x, c_num_grid[:, mid_j], label="DCM")
    axes[3].plot(x, c_ref_grid[:, mid_j], "--", label="Reference FEM")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_title("Centerline comparison, y=L/2")
    axes[3].set_xlabel("x"); axes[3].set_ylabel("c")
    axes[3].grid(True, alpha=0.3); axes[3].legend()

    for ax in axes[:3]:
        ax.set_xlabel("x"); ax.set_ylabel("y")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"comparison_step_{step:06d}.png"),
                dpi=120, bbox_inches="tight")
    plt.close(fig)


def save_error_history(error_history, output_dir):
    if not error_history:
        return
    csv_path = os.path.join(output_dir, "error_history.csv")
    keys = list(error_history[0].keys())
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
    ax.set_title("Error history: DCM vs characteristic+Q1 FEM reference")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "error_history.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 10. Main simulation runner
# ============================================================

def run_simulation(cfg: Config):
    """Run a DCM-MLP simulation with the given configuration.

    Returns:
        Dict with 'final_metrics', 'error_history', 'c_final', 'c_ref_final',
        'wall_time', and 'training_times'.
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
    print("\n[Stage 2] Building mixed VEM Darcy solver...")
    darcy_solver = MixedDarcyVEMSolver(cfg)

    x = np.linspace(0.0, L, N)
    y = np.linspace(0.0, L, N)
    X, Y = np.meshgrid(x, y, indexing="ij")
    K_grid_fixed = permeability_np(np.stack([X, Y], axis=-1), cfg)
    save_permeability_plot(X, Y, K_grid_fixed, cfg.output_dir)

    C_prev_dof = np.zeros(c_dof_pts.shape[0], dtype=np.float64)
    C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, N, L)

    darcy = darcy_solver.solve(C_prev_grid)
    p_grid = darcy["p_grid"]
    u_grid = darcy["u_grid"]
    v_grid = darcy["v_grid"]
    speed_grid = darcy["speed_grid"]
    K_grid = darcy["K_grid"]

    def diffusion_func(points, u, v):
        return cfg.d_m * np.ones(points.shape[0], dtype=float)

    # --- Build VEM concentration solver ---
    print("\n[Stage 3] Building VEM characteristic-diffusion solver...")
    vem_c_solver = VEMCharacteristicDiffusionSolver(
        space=space_c, cfg=cfg, u_grid=u_grid, v_grid=v_grid,
        diffusion_func=diffusion_func, mass_stab_scale=cfg.mass_stab_scale,
        source_quad_order=cfg.vem_quad_order)

    mass_vec_c = assemble_vem_source_vector(
        space_c, lambda pts: np.ones(pts.shape[:-1], dtype=float), q=cfg.vem_quad_order)

    # --- Reference solver ---
    print("\n[Stage 4] Preparing reference solver...")
    fem_ref_solver = None
    C_ref_grid = None
    error_history: List[Dict] = []
    if cfg.compare_reference:
        C_ref_grid = np.zeros((N, N), dtype=np.float64)
        fem_ref_solver = Q1FEMCharacteristicSolver(cfg, u_grid=u_grid, v_grid=v_grid)

    # --- MLP neural model ---
    print(f"\n[Stage 5] Preparing MLP neural model...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)

    neural = MLPNet(cfg)
    print(f"  MLP width={cfg.mlp_hidden_width}, depth={cfg.mlp_depth}, "
          f"activation={cfg.mlp_activation}, lr={cfg.mlp_lr}")

    # --- Initial condition ---
    print("\n[Stage 6] Initializing concentration field at t=0...")
    C0_dof_np = np.zeros((c_dof_pts.shape[0], 1), dtype=np.float32)
    t0 = time.perf_counter()
    loss_init = neural.fit_init(c_dof_pts, C0_dof_np)
    t1 = time.perf_counter()
    training_times.append({"step": 0, "phase": "init", "time": t1 - t0, "loss": loss_init})
    print(f"  Init fit loss: {loss_init:.3e}, time: {t1 - t0:.3f}s")

    c0_grid = neural.predict(pts_grid_np).reshape(N, N)
    save_snapshot(0, 0.0, p_grid, u_grid, v_grid, c0_grid, K_grid, X, Y, x, cfg, cfg.output_dir)

    # --- Time stepping ---
    print(f"\n[Stage 7] Time stepping ({num_steps} steps, dt={cfg.dt}, "
          f"sync={cfg.sync_enabled}, rk4={cfg.use_rk4})...")
    main_bar = tqdm(range(1, num_steps + 1), desc="Time stepping", ncols=145)

    for step in main_bar:
        current_time = step * cfg.dt

        # A. Update Darcy velocity
        darcy = darcy_solver.solve(C_prev_grid)
        p_grid = darcy["p_grid"]
        u_grid = darcy["u_grid"]
        v_grid = darcy["v_grid"]
        speed_grid = darcy["speed_grid"]
        K_grid = darcy["K_grid"]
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

        # C. Source term
        qI = make_gaussian_well(cfg.inj_x, cfg.inj_y, cfg.sigma, cfg.Q)

        def source_current(points):
            c_eval = neural.predict(points)
            return (cfg.c_inj - c_eval) * qI(points)

        # D. VEM diffusion solve
        C_new_dof = vem_c_solver.step(c_char_dof=C_char_dof, source_fun=source_current)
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

        # F. Reference solution
        latest_metrics = None
        if cfg.compare_reference and fem_ref_solver is not None and C_ref_grid is not None:
            darcy_ref = darcy_solver.solve(C_ref_grid)
            fem_ref_solver.update_velocity(darcy_ref["u_grid"], darcy_ref["v_grid"])
            C_ref_grid, _ = fem_ref_solver.step(C_ref_grid)

            if step == 1 or step % max(1, cfg.error_every) == 0 or step == num_steps:
                mass_num = cfg.phi * float(mass_vec_c @ C_prev_dof)
                mass_ref = fem_ref_solver.mass(C_ref_grid)
                latest_metrics = compute_error_metrics(
                    C_prev_grid, C_ref_grid, fem_ref_solver.M,
                    cfg.phi, mass_num=mass_num, mass_ref=mass_ref)
                latest_metrics.update({"step": step, "time": current_time})
                error_history.append(latest_metrics)

        # Progress bar
        if step == 1 or step % max(1, num_steps // 50) == 0 or step == num_steps:
            mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
            postfix = dict(t=f"{current_time:.3f}", adv=f"{loss_adv:.2e}",
                           sync=f"{loss_sync:.2e}", cmin=f"{C_prev_grid.min():.2e}",
                           cmax=f"{C_prev_grid.max():.2e}", mass=f"{mass_c:.3e}")
            if latest_metrics is not None:
                postfix.update(l2=f"{latest_metrics['l2']:.2e}",
                               rel=f"{latest_metrics['rel_l2']:.2e}",
                               linf=f"{latest_metrics['linf']:.2e}")
            main_bar.set_postfix(**postfix)

        # Snapshots
        if step % cfg.vis_every == 0 or step == num_steps:
            save_snapshot(step, current_time, p_grid, u_grid, v_grid, C_prev_grid,
                          K_grid, X, Y, x, cfg, cfg.output_dir)
            if cfg.compare_reference and C_ref_grid is not None:
                if latest_metrics is None:
                    mass_num = cfg.phi * float(mass_vec_c @ C_prev_dof)
                    mass_ref = fem_ref_solver.mass(C_ref_grid)
                    latest_metrics = compute_error_metrics(
                        C_prev_grid, C_ref_grid, fem_ref_solver.M,
                        cfg.phi, mass_num=mass_num, mass_ref=mass_ref)
                save_comparison_snapshot(step, current_time, C_prev_grid, C_ref_grid,
                                         X, Y, x, latest_metrics, cfg.output_dir)

    wall_end = time.perf_counter()
    wall_time = wall_end - wall_start

    # --- Final diagnostics ---
    print(f"\n[Stage 8] Final diagnostics...")
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)

    total_train_time = sum(d["time"] for d in training_times)
    print("=" * 80)
    print(f"Configuration: model=MLP, sync={cfg.sync_enabled}, rk4={cfg.use_rk4}")
    print(f"  N={cfg.N}, dt={cfg.dt}, T={cfg.T_end}")
    print(f"  Wall time: {wall_time:.2f}s, Total training time: {total_train_time:.2f}s")

    final_metrics = None
    if cfg.compare_reference and C_ref_grid is not None and fem_ref_solver is not None:
        mass_ref = fem_ref_solver.mass(C_ref_grid)
        final_metrics = compute_error_metrics(
            C_prev_grid, C_ref_grid, fem_ref_solver.M,
            cfg.phi, mass_num=mass_c, mass_ref=mass_ref)
        print(f"  L2 error: {final_metrics['l2']:.6e}")
        print(f"  Relative L2 error: {final_metrics['rel_l2']:.6e}")
        print(f"  Linf error: {final_metrics['linf']:.6e}")
        print(f"  Grid RMS error: {final_metrics['rms']:.6e}")
        print(f"  Mass absolute error: {final_metrics['mass_abs_err']:.6e}")
        print(f"  Mass relative error: {final_metrics['mass_rel_err']:.6e}")
        save_error_history(error_history, cfg.output_dir)
    print("=" * 80)

    # Final snapshots
    if cfg.compare_reference and C_ref_grid is not None and fem_ref_solver is not None:
        if final_metrics is None:
            mass_ref = fem_ref_solver.mass(C_ref_grid)
            final_metrics = compute_error_metrics(
                C_prev_grid, C_ref_grid, fem_ref_solver.M,
                cfg.phi, mass_num=mass_c, mass_ref=mass_ref)
        save_comparison_snapshot(num_steps, cfg.T_end, C_prev_grid, C_ref_grid,
                                 X, Y, x, final_metrics, cfg.output_dir)
    else:
        save_snapshot(num_steps, cfg.T_end, p_grid, u_grid, v_grid, C_prev_grid,
                      K_grid, X, Y, x, cfg, cfg.output_dir)

    return {
        "final_metrics": final_metrics,
        "error_history": error_history,
        "c_final": C_prev_grid,
        "c_ref_final": C_ref_grid,
        "wall_time": wall_time,
        "training_times": training_times,
        "config": cfg,
    }


# ============================================================
# 11. __main__ block — modify parameters here for different experiments
# ============================================================

if __name__ == "__main__":
    # Build configuration — tweak any field below
    cfg = Config()

    # ---- Mesh ----
    cfg.N = 128                         # grid resolution (h = L/(N-1))

    # ---- Time ----
    cfg.T_end = 1.0                     # final simulation time
    cfg.dt = 1e-3                       # time step size

    # ---- Physics ----
    cfg.phi = 0.2                       # porosity
    cfg.kappa = 1.0                     # permeability magnitude
    cfg.d_m = 1e-2                      # molecular diffusion coefficient
    cfg.mu0 = 0.9                       # resident fluid viscosity (c=0)
    cfg.mu1 = 1.3                       # injected fluid viscosity (c=1)

    # ---- Wells ----
    cfg.sigma = 0.05                    # Gaussian well width
    cfg.Q = 0.1                         # well strength
    cfg.inj_x = 0.25                    # injector x-coordinate
    cfg.inj_y = 0.25                    # injector y-coordinate
    cfg.prod_x = 0.75                   # producer x-coordinate
    cfg.prod_y = 0.75                   # producer y-coordinate
    cfg.c_inj = 1.0                     # injected concentration

    # ---- Permeability field ----
    cfg.permeability_floor = 0.01       # minimum permeability
    cfg.permeability_channel_amp = 0.1  # channel sine amplitude
    cfg.permeability_channel_width = 0.1  # channel Gaussian width
    cfg.permeability_channel_freq = 10.0  # channel sine frequency

    # ---- MLP hyperparameters ----
    cfg.mlp_hidden_width = 128          # neurons per hidden layer
    cfg.mlp_depth = 4                   # number of hidden layers
    cfg.mlp_activation = "tanh"         # activation: tanh, relu, sigmoid
    cfg.mlp_lr = 5e-4                   # Adam learning rate
    cfg.mlp_epochs_init = 60000         # epochs for initial condition fit
    cfg.mlp_epochs_adv = 25000          # epochs per advection step
    cfg.mlp_epochs_sync = 800           # epochs per synchronization step
    cfg.mlp_predict_batch = 32768       # batch size for prediction

    # ---- Ablation switches ----
    cfg.sync_enabled = True             # neural synchronization on/off
    cfg.use_rk4 = True                  # RK4 vs first-order Euler

    # ---- Output ----
    cfg.output_dir = "outputs/mlp_default"
    cfg.vis_every = 500                 # save snapshot every N steps
    cfg.error_every = 20                # compute error every N steps
    cfg.compare_reference = True        # also run Q1 FEM reference for comparison
    cfg.seed = 42                       # random seed

    # Run
    run_simulation(cfg)
