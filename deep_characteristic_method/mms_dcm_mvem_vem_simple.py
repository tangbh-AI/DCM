"""
DCM (Deep Characteristic Method) + corrected k=1 mixed VEM Darcy
+ scalar VEM concentration for a simplified trigonometric manufactured test.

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
    """Master configuration for the coupled DCM-mVEM-VEM manufactured test."""

    # --- Domain ---
    L: float = 1.0

    # --- Mesh (h = L/(N-1)) ---
    N: int = 128

    # --- Time ---
    T_end: float = 1.0
    dt: float = 2e-3

    # --- Physical parameters ---
    K11: float = 4.0
    K12: float = 2.0
    K22: float = 4.0
    phi: float = 1
    d_m: float = 1.0e-3

    # --- MLP parameters ---
    mlp_hidden_width: int = 80
    mlp_depth: int = 4
    mlp_activation: str = "tanh"
    mlp_lr: float = 2e-4
    mlp_epochs_init: int = 60000
    mlp_epochs_adv: int = 25000
    mlp_epochs_sync: int = 800
    mlp_predict_batch: int = 32768

    # --- Ablation switches ---
    sync_enabled: bool = True
    use_rk4: bool = True

    # --- Scalar VEM parameters ---
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # --- Corrected k=1 mixed VEM parameters ---
    stabilization_scale: float = 1.0
    geometry_quad_order: int = 5
    rhs_quad_order: int = 8
    boundary_quad_order: int = 10
    error_quad_order: int = 10

    # --- Output ---
    vis_every: int = 100
    error_every: int = 20
    save_figures: bool = True
    output_dir: str = "outputs/mvem_k1_simple"
    figure_dpi: int = 120

    # --- Reproducibility ---
    seed: int = 42

    @property
    def permeability(self) -> np.ndarray:
        K = np.array(
            [[self.K11, self.K12], [self.K12, self.K22]], dtype=float
        )
        eigenvalues = np.linalg.eigvalsh(K)
        if np.min(eigenvalues) <= 0.0:
            raise ValueError("Permeability tensor K must be symmetric positive definite.")
        return K

    @property
    def inverse_permeability(self) -> np.ndarray:
        return np.linalg.inv(self.permeability)

    @property
    def D(self) -> float:
        """Compatibility alias used by the unchanged scalar VEM code."""
        return self.d_m


# ============================================================
# 2. Exact solutions and manufactured source functions
# ============================================================
def exact_p(x, y):
    """p(x,y)=cos(pi*x) cos(pi*y), with zero mean on (0,1)^2."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.cos(np.pi * x) * np.cos(np.pi * y)


def exact_pressure(x, y):
    """Alias used by the corrected mVEM error evaluator."""
    return exact_p(x, y)


def exact_pressure_gradient(x, y) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    px = -np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    py = -np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    return np.stack((px, py), axis=-1)


def potential_gradient(x, y) -> np.ndarray:
    """grad(psi), psi=sin(pi*x) sin(pi*y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    psi_x = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    psi_y = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    return np.stack((psi_x, psi_y), axis=-1)


def exact_velocity(x, y, cfg: Config) -> np.ndarray:
    """u=K grad(psi); compatible with the K grad(P2)/R projection space."""
    return potential_gradient(x, y) @ cfg.permeability.T


def exact_u(x, y, cfg: Optional[Config] = None):
    cfg = Config() if cfg is None else cfg
    return exact_velocity(x, y, cfg)[..., 0]


def exact_v(x, y, cfg: Optional[Config] = None):
    cfg = Config() if cfg is None else cfg
    return exact_velocity(x, y, cfg)[..., 1]


def divergence_source(x, y, cfg: Config):
    """f=div(K grad(psi)) for psi=sin(pi*x)sin(pi*y)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    sin_sin = np.sin(np.pi * x) * np.sin(np.pi * y)
    cos_cos = np.cos(np.pi * x) * np.cos(np.pi * y)
    return (-(cfg.K11 + cfg.K22) * (np.pi**2) * sin_sin
            + 2.0 * cfg.K12 * (np.pi**2) * cos_cos)


def momentum_source(x, y, cfg: Config) -> np.ndarray:
    """g=K^{-1}u+grad(p)=grad(psi)+grad(p)."""
    return potential_gradient(x, y) + exact_pressure_gradient(x, y)


def exact_c(t, x, y):
    """c(t,x,y)=exp(-t) sin(pi*x) sin(pi*y), zero on the boundary."""
    t_val = float(t)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.exp(-t_val) * np.sin(np.pi * x) * np.sin(np.pi * y)


def exact_concentration_gradient(t, x, y) -> np.ndarray:
    t_val = float(t)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    exponential = np.exp(-t_val)
    cx = exponential * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    cy = exponential * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    return np.stack((cx, cy), axis=-1)


def source_S(t, x, y, cfg: Config):
    """s=phi*c_t+u.grad(c)-d_m*Delta(c)."""
    c_val = exact_c(t, x, y)
    c_t = -c_val
    grad_c = exact_concentration_gradient(t, x, y)
    velocity = exact_velocity(x, y, cfg)
    laplacian_c = -2.0 * (np.pi**2) * c_val
    advection = np.sum(velocity * grad_c, axis=-1)
    return cfg.phi * c_t + advection - cfg.d_m * laplacian_c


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
# 5. Corrected k=1 Mixed VEM Darcy solver
# ============================================================
def gauss_legendre(order: int) -> Tuple[np.ndarray, np.ndarray]:
    if order < 1:
        raise ValueError("Gauss quadrature order must be at least one.")
    return np.polynomial.legendre.leggauss(order)


class MixedDarcyVEMSolver:
    """k=1 H(div)-conforming mixed VEM on a uniform square mesh."""

    NUM_LOCAL_EDGES = 4
    NUM_LOCAL_VELOCITY_DOFS = 9
    NUM_PROJECTED_POLYNOMIALS = 5

    def __init__(self, cfg: Config, num_nodes: Optional[int] = None):
        num_nodes = cfg.N if num_nodes is None else int(num_nodes)
        if num_nodes < 3:
            raise ValueError("num_nodes must be at least 3.")

        self.cfg = cfg
        self.K = cfg.permeability
        self.K_inv = cfg.inverse_permeability
        self.num_nodes = int(num_nodes)
        self.nx = self.num_nodes - 1
        self.ny = self.num_nodes - 1
        self.L = float(cfg.L)
        if self.L <= 0.0:
            raise ValueError("L must be positive.")

        self.h = self.L / self.nx
        self.cell_area = self.h**2
        self.cell_diameter = np.sqrt(2.0) * self.h
        self.num_cells = self.nx * self.ny

        self._build_mesh_topology()
        self.num_velocity_dofs = 2 * self.num_edges + self.num_cells

        (
            self.local_D,
            self.local_projector,
            self.local_A,
            self.local_divergence,
            self.local_projection_condition,
        ) = self._build_local_mvem_matrices()
        self._solution_cache = None

    # ------------------------------------------------------------------
    # Structured mesh and global edge orientation
    # ------------------------------------------------------------------
    def cell_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def vertical_edge_id(self, i: int, j: int) -> int:
        # Global orientation: bottom -> top.
        return i * self.ny + j

    def horizontal_edge_id(self, i: int, j: int) -> int:
        # Global orientation: left -> right.
        return self.num_vertical_edges + i * (self.ny + 1) + j

    def _build_mesh_topology(self) -> None:
        self.num_vertical_edges = (self.nx + 1) * self.ny
        self.num_horizontal_edges = self.nx * (self.ny + 1)
        self.num_edges = self.num_vertical_edges + self.num_horizontal_edges

        self.cell_edges = np.empty((self.num_cells, 4), dtype=np.int64)
        self.cell_edge_signs = np.empty((self.num_cells, 4), dtype=float)
        self.cell_centers = np.empty((self.num_cells, 2), dtype=float)
        self.cell_vertices = np.empty((self.num_cells, 4, 2), dtype=float)

        # Local vertices/edges are counter-clockwise: bottom, right, top, left.
        # Only the zero-order normal moment changes sign when orientation reverses.
        local_zero_moment_signs = np.array([1.0, 1.0, -1.0, -1.0])

        for i in range(self.nx):
            for j in range(self.ny):
                cell = self.cell_id(i, j)
                x0, x1 = i * self.h, (i + 1) * self.h
                y0, y1 = j * self.h, (j + 1) * self.h
                self.cell_vertices[cell] = np.array(
                    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float
                )
                self.cell_centers[cell] = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
                self.cell_edges[cell] = np.array(
                    [
                        self.horizontal_edge_id(i, j),
                        self.vertical_edge_id(i + 1, j),
                        self.horizontal_edge_id(i, j + 1),
                        self.vertical_edge_id(i, j),
                    ],
                    dtype=np.int64,
                )
                self.cell_edge_signs[cell] = local_zero_moment_signs

        self.edge_start = np.empty((self.num_edges, 2), dtype=float)
        self.edge_end = np.empty((self.num_edges, 2), dtype=float)
        self.edge_is_boundary = np.zeros(self.num_edges, dtype=bool)

        for i in range(self.nx + 1):
            x = i * self.h
            for j in range(self.ny):
                edge = self.vertical_edge_id(i, j)
                self.edge_start[edge] = (x, j * self.h)
                self.edge_end[edge] = (x, (j + 1) * self.h)
                self.edge_is_boundary[edge] = i == 0 or i == self.nx

        for i in range(self.nx):
            for j in range(self.ny + 1):
                edge = self.horizontal_edge_id(i, j)
                self.edge_start[edge] = (i * self.h, j * self.h)
                self.edge_end[edge] = ((i + 1) * self.h, j * self.h)
                self.edge_is_boundary[edge] = j == 0 or j == self.ny

        self.boundary_edges = np.flatnonzero(self.edge_is_boundary)

    # ------------------------------------------------------------------
    # Scaled scalar monomials and K grad(P2) basis
    # ------------------------------------------------------------------
    @staticmethod
    def _scaled_monomials(x: float, y: float, xk: float, yk: float, hk: float):
        xi = (x - xk) / hk
        eta = (y - yk) / hk
        return np.array([xi, eta, xi * xi, xi * eta, eta * eta], dtype=float)

    @staticmethod
    def _scaled_gradient_basis(
        x: float, y: float, xk: float, yk: float, hk: float
    ) -> np.ndarray:
        """Columns are grad(hK*m2),...,grad(hK*m6)."""
        xi = (x - xk) / hk
        eta = (y - yk) / hk
        return np.array(
            [
                [1.0, 0.0, 2.0 * xi, eta, 0.0],
                [0.0, 1.0, 0.0, xi, 2.0 * eta],
            ],
            dtype=float,
        )

    def _projected_vector_basis(
        self, x: float, y: float, xk: float, yk: float, hk: float
    ) -> np.ndarray:
        """Columns are K grad(hK*m2),...,K grad(hK*m6)."""
        return self.K @ self._scaled_gradient_basis(x, y, xk, yk, hk)

    # ------------------------------------------------------------------
    # Local projection and bilinear form
    # ------------------------------------------------------------------
    def _build_local_mvem_matrices(self):
        vertices = self.cell_vertices[0]
        xk, yk = self.cell_centers[0]
        hk = self.cell_diameter
        area = self.cell_area
        ndof = self.NUM_LOCAL_VELOCITY_DOFS
        npoly = self.NUM_PROJECTED_POLYNOMIALS

        next_vertex = np.roll(np.arange(4), -1)
        x = vertices[:, 0]
        y = vertices[:, 1]
        edge_midpoints = 0.5 * (vertices + vertices[next_vertex])

        # Ne=|e|n_out and Te=|e|t_ccw for the local counter-clockwise boundary.
        normals_scaled = np.column_stack((y[next_vertex] - y, x - x[next_vertex]))
        tangents_scaled = np.column_stack(
            (-normals_scaled[:, 1], normals_scaled[:, 0])
        )

        # D[i,a] = dof_i(K grad(hK*m_{a+2})).
        D = np.zeros((ndof, npoly), dtype=float)
        for edge in range(4):
            a = edge
            b = next_vertex[edge]
            qa = self._projected_vector_basis(x[a], y[a], xk, yk, hk)
            qb = self._projected_vector_basis(x[b], y[b], xk, yk, hk)

            D[edge] = 0.5 * normals_scaled[edge] @ (qa + qb)
            D[4 + edge] = normals_scaled[edge] @ (qb - qa) / 12.0
            # The ninth DOF is the integral of rot(v), evaluated by Stokes.
            D[8] += 0.5 * tangents_scaled[edge] @ (qa + qb)

        # Bs[a,i]=(grad(hK*m_{a+2}),phi_i), computable by integration by parts.
        points, weights = gauss_legendre(self.cfg.geometry_quad_order)
        jacobian = 0.25 * self.h**2
        integrated_monomials = np.zeros(npoly, dtype=float)
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                integrated_monomials += (
                    wx
                    * wy
                    * jacobian
                    * self._scaled_monomials(xq, yq, xk, yk, hk)
                )

        divergence_coefficients = np.zeros(ndof, dtype=float)
        divergence_coefficients[:4] = 1.0 / area
        interior_term = np.outer(integrated_monomials, divergence_coefficients)

        rij = np.zeros((ndof, 4), dtype=float)
        sij = np.zeros((ndof, 4), dtype=float)
        rij[:4] = np.eye(4)
        sij[4:8] = np.eye(4)
        value_at_start = rij - 6.0 * sij
        value_at_mid = rij
        value_at_end = rij + 6.0 * sij

        boundary_term = np.zeros((npoly, ndof), dtype=float)
        for edge in range(4):
            a = edge
            b = next_vertex[edge]
            ma = self._scaled_monomials(x[a], y[a], xk, yk, hk)
            mm = self._scaled_monomials(
                edge_midpoints[edge, 0], edge_midpoints[edge, 1], xk, yk, hk
            )
            mb = self._scaled_monomials(x[b], y[b], xk, yk, hk)
            boundary_term += (
                np.outer(ma, value_at_start[:, edge])
                + 4.0 * np.outer(mm, value_at_mid[:, edge])
                + np.outer(mb, value_at_end[:, edge])
            ) / 6.0

        Bs = hk * (-interior_term + boundary_term)
        Gs = Bs @ D
        Gs = 0.5 * (Gs + Gs.T)
        condition = np.linalg.cond(Gs)
        if not np.isfinite(condition) or condition > 1.0e12:
            raise RuntimeError(f"Local projection matrix is ill-conditioned: {condition:.3e}")

        # Pi coefficients: coeff = Pis @ local_dofs.
        Pis = np.linalg.solve(Gs, Bs)
        Pi_dof = D @ Pis

        consistency = Pis.T @ Gs @ Pis
        kernel = np.eye(ndof) - Pi_dof
        stabilization_weight = (
            self.cfg.stabilization_scale * np.linalg.norm(self.K_inv, ord="fro")
        )
        local_A = consistency + stabilization_weight * (kernel.T @ kernel)
        local_A = 0.5 * (local_A + local_A.T)

        local_divergence = np.zeros(ndof, dtype=float)
        local_divergence[:4] = 1.0

        reproduction_error = np.linalg.norm(Pis @ D - np.eye(npoly), ord=np.inf)
        if reproduction_error > 1.0e-10:
            raise RuntimeError(
                f"K grad(P2) polynomial reproduction failed: {reproduction_error:.3e}"
            )

        return D, Pis, local_A, local_divergence, condition

    # ------------------------------------------------------------------
    # Element load vectors and assembly
    # ------------------------------------------------------------------
    def _local_momentum_rhs(self, cell: int) -> np.ndarray:
        xk, yk = self.cell_centers[cell]
        hk = self.cell_diameter
        points, weights = gauss_legendre(self.cfg.rhs_quad_order)
        jacobian = 0.25 * self.h**2
        source_moments = np.zeros(self.NUM_PROJECTED_POLYNOMIALS, dtype=float)

        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                weight = wx * wy * jacobian
                q = self._projected_vector_basis(xq, yq, xk, yk, hk)
                source_moments += weight * (
                    q.T @ momentum_source(xq, yq, self.cfg)
                )

        return self.local_projector.T @ source_moments

    def _local_divergence_rhs(self, cell: int) -> float:
        xk, yk = self.cell_centers[cell]
        points, weights = gauss_legendre(self.cfg.rhs_quad_order)
        jacobian = 0.25 * self.h**2
        value = 0.0
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                value += (
                    wx * wy * jacobian * float(divergence_source(xq, yq, self.cfg))
                )
        return value

    def _cell_velocity_map(self, cell: int) -> Tuple[np.ndarray, np.ndarray]:
        edges = self.cell_edges[cell]
        local_to_global = np.concatenate(
            (
                edges,
                self.num_edges + edges,
                np.array([2 * self.num_edges + cell], dtype=np.int64),
            )
        )
        signs = np.concatenate((self.cell_edge_signs[cell], np.ones(5)))
        return local_to_global, signs

    def assemble(self):
        ndof = self.NUM_LOCAL_VELOCITY_DOFS
        entries_per_cell = ndof * ndof
        rows_A = np.empty(self.num_cells * entries_per_cell, dtype=np.int64)
        cols_A = np.empty_like(rows_A)
        vals_A = np.empty(self.num_cells * entries_per_cell, dtype=float)
        rows_C = np.empty(self.num_cells * ndof, dtype=np.int64)
        cols_C = np.empty_like(rows_C)
        vals_C = np.empty(self.num_cells * ndof, dtype=float)

        momentum_rhs = np.zeros(self.num_velocity_dofs, dtype=float)
        divergence_rhs = np.zeros(self.num_cells, dtype=float)

        for cell in range(self.num_cells):
            local_to_global, signs = self._cell_velocity_map(cell)
            signed_A = signs[:, None] * self.local_A * signs[None, :]
            signed_divergence = signs * self.local_divergence
            signed_momentum_rhs = signs * self._local_momentum_rhs(cell)

            a_slice = slice(cell * entries_per_cell, (cell + 1) * entries_per_cell)
            rows_A[a_slice] = np.repeat(local_to_global, ndof)
            cols_A[a_slice] = np.tile(local_to_global, ndof)
            vals_A[a_slice] = signed_A.ravel()

            c_slice = slice(cell * ndof, (cell + 1) * ndof)
            rows_C[c_slice] = cell
            cols_C[c_slice] = local_to_global
            vals_C[c_slice] = signed_divergence

            np.add.at(momentum_rhs, local_to_global, signed_momentum_rhs)
            divergence_rhs[cell] = self._local_divergence_rhs(cell)

        A = coo_matrix(
            (vals_A, (rows_A, cols_A)),
            shape=(self.num_velocity_dofs, self.num_velocity_dofs),
        ).tocsr()
        C = coo_matrix(
            (vals_C, (rows_C, cols_C)),
            shape=(self.num_cells, self.num_velocity_dofs),
        ).tocsr()
        return A, C, momentum_rhs, divergence_rhs

    # ------------------------------------------------------------------
    # Essential normal-flux boundary DOFs
    # ------------------------------------------------------------------
    def _boundary_velocity_values(self) -> np.ndarray:
        values = np.zeros(self.num_velocity_dofs, dtype=float)
        points, weights = gauss_legendre(self.cfg.boundary_quad_order)

        for edge in self.boundary_edges:
            z0 = self.edge_start[edge]
            z1 = self.edge_end[edge]
            tangent = z1 - z0
            edge_length = np.linalg.norm(tangent)
            if edge_length <= 0.0:
                raise RuntimeError("Zero-length edge detected.")

            # Clockwise normal associated with the global edge orientation,
            # multiplied by edge length.
            normal_scaled = np.array([tangent[1], -tangent[0]])
            dof0 = 0.0
            dof1 = 0.0
            for t, weight in zip(points, weights):
                point = 0.5 * ((1.0 - t) * z0 + (1.0 + t) * z1)
                un_scaled = float(exact_velocity(point[0], point[1], self.cfg) @ normal_scaled)
                dof0 += 0.5 * weight * un_scaled
                # Edge polynomial is (s-s_mid)/|e| = t/2.
                dof1 += 0.25 * weight * t * un_scaled

            values[edge] = dof0
            values[self.num_edges + edge] = dof1

        values[np.abs(values) < 1.0e-14] = 0.0
        return values

    # ------------------------------------------------------------------
    # Saddle-point solve with zero-mean pressure constraint
    # ------------------------------------------------------------------
    def solve(self, use_cache: bool = True) -> Dict[str, np.ndarray | float]:
        """Solve the corrected k=1 mixed VEM system and reconstruct grid fields."""
        if use_cache and self._solution_cache is not None:
            return self._solution_cache

        A, C, momentum_rhs, divergence_rhs = self.assemble()
        boundary_values = self._boundary_velocity_values()

        boundary_velocity_dofs = np.concatenate(
            (self.boundary_edges, self.num_edges + self.boundary_edges)
        )
        is_boundary = np.zeros(self.num_velocity_dofs, dtype=bool)
        is_boundary[boundary_velocity_dofs] = True
        free_velocity_dofs = np.flatnonzero(~is_boundary)

        prescribed = boundary_values[boundary_velocity_dofs]
        A_ff = A[free_velocity_dofs][:, free_velocity_dofs].tocsr()
        A_fb = A[free_velocity_dofs][:, boundary_velocity_dofs]
        C_f = C[:, free_velocity_dofs].tocsr()
        C_b = C[:, boundary_velocity_dofs]

        rhs_u = momentum_rhs[free_velocity_dofs] - A_fb @ prescribed
        rhs_div = divergence_rhs - C_b @ prescribed

        zero_pressure = csr_matrix((self.num_cells, self.num_cells), dtype=float)
        pressure_mean_column = csr_matrix(
            np.full((self.num_cells, 1), self.cell_area, dtype=float)
        )
        zero_scalar = csr_matrix((1, 1), dtype=float)

        # p_tilde=-p gives the block convention [A C^T; C 0].
        system = bmat(
            [
                [A_ff, C_f.T, None],
                [C_f, zero_pressure, pressure_mean_column],
                [None, pressure_mean_column.T, zero_scalar],
            ],
            format="csr",
        )
        rhs = np.concatenate((rhs_u, rhs_div, np.zeros(1)))
        saddle_solution = _spsolve(system, rhs)
        if not np.all(np.isfinite(saddle_solution)):
            raise RuntimeError("Sparse solve failed: NaN or Inf encountered.")

        num_free = free_velocity_dofs.size
        velocity_dofs = boundary_values.copy()
        velocity_dofs[free_velocity_dofs] = saddle_solution[:num_free]
        pressure = -saddle_solution[num_free : num_free + self.num_cells]
        pressure -= np.mean(pressure)

        mass_residual = C @ velocity_dofs - divergence_rhs
        u_grid, v_grid, u_cell, v_cell = self._projected_velocity_grids(velocity_dofs)
        p_grid = self._cell_to_node_average(pressure.reshape(self.nx, self.ny))
        x = np.linspace(0.0, self.L, self.num_nodes)
        y = np.linspace(0.0, self.L, self.num_nodes)
        X, Y = np.meshgrid(x, y, indexing="ij")

        result = {
            "velocity_dofs": velocity_dofs,
            "pressure": pressure,
            "p_cell": pressure.reshape(self.nx, self.ny),
            "p_grid": p_grid,
            "u_grid": u_grid,
            "v_grid": v_grid,
            "u_cell": u_cell,
            "v_cell": v_cell,
            "speed_grid": np.sqrt(u_grid**2 + v_grid**2),
            "free_velocity_dofs": free_velocity_dofs,
            "h": self.h,
            "mass_residual_l2": float(np.linalg.norm(mass_residual)),
            "X": X,
            "Y": Y,
            "x": x,
            "y": y,
        }
        if use_cache:
            self._solution_cache = result
        return result

    def _cell_to_node_average(self, cell_field: np.ndarray) -> np.ndarray:
        nodal = np.zeros((self.num_nodes, self.num_nodes), dtype=float)
        counts = np.zeros_like(nodal)
        field = np.asarray(cell_field, dtype=float).reshape(self.nx, self.ny)
        for i in range(self.nx):
            for j in range(self.ny):
                value = field[i, j]
                nodal[i, j] += value
                nodal[i + 1, j] += value
                nodal[i + 1, j + 1] += value
                nodal[i, j + 1] += value
                counts[i, j] += 1.0
                counts[i + 1, j] += 1.0
                counts[i + 1, j + 1] += 1.0
                counts[i, j + 1] += 1.0
        return nodal / np.maximum(counts, 1.0)

    def _projected_velocity_grids(self, velocity_dofs: np.ndarray):
        """Evaluate Pi_K u_h at cell centers and vertices, averaging at nodes."""
        nodal_velocity = np.zeros((self.num_nodes, self.num_nodes, 2), dtype=float)
        counts = np.zeros((self.num_nodes, self.num_nodes), dtype=float)
        u_cell = np.zeros((self.nx, self.ny), dtype=float)
        v_cell = np.zeros((self.nx, self.ny), dtype=float)

        node_offsets = ((0, 0), (1, 0), (1, 1), (0, 1))
        for i in range(self.nx):
            for j in range(self.ny):
                cell = self.cell_id(i, j)
                xk, yk = self.cell_centers[cell]
                coefficients = self.local_velocity_coefficients(velocity_dofs, cell)
                q_center = self._projected_vector_basis(
                    xk, yk, xk, yk, self.cell_diameter
                )
                center_velocity = q_center @ coefficients
                u_cell[i, j], v_cell[i, j] = center_velocity

                for vertex, (di, dj) in zip(self.cell_vertices[cell], node_offsets):
                    q_vertex = self._projected_vector_basis(
                        vertex[0], vertex[1], xk, yk, self.cell_diameter
                    )
                    nodal_velocity[i + di, j + dj] += q_vertex @ coefficients
                    counts[i + di, j + dj] += 1.0

        nodal_velocity /= np.maximum(counts[..., None], 1.0)
        return nodal_velocity[..., 0], nodal_velocity[..., 1], u_cell, v_cell

    # ------------------------------------------------------------------
    # Projected velocity and true L2 errors
    # ------------------------------------------------------------------
    def local_velocity_coefficients(
        self, velocity_dofs: np.ndarray, cell: int
    ) -> np.ndarray:
        local_to_global, signs = self._cell_velocity_map(cell)
        local_dofs = signs * velocity_dofs[local_to_global]
        return self.local_projector @ local_dofs

    def compute_errors(self, solution: Dict[str, np.ndarray | float]):
        velocity_dofs = np.asarray(solution["velocity_dofs"])
        pressure = np.asarray(solution["pressure"])
        points, weights = gauss_legendre(self.cfg.error_quad_order)
        jacobian = 0.25 * self.h**2

        velocity_error_sq = 0.0
        pressure_error_sq = 0.0
        velocity_exact_sq = 0.0
        pressure_exact_sq = 0.0

        for cell in range(self.num_cells):
            xk, yk = self.cell_centers[cell]
            coefficients = self.local_velocity_coefficients(velocity_dofs, cell)
            for xi_q, wx in zip(points, weights):
                xq = xk + 0.5 * self.h * xi_q
                for eta_q, wy in zip(points, weights):
                    yq = yk + 0.5 * self.h * eta_q
                    weight = wx * wy * jacobian
                    q = self._projected_vector_basis(
                        xq, yq, xk, yk, self.cell_diameter
                    )
                    velocity_h = q @ coefficients
                    velocity_ex = exact_velocity(xq, yq, self.cfg)
                    pressure_ex = float(exact_pressure(xq, yq))

                    velocity_error_sq += weight * float(
                        np.dot(velocity_h - velocity_ex, velocity_h - velocity_ex)
                    )
                    pressure_error_sq += weight * (pressure[cell] - pressure_ex) ** 2
                    velocity_exact_sq += weight * float(np.dot(velocity_ex, velocity_ex))
                    pressure_exact_sq += weight * pressure_ex**2

        velocity_error = np.sqrt(velocity_error_sq)
        pressure_error = np.sqrt(pressure_error_sq)
        return {
            "velocity_l2": velocity_error,
            "pressure_l2": pressure_error,
            "velocity_relative": velocity_error / np.sqrt(velocity_exact_sq),
            "pressure_relative": pressure_error / np.sqrt(pressure_exact_sq),
        }




# Alias retained for compatibility with earlier driver code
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

        # Case C has c=0 on the boundary.  The VEM bilinear forms and time
        # discretization are unchanged; only essential boundary DOFs are removed.
        tol = 100.0 * np.finfo(float).eps * max(1.0, self.L)
        px = self.points[:, 0]
        py = self.points[:, 1]
        boundary_mask = (
            (np.abs(px) <= tol) | (np.abs(px - self.L) <= tol)
            | (np.abs(py) <= tol) | (np.abs(py - self.L) <= tol)
        )
        self.boundary_dofs = np.flatnonzero(boundary_mask)
        self.free_dofs = np.flatnonzero(~boundary_mask)
        self.A_free = self.A_base[self.free_dofs][:, self.free_dofs].tocsr()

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
        c_char = np.asarray(c_char_dof, dtype=float).reshape(-1).copy()
        c_char[self.boundary_dofs] = 0.0
        rhs = self.porosity * (self.M @ c_char) + self.dt * F
        solution = np.zeros_like(rhs)
        solution[self.free_dofs] = _spsolve(self.A_free, rhs[self.free_dofs])
        return solution


# ============================================================
# 7. MLP Neural Network (PyTorch) — with Xavier initialization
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

    Modified: weights are initialized with Xavier uniform distribution,
              biases are set to zero.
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

        # ---- Xavier initialization applied to all linear layers ----
        self.net.apply(self._init_weights)

        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.mse = nn.MSELoss()

    @staticmethod
    def _init_weights(module):
        """Initialize linear layer weights with Xavier uniform, biases to zero."""
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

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
                                 vmin=0.0, vmax=1.0)
    axes[1, 1].set_title(f"DCM concentration c_h, t={current_time:.3f}")
    axes[1, 1].set_aspect("equal")
    fig.colorbar(im2, ax=axes[1, 1])

    axes[1, 2].plot(x, c_grid[:, mid_j], label="DCM")
    axes[1, 2].plot(x, exact_c(current_time, X[:, mid_j], Y[:, mid_j]),
                    "--", label="Exact")
    axes[1, 2].set_ylim(-0.1, 1.1)
    axes[1, 2].set_title("Centerline y = L/2")
    axes[1, 2].legend(); axes[1, 2].grid(True, alpha=0.3)

    axes[1, 3].contour(X, Y, c_grid, levels=20)
    axes[1, 3].set_title("Concentration contours")
    axes[1, 3].set_aspect("equal")

    # ---------- 新增：第三行误差对比图 ----------
    # (2,0): 精确浓度
    im_ex = axes[2, 0].pcolormesh(X, Y, c_ex_grid, shading="auto", cmap="viridis",
                                   vmin=0.0, vmax=1.0)
    axes[2, 0].set_title("Exact concentration c_exact")
    axes[2, 0].set_aspect("equal")
    fig.colorbar(im_ex, ax=axes[2, 0])

    # (2,1): 数值浓度（便于并列比较）
    im_num = axes[2, 1].pcolormesh(X, Y, c_grid, shading="auto", cmap="viridis",
                                    vmin=0.0, vmax=1.0)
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
    print("\n[Stage 2] Building corrected k=1 mixed VEM Darcy solver (simple case)...")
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

        # A. Update Darcy velocity (steady Darcy field; solve() returns the cached corrected mVEM solution)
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

        # C. Manufactured transport source term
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
    u_ex_grid = exact_u(X, Y, cfg)
    v_ex_grid = exact_v(X, Y, cfg)
    u_err = np.sqrt(np.mean((darcy["u_grid"] - u_ex_grid)**2))
    v_err = np.sqrt(np.mean((darcy["v_grid"] - v_ex_grid)**2))
    print(f"  Darcy u RMS error: {u_err:.6e}")
    print(f"  Darcy v RMS error: {v_err:.6e}")
    darcy_metrics = darcy_solver.compute_errors(darcy)
    print(f"  mVEM projected velocity L2: {darcy_metrics['velocity_l2']:.6e}")
    print(f"  mVEM P0 pressure L2: {darcy_metrics['pressure_l2']:.6e}")
    print(f"  mVEM mass residual L2: {darcy['mass_residual_l2']:.6e}")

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
        "darcy_metrics": darcy_metrics,
    }


# ============================================================
# 10. Simplified verification script
# ============================================================
def run_verification():
    """Run a simplified (low-resolution, short time) test to verify correctness."""
    print("=" * 80)
    print("Case C DCM + corrected k=1 mVEM + VEM + MLP — Verification Run")
    print("=" * 80)

    cfg = Config()

    # --- Mesh (coarse for fast verification) ---
    cfg.N = 129
    cfg.L = 1.0

    # --- Time (short simulation) ---
    cfg.T_end = 1
    cfg.dt = 0.002

    # --- Physics (simplified trigonometric manufactured case) ---
    cfg.K11 = 1.0
    cfg.K12 = 0.0
    cfg.K22 = 1.0
    cfg.phi = 1
    cfg.d_m = 1.0e-3

    # --- MLP (reduced epochs for fast test) ---
    cfg.mlp_hidden_width = 80
    cfg.mlp_depth = 3
    cfg.mlp_activation = "tanh"
    cfg.mlp_lr = 3e-4
    cfg.mlp_epochs_init = 60000
    cfg.mlp_epochs_adv = 35000
    cfg.mlp_epochs_sync = 800
    cfg.mlp_predict_batch = 32768

    # --- Switches ---
    cfg.sync_enabled = True
    cfg.use_rk4 = True

    # --- Output ---
    cfg.output_dir = "outputs/mvem_k1_simple_verification"
    cfg.vis_every = 20
    cfg.error_every = 5
    cfg.figure_dpi = 100
    cfg.seed = 42

    # Print config summary
    num_steps = int(round(cfg.T_end / cfg.dt))
    print(f"  Domain: [{0}, {cfg.L}]^2, N = {cfg.N}")
    print(f"  Time: T={cfg.T_end}, dt={cfg.dt}, steps={num_steps}")
    print(f"  Physics: phi={cfg.phi}, d_m={cfg.d_m}, K=\n{cfg.permeability}")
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