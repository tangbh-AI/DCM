"""mVEM + DCM + VEM for the manufactured coupled case from
``h_mvem_k1_darcy_case_c.py``.

On Omega=(0,L)^2, with a constant symmetric positive-definite tensor K,

    K^{-1} u + grad(p) = g,
    div(u)              = f,
    u.n                  = u_exact.n on boundary(Omega),
    integral_Omega p     = 0,

where

    psi = sin(pi*x/L) sin(2*pi*y/L),
    u   = K grad(psi),
    p   = cos(2*pi*x/L) sin(pi*y/L),
    g   = grad(psi) + grad(p),
    f   = div(K grad(psi)).

The concentration equation is

    phi*c_t + u.grad(c) - div(d_m*grad(c)) = s,
    c = c_exact on boundary(Omega),
    c_exact = exp(-t) sin(pi*x/L) sin(pi*y/L),

with the manufactured source evaluated analytically.  The numerical machinery
(mVEM Darcy solve, DCM characteristic representation, and conforming VEM
characteristic-diffusion solve) is retained.  Exact-solution error fields and a
standalone mVEM convergence plot are added.  The mixed projection uses the
correct five-dimensional K grad(P2)/R space, so the expected Darcy rates are

    ||u-Pi_K u_h||_0 = O(h^2),
    ||p-p_h||_0      = O(h).
"""

import os
import copy
import math
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.sparse import lil_matrix, csr_matrix, bmat, coo_matrix
from scipy.sparse.linalg import spsolve

from fealpy.mesh import QuadrangleMesh, PolygonMesh
from fealpy.functionspace import ConformingScalarVESpace2d
from fealpy.vem import (
    LinearForm,
    ScalarSourceIntegrator,
)


# ============================================================
# 1. Configuration
# ============================================================
@dataclass
class Config:
    # Domain and space-time resolution
    L: float = 1.0
    N: int = 65
    T_end: float = 2.0
    dt: float = 1.0e-2

    # Manufactured coupled problem
    K11: float = 4.0
    K12: float = 2.0
    K22: float = 4.0
    phi: float = 0.2
    d_m: float = 1.0e-2

    # mVEM / VEM quadrature and stabilization
    stabilization_scale: float = 1.0
    geometry_quad_order: int = 5
    rhs_quad_order: int = 8
    boundary_quad_order: int = 10
    error_quad_order: int = 10
    vem_order: int = 1
    vem_quad_order: int = 8
    mass_stab_scale: float = 1.0

    # Darcy is independent of concentration for this manufactured case.
    viscosity_update_every: int = 0

    # Output archive
    data_save_every: int = 1
    output_dir: str = "mvem_dcm_vem_manufactured_case_c_results"
    concentration_filename: str = "mvem_dcm_vem_manufactured_case_c_concentration.npz"

    # Characteristic step retained from the second program
    characteristic_scheme: str = "single_euler_clipped"
    characteristic_boundary_tol: float = 1.0e-10
    characteristic_max_cfl: float = 1.0
    characteristic_max_substeps: int = 1

    # Disabled by default: the exact Dirichlet solution should not be altered
    # by a global conservative clipping correction.
    enforce_concentration_bounds: bool = False
    concentration_lower_bound: float = 0.0
    concentration_upper_bound: float = 1.0
    bound_mass_tolerance: float = 1.0e-12

    vis_every: int = 10
    make_interactive_plots: bool = True

    # Neural characteristic field parameters (unchanged)
    epochs_init: int = 60000
    epochs_adv: int = 30000
    epochs_sync: int = 1000
    lr_ncm: float = 3.0e-4

    # mVEM convergence verification
    run_mvem_convergence: bool = True
    convergence_nodes: Tuple[int, ...] = (9, 17, 33, 65)

    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    @property
    def permeability(self) -> np.ndarray:
        K = np.array([[self.K11, self.K12], [self.K12, self.K22]], dtype=float)
        eigenvalues = np.linalg.eigvalsh(K)
        if np.min(eigenvalues) <= 0.0:
            raise ValueError("Permeability tensor K must be symmetric positive definite.")
        return K

    @property
    def inverse_permeability(self) -> np.ndarray:
        return np.linalg.inv(self.permeability)


CFG = Config()


def _env_override(name, cast, default):
    raw = os.getenv(name)
    return default if raw is None else cast(raw)


CFG.N = _env_override("VEM_DCM_N", int, CFG.N)
CFG.T_end = _env_override("VEM_DCM_TEND", float, CFG.T_end)
CFG.dt = _env_override("VEM_DCM_DT", float, CFG.dt)
CFG.phi = _env_override("VEM_DCM_PHI", float, CFG.phi)
CFG.d_m = _env_override("VEM_DCM_DM", float, CFG.d_m)
CFG.K11 = _env_override("VEM_DCM_K11", float, CFG.K11)
CFG.K12 = _env_override("VEM_DCM_K12", float, CFG.K12)
CFG.K22 = _env_override("VEM_DCM_K22", float, CFG.K22)
CFG.stabilization_scale = _env_override(
    "VEM_DCM_MVEM_STAB", float, CFG.stabilization_scale
)
CFG.geometry_quad_order = _env_override(
    "VEM_DCM_GEOMETRY_Q", int, CFG.geometry_quad_order
)
CFG.rhs_quad_order = _env_override("VEM_DCM_RHS_Q", int, CFG.rhs_quad_order)
CFG.boundary_quad_order = _env_override(
    "VEM_DCM_BOUNDARY_Q", int, CFG.boundary_quad_order
)
CFG.error_quad_order = _env_override("VEM_DCM_ERROR_Q", int, CFG.error_quad_order)
CFG.epochs_init = _env_override("VEM_DCM_EPOCHS_INIT", int, CFG.epochs_init)
CFG.epochs_adv = _env_override("VEM_DCM_EPOCHS_ADV", int, CFG.epochs_adv)
CFG.epochs_sync = _env_override("VEM_DCM_EPOCHS_SYNC", int, CFG.epochs_sync)
CFG.lr_ncm = _env_override("VEM_DCM_LR_NCM", float, CFG.lr_ncm)
CFG.data_save_every = _env_override("VEM_DCM_DATA_SAVE_EVERY", int, CFG.data_save_every)
CFG.output_dir = os.getenv("VEM_DCM_OUTPUT_DIR", CFG.output_dir)
CFG.concentration_filename = os.getenv(
    "VEM_DCM_CONCENTRATION_FILE", CFG.concentration_filename
)
CFG.vem_order = _env_override("VEM_DCM_VEM_ORDER", int, CFG.vem_order)
CFG.vem_quad_order = _env_override("VEM_DCM_VEM_Q", int, CFG.vem_quad_order)
CFG.mass_stab_scale = _env_override("VEM_DCM_MASS_STAB", float, CFG.mass_stab_scale)
CFG.characteristic_boundary_tol = _env_override(
    "VEM_DCM_CHAR_BOUNDARY_TOL", float, CFG.characteristic_boundary_tol
)
CFG.enforce_concentration_bounds = bool(int(os.getenv(
    "VEM_DCM_ENFORCE_BOUNDS", "1" if CFG.enforce_concentration_bounds else "0"
)))
CFG.concentration_lower_bound = _env_override(
    "VEM_DCM_C_LOWER", float, CFG.concentration_lower_bound
)
CFG.concentration_upper_bound = _env_override(
    "VEM_DCM_C_UPPER", float, CFG.concentration_upper_bound
)
CFG.bound_mass_tolerance = _env_override(
    "VEM_DCM_BOUND_MASS_TOL", float, CFG.bound_mass_tolerance
)
CFG.vis_every = _env_override("VEM_DCM_VIS_EVERY", int, CFG.vis_every)
CFG.make_interactive_plots = bool(int(os.getenv(
    "VEM_DCM_INTERACTIVE", "1" if CFG.make_interactive_plots else "0"
)))
CFG.run_mvem_convergence = bool(int(os.getenv(
    "VEM_DCM_RUN_MVEM_CONVERGENCE", "1" if CFG.run_mvem_convergence else "0"
)))
_convergence_nodes_raw = os.getenv("VEM_DCM_CONVERGENCE_NODES")
if _convergence_nodes_raw:
    CFG.convergence_nodes = tuple(
        int(value.strip()) for value in _convergence_nodes_raw.split(",") if value.strip()
    )

# ============================================================
# 2. Reproducibility and device
# ============================================================
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Manufactured Darcy and concentration data
# ============================================================
def exact_pressure_np(points, cfg: Config):
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    return np.cos(2.0 * np.pi * x / cfg.L) * np.sin(np.pi * y / cfg.L)


def exact_pressure_gradient_np(points, cfg: Config) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    px = -(2.0 * np.pi / cfg.L) * np.sin(2.0 * np.pi * x / cfg.L) * np.sin(
        np.pi * y / cfg.L
    )
    py = (np.pi / cfg.L) * np.cos(2.0 * np.pi * x / cfg.L) * np.cos(
        np.pi * y / cfg.L
    )
    return np.stack((px, py), axis=-1)


def potential_gradient_np(points, cfg: Config) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    psi_x = (np.pi / cfg.L) * np.cos(np.pi * x / cfg.L) * np.sin(
        2.0 * np.pi * y / cfg.L
    )
    psi_y = (2.0 * np.pi / cfg.L) * np.sin(np.pi * x / cfg.L) * np.cos(
        2.0 * np.pi * y / cfg.L
    )
    return np.stack((psi_x, psi_y), axis=-1)


def exact_velocity_np(points, cfg: Config) -> np.ndarray:
    return potential_gradient_np(points, cfg) @ cfg.permeability.T


def divergence_source_np(points, cfg: Config):
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    scale = (np.pi / cfg.L) ** 2
    psi_xx = -scale * np.sin(np.pi * x / cfg.L) * np.sin(
        2.0 * np.pi * y / cfg.L
    )
    psi_xy = 2.0 * scale * np.cos(np.pi * x / cfg.L) * np.cos(
        2.0 * np.pi * y / cfg.L
    )
    psi_yy = -4.0 * scale * np.sin(np.pi * x / cfg.L) * np.sin(
        2.0 * np.pi * y / cfg.L
    )
    return cfg.K11 * psi_xx + 2.0 * cfg.K12 * psi_xy + cfg.K22 * psi_yy


def momentum_source_np(points, cfg: Config) -> np.ndarray:
    return potential_gradient_np(points, cfg) + exact_pressure_gradient_np(points, cfg)


def exact_concentration_np(points, t, cfg: Config):
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    return np.exp(-t) * np.sin(np.pi * x / cfg.L) * np.sin(np.pi * y / cfg.L)


def exact_concentration_time_derivative_np(points, t, cfg: Config):
    return -exact_concentration_np(points, t, cfg)


def exact_concentration_gradient_np(points, t, cfg: Config) -> np.ndarray:
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    factor = np.exp(-t) * np.pi / cfg.L
    cx = factor * np.cos(np.pi * x / cfg.L) * np.sin(np.pi * y / cfg.L)
    cy = factor * np.sin(np.pi * x / cfg.L) * np.cos(np.pi * y / cfg.L)
    return np.stack((cx, cy), axis=-1)


def exact_concentration_laplacian_np(points, t, cfg: Config):
    return -2.0 * (np.pi / cfg.L) ** 2 * exact_concentration_np(points, t, cfg)


def concentration_source_np(points, t, cfg: Config):
    c_t = exact_concentration_time_derivative_np(points, t, cfg)
    grad_c = exact_concentration_gradient_np(points, t, cfg)
    velocity = exact_velocity_np(points, cfg)
    laplacian_c = exact_concentration_laplacian_np(points, t, cfg)
    advection = np.sum(velocity * grad_c, axis=-1)
    return cfg.phi * c_t + advection - cfg.d_m * laplacian_c

# ============================================================
# 4. Mesh helpers
# ============================================================
def make_polygon_mesh_from_box(box, nx: int, ny: int):
    """Create a polygon mesh from a structured quadrangle mesh."""
    quad_mesh = QuadrangleMesh.from_box(box=box, nx=nx, ny=ny)
    return PolygonMesh.from_mesh(quad_mesh)


def to_numpy(a):
    """Convert FEALPy backend arrays or torch tensors to NumPy arrays."""
    if isinstance(a, np.ndarray):
        return a
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    try:
        return np.asarray(a)
    except Exception:
        return np.array(a)


def get_cell_to_dof(space):
    """Return cell-to-dof arrays for FEALPy VEM space."""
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
    except Exception:
        raise RuntimeError("Cannot get cell measures from the FEALPy mesh.")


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
    """Get interpolation/dof points. For p=1 VEM, these are mesh vertices."""
    if hasattr(space, "interpolation_points"):
        return to_numpy(space.interpolation_points()).astype(float)
    return get_mesh_nodes(space.mesh).astype(float)


def grid_values_from_points(points, values, N: int, L: float):
    """Map nodal values on a structured box mesh back to an N x N grid."""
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
    """Bilinearly sample an N x N grid field at arbitrary points in [0, L]^2."""
    field = np.asarray(field)
    points = np.asarray(points)
    N0, N1 = field.shape
    assert N0 == N1, "Only square grids are supported."
    N = N0
    hx = L / (N - 1)

    xp = np.clip(points[:, 0], 0.0, L) / hx
    yp = np.clip(points[:, 1], 0.0, L) / hx

    i0 = np.floor(xp).astype(int)
    j0 = np.floor(yp).astype(int)
    i0 = np.clip(i0, 0, N - 2)
    j0 = np.clip(j0, 0, N - 2)
    i1 = i0 + 1
    j1 = j0 + 1

    tx = xp - i0
    ty = yp - j0

    v00 = field[i0, j0]
    v10 = field[i1, j0]
    v01 = field[i0, j1]
    v11 = field[i1, j1]

    return (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )




def structured_cell_index_for_point(point, L: float, N: int) -> int:
    """Return the deterministic structured-cell index containing ``point``.

    Cells in the mVEM mesh are ordered with the x-cell index first and the
    y-cell index second.  Points on an internal grid line are assigned to the
    cell on the positive-coordinate side, matching the reference point-source
    implementation; points at x=L or y=L are assigned to the final cell.
    """
    if N < 2:
        raise ValueError("N must be at least two.")
    p = np.asarray(point, dtype=float).reshape(2)
    ncell = N - 1
    h = L / ncell
    i = min(max(int(np.floor(np.clip(p[0], 0.0, L) / h)), 0), ncell - 1)
    j = min(max(int(np.floor(np.clip(p[1], 0.0, L) / h)), 0), ncell - 1)
    return i * ncell + j


def make_vem_point_load_vector(space, point, L: float, N: int):
    """Distribute a unit point load equally over the selected p=1 VEM cell dofs."""
    ncell = N - 1
    flat_index = structured_cell_index_for_point(point, L, N)
    i = flat_index // ncell
    j = flat_index % ncell
    h = L / ncell
    target_center = np.array([(i + 0.5) * h, (j + 0.5) * h], dtype=float)

    cell_bc = get_cell_barycenters(space.mesh)
    icell = int(np.argmin(np.sum((cell_bc - target_center) ** 2, axis=1)))
    cell_dofs = np.asarray(split_cell_dofs(space)[icell], dtype=np.int64)
    if cell_dofs.size == 0:
        raise RuntimeError("The selected concentration cell has no VEM dofs.")

    load = np.zeros(space.number_of_global_dofs(), dtype=np.float64)
    load[cell_dofs] = 1.0 / cell_dofs.size
    return load, icell, cell_dofs


# ============================================================
# 5. VEM matrix assembly for Darcy and characteristic diffusion
# ============================================================
def assemble_vem_mass_matrix(space, mass_stab_scale: float = 1.0) -> csr_matrix:
    """
    Assemble a conforming scalar VEM mass matrix.

    For p=1 this gives a stable nodal VEM mass matrix suitable for the
    characteristic time-discrete problem.
    """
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


def assemble_vem_diffusion_matrix(
    space,
    cell_diffusion: Optional[np.ndarray] = None,
) -> csr_matrix:
    """
    Assemble a scalar VEM diffusion matrix for

        a(c, v) = integral D grad(c) · grad(v) dx.

    The coefficient D is represented as a cellwise constant. If None,
    coefficient 1 is used.
    """
    gdof = space.number_of_global_dofs()
    cdofs_list = split_cell_dofs(space)
    nc = len(cdofs_list)

    if cell_diffusion is None:
        cell_diffusion = np.ones(nc, dtype=float)
    else:
        cell_diffusion = np.asarray(cell_diffusion, dtype=float).reshape(nc)

    K = lil_matrix((gdof, gdof), dtype=np.float64)

    for icell, dofs in enumerate(cdofs_list):
        PI1 = to_numpy(space.PI1[icell]).astype(float)
        SS = to_numpy(space.SS[icell]).astype(float)
        stab = to_numpy(space.stab[icell]).astype(float)

        KK = PI1.T @ SS @ PI1 + stab
        KK = cell_diffusion[icell] * KK

        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                K[a_global, b_global] += KK[a_local, b_local]

    return K.tocsr()


def assemble_vem_source_vector(space, source_fun: Callable[[np.ndarray], np.ndarray], q: int = 4):
    """Assemble VEM source vector using FEALPy LinearForm and ScalarSourceIntegrator."""
    lform = LinearForm(space)
    lform.add_integrator(ScalarSourceIntegrator(source_fun, q=q))
    return to_numpy(lform.assembly()).astype(float)


@dataclass
class MVEMPolygonMeshData:
    """Geometry and topology required by the lowest-order mixed VEM."""

    nodes: np.ndarray
    cells: list
    edges: np.ndarray
    cell_to_edges: list
    cell_edge_sign0: list
    boundary_edges: np.ndarray
    centroids: np.ndarray
    areas: np.ndarray
    diameters: np.ndarray
    node_shape: Tuple[int, int]


def _polygon_signed_area(vertices: np.ndarray) -> float:
    x = vertices[:, 0]
    y = vertices[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def _polygon_centroid(vertices: np.ndarray) -> Tuple[np.ndarray, float]:
    """Return the area centroid and positive area of a simple CCW polygon."""
    cross = (
        vertices[:, 0] * np.roll(vertices[:, 1], -1)
        - np.roll(vertices[:, 0], -1) * vertices[:, 1]
    )
    signed_area = 0.5 * float(np.sum(cross))
    if signed_area <= 0.0:
        raise ValueError("mVEM cells must be nondegenerate and counter-clockwise.")
    cx = float(np.sum((vertices[:, 0] + np.roll(vertices[:, 0], -1)) * cross))
    cy = float(np.sum((vertices[:, 1] + np.roll(vertices[:, 1], -1)) * cross))
    centroid = np.array([cx, cy], dtype=float) / (6.0 * signed_area)
    return centroid, signed_area


def build_structured_mvem_mesh(L: float, N: int) -> MVEMPolygonMeshData:
    """
    Build the same (N-1) x (N-1) quadrilateral partition used by the example.

    Global nodes are ordered by ``node_id = i*N + j`` with x-index ``i`` and
    y-index ``j``.  Every cell is counter-clockwise.  Global edge orientation
    is fixed from the smaller node number to the larger node number.
    """
    if N < 2:
        raise ValueError("N must be at least 2.")

    xs = np.linspace(0.0, L, N)
    ys = np.linspace(0.0, L, N)
    nodes = np.array([[xs[i], ys[j]] for i in range(N) for j in range(N)], dtype=float)

    def node_id(i: int, j: int) -> int:
        return i * N + j

    cells = []
    for i in range(N - 1):
        for j in range(N - 1):
            cells.append(
                np.array(
                    [
                        node_id(i, j),
                        node_id(i + 1, j),
                        node_id(i + 1, j + 1),
                        node_id(i, j + 1),
                    ],
                    dtype=np.int64,
                )
            )

    edge_lookup = {}
    edges = []
    edge_counts = []
    cell_to_edges = []
    cell_edge_sign0 = []
    centroids = np.zeros((len(cells), 2), dtype=float)
    areas = np.zeros(len(cells), dtype=float)
    diameters = np.zeros(len(cells), dtype=float)

    for icell, cell in enumerate(cells):
        vertices = nodes[cell]
        if _polygon_signed_area(vertices) <= 0.0:
            cell = cell[::-1].copy()
            cells[icell] = cell
            vertices = nodes[cell]

        centroid, area = _polygon_centroid(vertices)
        centroids[icell] = centroid
        areas[icell] = area
        pairwise = vertices[:, None, :] - vertices[None, :, :]
        diameters[icell] = float(np.sqrt(np.max(np.sum(pairwise * pairwise, axis=-1))))

        local_edge_ids = []
        local_signs = []
        nv = len(cell)
        for ilocal in range(nv):
            a = int(cell[ilocal])
            b = int(cell[(ilocal + 1) % nv])
            key = (min(a, b), max(a, b))
            if key not in edge_lookup:
                edge_lookup[key] = len(edges)
                edges.append(np.array(key, dtype=np.int64))
                edge_counts.append(0)
            edge_id = edge_lookup[key]
            edge_counts[edge_id] += 1
            local_edge_ids.append(edge_id)

            za = nodes[a]
            zb = nodes[b]
            local_edge = zb - za
            local_normal_scaled = np.array([local_edge[1], -local_edge[0]], dtype=float)

            g0, g1 = edges[edge_id]
            global_edge = nodes[g1] - nodes[g0]
            global_normal_scaled = np.array([global_edge[1], -global_edge[0]], dtype=float)
            dot_value = float(np.dot(local_normal_scaled, global_normal_scaled))
            if abs(dot_value) <= 1e-30:
                raise RuntimeError("Failed to determine a cell-edge orientation sign.")
            local_signs.append(1.0 if dot_value > 0.0 else -1.0)

        cell_to_edges.append(np.asarray(local_edge_ids, dtype=np.int64))
        cell_edge_sign0.append(np.asarray(local_signs, dtype=float))

    edges = np.asarray(edges, dtype=np.int64)
    edge_counts = np.asarray(edge_counts, dtype=np.int64)
    boundary_edges = np.flatnonzero(edge_counts == 1).astype(np.int64)

    return MVEMPolygonMeshData(
        nodes=nodes,
        cells=cells,
        edges=edges,
        cell_to_edges=cell_to_edges,
        cell_edge_sign0=cell_edge_sign0,
        boundary_edges=boundary_edges,
        centroids=centroids,
        areas=areas,
        diameters=diameters,
        node_shape=(N, N),
    )


def gauss_legendre_rule(order: int) -> Tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [-1, 1]."""
    order = max(1, int(order))
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return nodes.astype(float), weights.astype(float)


def integrate_edge_gauss(
    func: Callable[[np.ndarray, np.ndarray], np.ndarray],
    z0: np.ndarray,
    z1: np.ndarray,
    order: int,
):
    """
    Integrate a scalar/vector/matrix-valued function along one edge.

    ``func(points, t)`` receives physical points and the reference coordinate
    t in [-1, 1].  The returned first dimension must match the number of Gauss
    points.  The Jacobian ``ds = |e|/2 dt`` is included here.
    """
    t, w = gauss_legendre_rule(order)
    points = 0.5 * ((1.0 - t)[:, None] * z0 + (1.0 + t)[:, None] * z1)
    edge_length = float(np.linalg.norm(z1 - z0))
    values = np.asarray(func(points, t), dtype=float)
    if values.ndim == 0:
        values = np.full(t.shape[0], float(values), dtype=float)
    if values.shape[0] != t.shape[0]:
        raise ValueError("Edge integrand must return one value per Gauss point.")
    weights = 0.5 * edge_length * w
    return np.tensordot(weights, values, axes=(0, 0))


def integrate_triangle_gauss(
    func: Callable[[np.ndarray], np.ndarray],
    triangle: np.ndarray,
    order: int,
):
    """
    Integrate over a triangle by a tensor Gauss rule and a Duffy transform.

    The mapping from (u,v) in [0,1]^2 is
        x = a + u(b-a) + (1-u)v(c-a),
    whose Jacobian is |det(b-a,c-a)|(1-u).
    """
    xi, wi = gauss_legendre_rule(order)
    uv = 0.5 * (xi + 1.0)
    w01 = 0.5 * wi

    a, b, c = np.asarray(triangle, dtype=float)
    det_j = abs(float(np.linalg.det(np.column_stack([b - a, c - a]))))

    points = []
    weights = []
    for iu, u in enumerate(uv):
        for iv, v in enumerate(uv):
            points.append(a + u * (b - a) + (1.0 - u) * v * (c - a))
            weights.append(w01[iu] * w01[iv] * det_j * (1.0 - u))

    points = np.asarray(points, dtype=float)
    weights = np.asarray(weights, dtype=float)
    values = np.asarray(func(points), dtype=float)
    if values.ndim == 0:
        values = np.full(points.shape[0], float(values), dtype=float)
    if values.shape[0] != points.shape[0]:
        raise ValueError("Triangle integrand must return one value per Gauss point.")
    return np.tensordot(weights, values, axes=(0, 0))


def integrate_polygon_gauss(
    func: Callable[[np.ndarray], np.ndarray],
    vertices: np.ndarray,
    center: np.ndarray,
    order: int,
):
    """Integrate over a star-shaped polygon using centroid-fan triangles."""
    total = None
    nv = len(vertices)
    for i in range(nv):
        triangle = np.vstack([center, vertices[i], vertices[(i + 1) % nv]])
        value = integrate_triangle_gauss(func, triangle, order)
        total = np.array(value, dtype=float, copy=True) if total is None else total + value
    return total


def scaled_monomials(points: np.ndarray, center: np.ndarray, hK: float) -> np.ndarray:
    """Return [xi, eta, xi^2, xi*eta, eta^2] at points."""
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    xi = (pts[:, 0] - center[0]) / hK
    eta = (pts[:, 1] - center[1]) / hK
    return np.column_stack([xi, eta, xi * xi, xi * eta, eta * eta])


def scaled_gradient_basis(points: np.ndarray, center: np.ndarray, hK: float) -> np.ndarray:
    """
    Gradients of hK*[xi,eta,xi^2,xi*eta,eta^2].

    Returns an array of shape (nq, 2, 5).
    """
    pts = np.asarray(points, dtype=float).reshape(-1, 2)
    xi = (pts[:, 0] - center[0]) / hK
    eta = (pts[:, 1] - center[1]) / hK
    result = np.zeros((pts.shape[0], 2, 5), dtype=float)
    result[:, 0, 0] = 1.0
    result[:, 1, 1] = 1.0
    result[:, 0, 2] = 2.0 * xi
    result[:, 0, 3] = eta
    result[:, 1, 3] = xi
    result[:, 1, 4] = 2.0 * eta
    return result


def projected_basis(
    points: np.ndarray,
    center: np.ndarray,
    hK: float,
    permeability: np.ndarray,
) -> np.ndarray:
    """Return K grad(hK*m) with shape (nq, 2, 5)."""
    gradients = scaled_gradient_basis(points, center, hK)
    return np.einsum("ab,qbc->qac", np.asarray(permeability, dtype=float), gradients)


@dataclass
class LocalMVEMReferenceData:
    D: np.ndarray
    Bs: np.ndarray
    G: np.ndarray
    Pi_star: np.ndarray
    Pi_dof: np.ndarray
    A: np.ndarray
    B: np.ndarray
    signs: np.ndarray
    global_velocity_dofs: np.ndarray


def build_local_mvem_reference(
    vertices: np.ndarray,
    center: np.ndarray,
    area: float,
    hK: float,
    global_edge_ids: np.ndarray,
    first_moment_signs: np.ndarray,
    num_edges: int,
    cell_id: int,
    quad_order: int,
    permeability: np.ndarray,
    stabilization_scale: float = 1.0,
) -> LocalMVEMReferenceData:
    """Build one corrected k=1 mixed-VEM element for constant tensor K.

    The projected space is K grad(P2)/R.  This is the essential replacement
    needed to retain the O(h^2) projected-velocity rate for the anisotropic
    manufactured case.
    """
    vertices = np.asarray(vertices, dtype=float)
    nv = len(vertices)
    ndof = 2 * nv + 1
    K = np.asarray(permeability, dtype=float)
    K_inv = np.linalg.inv(K)

    D = np.zeros((ndof, 5), dtype=float)
    I2 = np.zeros((5, ndof), dtype=float)

    for i in range(nv):
        z0 = vertices[i]
        z1 = vertices[(i + 1) % nv]
        edge = z1 - z0
        edge_length = float(np.linalg.norm(edge))
        if edge_length <= 0.0:
            raise ValueError("mVEM encountered a zero-length edge.")
        tangent = edge / edge_length
        normal = np.array([tangent[1], -tangent[0]], dtype=float)

        def q_basis(points, t):
            return projected_basis(points, center, hK, K)

        D[i, :] = integrate_edge_gauss(
            lambda points, t: np.einsum("qaf,a->qf", q_basis(points, t), normal),
            z0,
            z1,
            quad_order,
        )
        D[nv + i, :] = integrate_edge_gauss(
            lambda points, t: np.einsum("qaf,a->qf", q_basis(points, t), normal)
            * (0.5 * t)[:, None],
            z0,
            z1,
            quad_order,
        )
        D[-1, :] += integrate_edge_gauss(
            lambda points, t: np.einsum("qaf,a->qf", q_basis(points, t), tangent),
            z0,
            z1,
            quad_order,
        )

        def boundary_projection_integrand(points, t):
            mvals = scaled_monomials(points, center, hK)
            traces = np.zeros((points.shape[0], ndof), dtype=float)
            traces[:, i] = 1.0 / edge_length
            traces[:, nv + i] = 6.0 * t / edge_length
            return mvals[:, :, None] * traces[:, None, :]

        I2 += integrate_edge_gauss(
            boundary_projection_integrand,
            z0,
            z1,
            quad_order,
        )

    integrated_m = integrate_polygon_gauss(
        lambda points: scaled_monomials(points, center, hK),
        vertices,
        center,
        quad_order,
    )
    divergence_coeff = np.zeros(ndof, dtype=float)
    divergence_coeff[:nv] = 1.0 / area
    I1 = np.outer(integrated_m, divergence_coeff)

    Bs = hK * (-I1 + I2)
    G = Bs @ D
    asym_G = np.linalg.norm(G - G.T, ord=np.inf)
    scale_G = max(1.0, np.linalg.norm(G, ord=np.inf))
    if asym_G > 5e-11 * scale_G:
        raise RuntimeError(f"Local mVEM G matrix lost symmetry: {asym_G:.3e}.")
    G = 0.5 * (G + G.T)

    Pi_star = np.linalg.solve(G, Bs)
    Pi_dof = D @ Pi_star
    kernel = np.eye(ndof) - Pi_dof
    alpha = float(stabilization_scale) * np.linalg.norm(K_inv, ord="fro")
    A = Pi_star.T @ G @ Pi_star + alpha * (kernel.T @ kernel)
    A = 0.5 * (A + A.T)

    B = np.zeros(ndof, dtype=float)
    B[:nv] = 1.0

    signs = np.concatenate(
        [np.asarray(first_moment_signs, dtype=float), np.ones(nv + 1, dtype=float)]
    )
    global_velocity_dofs = np.concatenate(
        [
            np.asarray(global_edge_ids, dtype=np.int64),
            num_edges + np.asarray(global_edge_ids, dtype=np.int64),
            np.array([2 * num_edges + cell_id], dtype=np.int64),
        ]
    )

    reproduction_error = np.linalg.norm(Pi_star @ D - np.eye(5), ord=np.inf)
    idempotence_error = np.linalg.norm(Pi_dof @ Pi_dof - Pi_dof, ord=np.inf)
    if reproduction_error > 5e-10 or idempotence_error > 5e-10:
        raise RuntimeError(
            "Local mVEM projection test failed: "
            f"reproduction={reproduction_error:.3e}, idempotence={idempotence_error:.3e}."
        )
    if np.min(np.linalg.eigvalsh(A)) < -1e-10:
        raise RuntimeError("Local mVEM velocity matrix is not positive semidefinite.")

    return LocalMVEMReferenceData(
        D=D,
        Bs=Bs,
        G=G,
        Pi_star=Pi_star,
        Pi_dof=Pi_dof,
        A=A,
        B=B,
        signs=signs,
        global_velocity_dofs=global_velocity_dofs,
    )


class DarcyNeumannVEMSolver:
    """Corrected k=1 H(div) mixed VEM for the manufactured Darcy problem."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        if cfg.vem_order != 1:
            raise NotImplementedError("The supplied mixed-VEM specification is for k=1 only.")

        self.K = cfg.permeability
        self.mesh_data = build_structured_mvem_mesh(cfg.L, cfg.N)
        self.points = self.mesh_data.nodes
        self.cell_bc = self.mesh_data.centroids
        self.num_cells = len(self.mesh_data.cells)
        self.num_edges = len(self.mesh_data.edges)
        self.num_velocity_dofs = 2 * self.num_edges + self.num_cells
        self.num_pressure_dofs = self.num_cells
        self.local_data = []

        rows_A = []
        cols_A = []
        vals_A = []
        rows_B = []
        cols_B = []
        vals_B = []
        rhs_u = np.zeros(self.num_velocity_dofs, dtype=float)
        rhs_p = np.zeros(self.num_cells, dtype=float)

        print("Assembling corrected k=1 mixed-VEM manufactured Darcy data...")
        local_geometry_cache = {}
        for icell, cell in enumerate(self.mesh_data.cells):
            vertices = self.mesh_data.nodes[cell]
            center = self.mesh_data.centroids[icell]
            hK = self.mesh_data.diameters[icell]
            relative_vertices = np.round(vertices - center, decimals=14)
            geometry_key = (
                tuple(relative_vertices.ravel()),
                round(float(self.mesh_data.areas[icell]), 14),
                round(float(hK), 14),
                tuple(self.mesh_data.cell_edge_sign0[icell]),
            )

            if geometry_key not in local_geometry_cache:
                template = build_local_mvem_reference(
                    vertices=vertices,
                    center=center,
                    area=self.mesh_data.areas[icell],
                    hK=hK,
                    global_edge_ids=self.mesh_data.cell_to_edges[icell],
                    first_moment_signs=self.mesh_data.cell_edge_sign0[icell],
                    num_edges=self.num_edges,
                    cell_id=icell,
                    quad_order=cfg.geometry_quad_order,
                    permeability=self.K,
                    stabilization_scale=cfg.stabilization_scale,
                )
                local_geometry_cache[geometry_key] = template
                local = template
            else:
                template = local_geometry_cache[geometry_key]
                edge_ids = self.mesh_data.cell_to_edges[icell]
                nv = len(edge_ids)
                signs = np.concatenate(
                    [self.mesh_data.cell_edge_sign0[icell], np.ones(nv + 1, dtype=float)]
                )
                global_velocity_dofs = np.concatenate(
                    [
                        edge_ids,
                        self.num_edges + edge_ids,
                        np.array([2 * self.num_edges + icell], dtype=np.int64),
                    ]
                )
                local = LocalMVEMReferenceData(
                    D=template.D,
                    Bs=template.Bs,
                    G=template.G,
                    Pi_star=template.Pi_star,
                    Pi_dof=template.Pi_dof,
                    A=template.A,
                    B=template.B,
                    signs=signs,
                    global_velocity_dofs=global_velocity_dofs,
                )
            self.local_data.append(local)

            global_u = local.global_velocity_dofs
            ndof = global_u.size
            A_signed = local.signs[:, None] * local.A * local.signs[None, :]
            B_signed = local.signs * local.B

            rows_A.extend(np.repeat(global_u, ndof))
            cols_A.extend(np.tile(global_u, ndof))
            vals_A.extend(A_signed.ravel(order="C"))
            rows_B.extend(global_u)
            cols_B.extend(np.full(ndof, icell, dtype=np.int64))
            vals_B.extend(B_signed)

            source_moments = integrate_polygon_gauss(
                lambda points: np.einsum(
                    "qaf,qa->qf",
                    projected_basis(points, center, hK, self.K),
                    momentum_source_np(points, cfg),
                ),
                vertices,
                center,
                cfg.rhs_quad_order,
            )
            local_rhs_u = local.Pi_star.T @ source_moments
            np.add.at(rhs_u, global_u, local.signs * local_rhs_u)
            rhs_p[icell] = float(
                integrate_polygon_gauss(
                    lambda points: divergence_source_np(points, cfg),
                    vertices,
                    center,
                    cfg.rhs_quad_order,
                )
            )

        self.A = coo_matrix(
            (np.asarray(vals_A, dtype=float), (np.asarray(rows_A), np.asarray(cols_A))),
            shape=(self.num_velocity_dofs, self.num_velocity_dofs),
        ).tocsr()
        self.B = coo_matrix(
            (np.asarray(vals_B, dtype=float), (np.asarray(rows_B), np.asarray(cols_B))),
            shape=(self.num_velocity_dofs, self.num_pressure_dofs),
        ).tocsr()
        self.rhs_u = rhs_u
        self.rhs_p = rhs_p
        self.area_vector = self.mesh_data.areas.copy()

        self.boundary_dofs, self.boundary_values = self._boundary_flux_dofs(
            lambda points: exact_velocity_np(points, cfg), cfg.boundary_quad_order
        )
        total_unknowns = self.num_velocity_dofs + self.num_pressure_dofs + 1
        all_indices = np.arange(total_unknowns, dtype=np.int64)
        is_free = np.ones(total_unknowns, dtype=bool)
        is_free[self.boundary_dofs] = False
        self.free_dofs = all_indices[is_free]

        boundary_flux = float(
            np.sum(self.B.T[:, self.boundary_dofs] @ self.boundary_values)
        )
        source_integral = float(np.sum(self.rhs_p))
        print(
            "mVEM sizes: "
            f"cells={self.num_cells}, edges={self.num_edges}, "
            f"velocity dofs={self.num_velocity_dofs}, pressure dofs={self.num_pressure_dofs}"
        )
        print(
            "Manufactured compatibility residual: "
            f"{source_integral - boundary_flux:.3e}"
        )

    def _boundary_flux_dofs(
        self,
        velocity_fun: Callable[[np.ndarray], np.ndarray],
        order: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        known = []
        values = []
        for edge_id in self.mesh_data.boundary_edges:
            n0, n1 = self.mesh_data.edges[edge_id]
            z0 = self.mesh_data.nodes[n0]
            z1 = self.mesh_data.nodes[n1]
            edge = z1 - z0
            edge_length = float(np.linalg.norm(edge))
            tangent = edge / edge_length
            normal = np.array([tangent[1], -tangent[0]], dtype=float)

            dof0 = integrate_edge_gauss(
                lambda points, t: np.einsum("qa,a->q", velocity_fun(points), normal),
                z0,
                z1,
                order,
            )
            dof1 = integrate_edge_gauss(
                lambda points, t: np.einsum("qa,a->q", velocity_fun(points), normal)
                * (0.5 * t),
                z0,
                z1,
                order,
            )
            known.extend([int(edge_id), int(self.num_edges + edge_id)])
            values.extend([float(dof0), float(dof1)])

        values = np.asarray(values, dtype=float)
        values[np.abs(values) < 1.0e-14] = 0.0
        return np.asarray(known, dtype=np.int64), values

    def _assemble_velocity_matrix(self, lambda_cell=None) -> csr_matrix:
        return self.A

    def _recover_plot_grids(
        self,
        velocity_dofs: np.ndarray,
        pressure_cell: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        num_nodes = self.mesh_data.nodes.shape[0]
        p_sum = np.zeros(num_nodes, dtype=float)
        p_count = np.zeros(num_nodes, dtype=float)
        u_sum = np.zeros((num_nodes, 2), dtype=float)
        u_count = np.zeros(num_nodes, dtype=float)

        for icell, cell in enumerate(self.mesh_data.cells):
            local = self.local_data[icell]
            local_global = velocity_dofs[local.global_velocity_dofs]
            local_oriented = local.signs * local_global
            coeff = local.Pi_star @ local_oriented
            vertices = self.mesh_data.nodes[cell]
            basis = projected_basis(
                vertices,
                self.mesh_data.centroids[icell],
                self.mesh_data.diameters[icell],
                self.K,
            )
            u_values = np.einsum("qaf,f->qa", basis, coeff)

            p_sum[cell] += pressure_cell[icell]
            p_count[cell] += 1.0
            u_sum[cell] += u_values
            u_count[cell] += 1.0

        p_nodes = p_sum / np.maximum(p_count, 1.0)
        u_nodes = u_sum / np.maximum(u_count[:, None], 1.0)
        N0, N1 = self.mesh_data.node_shape
        return (
            p_nodes.reshape(N0, N1),
            u_nodes[:, 0].reshape(N0, N1),
            u_nodes[:, 1].reshape(N0, N1),
        )

    def evaluate_projected_velocity(
        self,
        points: np.ndarray,
        velocity_dofs: np.ndarray,
    ) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        original_shape = pts.shape
        if pts.ndim == 0 or original_shape[-1] != 2:
            raise ValueError("points must have shape (..., 2).")

        flat = pts.reshape(-1, 2).copy()
        velocity_dofs = np.asarray(velocity_dofs, dtype=np.float64).reshape(
            self.num_velocity_dofs
        )
        L = float(self.cfg.L)
        scale = max(1.0, abs(L))
        tol = max(
            float(self.cfg.characteristic_boundary_tol) * scale,
            64.0 * np.finfo(np.float64).eps * scale,
        )
        violation = np.maximum(np.maximum(-flat, 0.0), np.maximum(flat - L, 0.0))
        max_violation = float(np.max(violation)) if flat.size else 0.0
        if max_violation > tol:
            raise ValueError(
                "Velocity evaluation point lies outside the physical domain: "
                f"maximum violation={max_violation:.3e}, tolerance={tol:.3e}."
            )
        flat = np.minimum(np.maximum(flat, 0.0), L)

        num_intervals = self.cfg.N - 1
        hcell = L / num_intervals
        i = np.floor(flat[:, 0] / hcell).astype(np.int64)
        j = np.floor(flat[:, 1] / hcell).astype(np.int64)
        i = np.clip(i, 0, num_intervals - 1)
        j = np.clip(j, 0, num_intervals - 1)
        cell_ids = i * num_intervals + j

        values = np.zeros((flat.shape[0], 2), dtype=np.float64)
        for icell in np.unique(cell_ids):
            mask = cell_ids == icell
            local = self.local_data[int(icell)]
            local_global = velocity_dofs[local.global_velocity_dofs]
            local_oriented = local.signs * local_global
            coeff = local.Pi_star @ local_oriented
            basis = projected_basis(
                flat[mask],
                self.mesh_data.centroids[int(icell)],
                self.mesh_data.diameters[int(icell)],
                self.K,
            )
            values[mask] = np.einsum("qaf,f->qa", basis, coeff)
        return values.reshape(original_shape)

    def make_projected_velocity_evaluator(
        self,
        velocity_dofs: np.ndarray,
    ) -> Callable[[np.ndarray], np.ndarray]:
        frozen_dofs = np.asarray(velocity_dofs, dtype=np.float64).copy()

        def evaluator(points: np.ndarray) -> np.ndarray:
            return self.evaluate_projected_velocity(points, frozen_dofs)

        return evaluator

    def point_source_description(self) -> dict:
        return {"benchmark": "manufactured_case_c", "point_sources": False}

    def solve(self, c_grid: Optional[np.ndarray] = None):
        A = self._assemble_velocity_matrix()
        zero_pp = csr_matrix((self.num_pressure_dofs, self.num_pressure_dofs))
        area_col = csr_matrix(self.area_vector.reshape(-1, 1))
        zero_scalar = csr_matrix((1, 1))
        system = bmat(
            [
                [A, self.B, None],
                [self.B.T, zero_pp, area_col],
                [None, area_col.T, zero_scalar],
            ],
            format="csr",
        )
        rhs = np.concatenate([self.rhs_u, self.rhs_p, np.zeros(1, dtype=float)])

        solution = np.zeros(system.shape[0], dtype=float)
        solution[self.boundary_dofs] = self.boundary_values
        rhs_modified = rhs - system @ solution
        free_solution = spsolve(
            system[self.free_dofs][:, self.free_dofs], rhs_modified[self.free_dofs]
        )
        if not np.all(np.isfinite(free_solution)):
            raise RuntimeError("The mixed-VEM Darcy saddle-point solve returned non-finite values.")
        solution[self.free_dofs] = free_solution

        velocity_dofs = solution[: self.num_velocity_dofs]
        p_tilde = solution[
            self.num_velocity_dofs : self.num_velocity_dofs + self.num_pressure_dofs
        ]
        pressure_cell = -p_tilde
        weighted_mean = float(self.area_vector @ pressure_cell) / float(np.sum(self.area_vector))
        pressure_cell = pressure_cell - weighted_mean

        p_grid, u_grid, v_grid = self._recover_plot_grids(velocity_dofs, pressure_cell)
        x = np.linspace(0.0, self.cfg.L, self.cfg.N)
        y = np.linspace(0.0, self.cfg.L, self.cfg.N)
        X, Y = np.meshgrid(x, y, indexing="ij")
        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)

        pressure_mean_residual = float(self.area_vector @ pressure_cell)
        compatibility_multiplier = float(solution[-1])
        physical_mass_residual = self.B.T @ velocity_dofs - self.rhs_p
        augmented_mass_residual = physical_mass_residual + self.area_vector * compatibility_multiplier

        result = {
            "p_grid": p_grid,
            "u_grid": u_grid,
            "v_grid": v_grid,
            "speed_grid": speed_grid,
            "X": X,
            "Y": Y,
            "x": x,
            "y": y,
            "pressure_cell": pressure_cell,
            "velocity_dofs": velocity_dofs,
            "pressure_mean_residual": pressure_mean_residual,
            "mass_residual_norm": float(np.linalg.norm(augmented_mass_residual)),
            "physical_mass_residual_norm": float(np.linalg.norm(physical_mass_residual)),
            "compatibility_multiplier": compatibility_multiplier,
            "velocity_evaluator": self.make_projected_velocity_evaluator(velocity_dofs),
        }
        result.update(self.compute_errors(result))
        return result

    def compute_errors(self, solution: dict) -> dict:
        velocity_dofs = np.asarray(solution["velocity_dofs"], dtype=float)
        pressure_cell = np.asarray(solution["pressure_cell"], dtype=float)
        velocity_error_sq = 0.0
        pressure_error_sq = 0.0
        velocity_exact_sq = 0.0
        pressure_exact_sq = 0.0

        for icell, cell in enumerate(self.mesh_data.cells):
            vertices = self.mesh_data.nodes[cell]
            center = self.mesh_data.centroids[icell]
            hK = self.mesh_data.diameters[icell]
            local = self.local_data[icell]
            local_values = local.signs * velocity_dofs[local.global_velocity_dofs]
            coeff = local.Pi_star @ local_values

            def error_integrand(points):
                basis = projected_basis(points, center, hK, self.K)
                uh = np.einsum("qaf,f->qa", basis, coeff)
                ue = exact_velocity_np(points, self.cfg)
                pe = exact_pressure_np(points, self.cfg)
                du = uh - ue
                dp = pressure_cell[icell] - pe
                return np.column_stack(
                    [
                        np.sum(du * du, axis=1),
                        dp * dp,
                        np.sum(ue * ue, axis=1),
                        pe * pe,
                    ]
                )

            local_errors = integrate_polygon_gauss(
                error_integrand,
                vertices,
                center,
                self.cfg.error_quad_order,
            )
            velocity_error_sq += float(local_errors[0])
            pressure_error_sq += float(local_errors[1])
            velocity_exact_sq += float(local_errors[2])
            pressure_exact_sq += float(local_errors[3])

        velocity_l2 = np.sqrt(max(velocity_error_sq, 0.0))
        pressure_l2 = np.sqrt(max(pressure_error_sq, 0.0))
        return {
            "velocity_l2": velocity_l2,
            "pressure_l2": pressure_l2,
            "velocity_relative": velocity_l2 / np.sqrt(max(velocity_exact_sq, 1e-300)),
            "pressure_relative": pressure_l2 / np.sqrt(max(pressure_exact_sq, 1e-300)),
        }


def conservative_nodal_bound_correction(
    values: np.ndarray,
    weights: np.ndarray,
    lower: float = 0.0,
    upper: float = 1.0,
    mass_tolerance: float = 1e-12,
) -> Tuple[np.ndarray, dict]:
    """Enforce nodal bounds while preserving lumped VEM concentration mass.

    Direct clipping changes total concentration mass.  This correction clips
    first and redistributes the mass difference over nodes with remaining
    admissible capacity.  It is applied only to the VEM result before the
    existing neural synchronization step; the DCM network architecture and
    training procedure are unchanged.
    """
    x_raw = np.asarray(values, dtype=np.float64).reshape(-1)
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    if x_raw.size != w.size:
        raise ValueError("values and weights must have the same size.")
    if not np.all(np.isfinite(x_raw)):
        raise RuntimeError("Concentration solve returned non-finite values.")
    if not np.all(np.isfinite(w)) or np.any(w <= 0.0):
        raise RuntimeError(
            "Conservative bound correction requires finite positive lumped weights."
        )
    if not lower < upper:
        raise ValueError("The concentration lower bound must be smaller than the upper bound.")

    raw_mass = float(w @ x_raw)
    total_weight = float(np.sum(w))
    feasible_min = lower * total_weight
    feasible_max = upper * total_weight
    absolute_tol = mass_tolerance * max(1.0, abs(raw_mass), total_weight)
    if raw_mass < feasible_min - absolute_tol or raw_mass > feasible_max + absolute_tol:
        raise RuntimeError(
            "The raw concentration mass is incompatible with the requested bounds: "
            f"mass={raw_mass:.16e}, feasible=[{feasible_min:.16e}, "
            f"{feasible_max:.16e}]."
        )

    target_mass = min(max(raw_mass, feasible_min), feasible_max)
    corrected = np.clip(x_raw, lower, upper)
    delta = target_mass - float(w @ corrected)

    if delta > absolute_tol:
        capacity = upper - corrected
        capacity_mass = float(w @ capacity)
        if delta > capacity_mass + absolute_tol:
            raise RuntimeError("Insufficient upper-bound capacity for mass redistribution.")
        if capacity_mass > 0.0:
            corrected += (delta / capacity_mass) * capacity
    elif delta < -absolute_tol:
        capacity = corrected - lower
        capacity_mass = float(w @ capacity)
        remove_mass = -delta
        if remove_mass > capacity_mass + absolute_tol:
            raise RuntimeError("Insufficient lower-bound capacity for mass redistribution.")
        if capacity_mass > 0.0:
            corrected -= (remove_mass / capacity_mass) * capacity

    corrected = np.minimum(np.maximum(corrected, lower), upper)
    final_mass = float(w @ corrected)
    residual = target_mass - final_mass
    if abs(residual) > absolute_tol:
        if residual > 0.0:
            candidates = corrected < upper - 10.0 * np.finfo(float).eps
        else:
            candidates = corrected > lower + 10.0 * np.finfo(float).eps
        if not np.any(candidates):
            raise RuntimeError("Bound correction could not repair its mass residual.")
        index = int(np.flatnonzero(candidates)[0])
        corrected[index] += residual / w[index]
        if corrected[index] < lower - absolute_tol or corrected[index] > upper + absolute_tol:
            raise RuntimeError("Mass-residual repair violated a concentration bound.")
        corrected[index] = min(max(corrected[index], lower), upper)
        final_mass = float(w @ corrected)

    diagnostics = {
        "raw_min": float(np.min(x_raw)),
        "raw_max": float(np.max(x_raw)),
        "corrected_min": float(np.min(corrected)),
        "corrected_max": float(np.max(corrected)),
        "raw_mass": raw_mass,
        "corrected_mass": final_mass,
        "mass_change": final_mass - raw_mass,
        "num_lower_violations": int(np.count_nonzero(x_raw < lower)),
        "num_upper_violations": int(np.count_nonzero(x_raw > upper)),
        "num_modified": int(np.count_nonzero(np.abs(corrected - x_raw) > 1e-14)),
    }
    return corrected, diagnostics


class VEMCharacteristicDiffusionSolver:
    """VEM diffusion solve with the reference single-Euler characteristic step.

    The neural DCM representation evaluates the old continuous concentration at
    the clipped departure points and fits the transported field.  This wrapper
    supplies the cellwise projected mVEM velocity and conservative VEM bounds.
    """

    def __init__(
        self,
        space,
        dt: float,
        L: float,
        porosity: float,
        velocity_evaluator: Callable[[np.ndarray], np.ndarray],
        diffusion_func: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        characteristic_mesh_size: float,
        characteristic_max_cfl: float = 0.45,
        characteristic_boundary_tol: float = 1e-10,
        characteristic_max_substeps: int = 4096,
        mass_stab_scale: float = 1.0,
        source_quad_order: int = 4,
        enforce_concentration_bounds: bool = True,
        concentration_lower_bound: float = 0.0,
        concentration_upper_bound: float = 1.0,
        bound_mass_tolerance: float = 1e-12,
    ):
        self.space = space
        self.mesh = space.mesh
        self.dt = float(dt)
        self.L = float(L)
        self.porosity = float(porosity)
        if self.porosity <= 0.0:
            raise ValueError("Porosity must be strictly positive.")
        self.velocity_evaluator = velocity_evaluator
        self.diffusion_func = diffusion_func
        self.source_quad_order = int(source_quad_order)
        self.characteristic_mesh_size = float(characteristic_mesh_size)
        self.characteristic_max_cfl = float(characteristic_max_cfl)
        self.characteristic_boundary_tol = float(characteristic_boundary_tol)
        self.characteristic_max_substeps = int(characteristic_max_substeps)
        if self.characteristic_mesh_size <= 0.0:
            raise ValueError("characteristic_mesh_size must be positive.")
        if self.characteristic_max_cfl <= 0.0:
            raise ValueError("characteristic_max_cfl must be positive.")
        if self.characteristic_max_substeps < 1:
            raise ValueError("characteristic_max_substeps must be at least one.")

        self.enforce_concentration_bounds = bool(enforce_concentration_bounds)
        self.concentration_lower_bound = float(concentration_lower_bound)
        self.concentration_upper_bound = float(concentration_upper_bound)
        self.bound_mass_tolerance = float(bound_mass_tolerance)
        self.last_bound_diagnostics = {}
        self.last_trace_diagnostics = {}
        self._step_trace_diagnostics = self._empty_trace_diagnostics()
        self._cumulative_trace_diagnostics = self._empty_trace_diagnostics()

        self.points = dof_points(space)

        cell_bc = get_cell_barycenters(self.mesh)
        velocity_cell = np.asarray(self.velocity_evaluator(cell_bc), dtype=float).reshape(-1, 2)
        cell_diffusion = diffusion_func(
            cell_bc, velocity_cell[:, 0], velocity_cell[:, 1]
        )

        print("Assembling VEM mass matrix for concentration...")
        self.M = assemble_vem_mass_matrix(space, mass_stab_scale=mass_stab_scale)

        print("Assembling VEM diffusion matrix for concentration...")
        self.K = assemble_vem_diffusion_matrix(space, cell_diffusion=cell_diffusion)
        self.A_base = self.porosity * self.M + self.dt * self.K

        ones = np.ones(self.M.shape[0], dtype=np.float64)
        self.mass_lump_weights = np.asarray(self.M @ ones, dtype=np.float64).reshape(-1)
        if np.any(self.mass_lump_weights <= 0.0):
            raise RuntimeError(
                "The VEM mass matrix has non-positive row sums; the conservative "
                "nodal bound correction cannot be applied safely."
            )

    @staticmethod
    def _empty_trace_diagnostics():
        return {
            "calls": 0,
            "accepted_substeps": 0,
            "rejected_substeps": 0,
            "tiny_boundary_corrections": 0,
            "max_boundary_violation": 0.0,
        }

    @staticmethod
    def _merge_trace_diagnostics(target: dict, source: dict):
        target["calls"] += source["calls"]
        target["accepted_substeps"] += source["accepted_substeps"]
        target["rejected_substeps"] += source["rejected_substeps"]
        target["tiny_boundary_corrections"] += source["tiny_boundary_corrections"]
        target["max_boundary_violation"] = max(
            target["max_boundary_violation"], source["max_boundary_violation"]
        )

    def reset_step_diagnostics(self):
        self._step_trace_diagnostics = self._empty_trace_diagnostics()

    def step_trace_diagnostics(self) -> dict:
        return dict(self._step_trace_diagnostics)

    def cumulative_trace_diagnostics(self) -> dict:
        return dict(self._cumulative_trace_diagnostics)

    def update_velocity_evaluator(
        self,
        velocity_evaluator: Callable[[np.ndarray], np.ndarray],
    ):
        self.velocity_evaluator = velocity_evaluator

    def trace_departure_points(self, arrival_points: np.ndarray) -> np.ndarray:
        """Single backward Euler characteristic step used by the new example.

        x_departure = clip(x_arrival - dt*u(x_arrival)/phi, [0,L]^2).
        The unconditional clipping deliberately matches the supplied reference
        program; no RK4 or adaptive characteristic substepping is performed.
        """
        points = np.asarray(arrival_points, dtype=np.float64)
        original_shape = points.shape
        if points.ndim == 0 or original_shape[-1] != 2:
            raise ValueError("arrival_points must have shape (..., 2).")
        x = points.reshape(-1, 2)
        diagnostics = self._empty_trace_diagnostics()
        diagnostics["calls"] = 1
        x_safe = np.minimum(np.maximum(x, 0.0), self.L)
        velocity = np.asarray(self.velocity_evaluator(x_safe), dtype=np.float64).reshape(-1, 2)
        if not np.all(np.isfinite(velocity)):
            raise RuntimeError("The mVEM projected velocity evaluator returned non-finite values.")
        trial = x_safe - self.dt * velocity / self.porosity
        violation = np.maximum(np.maximum(-trial, 0.0), np.maximum(trial - self.L, 0.0))
        diagnostics["max_boundary_violation"] = float(np.max(violation)) if trial.size else 0.0
        diagnostics["tiny_boundary_corrections"] = int(
            np.count_nonzero(np.any(violation > 0.0, axis=1))
        )
        diagnostics["accepted_substeps"] = 1
        departure = np.minimum(np.maximum(trial, 0.0), self.L)
        self.last_trace_diagnostics = dict(diagnostics)
        self._merge_trace_diagnostics(self._step_trace_diagnostics, diagnostics)
        self._merge_trace_diagnostics(self._cumulative_trace_diagnostics, diagnostics)
        return departure.reshape(original_shape)

    def departure_points(self):
        return self.trace_departure_points(self.points)

    def step(
        self,
        c_char_dof: np.ndarray,
        source_fun: Optional[Callable[[np.ndarray], np.ndarray]] = None,
        source_vector: Optional[np.ndarray] = None,
        dirichlet_values: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        F = np.zeros(self.M.shape[0], dtype=np.float64)
        if source_fun is not None:
            F += assemble_vem_source_vector(
                self.space, source_fun, q=self.source_quad_order
            )
        if source_vector is not None:
            source_array = np.asarray(source_vector, dtype=np.float64).reshape(-1)
            if source_array.size != F.size:
                raise ValueError("source_vector has the wrong number of VEM dofs.")
            F += source_array
        rhs = self.porosity * (self.M @ c_char_dof.reshape(-1)) + self.dt * F
        if dirichlet_values is None:
            raw_solution = np.asarray(spsolve(self.A_base, rhs), dtype=np.float64).reshape(-1)
        else:
            boundary_values = np.asarray(dirichlet_values, dtype=np.float64).reshape(-1)
            if boundary_values.size != rhs.size:
                raise ValueError("dirichlet_values has the wrong number of VEM dofs.")
            tol = max(self.characteristic_boundary_tol * max(1.0, self.L), 1e-14)
            points = np.asarray(self.points, dtype=float)
            boundary = (
                (points[:, 0] <= tol)
                | (points[:, 0] >= self.L - tol)
                | (points[:, 1] <= tol)
                | (points[:, 1] >= self.L - tol)
            )
            known = np.flatnonzero(boundary)
            free = np.flatnonzero(~boundary)
            raw_solution = np.zeros(rhs.size, dtype=np.float64)
            raw_solution[known] = boundary_values[known]
            rhs_free = rhs[free] - self.A_base[free][:, known] @ raw_solution[known]
            raw_solution[free] = spsolve(self.A_base[free][:, free], rhs_free)
        if not np.all(np.isfinite(raw_solution)):
            raise RuntimeError("The VEM concentration solve returned non-finite values.")

        if self.enforce_concentration_bounds:
            corrected, diagnostics = conservative_nodal_bound_correction(
                raw_solution,
                self.mass_lump_weights,
                lower=self.concentration_lower_bound,
                upper=self.concentration_upper_bound,
                mass_tolerance=self.bound_mass_tolerance,
            )
            self.last_bound_diagnostics = diagnostics
            return corrected

        lumped_mass = float(self.mass_lump_weights @ raw_solution)
        self.last_bound_diagnostics = {
            "raw_min": float(np.min(raw_solution)),
            "raw_max": float(np.max(raw_solution)),
            "corrected_min": float(np.min(raw_solution)),
            "corrected_max": float(np.max(raw_solution)),
            "raw_mass": lumped_mass,
            "corrected_mass": lumped_mass,
            "mass_change": 0.0,
            "num_lower_violations": int(
                np.count_nonzero(raw_solution < self.concentration_lower_bound)
            ),
            "num_upper_violations": int(
                np.count_nonzero(raw_solution > self.concentration_upper_bound)
            ),
            "num_modified": 0,
        }
        return raw_solution


# ============================================================
# 6. Neural characteristic model
# ============================================================
class DCMNet(nn.Module):
    """Fully connected neural field for concentration c(x, y)."""

    def __init__(self, width=80, depth=4):
        super().__init__()
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1), nn.Sigmoid()]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def train_to_values(
    net: nn.Module,
    optimizer: optim.Optimizer,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    epochs: int,
    desc: Optional[str] = None,
):
    if epochs <= 0:
        with torch.no_grad():
            pred = net(x_train)
            loss = torch.mean((pred - y_train) ** 2)
        return loss.item()

    iterator = range(epochs) if desc is None else tqdm(range(epochs), desc=desc, ncols=110)
    last_loss = None
    for epoch in iterator:
        optimizer.zero_grad()
        pred = net(x_train)
        loss = torch.mean((pred - y_train) ** 2)
        loss.backward()
        optimizer.step()
        last_loss = loss.item()
        if desc is not None and ((epoch + 1) % max(1, epochs // 20) == 0 or epoch == 0):
            iterator.set_postfix(mse=f"{last_loss:.3e}")
    return last_loss


def eval_net_numpy(net: nn.Module, points: np.ndarray) -> np.ndarray:
    """Evaluate the neural concentration field at arbitrary NumPy points."""
    shape = points.shape[:-1]
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 2)
    try:
        net_device = next(net.parameters()).device
    except StopIteration:
        net_device = torch.device("cpu")
    pts_t = torch.tensor(pts, dtype=torch.float32, device=net_device)
    with torch.no_grad():
        vals = net(pts_t).detach().cpu().numpy().reshape(shape)
    return vals


# ============================================================
# 7. Concentration-data output
# ============================================================
def save_concentration_archive(
    cfg: Config,
    x: np.ndarray,
    y: np.ndarray,
    saved_steps: list,
    saved_times: list,
    concentration_history: list,
) -> str:
    """Save VEM nodal predictions and exact-solution errors."""
    if not concentration_history:
        raise ValueError("No concentration data are available for saving.")
    os.makedirs(cfg.output_dir, exist_ok=True)
    output_path = os.path.join(cfg.output_dir, cfg.concentration_filename)
    concentration = np.stack(concentration_history, axis=0).astype(np.float64)
    X, Y = np.meshgrid(x, y, indexing="ij")
    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    exact = np.stack(
        [exact_concentration_np(points, t, cfg).reshape(cfg.N, cfg.N) for t in saved_times],
        axis=0,
    )
    np.savez_compressed(
        output_path,
        archive_version=np.asarray(4, dtype=np.int64),
        benchmark_id=np.asarray("manufactured_mvem_case_c"),
        method=np.asarray("mVEM+DCM+VEM"),
        quantity=np.asarray("VEM nodal concentration prediction and exact error"),
        array_layout=np.asarray("field[time_index, x_index, y_index]"),
        coordinate_indexing=np.asarray("ij"),
        concentration=concentration,
        exact_concentration=exact,
        absolute_error=np.abs(concentration - exact),
        times=np.asarray(saved_times, dtype=np.float64),
        steps=np.asarray(saved_steps, dtype=np.int64),
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        N=np.asarray(cfg.N, dtype=np.int64),
        L=np.asarray(cfg.L, dtype=np.float64),
        dt=np.asarray(cfg.dt, dtype=np.float64),
        T_end=np.asarray(cfg.T_end, dtype=np.float64),
        phi=np.asarray(cfg.phi, dtype=np.float64),
        d_m=np.asarray(cfg.d_m, dtype=np.float64),
        permeability=cfg.permeability,
        characteristic_scheme=np.asarray(cfg.characteristic_scheme),
        data_save_every=np.asarray(cfg.data_save_every, dtype=np.int64),
        vem_order=np.asarray(cfg.vem_order, dtype=np.int64),
        vem_quad_order=np.asarray(cfg.vem_quad_order, dtype=np.int64),
        mass_stab_scale=np.asarray(cfg.mass_stab_scale, dtype=np.float64),
        epochs_init=np.asarray(cfg.epochs_init, dtype=np.int64),
        epochs_adv=np.asarray(cfg.epochs_adv, dtype=np.int64),
        epochs_sync=np.asarray(cfg.epochs_sync, dtype=np.int64),
        lr_ncm=np.asarray(cfg.lr_ncm, dtype=np.float64),
        seed=np.asarray(cfg.seed, dtype=np.int64),
    )
    return os.path.abspath(output_path)


# ============================================================
# 8. Visualization
# ============================================================
# Keep at most one live snapshot window.  Some interactive Matplotlib
# backends display a newly-created figure immediately, before its artists have
# been added.  Constructing the figure with interactive mode temporarily off
# avoids the extra blank window.
_ACTIVE_SNAPSHOT_FIGURE = None


def _begin_populated_figure(*args, **kwargs):
    """Create a figure without exposing an empty canvas to interactive backends."""
    restore_interactive = plt.isinteractive()
    if restore_interactive:
        plt.ioff()
    fig, axes = plt.subplots(*args, **kwargs)
    return fig, axes, restore_interactive


def _finish_populated_figure(
    fig,
    *,
    restore_interactive: bool,
    show: bool,
    pause_seconds: float = 0.05,
):
    """Restore pyplot state and display only the fully rendered figure."""
    if restore_interactive:
        plt.ion()
    if show:
        # Draw before making the window visible.  Do not call plt.show here:
        # pyplot.show() may also expose other half-built figures managed by the
        # current backend.
        fig.canvas.draw()
        fig.show()
        try:
            fig.canvas.flush_events()
        except NotImplementedError:
            pass
        plt.pause(max(float(pause_seconds), 1.0e-3))
    else:
        plt.close(fig)


def save_snapshot(
    cfg: Config,
    step,
    current_time,
    p_grid,
    u_grid,
    v_grid,
    c_grid,
    X,
    Y,
    x,
):
    global _ACTIVE_SNAPSHOT_FIGURE
    if _ACTIVE_SNAPSHOT_FIGURE is not None:
        try:
            plt.close(_ACTIVE_SNAPSHOT_FIGURE)
        finally:
            _ACTIVE_SNAPSHOT_FIGURE = None

    points = np.stack([X.ravel(), Y.ravel()], axis=1)
    p_exact = exact_pressure_np(points, cfg).reshape(cfg.N, cfg.N)
    u_exact = exact_velocity_np(points, cfg).reshape(cfg.N, cfg.N, 2)
    c_exact = exact_concentration_np(points, current_time, cfg).reshape(cfg.N, cfg.N)
    p_error = np.abs(p_grid - p_exact)
    velocity_error = np.sqrt((u_grid - u_exact[..., 0]) ** 2 + (v_grid - u_exact[..., 1]) ** 2)
    c_error = np.abs(c_grid - c_exact)

    mid_j = cfg.N // 2
    fig, axes, restore_interactive = _begin_populated_figure(2, 4, figsize=(22, 10))
    fields = [
        (p_grid, f"Pressure p_h, t={current_time:.3f}", "coolwarm"),
        (p_exact, "Exact pressure p", "coolwarm"),
        (p_error, "Pointwise |p_h-p|", "magma"),
        (velocity_error, "Pointwise |Pi_K u_h-u|", "magma"),
        (c_grid, f"Concentration c_h, t={current_time:.3f}", "viridis"),
        (c_exact, "Exact concentration c", "viridis"),
        (c_error, "Pointwise |c_h-c|", "magma"),
    ]
    for ax, (field, title, cmap) in zip(axes.ravel()[:7], fields):
        im = ax.pcolormesh(X, Y, field, shading="auto", cmap=cmap)
        fig.colorbar(im, ax=ax)
        ax.set_title(title)
        ax.set_aspect("equal")

    axes[1, 3].plot(x, c_grid[:, mid_j], label="Numerical")
    axes[1, 3].plot(x, c_exact[:, mid_j], "--", label="Exact")
    axes[1, 3].set_title("Concentration centerline y=L/2")
    axes[1, 3].legend()
    axes[1, 3].grid(True, alpha=0.3)

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    fig.tight_layout()

    snapshot_dir = os.path.join(cfg.output_dir, "snapshots")
    os.makedirs(snapshot_dir, exist_ok=True)
    snapshot_path = os.path.join(snapshot_dir, f"snapshot_{int(step):06d}.png")
    fig.savefig(snapshot_path, dpi=180, bbox_inches="tight")
    _finish_populated_figure(
        fig,
        restore_interactive=restore_interactive,
        show=cfg.make_interactive_plots,
        pause_seconds=0.05,
    )
    if cfg.make_interactive_plots:
        _ACTIVE_SNAPSHOT_FIGURE = fig
    return os.path.abspath(snapshot_path)


# ============================================================
# 9. Error and convergence postprocessing
# ============================================================
def concentration_error_metrics(
    solver: VEMCharacteristicDiffusionSolver,
    c_dof: np.ndarray,
    exact_dof: np.ndarray,
) -> dict:
    error = np.asarray(c_dof, dtype=float).reshape(-1) - np.asarray(exact_dof, dtype=float).reshape(-1)
    exact = np.asarray(exact_dof, dtype=float).reshape(-1)
    error_sq = float(error @ (solver.M @ error))
    exact_sq = float(exact @ (solver.M @ exact))
    return {
        "concentration_l2_discrete": np.sqrt(max(error_sq, 0.0)),
        "concentration_relative_discrete": np.sqrt(max(error_sq, 0.0)) / np.sqrt(max(exact_sq, 1e-300)),
        "concentration_linf_nodal": float(np.max(np.abs(error))),
    }


def run_mvem_convergence_study(cfg: Config):
    rows = []
    print("\n[mVEM convergence check]")
    print(
        f"{'nodes':>7s} {'h':>11s} {'||u-Pi_K u_h||':>18s} {'rate_u':>9s} "
        f"{'||p-p_h||':>14s} {'rate_p':>9s}"
    )
    print("-" * 82)
    previous = None
    for nodes in cfg.convergence_nodes:
        local_cfg = copy.copy(cfg)
        local_cfg.N = int(nodes)
        solver = DarcyNeumannVEMSolver(local_cfg)
        result = solver.solve()
        h = local_cfg.L / (local_cfg.N - 1)
        row = {
            "N": local_cfg.N,
            "h": h,
            "velocity_l2": result["velocity_l2"],
            "pressure_l2": result["pressure_l2"],
        }
        if previous is None:
            row["rate_u"] = np.nan
            row["rate_p"] = np.nan
        else:
            denom = np.log(previous["h"] / h)
            row["rate_u"] = np.log(previous["velocity_l2"] / row["velocity_l2"]) / denom
            row["rate_p"] = np.log(previous["pressure_l2"] / row["pressure_l2"]) / denom
        rows.append(row)
        ru = "--" if np.isnan(row["rate_u"]) else f"{row['rate_u']:.3f}"
        rp = "--" if np.isnan(row["rate_p"]) else f"{row['rate_p']:.3f}"
        print(
            f"{row['N']:7d} {h:11.4e} {row['velocity_l2']:18.6e} {ru:>9s} "
            f"{row['pressure_l2']:14.6e} {rp:>9s}"
        )
        previous = row

    os.makedirs(cfg.output_dir, exist_ok=True)
    csv_path = os.path.join(cfg.output_dir, "mvem_convergence.csv")
    data = np.array(
        [[r["N"], r["h"], r["velocity_l2"], r["rate_u"], r["pressure_l2"], r["rate_p"]] for r in rows],
        dtype=float,
    )
    np.savetxt(
        csv_path,
        data,
        delimiter=",",
        header="N,h,velocity_l2,rate_u,pressure_l2,rate_p",
        comments="",
    )

    h = np.array([r["h"] for r in rows])
    eu = np.array([r["velocity_l2"] for r in rows])
    ep = np.array([r["pressure_l2"] for r in rows])
    fig, ax, restore_interactive = _begin_populated_figure(figsize=(7.2, 5.2))
    ax.loglog(h, eu, "o-", label=r"$\|u-\Pi_Ku_h\|_0$")
    ax.loglog(h, ep, "s-", label=r"$\|p-p_h\|_0$")
    ax.loglog(h, eu[-1] * (h / h[-1]) ** 2, "--", label=r"$O(h^2)$")
    ax.loglog(h, ep[-1] * (h / h[-1]), ":", label=r"$O(h)$")
    ax.set_xlabel("h")
    ax.set_ylabel("L2 error")
    ax.set_title("Corrected k=1 mVEM convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    plot_path = os.path.join(cfg.output_dir, "mvem_convergence.png")
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    _finish_populated_figure(
        fig,
        restore_interactive=restore_interactive,
        show=False,
    )
    return rows, os.path.abspath(csv_path), os.path.abspath(plot_path)


# ============================================================
# 10. Main program
# ============================================================
def main(cfg: Config):
    set_seed(cfg.seed)
    local_device = torch.device(cfg.device)
    print(f"Using device: {local_device}")
    local_num_steps = int(round(cfg.T_end / cfg.dt))
    if local_num_steps < 1:
        raise ValueError("T_end/dt must define at least one time step.")
    if cfg.N < 2:
        raise ValueError("N must be at least two.")
    if cfg.data_save_every < 1:
        raise ValueError("data_save_every must be at least one.")
    plt.ion() if cfg.make_interactive_plots else plt.ioff()
    os.makedirs(cfg.output_dir, exist_ok=True)

    convergence_info = None
    if cfg.run_mvem_convergence:
        convergence_info = run_mvem_convergence_study(cfg)

    print("\n[Stage 1] Building p=1 VEM concentration space...")
    mesh_c = make_polygon_mesh_from_box(
        box=[0.0, cfg.L, 0.0, cfg.L], nx=cfg.N - 1, ny=cfg.N - 1
    )
    space_c = ConformingScalarVESpace2d(mesh_c, p=cfg.vem_order)
    c_dof_pts = dof_points(space_c)
    if cfg.vem_order != 1:
        raise NotImplementedError("This manufactured implementation assumes vem_order=1.")

    print("\n[Stage 2] Building manufactured anisotropic mVEM Darcy solver...")
    darcy_solver = DarcyNeumannVEMSolver(cfg)
    x = np.linspace(0.0, cfg.L, cfg.N)
    y = np.linspace(0.0, cfg.L, cfg.N)
    X, Y = np.meshgrid(x, y, indexing="ij")
    C_prev_dof = exact_concentration_np(c_dof_pts, 0.0, cfg).astype(np.float64)
    C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)
    darcy = darcy_solver.solve(C_prev_grid)
    p_grid, u_grid, v_grid = darcy["p_grid"], darcy["u_grid"], darcy["v_grid"]
    speed_grid = darcy["speed_grid"]

    def diffusion_func(points, u, v):
        return cfg.d_m * np.ones(points.shape[0], dtype=float)

    print("\n[Stage 3] Building single-Euler characteristic/VEM diffusion solver...")
    vem_c_solver = VEMCharacteristicDiffusionSolver(
        space=space_c,
        dt=cfg.dt,
        L=cfg.L,
        porosity=cfg.phi,
        velocity_evaluator=darcy["velocity_evaluator"],
        diffusion_func=diffusion_func,
        characteristic_mesh_size=cfg.L / (cfg.N - 1),
        characteristic_max_cfl=cfg.characteristic_max_cfl,
        characteristic_boundary_tol=cfg.characteristic_boundary_tol,
        characteristic_max_substeps=cfg.characteristic_max_substeps,
        mass_stab_scale=cfg.mass_stab_scale,
        source_quad_order=cfg.vem_quad_order,
        enforce_concentration_bounds=cfg.enforce_concentration_bounds,
        concentration_lower_bound=cfg.concentration_lower_bound,
        concentration_upper_bound=cfg.concentration_upper_bound,
        bound_mass_tolerance=cfg.bound_mass_tolerance,
    )
    mass_vec_c = assemble_vem_source_vector(
        space_c, lambda points: np.ones(points.shape[:-1], dtype=float), q=cfg.vem_quad_order
    )

    print("\n[Stage 4] Preparing neural characteristic representation...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)
    pts_grid = torch.tensor(pts_grid_np, dtype=torch.float32, device=local_device)
    pts_dof = torch.tensor(c_dof_pts, dtype=torch.float32, device=local_device)
    net_c = DCMNet().to(local_device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=cfg.lr_ncm)
    C0_dof_torch = torch.tensor(
        C_prev_dof.reshape(-1, 1), dtype=torch.float32, device=local_device
    )
    train_to_values(net_c, optimizer_c, pts_dof, C0_dof_torch, cfg.epochs_init, "NCM init")

    saved_steps = [0]
    saved_times = [0.0]
    concentration_history = [C_prev_grid.copy()]
    save_snapshot(cfg, 0, 0.0, p_grid, u_grid, v_grid, C_prev_grid, X, Y, x)

    print("\n[Stage 5] Time stepping: mVEM + single-Euler DCM + VEM...")
    main_bar = tqdm(range(1, local_num_steps + 1), desc="Time stepping", ncols=125)
    concentration_errors = concentration_error_metrics(
        vem_c_solver,
        C_prev_dof,
        exact_concentration_np(c_dof_pts, 0.0, cfg),
    )
    for step in main_bar:
        current_time = step * cfg.dt
        vem_c_solver.reset_step_diagnostics()
        net_c_prev = copy.deepcopy(net_c).to(local_device)
        net_c_prev.eval()
        for parameter in net_c_prev.parameters():
            parameter.requires_grad = False

        dep_np = vem_c_solver.departure_points()
        dep_torch = torch.tensor(dep_np, dtype=torch.float32, device=local_device)
        with torch.no_grad():
            C_char_target = net_c_prev(dep_torch).detach()
        loss_adv_value = train_to_values(
            net_c, optimizer_c, pts_dof, C_char_target, cfg.epochs_adv, None
        )
        with torch.no_grad():
            C_char_dof = net_c(pts_dof).detach().cpu().numpy().reshape(-1)

        source_fun = lambda points, t=current_time: concentration_source_np(points, t, cfg)
        exact_dof = exact_concentration_np(c_dof_pts, current_time, cfg)
        C_prev_dof = vem_c_solver.step(
            c_char_dof=C_char_dof,
            source_fun=source_fun,
            source_vector=None,
            dirichlet_values=exact_dof,
        ).reshape(-1)
        C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)
        concentration_errors = concentration_error_metrics(vem_c_solver, C_prev_dof, exact_dof)

        C_new_torch = torch.tensor(
            C_prev_dof.reshape(-1, 1), dtype=torch.float32, device=local_device
        )
        loss_sync_value = train_to_values(
            net_c, optimizer_c, pts_dof, C_new_torch, cfg.epochs_sync, None
        )

        if step % cfg.data_save_every == 0 or step == local_num_steps:
            saved_steps.append(step)
            saved_times.append(current_time)
            concentration_history.append(C_prev_grid.copy())

        if step == 1 or step % max(1, local_num_steps // 50) == 0 or step == local_num_steps:
            mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
            main_bar.set_postfix(
                t=f"{current_time:.3f}",
                adv=f"{loss_adv_value:.2e}",
                sync=f"{loss_sync_value:.2e}",
                cL2=f"{concentration_errors['concentration_l2_discrete']:.2e}",
                cInf=f"{concentration_errors['concentration_linf_nodal']:.2e}",
                mass=f"{mass_c:.3e}",
            )

        if step % cfg.vis_every == 0 or step == local_num_steps:
            save_snapshot(cfg, step, current_time, p_grid, u_grid, v_grid, C_prev_grid, X, Y, x)

    print("\n[Stage 6] Saving manufactured concentration and error data...")
    concentration_path = save_concentration_archive(
        cfg, x, y, saved_steps, saved_times, concentration_history
    )
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
    print("=" * 76)
    print("Method                                      : mVEM + DCM + VEM")
    print("Benchmark                                   : manufactured anisotropic case C")
    print(f"Permeability tensor K                       :\n{cfg.permeability}")
    print(f"Characteristic scheme                      : {cfg.characteristic_scheme}")
    print(f"Darcy velocity L2 error                    : {darcy['velocity_l2']:.6e}")
    print(f"Darcy pressure L2 error                    : {darcy['pressure_l2']:.6e}")
    print(f"Final concentration discrete L2 error      : {concentration_errors['concentration_l2_discrete']:.6e}")
    print(f"Final concentration nodal Linf error       : {concentration_errors['concentration_linf_nodal']:.6e}")
    print(f"Porosity-weighted concentration mass       : {mass_c:.6e}")
    print(f"Darcy discrete mass residual               : {darcy['mass_residual_norm']:.6e}")
    print(f"Concentration archive                      : {concentration_path}")
    if convergence_info is not None:
        _, convergence_csv, convergence_plot = convergence_info
        print(f"mVEM convergence CSV                       : {convergence_csv}")
        print(f"mVEM convergence plot                      : {convergence_plot}")
    print("=" * 76)

    save_snapshot(
        cfg,
        local_num_steps,
        cfg.T_end,
        p_grid,
        u_grid,
        v_grid,
        C_prev_grid,
        X,
        Y,
        x,
    )


if __name__ == "__main__":
    main(CFG)
