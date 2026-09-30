"""mVEM + DCM + VEM solver for the miscible Darcy displacement benchmark.

This version keeps the numerical algorithm unchanged and adds a standardized
concentration archive for cross-device comparison with the CM version.

The saved concentration is the VEM nodal prediction C_h, not the neural-field
visualization approximation.  By default every time level, including t=0 and
t=T_end, is stored in a compressed NumPy NPZ archive.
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
    # Domain [0, L] x [0, L]
    L: float = 1.0

    # h = 1 / 64, so the number of grid nodes is 65.
    N: int = 128

    # Miscible displacement model parameters
    T_end: float = 2.0
    dt: float = 1e-2
    phi: float = 1
    kappa: float = 1.0
    d_m: float = 1e-3
    mu0: float = 0.9
    mu1: float = 1.3

    # Smooth injection/production wells
    sigma: float = 0.05
    Q: float = 0.1
    inj_x: float = 0.25
    inj_y: float = 0.25
    prod_x: float = 0.75
    prod_y: float = 0.75
    c_inj: float = 1.0

    # Neural characteristic model parameters.
    # The default epochs are kept modest because this example has 2000 time steps.
    # Increase them with environment variables if a more accurate neural synchronization
    # is desired.
    epochs_init: int = 60000
    epochs_adv: int = 30000
    epochs_sync: int = 1000
    lr_ncm: float = 3e-4

    # Concentration-data output controls. The DCM algorithm is unchanged.
    data_save_every: int = 1
    output_dir: str = "mvem_dcm_vem_results"
    concentration_filename: str = "mvem_dcm_vem_concentration.npz"

    # VEM parameters
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # Characteristic tracing controls.  DCM still uses the neural network to
    # represent and synchronize the continuous characteristic concentration
    # field; only the Darcy velocity evaluator used by RK4 is corrected here.
    characteristic_max_cfl: float = 0.45
    characteristic_boundary_tol: float = 1e-10
    characteristic_max_substeps: int = 4096

    # Conservative nodal bound correction for the VEM concentration solution.
    enforce_concentration_bounds: bool = True
    concentration_lower_bound: float = 0.0
    concentration_upper_bound: float = 1.0
    bound_mass_tolerance: float = 1e-12

    # Output
    vis_every: int = 50
    make_interactive_plots: bool = True

    # Hardware
    seed: int = 42
    device: str = "cuda" if torch.cuda.is_available() else "cpu"


CFG = Config()


def _env_override(name, cast, default):
    raw = os.getenv(name)
    return default if raw is None else cast(raw)


CFG.N = _env_override("VEM_DCM_N", int, CFG.N)
CFG.T_end = _env_override("VEM_DCM_TEND", float, CFG.T_end)
CFG.dt = _env_override("VEM_DCM_DT", float, CFG.dt)
CFG.phi = _env_override("VEM_DCM_PHI", float, CFG.phi)
CFG.kappa = _env_override("VEM_DCM_KAPPA", float, CFG.kappa)
CFG.d_m = _env_override("VEM_DCM_DM", float, CFG.d_m)
CFG.mu0 = _env_override("VEM_DCM_MU0", float, CFG.mu0)
CFG.mu1 = _env_override("VEM_DCM_MU1", float, CFG.mu1)
CFG.sigma = _env_override("VEM_DCM_SIGMA", float, CFG.sigma)
CFG.Q = _env_override("VEM_DCM_Q", float, CFG.Q)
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
CFG.characteristic_max_cfl = _env_override(
    "VEM_DCM_CHAR_MAX_CFL", float, CFG.characteristic_max_cfl
)
CFG.characteristic_boundary_tol = _env_override(
    "VEM_DCM_CHAR_BOUNDARY_TOL", float, CFG.characteristic_boundary_tol
)
CFG.characteristic_max_substeps = _env_override(
    "VEM_DCM_CHAR_MAX_SUBSTEPS", int, CFG.characteristic_max_substeps
)
CFG.enforce_concentration_bounds = bool(
    int(os.getenv(
        "VEM_DCM_ENFORCE_BOUNDS",
        "1" if CFG.enforce_concentration_bounds else "0",
    ))
)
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
CFG.make_interactive_plots = bool(
    int(os.getenv("VEM_DCM_INTERACTIVE", "1" if CFG.make_interactive_plots else "0"))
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
# 3. Smooth double-well miscible displacement data
# ============================================================
# All derived physical data are computed from the Config instance passed to
# main()/DarcyNeumannVEMSolver.  No module-level L, N, h, time-step count, well
# normalization, or mobility parameter is cached here.


def _gaussian_normalization_on_square(
    x0: float,
    y0: float,
    sigma: float,
    side_length: float,
) -> float:
    """Integral of exp(-r^2/(2 sigma^2)) over [0, L]^2."""
    if sigma <= 0.0:
        raise ValueError("sigma must be positive.")
    if side_length <= 0.0:
        raise ValueError("The domain side length L must be positive.")
    s2 = math.sqrt(2.0) * sigma
    factor = math.sqrt(math.pi / 2.0) * sigma
    ix = factor * (
        math.erf((side_length - x0) / s2) + math.erf(x0 / s2)
    )
    iy = factor * (
        math.erf((side_length - y0) / s2) + math.erf(y0 / s2)
    )
    return ix * iy


def gaussian_well_normalizations(cfg: Config) -> Tuple[float, float]:
    """Return injection and production Gaussian normalizations for ``cfg``."""
    inj_norm = _gaussian_normalization_on_square(
        cfg.inj_x, cfg.inj_y, cfg.sigma, cfg.L
    )
    prod_norm = _gaussian_normalization_on_square(
        cfg.prod_x, cfg.prod_y, cfg.sigma, cfg.L
    )
    return inj_norm, prod_norm


def gaussian_well_np(points, x0: float, y0: float, sigma: float, norm: float):
    x = points[..., 0]
    y = points[..., 1]
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return np.exp(-r2 / (2.0 * sigma ** 2)) / norm


def qI_np(points, cfg: Config, norm: Optional[float] = None):
    """Injection source evaluated with the explicitly supplied configuration."""
    if norm is None:
        norm = gaussian_well_normalizations(cfg)[0]
    return cfg.Q * gaussian_well_np(
        points, cfg.inj_x, cfg.inj_y, cfg.sigma, norm
    )


def qP_np(points, cfg: Config, norm: Optional[float] = None):
    """Production source evaluated with the explicitly supplied configuration."""
    if norm is None:
        norm = gaussian_well_normalizations(cfg)[1]
    return cfg.Q * gaussian_well_np(
        points, cfg.prod_x, cfg.prod_y, cfg.sigma, norm
    )


def q_total_np(
    points,
    cfg: Config,
    inj_norm: Optional[float] = None,
    prod_norm: Optional[float] = None,
):
    return qI_np(points, cfg, inj_norm) - qP_np(points, cfg, prod_norm)


def mu_np(c, cfg: Config):
    """Viscosity law evaluated with the explicitly supplied configuration."""
    c = np.asarray(c, dtype=float)
    ratio = (cfg.mu0 / cfg.mu1) ** 0.25
    return cfg.mu0 * (ratio * c + (1.0 - c)) ** (-4.0)


def mobility_np(c, cfg: Config):
    return cfg.kappa / mu_np(c, cfg)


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
) -> LocalMVEMReferenceData:
    """
    Build one k=1 mixed-VEM element for the reference permeability K=I.

    In this example the physical permeability is lambda_K I.  For a scalar
    isotropic coefficient, the exact local matrix is A_K(lambda)=A_K(I)/lambda,
    while the projected physical velocity reconstruction is unchanged.  This
    permits all geometry/projection quantities to be precomputed once.
    """
    vertices = np.asarray(vertices, dtype=float)
    nv = len(vertices)
    ndof = 2 * nv + 1
    identity_K = np.eye(2, dtype=float)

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
            return projected_basis(points, center, hK, identity_K)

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
    alpha = np.linalg.norm(np.eye(2), ord="fro")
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
    """
    Lowest-order H(div)-conforming mixed virtual element solver for

        lambda(c)^(-1) u + grad(p) = 0,
        div(u) = q_I - q_P,
        u dot n = 0,
        integral p dx = 0.

    The velocity has two normal-flux moments on every edge plus one cell
    rotation moment.  Pressure is P0 on every cell.  The algebraic pressure
    variable is p_tilde=-p, exactly as required by the supplied mVEM
    specification.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._inj_well_norm, self._prod_well_norm = gaussian_well_normalizations(cfg)
        if cfg.vem_order != 1:
            raise NotImplementedError("The supplied mixed-VEM specification is for k=1 only.")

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
        vals_A_unit = []
        cell_ids_A = []
        rows_B = []
        cols_B = []
        vals_B = []

        rhs_p = np.zeros(self.num_cells, dtype=float)

        print("Assembling k=1 mixed-VEM geometry, projections, and Gauss source moments...")
        local_geometry_cache = {}
        for icell, cell in enumerate(self.mesh_data.cells):
            vertices = self.mesh_data.nodes[cell]
            center = self.mesh_data.centroids[icell]
            relative_vertices = np.round(vertices - center, decimals=14)
            geometry_key = (
                tuple(relative_vertices.ravel()),
                round(float(self.mesh_data.areas[icell]), 14),
                round(float(self.mesh_data.diameters[icell]), 14),
                tuple(self.mesh_data.cell_edge_sign0[icell]),
            )

            if geometry_key not in local_geometry_cache:
                template = build_local_mvem_reference(
                    vertices=vertices,
                    center=center,
                    area=self.mesh_data.areas[icell],
                    hK=self.mesh_data.diameters[icell],
                    global_edge_ids=self.mesh_data.cell_to_edges[icell],
                    first_moment_signs=self.mesh_data.cell_edge_sign0[icell],
                    num_edges=self.num_edges,
                    cell_id=icell,
                    quad_order=cfg.vem_quad_order,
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
            A_signed_unit = local.signs[:, None] * local.A * local.signs[None, :]
            B_signed = local.signs * local.B

            rows_A.extend(np.repeat(global_u, ndof))
            cols_A.extend(np.tile(global_u, ndof))
            vals_A_unit.extend(A_signed_unit.ravel(order="C"))
            cell_ids_A.extend(np.full(ndof * ndof, icell, dtype=np.int64))

            rows_B.extend(global_u)
            cols_B.extend(np.full(ndof, icell, dtype=np.int64))
            vals_B.extend(B_signed)

            rhs_p[icell] = float(
                integrate_polygon_gauss(
                    lambda points: q_total_np(
                        points,
                        self.cfg,
                        self._inj_well_norm,
                        self._prod_well_norm,
                    ),
                    vertices,
                    self.mesh_data.centroids[icell],
                    cfg.vem_quad_order,
                )
            )

        self._A_rows = np.asarray(rows_A, dtype=np.int64)
        self._A_cols = np.asarray(cols_A, dtype=np.int64)
        self._A_vals_unit = np.asarray(vals_A_unit, dtype=float)
        self._A_cell_ids = np.asarray(cell_ids_A, dtype=np.int64)
        self.B = coo_matrix(
            (np.asarray(vals_B, dtype=float), (np.asarray(rows_B), np.asarray(cols_B))),
            shape=(self.num_velocity_dofs, self.num_pressure_dofs),
        ).tocsr()
        self.rhs_u = np.zeros(self.num_velocity_dofs, dtype=float)  # momentum source g_f=0
        self.rhs_p = rhs_p
        self.area_vector = self.mesh_data.areas.copy()

        self.boundary_dofs, self.boundary_values = self._boundary_flux_dofs(
            lambda points: np.zeros((points.shape[0], 2), dtype=float),
            cfg.vem_quad_order,
        )
        total_unknowns = self.num_velocity_dofs + self.num_pressure_dofs + 1
        all_indices = np.arange(total_unknowns, dtype=np.int64)
        is_free = np.ones(total_unknowns, dtype=bool)
        is_free[self.boundary_dofs] = False
        self.free_dofs = all_indices[is_free]

        source_balance = float(np.sum(self.rhs_p))
        print(
            "mVEM sizes: "
            f"cells={self.num_cells}, edges={self.num_edges}, "
            f"velocity dofs={self.num_velocity_dofs}, pressure dofs={self.num_pressure_dofs}"
        )
        print(f"Gauss-integrated source compatibility residual: {source_balance:.3e}")

    def _boundary_flux_dofs(
        self,
        velocity_fun: Callable[[np.ndarray], np.ndarray],
        order: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Compute both global boundary flux moments by Gauss-Legendre rules."""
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

        return np.asarray(known, dtype=np.int64), np.asarray(values, dtype=float)

    def _assemble_velocity_matrix(self, lambda_cell: np.ndarray) -> csr_matrix:
        lambda_cell = np.asarray(lambda_cell, dtype=float).reshape(self.num_cells)
        if np.any(lambda_cell <= 0.0) or not np.all(np.isfinite(lambda_cell)):
            raise ValueError("Darcy mobility must be finite and strictly positive in every cell.")

        # For K_K=lambda_K I, the supplied mVEM formulas give A_K=A_K(I)/lambda_K.
        values = self._A_vals_unit / lambda_cell[self._A_cell_ids]
        return coo_matrix(
            (values, (self._A_rows, self._A_cols)),
            shape=(self.num_velocity_dofs, self.num_velocity_dofs),
        ).tocsr()

    def _recover_plot_grids(
        self,
        velocity_dofs: np.ndarray,
        pressure_cell: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Recover nodal plotting/tracing grids from computable mVEM projections.

        Pressure is P0, so nodal pressure is the average of adjacent cell
        constants.  Velocity is evaluated from Pi_K u_h at cell vertices and
        averaged at shared nodes.  This is only a postprocessing grid; the mixed
        solve itself uses the H(div) degrees of freedom.
        """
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
            basis = scaled_gradient_basis(
                vertices,
                self.mesh_data.centroids[icell],
                self.mesh_data.diameters[icell],
            )
            u_values = np.einsum("qaf,f->qa", basis, coeff)

            p_sum[cell] += pressure_cell[icell]
            p_count[cell] += 1.0
            u_sum[cell] += u_values
            u_count[cell] += 1.0

        p_nodes = p_sum / np.maximum(p_count, 1.0)
        u_nodes = u_sum / np.maximum(u_count[:, None], 1.0)
        N0, N1 = self.mesh_data.node_shape
        p_grid = p_nodes.reshape(N0, N1)
        u_grid = u_nodes[:, 0].reshape(N0, N1)
        v_grid = u_nodes[:, 1].reshape(N0, N1)

        # Enforce the prescribed zero normal trace exactly on the grid used by DCM.
        u_grid[0, :] = 0.0
        u_grid[-1, :] = 0.0
        v_grid[:, 0] = 0.0
        v_grid[:, -1] = 0.0
        return p_grid, u_grid, v_grid

    def evaluate_projected_velocity(
        self,
        points: np.ndarray,
        velocity_dofs: np.ndarray,
    ) -> np.ndarray:
        """Evaluate the computable cellwise mVEM velocity projection.

        The DCM neural concentration representation is left unchanged.  This
        routine only prevents its RK4 characteristic tracing from using the
        nodally averaged plotting velocity, which discards the H(div) flux
        information carried by the mixed method.

        Points on an interior edge are assigned deterministically to one of the
        adjacent cells.  On the physical boundary, only the normal component is
        set to zero, preserving tangential transport.
        """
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
        violation = np.maximum(
            np.maximum(-flat, 0.0),
            np.maximum(flat - L, 0.0),
        )
        max_violation = float(np.max(violation)) if flat.size else 0.0
        if max_violation > tol:
            raise ValueError(
                "Velocity evaluation point lies outside the physical domain: "
                f"maximum violation={max_violation:.3e}, tolerance={tol:.3e}."
            )

        # Only round-off-sized coordinate violations are admitted here.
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
            basis = scaled_gradient_basis(
                flat[mask],
                self.mesh_data.centroids[int(icell)],
                self.mesh_data.diameters[int(icell)],
            )
            values[mask] = np.einsum("qaf,f->qa", basis, coeff)

        on_x_boundary = (flat[:, 0] <= tol) | (flat[:, 0] >= L - tol)
        on_y_boundary = (flat[:, 1] <= tol) | (flat[:, 1] >= L - tol)
        values[on_x_boundary, 0] = 0.0
        values[on_y_boundary, 1] = 0.0
        return values.reshape(original_shape)

    def make_projected_velocity_evaluator(
        self,
        velocity_dofs: np.ndarray,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Freeze one mVEM velocity solution in a pointwise evaluator."""
        frozen_dofs = np.asarray(velocity_dofs, dtype=np.float64).copy()

        def evaluator(points: np.ndarray) -> np.ndarray:
            return self.evaluate_projected_velocity(points, frozen_dofs)

        return evaluator

    def injection_source(self, points: np.ndarray) -> np.ndarray:
        """Evaluate q_I using this solver's configuration."""
        return qI_np(points, self.cfg, self._inj_well_norm)

    def production_source(self, points: np.ndarray) -> np.ndarray:
        """Evaluate q_P using this solver's configuration."""
        return qP_np(points, self.cfg, self._prod_well_norm)

    def total_source(self, points: np.ndarray) -> np.ndarray:
        """Evaluate q_I-q_P using this solver's configuration."""
        return q_total_np(
            points, self.cfg, self._inj_well_norm, self._prod_well_norm
        )

    def solve(self, c_grid: np.ndarray):
        c_cell = sample_grid_bilinear(c_grid, self.cell_bc, self.cfg.L)
        c_cell = np.clip(c_cell, 0.0, 1.0)
        lambda_cell = mobility_np(c_cell, self.cfg)

        A = self._assemble_velocity_matrix(lambda_cell)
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
        free_solution = spsolve(system[self.free_dofs][:, self.free_dofs], rhs_modified[self.free_dofs])
        if not np.all(np.isfinite(free_solution)):
            raise RuntimeError("The mixed-VEM Darcy saddle-point solve returned non-finite values.")
        solution[self.free_dofs] = free_solution

        velocity_dofs = solution[: self.num_velocity_dofs]
        p_tilde = solution[
            self.num_velocity_dofs : self.num_velocity_dofs + self.num_pressure_dofs
        ]
        pressure_cell = -p_tilde

        p_grid, u_grid, v_grid = self._recover_plot_grids(velocity_dofs, pressure_cell)
        x = np.linspace(0.0, self.cfg.L, self.cfg.N)
        y = np.linspace(0.0, self.cfg.L, self.cfg.N)
        X, Y = np.meshgrid(x, y, indexing="ij")
        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)

        pressure_mean_residual = float(self.area_vector @ pressure_cell)
        compatibility_multiplier = float(solution[-1])
        physical_mass_residual = self.B.T @ velocity_dofs - self.rhs_p
        augmented_mass_residual = (
            physical_mass_residual + self.area_vector * compatibility_multiplier
        )

        return {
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
    """VEM diffusion solve with boundary-safe mVEM characteristic tracing.

    The neural DCM representation remains responsible for evaluating the old
    continuous concentration at the computed departure points and for fitting
    the transported continuous field.  This wrapper only supplies corrected
    mVEM velocity trajectories and a conservative bound correction for the VEM
    nodal solution.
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

    def _sanitize_characteristic_points(
        self,
        points: np.ndarray,
        diagnostics: dict,
    ) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64)
        scale = max(1.0, abs(self.L))
        tol = max(
            self.characteristic_boundary_tol * scale,
            64.0 * np.finfo(np.float64).eps * scale,
        )
        violation = np.maximum(
            np.maximum(-pts, 0.0),
            np.maximum(pts - self.L, 0.0),
        )
        max_violation = float(np.max(violation)) if pts.size else 0.0
        diagnostics["max_boundary_violation"] = max(
            diagnostics["max_boundary_violation"], max_violation
        )
        if max_violation > tol:
            raise FloatingPointError(
                f"Characteristic RK4 stage left the domain by {max_violation:.3e}."
            )
        if max_violation > 0.0:
            diagnostics["tiny_boundary_corrections"] += int(
                np.count_nonzero(np.any(violation > 0.0, axis=1))
            )
        return np.minimum(np.maximum(pts, 0.0), self.L)

    def _transport_velocity_at(
        self,
        flat_points: np.ndarray,
        diagnostics: dict,
    ) -> np.ndarray:
        pts = self._sanitize_characteristic_points(flat_points, diagnostics)
        velocity = np.asarray(self.velocity_evaluator(pts), dtype=np.float64).reshape(-1, 2)
        if not np.all(np.isfinite(velocity)):
            raise RuntimeError("The mVEM projected velocity evaluator returned non-finite values.")
        return velocity / self.porosity

    def _rk4_backward_trial(
        self,
        x0: np.ndarray,
        sub_dt: float,
        diagnostics: dict,
    ) -> np.ndarray:
        k1 = self._transport_velocity_at(x0, diagnostics)
        k2 = self._transport_velocity_at(x0 - 0.5 * sub_dt * k1, diagnostics)
        k3 = self._transport_velocity_at(x0 - 0.5 * sub_dt * k2, diagnostics)
        k4 = self._transport_velocity_at(x0 - sub_dt * k3, diagnostics)
        trial = x0 - (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return self._sanitize_characteristic_points(trial, diagnostics)

    def trace_departure_points(self, arrival_points: np.ndarray) -> np.ndarray:
        """Trace arbitrary points backward with direct mVEM velocity and RK4.

        A characteristic-CFL limit is used.  Any RK4 trial leaving the physical
        domain beyond round-off tolerance is rejected and retried with half the
        substep, rather than being silently clipped to the boundary.
        """
        points = np.asarray(arrival_points, dtype=np.float64)
        original_shape = points.shape
        if points.ndim == 0 or original_shape[-1] != 2:
            raise ValueError("arrival_points must have shape (..., 2).")

        x = points.reshape(-1, 2).copy()
        diagnostics = self._empty_trace_diagnostics()
        diagnostics["calls"] = 1
        x = self._sanitize_characteristic_points(x, diagnostics)

        remaining = self.dt
        time_tol = 32.0 * np.finfo(np.float64).eps * max(1.0, self.dt)
        while remaining > time_tol:
            velocity_now = self._transport_velocity_at(x, diagnostics)
            max_speed = float(np.max(np.linalg.norm(velocity_now, axis=1))) if x.size else 0.0
            if max_speed > 0.0:
                cfl_dt = (
                    self.characteristic_max_cfl
                    * self.characteristic_mesh_size
                    / max_speed
                )
                sub_dt = min(remaining, cfl_dt)
            else:
                sub_dt = remaining

            accepted = False
            while not accepted:
                if diagnostics["accepted_substeps"] >= self.characteristic_max_substeps:
                    raise RuntimeError(
                        "Characteristic tracing exceeded the configured maximum "
                        f"number of substeps ({self.characteristic_max_substeps})."
                    )
                try:
                    trial = self._rk4_backward_trial(x, sub_dt, diagnostics)
                    accepted = True
                except FloatingPointError:
                    diagnostics["rejected_substeps"] += 1
                    sub_dt *= 0.5
                    if sub_dt <= time_tol:
                        raise RuntimeError(
                            "Characteristic tracing repeatedly crossed the boundary "
                            "even after adaptive substep halving. Inspect the mVEM "
                            "projected boundary velocity or reduce dt."
                        )

            x = trial
            remaining = max(0.0, remaining - sub_dt)
            diagnostics["accepted_substeps"] += 1

        self.last_trace_diagnostics = dict(diagnostics)
        self._merge_trace_diagnostics(self._step_trace_diagnostics, diagnostics)
        self._merge_trace_diagnostics(self._cumulative_trace_diagnostics, diagnostics)
        return x.reshape(original_shape)

    def departure_points(self):
        return self.trace_departure_points(self.points)

    def step(
        self,
        c_char_dof: np.ndarray,
        source_fun: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        F = assemble_vem_source_vector(self.space, source_fun, q=self.source_quad_order)
        rhs = self.porosity * (self.M @ c_char_dof.reshape(-1)) + self.dt * F
        raw_solution = np.asarray(spsolve(self.A_base, rhs), dtype=np.float64).reshape(-1)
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
    """Save DCM concentration predictions using the same format as the CM program."""
    if not concentration_history:
        raise ValueError("No concentration data are available for saving.")

    os.makedirs(cfg.output_dir, exist_ok=True)
    output_path = os.path.join(cfg.output_dir, cfg.concentration_filename)
    # Keep float64 so that the subsequent CM/DCM error comparison is not
    # contaminated by avoidable float32 archive-rounding error.
    concentration = np.stack(concentration_history, axis=0).astype(np.float64)

    np.savez_compressed(
        output_path,
        archive_version=np.asarray(2, dtype=np.int64),
        method=np.asarray("mVEM+DCM+VEM"),
        quantity=np.asarray("VEM nodal concentration prediction"),
        array_layout=np.asarray("concentration[time_index, x_index, y_index]"),
        coordinate_indexing=np.asarray("ij"),
        concentration=concentration,
        times=np.asarray(saved_times, dtype=np.float64),
        steps=np.asarray(saved_steps, dtype=np.int64),
        x=np.asarray(x, dtype=np.float64),
        y=np.asarray(y, dtype=np.float64),
        N=np.asarray(cfg.N, dtype=np.int64),
        L=np.asarray(cfg.L, dtype=np.float64),
        dt=np.asarray(cfg.dt, dtype=np.float64),
        T_end=np.asarray(cfg.T_end, dtype=np.float64),
        phi=np.asarray(cfg.phi, dtype=np.float64),
        kappa=np.asarray(cfg.kappa, dtype=np.float64),
        d_m=np.asarray(cfg.d_m, dtype=np.float64),
        mu0=np.asarray(cfg.mu0, dtype=np.float64),
        mu1=np.asarray(cfg.mu1, dtype=np.float64),
        sigma=np.asarray(cfg.sigma, dtype=np.float64),
        Q=np.asarray(cfg.Q, dtype=np.float64),
        inj_xy=np.asarray([cfg.inj_x, cfg.inj_y], dtype=np.float64),
        prod_xy=np.asarray([cfg.prod_x, cfg.prod_y], dtype=np.float64),
        c_inj=np.asarray(cfg.c_inj, dtype=np.float64),
        data_save_every=np.asarray(cfg.data_save_every, dtype=np.int64),
        vem_order=np.asarray(cfg.vem_order, dtype=np.int64),
        vem_quad_order=np.asarray(cfg.vem_quad_order, dtype=np.int64),
        mass_stab_scale=np.asarray(cfg.mass_stab_scale, dtype=np.float64),
        characteristic_max_cfl=np.asarray(cfg.characteristic_max_cfl, dtype=np.float64),
        characteristic_boundary_tol=np.asarray(cfg.characteristic_boundary_tol, dtype=np.float64),
        characteristic_max_substeps=np.asarray(cfg.characteristic_max_substeps, dtype=np.int64),
        enforce_concentration_bounds=np.asarray(cfg.enforce_concentration_bounds, dtype=np.bool_),
        concentration_lower_bound=np.asarray(cfg.concentration_lower_bound, dtype=np.float64),
        concentration_upper_bound=np.asarray(cfg.concentration_upper_bound, dtype=np.float64),
        bound_mass_tolerance=np.asarray(cfg.bound_mass_tolerance, dtype=np.float64),
        seed=np.asarray(cfg.seed, dtype=np.int64),
        epochs_init=np.asarray(cfg.epochs_init, dtype=np.int64),
        epochs_adv=np.asarray(cfg.epochs_adv, dtype=np.int64),
        epochs_sync=np.asarray(cfg.epochs_sync, dtype=np.int64),
        lr_ncm=np.asarray(cfg.lr_ncm, dtype=np.float64),
    )
    return os.path.abspath(output_path)


# ============================================================
# 8. Visualization
# ============================================================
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
    mid_j = cfg.N // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    im0 = axes[0, 0].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0, 0].set_title(f"Pressure p_h, t={current_time:.3f}")
    axes[0, 0].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5, label="Injector")
    axes[0, 0].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5, label="Producer")
    axes[0, 0].legend(loc="best")
    fig.colorbar(im0, ax=axes[0, 0])

    axes[0, 1].contour(X, Y, p_grid, levels=20)
    axes[0, 1].set_title("Pressure contours")
    axes[0, 1].set_aspect("equal")

    skip = max(1, cfg.N // 24)
    axes[0, 2].quiver(
        X[::skip, ::skip],
        Y[::skip, ::skip],
        u_grid[::skip, ::skip],
        v_grid[::skip, ::skip],
    )
    axes[0, 2].set_title("Darcy velocity field u_h")
    axes[0, 2].set_aspect("equal")

    im1 = axes[1, 0].pcolormesh(
        X,
        Y,
        np.sqrt(u_grid ** 2 + v_grid ** 2),
        shading="auto",
        cmap="viridis",
    )
    axes[1, 0].set_title("Velocity magnitude |u_h|")
    fig.colorbar(im1, ax=axes[1, 0])

    im2 = axes[1, 1].pcolormesh(
        X,
        Y,
        c_grid,
        shading="auto",
        cmap="viridis",
        vmin=0.0,
        vmax=1.0,
    )
    axes[1, 1].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5)
    axes[1, 1].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5)
    axes[1, 1].set_title(f"Concentration c_h, t={current_time:.3f}")
    fig.colorbar(im2, ax=axes[1, 1])

    axes[1, 2].plot(x, c_grid[:, mid_j], label="Predicted concentration")
    axes[1, 2].set_ylim(-0.05, 1.05)
    axes[1, 2].set_title("Concentration centerline y = L/2")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    for axx in axes.ravel():
        axx.set_xlabel("x")
        axx.set_ylabel("y")

    plt.tight_layout()

    # 实时可视化：每次调用 save_snapshot 时立即显示当前时间层结果
    if cfg.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)


# ============================================================
# 9. Main program
# ============================================================
def main(cfg: Config):
    set_seed(cfg.seed)
    local_device = torch.device(cfg.device)
    print(f"Using device: {local_device}")
    local_num_steps = int(round(cfg.T_end / cfg.dt))
    if local_num_steps < 1:
        raise ValueError("T_end/dt must define at least one time step.")
    if cfg.make_interactive_plots:
        plt.ion()
    else:
        plt.ioff()
    if cfg.data_save_every < 1:
        raise ValueError("data_save_every must be at least 1.")

    print("\n[Stage 1] Building physical-domain VEM space for concentration...")
    mesh_c = make_polygon_mesh_from_box(
        box=[0.0, cfg.L, 0.0, cfg.L],
        nx=cfg.N - 1,
        ny=cfg.N - 1,
    )
    space_c = ConformingScalarVESpace2d(mesh_c, p=cfg.vem_order)
    c_dof_pts = dof_points(space_c)

    if cfg.vem_order != 1:
        raise NotImplementedError(
            "This full-grid visualization and neural synchronization script currently assumes vem_order=1."
        )

    print("\n[Stage 2] Building pressure VEM solver for smooth double-well Darcy flow...")
    darcy_solver = DarcyNeumannVEMSolver(cfg)

    x = np.linspace(0.0, cfg.L, cfg.N)
    y = np.linspace(0.0, cfg.L, cfg.N)
    X, Y = np.meshgrid(x, y, indexing="ij")

    C_prev_dof = np.zeros(c_dof_pts.shape[0], dtype=np.float64)
    C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)

    darcy = darcy_solver.solve(C_prev_grid)
    p_grid = darcy["p_grid"]
    u_grid = darcy["u_grid"]
    v_grid = darcy["v_grid"]
    speed_grid = darcy["speed_grid"]

    # D(u) = d_m I in this example.
    def diffusion_func(points, u, v):
        return cfg.d_m * np.ones(points.shape[0], dtype=float)

    print("\n[Stage 3] Building VEM characteristic-diffusion solver...")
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
        space_c,
        lambda points: np.ones(points.shape[:-1], dtype=float),
        q=cfg.vem_quad_order,
    )

    print("\n[Stage 4] Preparing neural characteristic representation...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)
    pts_grid = torch.tensor(pts_grid_np, dtype=torch.float32, device=local_device)
    pts_dof = torch.tensor(c_dof_pts, dtype=torch.float32, device=local_device)

    net_c = DCMNet().to(local_device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=cfg.lr_ncm)

    print("\n[Stage 5] Pretraining neural concentration field at t = 0, c(x,y,0)=0...")
    C0_dof_np = np.zeros((c_dof_pts.shape[0], 1), dtype=np.float64)
    C0_dof_torch = torch.tensor(C0_dof_np, dtype=torch.float32, device=local_device)
    train_to_values(
        net=net_c,
        optimizer=optimizer_c,
        x_train=pts_dof,
        y_train=C0_dof_torch,
        epochs=cfg.epochs_init,
        desc="NCM init",
    )

    with torch.no_grad():
        c0_grid = net_c(pts_grid).detach().cpu().numpy().reshape(cfg.N, cfg.N)

    # Store the VEM prediction, not the neural display approximation, so the
    # DCM and CM archives use exactly the same comparison quantity.
    saved_steps = [0]
    saved_times = [0.0]
    concentration_history = [C_prev_grid.astype(np.float64).copy()]

    save_snapshot(cfg, 0, 0.0, p_grid, u_grid, v_grid, c0_grid, X, Y, x)

    print("\n[Stage 6] Time stepping: Darcy update + RK4 DCM characteristic tracing + VEM diffusion solve...")
    main_bar = tqdm(range(1, local_num_steps + 1), desc="Time stepping", ncols=125)

    for step in main_bar:
        current_time = step * cfg.dt

        # A. Update Darcy pressure and velocity using the latest concentration.
        darcy = darcy_solver.solve(C_prev_grid)
        p_grid = darcy["p_grid"]
        u_grid = darcy["u_grid"]
        v_grid = darcy["v_grid"]
        speed_grid = darcy["speed_grid"]
        vem_c_solver.update_velocity_evaluator(darcy["velocity_evaluator"])
        vem_c_solver.reset_step_diagnostics()

        # B. Deep neural characteristic transport.  The DCM network operations
        #    below are unchanged; only the RK4 velocity comes directly from the
        #    cellwise mVEM projection.
        net_c_prev = copy.deepcopy(net_c).to(local_device)
        net_c_prev.eval()
        for p in net_c_prev.parameters():
            p.requires_grad = False

        dep_np = vem_c_solver.departure_points()
        dep_torch = torch.tensor(dep_np, dtype=torch.float32, device=local_device)

        with torch.no_grad():
            C_char_target = net_c_prev(dep_torch).detach()

        loss_adv_value = train_to_values(
            net=net_c,
            optimizer=optimizer_c,
            x_train=pts_dof,
            y_train=C_char_target,
            epochs=cfg.epochs_adv,
            desc=None,
        )

        with torch.no_grad():
            C_char_dof = net_c(pts_dof).detach().cpu().numpy().reshape(-1)

        # C. Source term for miscible displacement:
        #       f(c) = (c^I - c) q_I, with c^I = 1.
        # The source is evaluated using the neural characteristic field after
        # the advection step.
        def source_current(points):
            c_eval = eval_net_numpy(net_c, points)
            return (cfg.c_inj - c_eval) * darcy_solver.injection_source(points)

        # D. Time-difference + VEM solve with natural no-flux boundary condition.
        C_new_dof = vem_c_solver.step(
            c_char_dof=C_char_dof,
            source_fun=source_current,
        )
        C_prev_dof = C_new_dof.reshape(-1)
        C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)

        # E. Synchronize the VEM solution back to the neural field.
        C_new_torch = torch.tensor(C_prev_dof.reshape(-1, 1), dtype=torch.float32, device=local_device)
        loss_sync_value = train_to_values(
            net=net_c,
            optimizer=optimizer_c,
            x_train=pts_dof,
            y_train=C_new_torch,
            epochs=cfg.epochs_sync,
            desc=None,
        )

        if step % cfg.data_save_every == 0 or step == local_num_steps:
            saved_steps.append(step)
            saved_times.append(current_time)
            concentration_history.append(C_prev_grid.astype(np.float64).copy())

        if step == 1 or step % max(1, local_num_steps // 50) == 0 or step == local_num_steps:
            mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
            trace_diag = vem_c_solver.step_trace_diagnostics()
            bound_diag = vem_c_solver.last_bound_diagnostics
            main_bar.set_postfix(
                t=f"{current_time:.3f}",
                adv=f"{loss_adv_value:.2e}",
                sync=f"{loss_sync_value:.2e}",
                cmin=f"{C_prev_grid.min():.2e}",
                cmax=f"{C_prev_grid.max():.2e}",
                mass=f"{mass_c:.3e}",
                limited=bound_diag.get("num_modified", 0),
                char_reject=trace_diag.get("rejected_substeps", 0),
            )

        if step % cfg.vis_every == 0 or step == local_num_steps:
            save_snapshot(
                cfg,
                step,
                current_time,
                p_grid,
                u_grid,
                v_grid,
                C_prev_grid,
                X,
                Y,
                x,
            )

    print("\n[Stage 7] Saving concentration prediction data...")
    concentration_path = save_concentration_archive(
        cfg=cfg,
        x=x,
        y=y,
        saved_steps=saved_steps,
        saved_times=saved_times,
        concentration_history=concentration_history,
    )

    print("\n[Stage 8] Final diagnostic report for the no-exact-solution example...")
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
    print("=" * 70)
    print(f"Final time                                   : {cfg.T_end:.6e}")
    print(f"Pressure range                              : [{p_grid.min():.6e}, {p_grid.max():.6e}]")
    print(f"Velocity magnitude range                    : [{speed_grid.min():.6e}, {speed_grid.max():.6e}]")
    print(f"Concentration range                         : [{C_prev_grid.min():.6e}, {C_prev_grid.max():.6e}]")
    print(f"Porosity-weighted total concentration mass  : {mass_c:.6e}")
    print(f"Saved concentration time levels             : {len(saved_times)}")
    print(f"Concentration archive                       : {concentration_path}")
    print("No analytic exact solution is prescribed for this benchmark.")
    print("=" * 70)

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.5))
    im0 = axes[0].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0].set_title("Pressure p_h")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X, Y, speed_grid, shading="auto", cmap="viridis")
    axes[1].set_title("Velocity magnitude |u_h|")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].pcolormesh(X, Y, C_prev_grid, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axes[2].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5)
    axes[2].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5)
    axes[2].set_title(f"Concentration c_h(T={cfg.T_end:.3f})")
    fig.colorbar(im2, ax=axes[2])

    axes[3].contour(X, Y, C_prev_grid, levels=20)
    axes[3].set_title("Concentration contours")
    axes[3].set_aspect("equal")

    for axx in axes:
        axx.set_xlabel("x")
        axx.set_ylabel("y")
    plt.tight_layout()
    if cfg.make_interactive_plots:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main(CFG)
