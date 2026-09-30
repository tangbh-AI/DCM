import os
import copy
import math
from dataclasses import dataclass
from typing import Callable, Optional, Dict, List, Tuple

import numpy as np
import matplotlib
from tqdm.auto import tqdm
from scipy.sparse import lil_matrix, csr_matrix, bmat
from scipy.sparse.linalg import spsolve
from scipy.linalg import cho_factor, cho_solve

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

    # h = 1 / (N - 1), so the number of grid nodes is N.
    N: int = 128

    # Miscible displacement model parameters kept from the original code.
    T_end: float = 1.0
    dt: float = 1e-3
    phi: float = 0.2

    # In this revised code kappa is only a scalar multiplier of the variable
    # permeability field K(x, y). Its default is 1.0, so K is exactly the field
    # in the uploaded figure.
    kappa: float = 1.0

    d_m: float = 1e-2
    mu0: float = 0.9
    mu1: float = 1.3

    # Smooth injection/production wells kept from the original code.
    sigma: float = 0.05
    Q: float = 0.1
    inj_x: float = 0.25
    inj_y: float = 0.25
    prod_x: float = 0.75
    prod_y: float = 0.75
    c_inj: float = 1.0

    # Variable permeability from the uploaded figure:
    # K(x,y)=max(exp(-((y-0.5-0.1 sin(10x))/0.1)^2), 0.01).
    permeability_floor: float = 0.01
    permeability_channel_amp: float = 0.1
    permeability_channel_width: float = 0.1
    permeability_channel_freq: float = 10.0

    # ELM neural characteristic model parameters.
    # Only the neural field representation/trainer is changed: the hidden layer
    # is randomly initialized once and fixed, while the output weights are
    # recomputed by ridge least squares at each DCM synchronization/tracing step.
    elm_hidden_dim: int = 2048
    elm_ridge: float = 1e-5
    elm_weight_scale: float = 4.0
    elm_bias_scale: float = 1.0
    elm_activation: str = "tanh"
    elm_predict_batch: int = 32768

    # VEM parameters
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # Mixed VEM Darcy parameters.  The pressure/velocity subsystem is now
    # solved in mixed form with edge flux DOFs and cellwise pressure DOFs.
    mvem_stab_scale: float = 1.0
    mvem_source_quad_order: int = 3

    # Output and visualization.
    # Changed default to non-interactive + file saving to avoid the blank figure
    # problem caused by interactive backends in notebooks/IDEs.
    vis_every: int = 100
    error_every: int = 10
    make_interactive_plots: bool = False
    save_figures: bool = True
    output_dir: str = "outputs_variableK_vem_dcm_fem"

    # Whether to run the traditional reference solver:
    # VEM Darcy + characteristic tracing + Q1 FEM concentration.
    compare_reference: bool = True

    # Reproducibility
    seed: int = 42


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
CFG.permeability_floor = _env_override("VEM_DCM_K_FLOOR", float, CFG.permeability_floor)
CFG.permeability_channel_amp = _env_override("VEM_DCM_K_AMP", float, CFG.permeability_channel_amp)
CFG.permeability_channel_width = _env_override("VEM_DCM_K_WIDTH", float, CFG.permeability_channel_width)
CFG.permeability_channel_freq = _env_override("VEM_DCM_K_FREQ", float, CFG.permeability_channel_freq)
CFG.elm_hidden_dim = _env_override("VEM_DCM_ELM_HIDDEN", int, CFG.elm_hidden_dim)
CFG.elm_ridge = _env_override("VEM_DCM_ELM_RIDGE", float, CFG.elm_ridge)
CFG.elm_weight_scale = _env_override("VEM_DCM_ELM_WEIGHT_SCALE", float, CFG.elm_weight_scale)
CFG.elm_bias_scale = _env_override("VEM_DCM_ELM_BIAS_SCALE", float, CFG.elm_bias_scale)
CFG.elm_activation = _env_override("VEM_DCM_ELM_ACTIVATION", str, CFG.elm_activation)
CFG.elm_predict_batch = _env_override("VEM_DCM_ELM_PREDICT_BATCH", int, CFG.elm_predict_batch)
CFG.vem_order = _env_override("VEM_DCM_VEM_ORDER", int, CFG.vem_order)
CFG.vem_quad_order = _env_override("VEM_DCM_VEM_Q", int, CFG.vem_quad_order)
CFG.mass_stab_scale = _env_override("VEM_DCM_MASS_STAB", float, CFG.mass_stab_scale)
CFG.mvem_stab_scale = _env_override("VEM_DCM_MVEM_STAB", float, CFG.mvem_stab_scale)
CFG.mvem_source_quad_order = _env_override("VEM_DCM_MVEM_Q", int, CFG.mvem_source_quad_order)
CFG.vis_every = _env_override("VEM_DCM_VIS_EVERY", int, CFG.vis_every)
CFG.error_every = _env_override("VEM_DCM_ERROR_EVERY", int, CFG.error_every)
CFG.output_dir = _env_override("VEM_DCM_OUTPUT_DIR", str, CFG.output_dir)
CFG.make_interactive_plots = bool(
    int(os.getenv("VEM_DCM_INTERACTIVE", "1" if CFG.make_interactive_plots else "0"))
)
CFG.save_figures = bool(int(os.getenv("VEM_DCM_SAVE_FIGURES", "1" if CFG.save_figures else "0")))
CFG.compare_reference = bool(
    int(os.getenv("VEM_DCM_COMPARE_REFERENCE", "1" if CFG.compare_reference else "0"))
)


# ============================================================
# 2. Reproducibility, device, plotting backend
# ============================================================
# The backend must be selected before importing pyplot.  This is the main
# change that prevents the extra blank figure in many IDEs/notebooks.
if not CFG.make_interactive_plots:
    try:
        matplotlib.use("Agg")
    except Exception:
        pass

import matplotlib.pyplot as plt


def set_seed(seed: int):
    np.random.seed(seed)


set_seed(CFG.seed)
print("Using ELM backend: NumPy/SciPy ridge least squares")

# Avoid blank figures in scripts/headless runs. If the user wants real-time
# windows, set VEM_DCM_INTERACTIVE=1 before running.
if not CFG.make_interactive_plots:
    plt.ioff()

if CFG.save_figures:
    os.makedirs(CFG.output_dir, exist_ok=True)

# ============================================================
# 3. Smooth double-well miscible displacement data
# ============================================================
L = CFG.L
N = CFG.N
h = L / (N - 1)
num_steps = int(round(CFG.T_end / CFG.dt))


def permeability_np(points):
    """
    Variable permeability field from the uploaded figure:

        K(x, y) = max{ exp(-((y - 0.5 - 0.1 sin(10x))/0.1)^2), 0.01 }.

    CFG.kappa is kept as a scalar multiplier for compatibility with the
    original code. With default CFG.kappa=1, this is exactly the plotted field.
    """
    pts = np.asarray(points, dtype=float)
    x = pts[..., 0]
    y = pts[..., 1]
    centerline = 0.5 + CFG.permeability_channel_amp * np.sin(CFG.permeability_channel_freq * x)
    raw = np.exp(-((y - centerline) / CFG.permeability_channel_width) ** 2)
    return CFG.kappa * np.maximum(raw, CFG.permeability_floor)


def _gaussian_normalization_on_unit_square(x0: float, y0: float, sigma: float) -> float:
    """Integral of exp(-r^2/(2 sigma^2)) over [0, 1]^2."""
    s2 = math.sqrt(2.0) * sigma
    factor = math.sqrt(math.pi / 2.0) * sigma
    ix = factor * (math.erf((1.0 - x0) / s2) + math.erf(x0 / s2))
    iy = factor * (math.erf((1.0 - y0) / s2) + math.erf(y0 / s2))
    return ix * iy


_GNORM_I = _gaussian_normalization_on_unit_square(CFG.inj_x, CFG.inj_y, CFG.sigma)
_GNORM_P = _gaussian_normalization_on_unit_square(CFG.prod_x, CFG.prod_y, CFG.sigma)


def gaussian_well_np(points, x0: float, y0: float, sigma: float, norm: float):
    x = points[..., 0]
    y = points[..., 1]
    r2 = (x - x0) ** 2 + (y - y0) ** 2
    return np.exp(-r2 / (2.0 * sigma ** 2)) / norm


def qI_np(points):
    return CFG.Q * gaussian_well_np(points, CFG.inj_x, CFG.inj_y, CFG.sigma, _GNORM_I)


def qP_np(points):
    return CFG.Q * gaussian_well_np(points, CFG.prod_x, CFG.prod_y, CFG.sigma, _GNORM_P)


def q_total_np(points):
    return qI_np(points) - qP_np(points)


def mu_np(c):
    """Viscosity law mu(c) on c in [0, 1], extended smoothly to numerical values."""
    c = np.asarray(c, dtype=float)
    ratio = (CFG.mu0 / CFG.mu1) ** 0.25
    return CFG.mu0 * (ratio * c + (1.0 - c)) ** (-4.0)


def mobility_np(c, permeability=None):
    """Mobility lambda(c,x)=K(x)/mu(c)."""
    if permeability is None:
        permeability = CFG.kappa
    return np.asarray(permeability, dtype=float) / mu_np(c)


# ============================================================
# 4. Mesh helpers
# ============================================================
def make_polygon_mesh_from_box(box, nx: int, ny: int):
    """Create a polygon mesh from a structured quadrangle mesh."""
    quad_mesh = QuadrangleMesh.from_box(box=box, nx=nx, ny=ny)
    return PolygonMesh.from_mesh(quad_mesh)


def to_numpy(a):
    """Convert FEALPy backend arrays, NumPy arrays, or tensor-like objects to NumPy arrays."""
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

    vals = (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )
    return vals.reshape(original_shape)


# ============================================================
# 5. VEM matrix assembly for Darcy and VEM concentration solver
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

        a(c, v) = integral D grad(c) 路 grad(v) dx.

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


def assemble_vem_source_vector(space, source_fun: Callable[[np.ndarray], np.ndarray], q: int = 4):
    """Assemble VEM source vector using FEALPy LinearForm and ScalarSourceIntegrator."""
    lform = LinearForm(space)
    lform.add_integrator(ScalarSourceIntegrator(source_fun, q=q))
    return to_numpy(lform.assembly()).astype(float)


class MixedDarcyVEMSolver:
    """
    Lowest-order mixed virtual element solver for the Darcy subsystem.

    Mixed form used here:

        lambda^{-1} u + grad p = 0,
        div u = q_I - q_P,
        u · n = 0 on the boundary,
        integral_Omega p dx = 0.

    Unknowns are
        1) one H(div)-conforming flux DOF per mesh edge,
           U_e = integral_e u · n_e ds, where n_e is a fixed global normal;
        2) one piecewise-constant pressure DOF per cell.

    This replaces the old workflow
        scalar VEM pressure -> np.gradient(p_grid) -> velocity,
    so the normal fluxes are obtained directly from the mixed saddle-point
    system.  The nodal velocity grid returned by solve() is only a visualization
    and characteristic-tracing reconstruction of the mVEM flux field; it is not
    computed from a pressure gradient.

    The implementation is specialized to the structured quadrilateral mesh used
    by the rest of this script.  On each rectangular cell it uses the standard
    lowest-order mixed-VEM/mimetic local inner product: a consistency term based
    on the exact projection onto constant vector fields plus a stabilization on
    the kernel of that projection.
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

        # Cell centers and fixed permeability sampled at cell centers.
        xc = (np.arange(self.nx, dtype=float) + 0.5) * self.h
        yc = (np.arange(self.ny, dtype=float) + 0.5) * self.h
        Xc, Yc = np.meshgrid(xc, yc, indexing="ij")
        self.cell_bc = np.stack([Xc.ravel(), Yc.ravel()], axis=1)
        self.cell_area = np.full(self.num_cells, self.area, dtype=float)
        self.K_cell = permeability_np(self.cell_bc)

        # Grid data used by visualization and by downstream characteristic tracing.
        self.x = np.linspace(0.0, self.L, self.N)
        self.y = np.linspace(0.0, self.L, self.N)
        self.X, self.Y = np.meshgrid(self.x, self.y, indexing="ij")
        self.grid_points = np.stack([self.X, self.Y], axis=-1)
        self.K_grid = permeability_np(self.grid_points)

        self._build_edges_and_cell_connectivity()
        self._precompute_local_mvem_geometry()
        self.B = self._assemble_divergence_matrix()
        self.B_free = self.B[:, self.free_edges].tocsr()
        self.pressure_mean_vec = self.cell_area.copy()
        self.source_vec = self._integrate_cell_source(q_total_np)

        # Enforce the discrete compatibility condition for the no-flow Neumann
        # problem.  Analytically the smooth injector and producer have equal
        # total strength, but finite quadrature can leave a tiny residual.
        total_source = float(np.sum(self.source_vec))
        if abs(total_source) > 1e-13:
            self.source_vec -= total_source / float(np.sum(self.cell_area)) * self.cell_area

    def cell_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def vertical_edge_id(self, i: int, j: int) -> int:
        # Vertical edges: i=0..nx, j=0..ny-1, global normal is +x.
        return i * self.ny + j

    def horizontal_edge_id(self, i: int, j: int) -> int:
        # Horizontal edges: i=0..nx-1, j=0..ny, global normal is +y.
        return self.num_vertical_edges + i * (self.ny + 1) + j

    def _build_edges_and_cell_connectivity(self):
        self.num_vertical_edges = (self.nx + 1) * self.ny
        self.num_horizontal_edges = self.nx * (self.ny + 1)
        self.num_edges = self.num_vertical_edges + self.num_horizontal_edges

        self.edge_is_boundary = np.zeros(self.num_edges, dtype=bool)
        self.edge_length = np.full(self.num_edges, self.h, dtype=float)

        # Boundary vertical edges: left and right sides.
        for j in range(self.ny):
            self.edge_is_boundary[self.vertical_edge_id(0, j)] = True
            self.edge_is_boundary[self.vertical_edge_id(self.nx, j)] = True

        # Boundary horizontal edges: bottom and top sides.
        for i in range(self.nx):
            self.edge_is_boundary[self.horizontal_edge_id(i, 0)] = True
            self.edge_is_boundary[self.horizontal_edge_id(i, self.ny)] = True

        self.free_edges = np.where(~self.edge_is_boundary)[0]
        self.num_free_edges = int(self.free_edges.size)

        # For each cell: local edges in order left, right, bottom, top.
        # The signs convert the global edge-normal flux DOF to the cell-outward
        # flux DOF.  Global normals are +x for vertical and +y for horizontal.
        cell_edges = np.zeros((self.num_cells, 4), dtype=np.int64)
        cell_signs = np.zeros((self.num_cells, 4), dtype=float)

        for i in range(self.nx):
            for j in range(self.ny):
                c = self.cell_id(i, j)
                cell_edges[c, :] = [
                    self.vertical_edge_id(i, j),
                    self.vertical_edge_id(i + 1, j),
                    self.horizontal_edge_id(i, j),
                    self.horizontal_edge_id(i, j + 1),
                ]
                cell_signs[c, :] = [-1.0, 1.0, -1.0, 1.0]

        self.cell_edges = cell_edges
        self.cell_signs = cell_signs

    def _precompute_local_mvem_geometry(self):
        h = self.h
        area = self.area

        # Local edge order: left, right, bottom, top.
        # These are cell-outward normals and edge-midpoint offsets from the cell
        # centroid.  For a general polygon mVEM code these arrays would be
        # computed cell by cell; here the structured cells are congruent.
        outward_normals = np.array(
            [[-1.0, 0.0], [1.0, 0.0], [0.0, -1.0], [0.0, 1.0]],
            dtype=float,
        )
        midpoint_offsets = np.array(
            [[-0.5 * h, 0.0], [0.5 * h, 0.0], [0.0, -0.5 * h], [0.0, 0.5 * h]],
            dtype=float,
        )

        # mean(v) = D.T @ flux_out / |K| is exactly computable in the
        # lowest-order mixed VEM space.
        D = midpoint_offsets
        Nmat = h * outward_normals

        # Consistency term for the L2 inner product of projected constant vector
        # fields: |K| * mean(v) · mean(w).
        self.local_consistency = (D @ D.T) / area

        # Project cell-outward edge fluxes onto the fluxes of their constant
        # vector-field projection.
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

    def _integrate_cell_source(self, source_fun: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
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

    def _cell_velocity_from_fluxes(self, flux_all: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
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
                nodal[i, j] += val
                nodal[i + 1, j] += val
                nodal[i, j + 1] += val
                nodal[i + 1, j + 1] += val
                counts[i, j] += 1.0
                counts[i + 1, j] += 1.0
                counts[i, j + 1] += 1.0
                counts[i + 1, j + 1] += 1.0

        return nodal / np.maximum(counts, 1.0)

    def solve(self, c_grid: np.ndarray):
        c_cell = sample_grid_bilinear(c_grid, self.cell_bc, self.cfg.L)
        c_cell = np.clip(c_cell, 0.0, 1.0)
        lambda_cell = mobility_np(c_cell, self.K_cell)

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

        # Mixed mVEM saddle-point system:
        #   A u - B^T p = 0,
        #   B u + m eta = f,
        #   m^T p = 0.
        system = bmat(
            [
                [A_free, -B_free.T, zero_e1],
                [B_free, zero_pp, m_col],
                [zero_1e, m_row, zero_11],
            ],
            format="csr",
        )
        rhs = np.concatenate(
            [
                np.zeros(self.num_free_edges, dtype=float),
                self.source_vec,
                np.array([0.0], dtype=float),
            ]
        )

        sol = spsolve(system, rhs)
        flux_free = sol[: self.num_free_edges]
        p_cell = sol[self.num_free_edges : self.num_free_edges + self.num_cells]

        flux_all = np.zeros(self.num_edges, dtype=float)
        flux_all[self.free_edges] = flux_free

        u_cell, v_cell = self._cell_velocity_from_fluxes(flux_all)
        p_grid = self._cell_to_node_average(p_cell.reshape(self.nx, self.ny))
        u_grid = self._cell_to_node_average(u_cell)
        v_grid = self._cell_to_node_average(v_cell)

        # Respect the no-flow boundary condition on the structured nodal grid
        # used by characteristic tracing and plotting.
        u_grid[0, :] = 0.0
        u_grid[-1, :] = 0.0
        v_grid[:, 0] = 0.0
        v_grid[:, -1] = 0.0

        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)
        return {
            "p_grid": p_grid,
            "p_cell": p_cell.reshape(self.nx, self.ny),
            "u_grid": u_grid,
            "v_grid": v_grid,
            "u_cell": u_cell,
            "v_cell": v_cell,
            "flux_edge": flux_all,
            "speed_grid": speed_grid,
            "K_grid": self.K_grid,
            "X": self.X,
            "Y": self.Y,
            "x": self.x,
            "y": self.y,
        }


# Backward-compatible alias: downstream code can still instantiate the old name,
# but the implementation is now mixed VEM rather than scalar VEM + differentiation.
DarcyNeumannVEMSolver = MixedDarcyVEMSolver


class VEMCharacteristicDiffusionSolver:
    """
    Original method's concentration solver:

        phi (c^{n+1} - c_char^n) / dt
        - div(d_m grad c^{n+1}) = f^{n+1}.

    The characteristic velocity for phi c_t + u 路 grad c is u / phi.
    The departure points are computed by RK4.

    Weak form after VEM discretization:

        (phi M + dt K) C^{n+1} = phi M C_char + dt F^{n+1}.

    The no-flux concentration boundary condition is natural, so no Dirichlet
    modification is applied in this miscible displacement example.
    """

    def __init__(
        self,
        space,
        dt: float,
        L: float,
        porosity: float,
        u_grid: np.ndarray,
        v_grid: np.ndarray,
        diffusion_func: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        mass_stab_scale: float = 1.0,
        source_quad_order: int = 4,
    ):
        self.space = space
        self.mesh = space.mesh
        self.dt = dt
        self.L = L
        self.porosity = porosity
        self.u_grid = u_grid
        self.v_grid = v_grid
        self.diffusion_func = diffusion_func
        self.source_quad_order = source_quad_order

        self.points = dof_points(space)

        cell_bc = get_cell_barycenters(self.mesh)
        u_cell = sample_grid_bilinear(u_grid, cell_bc, L)
        v_cell = sample_grid_bilinear(v_grid, cell_bc, L)
        cell_diffusion = diffusion_func(cell_bc, u_cell, v_cell)

        print("Assembling VEM mass matrix for concentration...")
        self.M = assemble_vem_mass_matrix(space, mass_stab_scale=mass_stab_scale)

        print("Assembling VEM diffusion matrix for concentration...")
        self.K = assemble_vem_diffusion_matrix(space, cell_diffusion=cell_diffusion)

        self.A_base = porosity * self.M + dt * self.K

    def update_velocity(self, u_grid: np.ndarray, v_grid: np.ndarray):
        self.u_grid = u_grid
        self.v_grid = v_grid

    def departure_points(self):
        """
        Compute characteristic departure points with fourth-order Runge-Kutta
        for the backward characteristic ODE

            dX / d蟿 = -u(X) / phi,    X(0) = x^{n+1},    蟿 in [0, dt].
        """
        x0 = self.points.copy()
        dt = self.dt

        def transport_velocity_at(points):
            pts = np.asarray(points, dtype=np.float64)
            u = sample_grid_bilinear(self.u_grid, pts, self.L) / self.porosity
            v = sample_grid_bilinear(self.v_grid, pts, self.L) / self.porosity
            return np.stack([u, v], axis=1)

        k1 = transport_velocity_at(x0)
        k2 = transport_velocity_at(x0 - 0.5 * dt * k1)
        k3 = transport_velocity_at(x0 - 0.5 * dt * k2)
        k4 = transport_velocity_at(x0 - dt * k3)

        dep = x0 - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def step(
        self,
        c_char_dof: np.ndarray,
        source_fun: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        F = assemble_vem_source_vector(self.space, source_fun, q=self.source_quad_order)
        rhs = self.porosity * (self.M @ c_char_dof.reshape(-1)) + self.dt * F
        return spsolve(self.A_base, rhs)


# ============================================================
# 6. Traditional reference solver: characteristic tracing + Q1 FEM
# ============================================================
def q1_shape_and_grad_ref(xi: float, eta: float):
    """Q1 shape functions on [-1,1]^2 with node order LL, LR, UR, UL."""
    Nvals = 0.25 * np.array(
        [
            (1.0 - xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 - eta),
            (1.0 + xi) * (1.0 + eta),
            (1.0 - xi) * (1.0 + eta),
        ],
        dtype=float,
    )
    dN_dxi = 0.25 * np.array(
        [
            -(1.0 - eta),
            (1.0 - eta),
            (1.0 + eta),
            -(1.0 + eta),
        ],
        dtype=float,
    )
    dN_deta = 0.25 * np.array(
        [
            -(1.0 - xi),
            -(1.0 + xi),
            (1.0 + xi),
            (1.0 - xi),
        ],
        dtype=float,
    )
    return Nvals, dN_dxi, dN_deta


class Q1FEMCharacteristicSolver:
    """
    Traditional reference method for concentration:

    - Darcy velocity is still supplied by the VEM Darcy solver.
    - Characteristics are traced backward by RK4 using u/phi.
    - The concentration equation is solved by bilinear Q1 FEM on the same
      structured grid, with natural no-flux boundary condition.

        (phi M_FEM + dt K_FEM) C_ref^{n+1}
        = phi M_FEM C_char^n + dt F_char.
    """

    def __init__(self, cfg: Config, u_grid: np.ndarray, v_grid: np.ndarray):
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

        print("Assembling Q1 FEM mass and diffusion matrices for reference concentration...")
        self.M, self.K = self._assemble_mass_and_diffusion()
        self.A = cfg.phi * self.M + cfg.dt * self.K
        self.ones = np.ones(cfg.N * cfg.N, dtype=float)

        print("Precomputing Q1 FEM source quadrature for reference concentration...")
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

        rows: List[int] = []
        cols: List[int] = []
        mdata: List[float] = []
        kdata: List[float] = []

        for i in range(self.N - 1):
            for j in range(self.N - 1):
                dofs = [
                    self.node_id(i, j),
                    self.node_id(i + 1, j),
                    self.node_id(i + 1, j + 1),
                    self.node_id(i, j + 1),
                ]
                for a in range(4):
                    for b in range(4):
                        rows.append(dofs[a])
                        cols.append(dofs[b])
                        mdata.append(Mloc[a, b])
                        kdata.append(Kloc[a, b])

        from scipy.sparse import coo_matrix

        M = coo_matrix((mdata, (rows, cols)), shape=(ndof, ndof), dtype=float).tocsr()
        K = coo_matrix((kdata, (rows, cols)), shape=(ndof, ndof), dtype=float).tocsr()
        return M, K

    def update_velocity(self, u_grid: np.ndarray, v_grid: np.ndarray):
        self.u_grid = u_grid
        self.v_grid = v_grid

    def departure_points(self):
        x0 = self.points.copy()
        dt = self.dt

        def transport_velocity_at(points):
            pts = np.asarray(points, dtype=np.float64)
            u = sample_grid_bilinear(self.u_grid, pts, self.L) / self.porosity
            v = sample_grid_bilinear(self.v_grid, pts, self.L) / self.porosity
            return np.stack([u, v], axis=1)

        k1 = transport_velocity_at(x0)
        k2 = transport_velocity_at(x0 - 0.5 * dt * k1)
        k3 = transport_velocity_at(x0 - 0.5 * dt * k2)
        k4 = transport_velocity_at(x0 - dt * k3)

        dep = x0 - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def _precompute_source_quadrature(self):
        """Precompute rows, weights and quadrature points for fast load assembly."""
        h = self.h
        detJ = h * h / 4.0
        gp = [-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0)]

        rows: List[int] = []
        weights: List[float] = []
        points: List[Tuple[float, float]] = []

        for i in range(self.N - 1):
            for j in range(self.N - 1):
                dofs = [
                    self.node_id(i, j),
                    self.node_id(i + 1, j),
                    self.node_id(i + 1, j + 1),
                    self.node_id(i, j + 1),
                ]
                coords = np.array(
                    [
                        [i * h, j * h],
                        [(i + 1) * h, j * h],
                        [(i + 1) * h, (j + 1) * h],
                        [i * h, (j + 1) * h],
                    ],
                    dtype=float,
                )
                for xi in gp:
                    for eta in gp:
                        Nvals, _, _ = q1_shape_and_grad_ref(xi, eta)
                        pt = Nvals @ coords
                        for a in range(4):
                            rows.append(dofs[a])
                            weights.append(detJ * Nvals[a])
                            points.append((float(pt[0]), float(pt[1])))

        return (
            np.asarray(rows, dtype=np.int64),
            np.asarray(weights, dtype=float),
            np.asarray(points, dtype=float),
        )

    def assemble_source_vector(self, source_fun: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        b = np.zeros(self.N * self.N, dtype=float)
        svals = np.asarray(source_fun(self.src_points), dtype=float).reshape(-1)
        np.add.at(b, self.src_rows, self.src_weights * svals)
        return b

    def mass(self, c_grid: np.ndarray) -> float:
        c_vec = np.asarray(c_grid, dtype=float).reshape(-1)
        return self.porosity * float(self.ones @ (self.M @ c_vec))

    def step(self, c_prev_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        dep = self.departure_points()
        c_char_vec = sample_grid_bilinear(c_prev_grid, dep, self.L).reshape(-1)
        c_char_grid = c_char_vec.reshape(self.N, self.N)

        def source_current(points):
            pts = np.asarray(points, dtype=float)
            shape = pts.shape[:-1]
            c_eval = sample_grid_bilinear(c_char_grid, pts.reshape(-1, 2), self.L).reshape(shape)
            return (self.cfg.c_inj - c_eval) * qI_np(pts)

        F = self.assemble_source_vector(source_current)
        rhs = self.porosity * (self.M @ c_char_vec) + self.dt * F
        c_new_vec = spsolve(self.A, rhs)
        c_new_grid = c_new_vec.reshape(self.N, self.N)
        return c_new_grid, c_char_grid


# ============================================================
# 7. Neural characteristic model: ELM representation and trainer
# ============================================================
class ELMNet:
    """
    Extreme Learning Machine representation for the concentration field c(x, y).

    The hidden layer is fixed after initialization:

        H(x) = sigma(x W + b),
        c(x) = H(x) beta.

    Training only updates beta by ridge least squares. This replaces the
    Adam-trained MLP in the original NCM part, while leaving the VEM/DCM
    algorithmic structure unchanged.
    """

    def __init__(
        self,
        input_dim: int = 2,
        hidden_dim: int = 1024,
        activation: str = "tanh",
        ridge: float = 1e-8,
        weight_scale: float = 2.0,
        bias_scale: float = 1.0,
        seed: int = 42,
        predict_batch: int = 32768,
    ):
        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.activation_name = str(activation).lower()
        self.ridge = float(ridge)
        self.predict_batch = int(predict_batch)

        rng = np.random.default_rng(seed)
        self.W = rng.normal(
            loc=0.0,
            scale=float(weight_scale),
            size=(self.input_dim, self.hidden_dim),
        ).astype(np.float64)
        self.b = rng.normal(
            loc=0.0,
            scale=float(bias_scale),
            size=(self.hidden_dim,),
        ).astype(np.float64)
        self.beta = np.zeros((self.hidden_dim, 1), dtype=np.float64)

        self._fit_points_shape: Optional[Tuple[int, int]] = None
        self._fit_points: Optional[np.ndarray] = None
        self._H_fit: Optional[np.ndarray] = None
        self._cho = None
        self._A: Optional[np.ndarray] = None

    def _activation(self, z: np.ndarray) -> np.ndarray:
        if self.activation_name == "tanh":
            return np.tanh(z)
        if self.activation_name == "sigmoid":
            z = np.clip(z, -60.0, 60.0)
            return 1.0 / (1.0 + np.exp(-z))
        if self.activation_name == "relu":
            return np.maximum(z, 0.0)
        if self.activation_name in ("sin", "sine"):
            return np.sin(z)
        raise ValueError(
            f"Unsupported ELM activation '{self.activation_name}'. "
            "Use tanh, sigmoid, relu, or sin."
        )

    def hidden(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, self.input_dim)
        return self._activation(pts @ self.W + self.b)

    def prepare_fit(self, points: np.ndarray):
        """
        Precompute the hidden matrix and ridge system for fixed DOF training
        points. In this code the VEM DOF points do not move, so this is done
        once before time stepping.
        """
        pts = np.asarray(points, dtype=np.float64).reshape(-1, self.input_dim)
        H = self.hidden(pts)
        A = H.T @ H
        A.flat[:: A.shape[0] + 1] += self.ridge

        self._fit_points_shape = pts.shape
        self._fit_points = pts.copy()
        self._H_fit = H
        self._A = A
        try:
            self._cho = cho_factor(A, lower=True, check_finite=False, overwrite_a=False)
        except Exception:
            self._cho = None

    def fit(self, points: np.ndarray, values: np.ndarray, use_precomputed: bool = True) -> float:
        """
        Fit output weights beta by ridge least squares and return the training MSE.
        """
        y = np.asarray(values, dtype=np.float64).reshape(-1, 1)

        pts = np.asarray(points, dtype=np.float64).reshape(-1, self.input_dim)
        can_use_cache = (
            use_precomputed
            and self._H_fit is not None
            and self._fit_points_shape == pts.shape
            and self._fit_points is not None
            and np.array_equal(self._fit_points, pts)
        )
        if can_use_cache:
            H = self._H_fit
            A = self._A
            cho = self._cho
        else:
            H = self.hidden(pts)
            A = H.T @ H
            A.flat[:: A.shape[0] + 1] += self.ridge
            try:
                cho = cho_factor(A, lower=True, check_finite=False, overwrite_a=False)
            except Exception:
                cho = None

        rhs = H.T @ y
        if cho is not None:
            beta = cho_solve(cho, rhs, check_finite=False)
        else:
            beta = np.linalg.solve(A, rhs)

        self.beta = beta.astype(np.float64, copy=False)
        pred = H @ self.beta
        return float(np.mean((pred - y) ** 2))

    def predict(self, points: np.ndarray, batch_size: Optional[int] = None) -> np.ndarray:
        """Evaluate c(x,y) at arbitrary points with optional batching."""
        pts_in = np.asarray(points, dtype=np.float64)
        original_shape = pts_in.shape[:-1]
        pts = pts_in.reshape(-1, self.input_dim)

        if batch_size is None:
            batch_size = self.predict_batch
        if batch_size <= 0 or pts.shape[0] <= batch_size:
            out = self.hidden(pts) @ self.beta
            return out.reshape(original_shape)

        out = np.empty((pts.shape[0], 1), dtype=np.float64)
        for start in range(0, pts.shape[0], batch_size):
            stop = min(start + batch_size, pts.shape[0])
            out[start:stop] = self.hidden(pts[start:stop]) @ self.beta
        return out.reshape(original_shape)


def eval_net_numpy(net: ELMNet, points: np.ndarray) -> np.ndarray:
    """Evaluate the ELM concentration field at arbitrary NumPy points."""
    return net.predict(points)


# ============================================================
# 8. Error metrics and visualization
# ============================================================
def compute_error_metrics(
    c_num_grid: np.ndarray,
    c_ref_grid: np.ndarray,
    M_ref: csr_matrix,
    phi: float,
    mass_num: float,
    mass_ref: float,
) -> Dict[str, float]:
    num = np.asarray(c_num_grid, dtype=float).reshape(-1)
    ref = np.asarray(c_ref_grid, dtype=float).reshape(-1)
    diff = num - ref
    l2 = math.sqrt(max(float(diff @ (M_ref @ diff)), 0.0))
    ref_l2 = math.sqrt(max(float(ref @ (M_ref @ ref)), 0.0))
    rel_l2 = l2 / (ref_l2 + 1e-14)
    linf = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff ** 2)))
    return {
        "l2": l2,
        "rel_l2": rel_l2,
        "linf": linf,
        "rms": rms,
        "mass_num": float(mass_num),
        "mass_ref": float(mass_ref),
        "mass_abs_err": abs(float(mass_num) - float(mass_ref)),
        "mass_rel_err": abs(float(mass_num) - float(mass_ref)) / (abs(float(mass_ref)) + 1e-14),
    }


def _save_or_show(fig, filename: Optional[str] = None):
    if CFG.save_figures and filename is not None:
        fig.savefig(os.path.join(CFG.output_dir, filename), dpi=180, bbox_inches="tight")
    if CFG.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)


def save_permeability_plot(X, Y, K_grid):
    fig, ax = plt.subplots(1, 1, figsize=(6.5, 5.5))
    im = ax.pcolormesh(X, Y, K_grid, shading="auto", cmap="viridis")
    ax.set_title("Variable permeability K(x, y)")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    _save_or_show(fig, "permeability_K.png")


def save_snapshot(
    step,
    current_time,
    p_grid,
    u_grid,
    v_grid,
    c_grid,
    K_grid,
    X,
    Y,
    x,
):
    mid_j = N // 2

    fig, axes = plt.subplots(2, 4, figsize=(23, 10))

    imK = axes[0, 0].pcolormesh(X, Y, K_grid, shading="auto", cmap="viridis")
    axes[0, 0].set_title("Permeability K(x,y)")
    axes[0, 0].set_aspect("equal")
    fig.colorbar(imK, ax=axes[0, 0])

    im0 = axes[0, 1].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0, 1].set_title(f"Pressure p_h, t={current_time:.3f}")
    axes[0, 1].plot(CFG.inj_x, CFG.inj_y, "ko", markersize=5, label="Injector")
    axes[0, 1].plot(CFG.prod_x, CFG.prod_y, "ks", markersize=5, label="Producer")
    axes[0, 1].legend(loc="best")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0, 1])

    axes[0, 2].contour(X, Y, p_grid, levels=20)
    axes[0, 2].set_title("Pressure contours")
    axes[0, 2].set_aspect("equal")

    skip = max(1, N // 24)
    axes[0, 3].quiver(
        X[::skip, ::skip],
        Y[::skip, ::skip],
        u_grid[::skip, ::skip],
        v_grid[::skip, ::skip],
    )
    axes[0, 3].set_title("Darcy velocity field u_h")
    axes[0, 3].set_aspect("equal")

    im1 = axes[1, 0].pcolormesh(
        X,
        Y,
        np.sqrt(u_grid ** 2 + v_grid ** 2),
        shading="auto",
        cmap="viridis",
    )
    axes[1, 0].set_title("Velocity magnitude |u_h|")
    axes[1, 0].set_aspect("equal")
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
    axes[1, 1].plot(CFG.inj_x, CFG.inj_y, "ko", markersize=5)
    axes[1, 1].plot(CFG.prod_x, CFG.prod_y, "ks", markersize=5)
    axes[1, 1].set_title(f"ELM+VEM concentration c_h, t={current_time:.3f}")
    axes[1, 1].set_aspect("equal")
    fig.colorbar(im2, ax=axes[1, 1])

    axes[1, 2].plot(x, c_grid[:, mid_j], label="ELM+VEM concentration")
    axes[1, 2].set_ylim(-0.05, 1.05)
    axes[1, 2].set_title("Centerline y = L/2")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    axes[1, 3].contour(X, Y, c_grid, levels=20)
    axes[1, 3].set_title("Concentration contours")
    axes[1, 3].set_aspect("equal")

    for axx in axes.ravel():
        axx.set_xlabel("x")
        axx.set_ylabel("y")

    fig.tight_layout()
    _save_or_show(fig, f"snapshot_step_{step:06d}.png")


def save_comparison_snapshot(
    step: int,
    current_time: float,
    c_num_grid: np.ndarray,
    c_ref_grid: np.ndarray,
    X: np.ndarray,
    Y: np.ndarray,
    x: np.ndarray,
    metrics: Dict[str, float],
):
    diff = c_num_grid - c_ref_grid
    mid_j = N // 2

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.8))

    im0 = axes[0].pcolormesh(X, Y, c_num_grid, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axes[0].set_title("ELM+VEM c")
    axes[0].set_aspect("equal")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X, Y, c_ref_grid, shading="auto", cmap="viridis", vmin=0.0, vmax=1.0)
    axes[1].set_title("Reference: characteristic + Q1 FEM")
    axes[1].set_aspect("equal")
    fig.colorbar(im1, ax=axes[1])

    vmax = max(float(np.max(np.abs(diff))), 1e-14)
    im2 = axes[2].pcolormesh(X, Y, diff, shading="auto", cmap="coolwarm", vmin=-vmax, vmax=vmax)
    axes[2].set_title(
        f"Difference, t={current_time:.3f}\n"
        f"L2={metrics['l2']:.3e}, rel={metrics['rel_l2']:.3e}"
    )
    axes[2].set_aspect("equal")
    fig.colorbar(im2, ax=axes[2])

    axes[3].plot(x, c_num_grid[:, mid_j], label="ELM+VEM")
    axes[3].plot(x, c_ref_grid[:, mid_j], "--", label="Reference FEM")
    axes[3].set_ylim(-0.05, 1.05)
    axes[3].set_title("Centerline comparison, y=L/2")
    axes[3].set_xlabel("x")
    axes[3].set_ylabel("c")
    axes[3].grid(True, alpha=0.3)
    axes[3].legend()

    for ax in axes[:3]:
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.tight_layout()
    _save_or_show(fig, f"comparison_step_{step:06d}.png")


def save_error_history(error_history: List[Dict[str, float]]):
    if not error_history:
        return
    if CFG.save_figures:
        csv_path = os.path.join(CFG.output_dir, "error_history.csv")
        keys = list(error_history[0].keys())
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write(",".join(keys) + "\n")
            for row in error_history:
                f.write(",".join(str(row[k]) for k in keys) + "\n")

    t = np.array([row["time"] for row in error_history], dtype=float)
    l2 = np.array([row["l2"] for row in error_history], dtype=float)
    rel_l2 = np.array([row["rel_l2"] for row in error_history], dtype=float)
    linf = np.array([row["linf"] for row in error_history], dtype=float)

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.0))
    ax.semilogy(t, l2, label="L2 error")
    ax.semilogy(t, rel_l2, label="Relative L2 error")
    ax.semilogy(t, linf, label="Linf error")
    ax.set_xlabel("time")
    ax.set_ylabel("error")
    ax.set_title("Error history: DCM+VEM vs characteristic+Q1 FEM reference")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save_or_show(fig, "error_history.png")


# ============================================================
# 9. Main program
# ============================================================
def main(cfg: Config):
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

    print("\n[Stage 2] Building mixed VEM Darcy solver with variable permeability K(x,y)...")
    darcy_solver = DarcyNeumannVEMSolver(cfg)

    x = np.linspace(0.0, cfg.L, cfg.N)
    y = np.linspace(0.0, cfg.L, cfg.N)
    X, Y = np.meshgrid(x, y, indexing="ij")
    K_grid_fixed = permeability_np(np.stack([X, Y], axis=-1))
    save_permeability_plot(X, Y, K_grid_fixed)

    C_prev_dof = np.zeros(c_dof_pts.shape[0], dtype=np.float64)
    C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)

    darcy = darcy_solver.solve(C_prev_grid)
    p_grid = darcy["p_grid"]
    u_grid = darcy["u_grid"]
    v_grid = darcy["v_grid"]
    speed_grid = darcy["speed_grid"]
    K_grid = darcy["K_grid"]

    # D(u) = d_m I in this example.
    def diffusion_func(points, u, v):
        return cfg.d_m * np.ones(points.shape[0], dtype=float)

    print("\n[Stage 3] Building VEM characteristic-diffusion solver for DCM/VEM solution...")
    vem_c_solver = VEMCharacteristicDiffusionSolver(
        space=space_c,
        dt=cfg.dt,
        L=cfg.L,
        porosity=cfg.phi,
        u_grid=u_grid,
        v_grid=v_grid,
        diffusion_func=diffusion_func,
        mass_stab_scale=cfg.mass_stab_scale,
        source_quad_order=cfg.vem_quad_order,
    )

    mass_vec_c = assemble_vem_source_vector(
        space_c,
        lambda points: np.ones(points.shape[:-1], dtype=float),
        q=cfg.vem_quad_order,
    )

    print("\n[Stage 4] Preparing traditional reference solver: mVEM Darcy + characteristic + Q1 FEM...")
    fem_ref_solver = None
    C_ref_grid = None
    error_history: List[Dict[str, float]] = []
    if cfg.compare_reference:
        C_ref_grid = np.zeros((cfg.N, cfg.N), dtype=np.float64)
        fem_ref_solver = Q1FEMCharacteristicSolver(cfg, u_grid=u_grid, v_grid=v_grid)

    print("\n[Stage 5] Preparing ELM neural characteristic representation...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)

    net_c = ELMNet(
        input_dim=2,
        hidden_dim=cfg.elm_hidden_dim,
        activation=cfg.elm_activation,
        ridge=cfg.elm_ridge,
        weight_scale=cfg.elm_weight_scale,
        bias_scale=cfg.elm_bias_scale,
        seed=cfg.seed,
        predict_batch=cfg.elm_predict_batch,
    )
    print(
        f"ELM hidden_dim={cfg.elm_hidden_dim}, activation={cfg.elm_activation}, "
        f"ridge={cfg.elm_ridge:.3e}"
    )
    print("Precomputing ELM hidden matrix and ridge factorization on VEM DOF points...")
    net_c.prepare_fit(c_dof_pts)

    print("\n[Stage 6] Initializing ELM concentration field at t = 0, c(x,y,0)=0...")
    C0_dof_np = np.zeros((c_dof_pts.shape[0], 1), dtype=np.float64)
    loss_init_value = net_c.fit(c_dof_pts, C0_dof_np, use_precomputed=True)
    print(f"ELM init fit MSE: {loss_init_value:.3e}")

    c0_grid = net_c.predict(pts_grid_np).reshape(cfg.N, cfg.N)
    save_snapshot(0, 0.0, p_grid, u_grid, v_grid, c0_grid, K_grid, X, Y, x)

    print("\n[Stage 7] Time stepping: variable-K Darcy + characteristic tracing + diffusion solve...")
    main_bar = tqdm(range(1, num_steps + 1), desc="Time stepping", ncols=145)

    for step in main_bar:
        current_time = step * cfg.dt

        # ------------------------------------------------------------------
        # A. ELM+VEM solution: update Darcy pressure and velocity using the
        #    latest ELM/VEM concentration.  Darcy velocity is solved directly by mVEM.
        # ------------------------------------------------------------------
        darcy = darcy_solver.solve(C_prev_grid)
        p_grid = darcy["p_grid"]
        u_grid = darcy["u_grid"]
        v_grid = darcy["v_grid"]
        speed_grid = darcy["speed_grid"]
        K_grid = darcy["K_grid"]
        vem_c_solver.update_velocity(u_grid, v_grid)

        # B. Deep RK4 characteristic tracing through the neural representation.
        net_c_prev = copy.deepcopy(net_c)

        dep_np = vem_c_solver.departure_points()
        C_char_target = net_c_prev.predict(dep_np).reshape(-1, 1)

        loss_adv_value = net_c.fit(
            c_dof_pts,
            C_char_target,
            use_precomputed=True,
        )

        C_char_dof = net_c.predict(c_dof_pts).reshape(-1)

        # C. Source term for miscible displacement:
        #       f(c) = (c^I - c) q_I, with c^I = 1.
        def source_current(points):
            c_eval = eval_net_numpy(net_c, points)
            return (cfg.c_inj - c_eval) * qI_np(points)

        # D. Time-difference + VEM solve with natural no-flux boundary condition.
        C_new_dof = vem_c_solver.step(
            c_char_dof=C_char_dof,
            source_fun=source_current,
        )
        C_prev_dof = C_new_dof.reshape(-1)
        C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)

        # E. Synchronize the VEM solution back to the neural field.
        loss_sync_value = net_c.fit(
            c_dof_pts,
            C_prev_dof.reshape(-1, 1),
            use_precomputed=True,
        )

        # ------------------------------------------------------------------
        # F. Traditional reference solution: VEM Darcy + characteristic + FEM.
        #    This branch does not use the neural model.
        # ------------------------------------------------------------------
        latest_metrics = None
        if cfg.compare_reference and fem_ref_solver is not None and C_ref_grid is not None:
            darcy_ref = darcy_solver.solve(C_ref_grid)
            fem_ref_solver.update_velocity(darcy_ref["u_grid"], darcy_ref["v_grid"])
            C_ref_grid, _ = fem_ref_solver.step(C_ref_grid)

            if step == 1 or step % max(1, cfg.error_every) == 0 or step == num_steps:
                mass_num = cfg.phi * float(mass_vec_c @ C_prev_dof)
                mass_ref = fem_ref_solver.mass(C_ref_grid)
                latest_metrics = compute_error_metrics(
                    C_prev_grid,
                    C_ref_grid,
                    fem_ref_solver.M,
                    cfg.phi,
                    mass_num=mass_num,
                    mass_ref=mass_ref,
                )
                latest_metrics.update({"step": step, "time": current_time})
                error_history.append(latest_metrics)

        if step == 1 or step % max(1, num_steps // 50) == 0 or step == num_steps:
            mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
            postfix = dict(
                t=f"{current_time:.3f}",
                adv=f"{loss_adv_value:.2e}",
                sync=f"{loss_sync_value:.2e}",
                cmin=f"{C_prev_grid.min():.2e}",
                cmax=f"{C_prev_grid.max():.2e}",
                mass=f"{mass_c:.3e}",
            )
            if latest_metrics is not None:
                postfix.update(
                    l2=f"{latest_metrics['l2']:.2e}",
                    rel=f"{latest_metrics['rel_l2']:.2e}",
                    linf=f"{latest_metrics['linf']:.2e}",
                )
            main_bar.set_postfix(**postfix)

        if step % cfg.vis_every == 0 or step == num_steps:
            save_snapshot(
                step,
                current_time,
                p_grid,
                u_grid,
                v_grid,
                C_prev_grid,
                K_grid,
                X,
                Y,
                x,
            )
            if cfg.compare_reference and C_ref_grid is not None:
                if latest_metrics is None:
                    mass_num = cfg.phi * float(mass_vec_c @ C_prev_dof)
                    mass_ref = fem_ref_solver.mass(C_ref_grid)
                    latest_metrics = compute_error_metrics(
                        C_prev_grid,
                        C_ref_grid,
                        fem_ref_solver.M,
                        cfg.phi,
                        mass_num=mass_num,
                        mass_ref=mass_ref,
                    )
                save_comparison_snapshot(
                    step,
                    current_time,
                    C_prev_grid,
                    C_ref_grid,
                    X,
                    Y,
                    x,
                    latest_metrics,
                )

    print("\n[Stage 8] Final diagnostic report for the variable-permeability benchmark...")
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
    print("=" * 80)
    print(f"Final time                                   : {cfg.T_end:.6e}")
    print(f"Permeability range K(x,y)                    : [{K_grid.min():.6e}, {K_grid.max():.6e}]")
    print(f"Pressure range, ELM+VEM                      : [{p_grid.min():.6e}, {p_grid.max():.6e}]")
    print(f"Velocity magnitude range, ELM+VEM            : [{speed_grid.min():.6e}, {speed_grid.max():.6e}]")
    print(f"Concentration range, ELM+VEM                 : [{C_prev_grid.min():.6e}, {C_prev_grid.max():.6e}]")
    print(f"Porosity-weighted concentration mass, ELM+VEM : {mass_c:.6e}")

    if cfg.compare_reference and C_ref_grid is not None and fem_ref_solver is not None:
        mass_ref = fem_ref_solver.mass(C_ref_grid)
        final_metrics = compute_error_metrics(
            C_prev_grid,
            C_ref_grid,
            fem_ref_solver.M,
            cfg.phi,
            mass_num=mass_c,
            mass_ref=mass_ref,
        )
        print("-" * 80)
        print("Reference solver: mVEM Darcy + RK4 characteristic tracing + Q1 FEM concentration")
        print(f"Concentration range, FEM reference            : [{C_ref_grid.min():.6e}, {C_ref_grid.max():.6e}]")
        print(f"Porosity-weighted concentration mass, ref     : {mass_ref:.6e}")
        print(f"L2 error ||c_num-c_ref||                     : {final_metrics['l2']:.6e}")
        print(f"Relative L2 error                            : {final_metrics['rel_l2']:.6e}")
        print(f"Linf error                                   : {final_metrics['linf']:.6e}")
        print(f"Grid RMS error                               : {final_metrics['rms']:.6e}")
        print(f"Mass absolute error                          : {final_metrics['mass_abs_err']:.6e}")
        print(f"Mass relative error                          : {final_metrics['mass_rel_err']:.6e}")
        save_error_history(error_history)
    print("No analytic exact solution is prescribed; errors above are against the traditional FEM reference.")
    if cfg.save_figures:
        print(f"Figures and error_history.csv are saved in: {os.path.abspath(cfg.output_dir)}")
    print("=" * 80)

    # Final fields and comparison.
    if cfg.compare_reference and C_ref_grid is not None and fem_ref_solver is not None:
        final_metrics = compute_error_metrics(
            C_prev_grid,
            C_ref_grid,
            fem_ref_solver.M,
            cfg.phi,
            mass_num=mass_c,
            mass_ref=fem_ref_solver.mass(C_ref_grid),
        )
        save_comparison_snapshot(num_steps, cfg.T_end, C_prev_grid, C_ref_grid, X, Y, x, final_metrics)
    else:
        save_snapshot(num_steps, cfg.T_end, p_grid, u_grid, v_grid, C_prev_grid, K_grid, X, Y, x)

    if cfg.make_interactive_plots:
        plt.show()


if __name__ == "__main__":
    main(CFG)
