"""Multiscale PINN + DCM + VEM for a random multiscale-permeability benchmark.

Mathematical model on [0,L]^2:
    (mu(c)/k(x,y)) u + grad p = 0,
    div u = Q delta_(0,0.5) - Q delta_(L,0.5),
    phi c_t + u.grad(c) - div(d_m grad c)
        = q_c (1-c) delta_(0,0.5),
with zero normal Darcy flux, natural zero diffusive flux, mean-zero pressure,
a reproducible multiscale random permeability multiplier modulated by a
sinuous high-permeability channel, and the quarter-power viscosity mixing law.

Only the Darcy block is changed relative to the mVEM + DCM + VEM reference:
a warm-started multiscale PINN predicts (u,v,p), while the clipped single-Euler
DCM transport step, VEM diffusion solve, conservative concentration correction,
visualization, and concentration NPZ layout are retained.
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
from scipy.interpolate import RectBivariateSpline
from scipy.ndimage import gaussian_filter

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
    # Domain [0,L]^2. N is the node count; N=257 gives 256^2 cells.
    L: float = 1.0
    N: int = 129

    # Coupled miscible-displacement parameters
    T_end: float = 2.0
    dt: float = 1e-2
    phi: float = 1.0
    d_m: float = 1.0e-3

    # Quarter-power viscosity law: c=0 resident, c=1 injected fluid
    mu_resident: float = 0.6
    mu_injected: float = 1.2

    # Reproducible random multiscale permeability benchmark.
    # A multi-octave Gaussian-smoothed random multiplier in [k_min, k_max]
    # is modulated by the same sinuous channel envelope as the uploaded case.
    permeability_value_min: float = 1.0
    permeability_value_max: float = 1000.0
    permeability_offset: float = 1.0e-2
    permeability_random_grid_res: int = 150
    permeability_random_octaves: int = 60
    permeability_random_base_sigma_factor: float = 50.0
    permeability_seed: int = 42
    channel_floor: float = 1.0e-2
    channel_center_y: float = 0.5
    channel_amplitude: float = 0.1
    channel_frequency: float = 10.0
    channel_width: float = 0.1

    # Balanced Darcy point source/sink and concentration point source
    darcy_source_strength: float = 0.05
    concentration_source_strength: float = 1.0
    inj_x: float = 0.0
    inj_y: float = 0.5
    prod_x: float = 1.0
    prod_y: float = 0.5
    c_inj: float = 1.0

    # Sequential coupling: 0 freezes Darcy, 1 updates every step.
    viscosity_update_every: int = 10

    # Multiscale PINN Darcy solver.  Initial training is followed by warm-started
    # retraining whenever the concentration-dependent viscosity is refreshed.
    pinn_scales: Tuple[float, ...] = (1.0, 2.0, 10.0, 20.0, 50.0, 100.0)
    pinn_subnet_width: int = 48
    pinn_feature_dim: int = 32
    pinn_combiner_width: int = 128
    pinn_subnet_depth: int = 3
    pinn_epochs_initial: int = 60000
    pinn_epochs_update: int = 12000
    pinn_lr: float = 3.0e-4
    pinn_num_interior: int = 16000
    pinn_num_source: int = 2048
    pinn_batch_interior: int = 4096
    pinn_batch_source: int = 1024
    pinn_mean_points: int = 4096
    pinn_resample_every: int = 400
    pinn_candidate_factor: int = 4
    pinn_adaptive_fraction: float = 0.5
    pinn_loss_mass: float = 1.0
    pinn_loss_source: float = 5.0
    pinn_loss_darcy: float = 1.0
    pinn_loss_mean_pressure: float = 1.0
    pinn_grad_clip: float = 10.0

    # Output archive
    data_save_every: int = 10
    output_dir: str = os.path.join(os.path.dirname(os.path.abspath(__file__)), "multiscale_pinn_dcm_random_multiscale_results")
    concentration_filename: str = "multiscale_pinn_dcm_random_multiscale_concentration.npz"

    # VEM parameters
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # The new reference example uses one backward Euler characteristic step:
    # x_departure = clip(x - dt*u(x)/phi, [0,L]^2).
    characteristic_scheme: str = "single_euler_clipped"
    characteristic_boundary_tol: float = 1.0e-10
    # Retained only for constructor/API compatibility; unused by this scheme.
    characteristic_max_cfl: float = 1.0
    characteristic_max_substeps: int = 1

    # Conservative concentration bound correction
    enforce_concentration_bounds: bool = True
    concentration_lower_bound: float = 0.0
    concentration_upper_bound: float = 1.0
    bound_mass_tolerance: float = 1.0e-12

    vis_every: int = 10
    make_interactive_plots: bool = False
    # Neural characteristic field parameters
    epochs_init: int = 60000
    epochs_adv: int = 30000
    epochs_sync: int = 1000
    lr_ncm: float = 3.0e-4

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
CFG.d_m = _env_override("VEM_DCM_DM", float, CFG.d_m)
CFG.mu_resident = _env_override("VEM_DCM_MU_RESIDENT", float, CFG.mu_resident)
CFG.mu_injected = _env_override("VEM_DCM_MU_INJECTED", float, CFG.mu_injected)
CFG.permeability_value_min = _env_override("VEM_DCM_K_MIN", float, CFG.permeability_value_min)
CFG.permeability_value_max = _env_override("VEM_DCM_K_MAX", float, CFG.permeability_value_max)
CFG.permeability_offset = _env_override("VEM_DCM_K_OFFSET", float, CFG.permeability_offset)
CFG.permeability_random_grid_res = _env_override("VEM_DCM_K_RANDOM_GRID", int, CFG.permeability_random_grid_res)
CFG.permeability_random_octaves = _env_override("VEM_DCM_K_RANDOM_OCTAVES", int, CFG.permeability_random_octaves)
CFG.permeability_random_base_sigma_factor = _env_override(
    "VEM_DCM_K_RANDOM_BASE_SIGMA", float, CFG.permeability_random_base_sigma_factor
)
CFG.permeability_seed = _env_override("VEM_DCM_K_RANDOM_SEED", int, CFG.permeability_seed)
CFG.channel_floor = _env_override("VEM_DCM_CHANNEL_FLOOR", float, CFG.channel_floor)
CFG.channel_center_y = _env_override("VEM_DCM_CHANNEL_Y0", float, CFG.channel_center_y)
CFG.channel_amplitude = _env_override("VEM_DCM_CHANNEL_AMP", float, CFG.channel_amplitude)
CFG.channel_frequency = _env_override("VEM_DCM_CHANNEL_FREQ", float, CFG.channel_frequency)
CFG.channel_width = _env_override("VEM_DCM_CHANNEL_WIDTH", float, CFG.channel_width)
CFG.darcy_source_strength = _env_override("VEM_DCM_DARCY_SOURCE", float, CFG.darcy_source_strength)
CFG.concentration_source_strength = _env_override(
    "VEM_DCM_CONCENTRATION_SOURCE", float, CFG.concentration_source_strength
)
CFG.viscosity_update_every = _env_override(
    "VEM_DCM_VISCOSITY_UPDATE_EVERY", int, CFG.viscosity_update_every
)
CFG.pinn_epochs_initial = _env_override("MSPINN_DCM_EPOCHS_INITIAL", int, CFG.pinn_epochs_initial)
CFG.pinn_epochs_update = _env_override("MSPINN_DCM_EPOCHS_UPDATE", int, CFG.pinn_epochs_update)
CFG.pinn_lr = _env_override("MSPINN_DCM_LR", float, CFG.pinn_lr)
CFG.pinn_num_interior = _env_override("MSPINN_DCM_NUM_INTERIOR", int, CFG.pinn_num_interior)
CFG.pinn_num_source = _env_override("MSPINN_DCM_NUM_SOURCE", int, CFG.pinn_num_source)
CFG.pinn_batch_interior = _env_override("MSPINN_DCM_BATCH_INTERIOR", int, CFG.pinn_batch_interior)
CFG.pinn_batch_source = _env_override("MSPINN_DCM_BATCH_SOURCE", int, CFG.pinn_batch_source)
CFG.pinn_mean_points = _env_override("MSPINN_DCM_MEAN_POINTS", int, CFG.pinn_mean_points)
CFG.pinn_resample_every = _env_override("MSPINN_DCM_RESAMPLE_EVERY", int, CFG.pinn_resample_every)
CFG.pinn_candidate_factor = _env_override("MSPINN_DCM_CANDIDATE_FACTOR", int, CFG.pinn_candidate_factor)
CFG.pinn_adaptive_fraction = _env_override(
    "MSPINN_DCM_ADAPTIVE_FRACTION", float, CFG.pinn_adaptive_fraction
)
CFG.epochs_init = _env_override("VEM_DCM_EPOCHS_INIT", int, CFG.epochs_init)
CFG.epochs_adv = _env_override("VEM_DCM_EPOCHS_ADV", int, CFG.epochs_adv)
CFG.epochs_sync = _env_override("VEM_DCM_EPOCHS_SYNC", int, CFG.epochs_sync)
CFG.lr_ncm = _env_override("VEM_DCM_LR_NCM", float, CFG.lr_ncm)
CFG.data_save_every = _env_override("VEM_DCM_DATA_SAVE_EVERY", int, CFG.data_save_every)
CFG.output_dir = os.getenv("VEM_DCM_OUTPUT_DIR", CFG.output_dir)
CFG.concentration_filename = os.getenv("VEM_DCM_CONCENTRATION_FILE", CFG.concentration_filename)
CFG.vem_order = _env_override("VEM_DCM_VEM_ORDER", int, CFG.vem_order)
CFG.vem_quad_order = _env_override("VEM_DCM_VEM_Q", int, CFG.vem_quad_order)
CFG.mass_stab_scale = _env_override("VEM_DCM_MASS_STAB", float, CFG.mass_stab_scale)
CFG.characteristic_boundary_tol = _env_override(
    "VEM_DCM_CHAR_BOUNDARY_TOL", float, CFG.characteristic_boundary_tol
)
CFG.enforce_concentration_bounds = bool(int(os.getenv(
    "VEM_DCM_ENFORCE_BOUNDS", "1" if CFG.enforce_concentration_bounds else "0"
)))
CFG.concentration_lower_bound = _env_override("VEM_DCM_C_LOWER", float, CFG.concentration_lower_bound)
CFG.concentration_upper_bound = _env_override("VEM_DCM_C_UPPER", float, CFG.concentration_upper_bound)
CFG.bound_mass_tolerance = _env_override("VEM_DCM_BOUND_MASS_TOL", float, CFG.bound_mass_tolerance)
CFG.vis_every = _env_override("VEM_DCM_VIS_EVERY", int, CFG.vis_every)
CFG.make_interactive_plots = bool(int(os.getenv(
    "VEM_DCM_INTERACTIVE", "1" if CFG.make_interactive_plots else "0"
)))


# ============================================================
# 2. Reproducibility and device
# ============================================================
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Random multiscale-permeability point-source miscible displacement data
# ============================================================
_PERMEABILITY_CACHE = {}


def channel_centerline_np(x, cfg: Config):
    """Centerline of the sinuous high-permeability channel."""
    return cfg.channel_center_y + cfg.channel_amplitude * np.sin(
        cfg.channel_frequency * np.asarray(x, dtype=float)
    )


def _permeability_cache_key(cfg: Config):
    return (
        float(cfg.L),
        int(cfg.permeability_random_grid_res),
        float(cfg.permeability_value_min),
        float(cfg.permeability_value_max),
        int(cfg.permeability_random_octaves),
        float(cfg.permeability_random_base_sigma_factor),
        int(cfg.permeability_seed),
    )


def _build_random_multiscale_sampler(cfg: Config):
    """Build the deterministic multi-octave random multiplier from the uploaded case."""
    key = _permeability_cache_key(cfg)
    cached = _PERMEABILITY_CACHE.get(key)
    if cached is not None:
        return cached

    grid_res = int(cfg.permeability_random_grid_res)
    octaves = int(cfg.permeability_random_octaves)
    if grid_res < 4:
        raise ValueError("permeability_random_grid_res must be at least four.")
    if octaves < 1:
        raise ValueError("permeability_random_octaves must be positive.")
    if cfg.permeability_random_base_sigma_factor <= 0.0:
        raise ValueError("permeability_random_base_sigma_factor must be positive.")
    if cfg.permeability_value_min <= 0.0:
        raise ValueError("permeability_value_min must be positive.")
    if cfg.permeability_value_max <= cfg.permeability_value_min:
        raise ValueError("permeability_value_max must exceed permeability_value_min.")

    field = np.zeros((grid_res, grid_res), dtype=np.float64)
    for octave in range(octaves):
        octave_seed = int(cfg.permeability_seed) + octave * 997 + octave * octave * 31
        rng_oct = np.random.RandomState(octave_seed)
        raw = rng_oct.uniform(0.0, 1.0, size=(grid_res, grid_res))
        sigma = grid_res / (
            float(cfg.permeability_random_base_sigma_factor) * (2.0 ** octave)
        )
        sigma = max(float(sigma), 0.6)
        smoothed = gaussian_filter(raw, sigma=sigma, mode="wrap")
        s_min = float(np.min(smoothed))
        s_max = float(np.max(smoothed))
        if s_max - s_min > 1.0e-14:
            smoothed = (smoothed - s_min) / (s_max - s_min)
        field += (0.5 ** octave) * smoothed

    f_min = float(np.min(field))
    f_max = float(np.max(field))
    if f_max - f_min > 1.0e-14:
        field = (field - f_min) / (f_max - f_min)
    field = (
        cfg.permeability_value_min
        + field * (cfg.permeability_value_max - cfg.permeability_value_min)
    )

    coordinates = np.linspace(0.0, cfg.L, grid_res)
    # The transpose reproduces the uploaded random-field convention in which
    # the spline receives axes (x, y) while the generated array
    # was initially stored in image-like row/column order.
    interpolator = RectBivariateSpline(
        coordinates, coordinates, field.T, kx=3, ky=3, s=0.0
    )
    cached = (field, interpolator)
    _PERMEABILITY_CACHE[key] = cached
    return cached


def random_multiscale_multiplier_np(points, cfg: Config):
    """Evaluate the deterministic multiscale random permeability multiplier."""
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[-1] != 2:
        raise ValueError("Permeability evaluation points must have final dimension two.")
    value_shape = pts.shape[:-1]
    flat = np.clip(pts.reshape(-1, 2), 0.0, cfg.L)
    _, interpolator = _build_random_multiscale_sampler(cfg)
    values = np.asarray(
        interpolator.ev(flat[:, 0], flat[:, 1]), dtype=np.float64
    )
    values = np.clip(values, cfg.permeability_value_min, cfg.permeability_value_max)
    return values.reshape(value_shape)


def channel_permeability_np(points, cfg: Config):
    """Random multiscale scalar permeability with a sinuous channel envelope."""
    pts = np.asarray(points, dtype=np.float64)
    x = pts[..., 0]
    y = pts[..., 1]
    random_multiplier = random_multiscale_multiplier_np(pts, cfg)
    centerline = channel_centerline_np(x, cfg)
    channel_envelope = np.exp(-((y - centerline) / cfg.channel_width) ** 2)
    return (
        random_multiplier * np.maximum(channel_envelope, cfg.channel_floor)
        + cfg.permeability_offset
    )


def mu_np(c, cfg: Config):
    """Quarter-power viscosity mixing law used by the new coupled example."""
    if cfg.mu_resident <= 0.0 or cfg.mu_injected <= 0.0:
        raise ValueError("Resident and injected viscosities must be positive.")
    c_arr = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    inv_quarter_mix = (
        (1.0 - c_arr) * cfg.mu_resident ** (-0.25)
        + c_arr * cfg.mu_injected ** (-0.25)
    )
    return inv_quarter_mix ** (-4.0)


def mobility_np(points, c, cfg: Config):
    """Effective scalar Darcy mobility lambda(x,c)=k(x)/mu(c)."""
    return channel_permeability_np(points, cfg) / mu_np(c, cfg)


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

        (mu(c)/k(x)) u + grad(p) = 0,
        div(u) = Q delta_inj - Q delta_prod,
        u dot n = 0,
        integral p dx = 0.

    The velocity has two normal-flux moments on every edge plus one cell
    rotation moment.  Pressure is P0 on every cell.  The algebraic pressure
    variable is p_tilde=-p, exactly as required by the supplied mVEM
    specification.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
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

        print("Assembling k=1 mixed-VEM geometry and point-source divergence data...")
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

            rhs_p[icell] = 0.0

        self.injection_cell = structured_cell_index_for_point(
            (cfg.inj_x, cfg.inj_y), cfg.L, cfg.N
        )
        self.production_cell = structured_cell_index_for_point(
            (cfg.prod_x, cfg.prod_y), cfg.L, cfg.N
        )
        rhs_p[self.injection_cell] += cfg.darcy_source_strength
        rhs_p[self.production_cell] -= cfg.darcy_source_strength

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
        print(f"Point-source compatibility residual: {source_balance:.3e}")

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
        routine prevents its characteristic tracing from using the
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

    def point_source_description(self) -> dict:
        return {
            "injection_cell": int(self.injection_cell),
            "production_cell": int(self.production_cell),
            "strength": float(self.cfg.darcy_source_strength),
        }

    def solve(self, c_grid: np.ndarray):
        c_cell = sample_grid_bilinear(c_grid, self.cell_bc, self.cfg.L)
        c_cell = np.clip(c_cell, 0.0, 1.0)
        lambda_cell = mobility_np(self.cell_bc, c_cell, self.cfg)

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


# ============================================================
# 5b. Multiscale PINN Darcy solver (drop-in replacement for mVEM)
# ============================================================
class DarcyScaleSubNet(nn.Module):
    """One coordinate-scale feature extractor used by the Darcy PINN."""

    def __init__(self, scale: float, width: int, feature_dim: int, depth: int):
        super().__init__()
        if depth < 2:
            raise ValueError("pinn_subnet_depth must be at least two.")
        self.scale = float(scale)
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, feature_dim), nn.Tanh()]
        self.net = nn.Sequential(*layers)

    def forward(self, normalized_xy: torch.Tensor) -> torch.Tensor:
        return self.net(self.scale * normalized_xy)


class MultiscaleDarcyPINN(nn.Module):
    """Multiscale neural field for Darcy velocity and pressure.

    Coordinates are normalized to [-1,1]^2 before scale expansion.  The normal
    velocity is embedded strongly:
        u_x = 4*x/L*(1-x/L)*u_raw,
        u_y = 4*y/L*(1-y/L)*v_raw,
    so u.n=0 on every side of the square without a boundary penalty.
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.L = float(cfg.L)
        self.subnets = nn.ModuleList([
            DarcyScaleSubNet(
                scale=s,
                width=cfg.pinn_subnet_width,
                feature_dim=cfg.pinn_feature_dim,
                depth=cfg.pinn_subnet_depth,
            )
            for s in cfg.pinn_scales
        ])
        total_features = cfg.pinn_feature_dim * len(cfg.pinn_scales)
        self.combiner = nn.Sequential(
            nn.Linear(total_features, cfg.pinn_combiner_width),
            nn.Tanh(),
            nn.Linear(cfg.pinn_combiner_width, cfg.pinn_combiner_width),
            nn.Tanh(),
            nn.Linear(cfg.pinn_combiner_width, 3),
        )

    def forward(self, xy: torch.Tensor) -> torch.Tensor:
        xy01 = xy / self.L
        normalized = 2.0 * xy01 - 1.0
        features = torch.cat([subnet(normalized) for subnet in self.subnets], dim=-1)
        raw = self.combiner(features)
        bx = 4.0 * xy01[:, 0:1] * (1.0 - xy01[:, 0:1])
        by = 4.0 * xy01[:, 1:2] * (1.0 - xy01[:, 1:2])
        u = bx * raw[:, 0:1]
        v = by * raw[:, 1:2]
        p = raw[:, 2:3]
        return torch.cat([u, v, p], dim=1)


class MultiscalePINNDarcySolver:
    """Warm-started strong-form PINN for the coupled Darcy subproblem.

    The mVEM source convention is retained by replacing each point source with
    a cellwise constant density on the same structured source cell.  Its cell
    integral is exactly +/-Q.  Away from those two cells, div(u)=0.

    This class intentionally returns the same grid/evaluator interface consumed
    by the existing DCM + VEM concentration code.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device(cfg.device)
        self.net = MultiscaleDarcyPINN(cfg).to(self.device)
        self.solve_count = 0
        self.last_losses = {}
        self.ncell = cfg.N - 1
        self.hcell = cfg.L / self.ncell
        self.injection_cell = structured_cell_index_for_point(
            (cfg.inj_x, cfg.inj_y), cfg.L, cfg.N
        )
        self.production_cell = structured_cell_index_for_point(
            (cfg.prod_x, cfg.prod_y), cfg.L, cfg.N
        )
        if self.injection_cell == self.production_cell:
            raise ValueError("Darcy injection and production must occupy different cells.")
        self.source_density = cfg.darcy_source_strength / (self.hcell ** 2)
        self._mean_points = self._uniform_points(max(1, cfg.pinn_mean_points))
        self._inj_flux_rule = self._cell_flux_quadrature(self.injection_cell)
        self._prod_flux_rule = self._cell_flux_quadrature(self.production_cell)
        parameter_count = sum(p.numel() for p in self.net.parameters())
        print(
            "Multiscale PINN Darcy solver: "
            f"scales={tuple(cfg.pinn_scales)}, parameters={parameter_count}, "
            f"source cells=({self.injection_cell}, {self.production_cell})"
        )

    def point_source_description(self) -> dict:
        return {
            "injection_cell": int(self.injection_cell),
            "production_cell": int(self.production_cell),
            "strength": float(self.cfg.darcy_source_strength),
        }

    def _cell_ij(self, cell_id: int) -> Tuple[int, int]:
        return int(cell_id // self.ncell), int(cell_id % self.ncell)

    def _points_in_cell(self, cell_id: int, count: int) -> torch.Tensor:
        i, j = self._cell_ij(cell_id)
        low = torch.tensor(
            [i * self.hcell, j * self.hcell], dtype=torch.float32, device=self.device
        )
        return low + self.hcell * torch.rand(count, 2, device=self.device)

    def _source_points(self, count: int) -> torch.Tensor:
        """Constitutive-law points in the two source cells."""
        count = max(2, int(count))
        n_inj = count // 2
        n_prod = count - n_inj
        points = torch.cat([
            self._points_in_cell(self.injection_cell, n_inj),
            self._points_in_cell(self.production_cell, n_prod),
        ], dim=0)
        return points[torch.randperm(points.shape[0], device=self.device)]

    def _cell_flux_quadrature(self, cell_id: int):
        """Differentiable boundary quadrature for one structured source cell."""
        i, j = self._cell_ij(cell_id)
        x0, x1 = i * self.hcell, (i + 1) * self.hcell
        y0, y1 = j * self.hcell, (j + 1) * self.hcell
        order = max(8, 2 * int(self.cfg.vem_quad_order))
        xi, wi = np.polynomial.legendre.leggauss(order)
        t = 0.5 * (xi + 1.0)
        edge_weight = 0.5 * self.hcell * wi
        points = []
        normals = []
        weights = []
        edge_data = [
            (np.column_stack([np.full(order, x0), y0 + self.hcell * t]), (-1.0, 0.0)),
            (np.column_stack([np.full(order, x1), y0 + self.hcell * t]), (1.0, 0.0)),
            (np.column_stack([x0 + self.hcell * t, np.full(order, y0)]), (0.0, -1.0)),
            (np.column_stack([x0 + self.hcell * t, np.full(order, y1)]), (0.0, 1.0)),
        ]
        for edge_points, normal in edge_data:
            points.append(edge_points)
            normals.append(np.tile(np.asarray(normal, dtype=np.float32), (order, 1)))
            weights.append(edge_weight)
        return (
            torch.tensor(np.vstack(points), dtype=torch.float32, device=self.device),
            torch.tensor(np.vstack(normals), dtype=torch.float32, device=self.device),
            torch.tensor(np.concatenate(weights), dtype=torch.float32, device=self.device).view(-1, 1),
        )

    def _cell_flux(self, rule) -> torch.Tensor:
        points, normals, weights = rule
        velocity = self.net(points)[:, :2]
        return torch.sum(torch.sum(velocity * normals, dim=1, keepdim=True) * weights)

    def _cell_ids_numpy(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        i = np.floor(np.clip(pts[:, 0], 0.0, self.cfg.L) / self.hcell).astype(np.int64)
        j = np.floor(np.clip(pts[:, 1], 0.0, self.cfg.L) / self.hcell).astype(np.int64)
        i = np.clip(i, 0, self.ncell - 1)
        j = np.clip(j, 0, self.ncell - 1)
        return i * self.ncell + j

    def _uniform_points(self, count: int, exclude_source_cells: bool = False) -> torch.Tensor:
        count = max(1, int(count))
        if not exclude_source_cells:
            return torch.rand(count, 2, device=self.device) * self.cfg.L
        chunks = []
        remaining = count
        while remaining > 0:
            candidates = torch.rand(max(2 * remaining, 128), 2, device=self.device) * self.cfg.L
            ids = self._cell_ids_numpy(candidates.detach().cpu().numpy())
            keep_np = (ids != self.injection_cell) & (ids != self.production_cell)
            keep = torch.from_numpy(keep_np).to(self.device)
            accepted = candidates[keep][:remaining]
            if accepted.numel() > 0:
                chunks.append(accepted)
                remaining -= accepted.shape[0]
        return torch.cat(chunks, dim=0)

    def _coefficient_alpha(self, points: torch.Tensor, c_grid: np.ndarray) -> torch.Tensor:
        pts_np = points.detach().cpu().numpy()
        c_values = np.clip(sample_grid_bilinear(c_grid, pts_np, self.cfg.L), 0.0, 1.0)
        alpha = mu_np(c_values, self.cfg) / channel_permeability_np(pts_np, self.cfg)
        return torch.tensor(alpha, dtype=torch.float32, device=self.device).view(-1, 1)

    @staticmethod
    def _derivatives(
        prediction: torch.Tensor,
        points: torch.Tensor,
        create_graph: bool = True,
    ):
        u = prediction[:, 0:1]
        v = prediction[:, 1:2]
        p = prediction[:, 2:3]
        grad_u = torch.autograd.grad(
            u, points, grad_outputs=torch.ones_like(u),
            create_graph=create_graph, retain_graph=True,
        )[0]
        grad_v = torch.autograd.grad(
            v, points, grad_outputs=torch.ones_like(v),
            create_graph=create_graph, retain_graph=True,
        )[0]
        grad_p = torch.autograd.grad(
            p, points, grad_outputs=torch.ones_like(p),
            create_graph=create_graph, retain_graph=create_graph,
        )[0]
        divergence = grad_u[:, 0:1] + grad_v[:, 1:2]
        return u, v, p, grad_p[:, 0:1], grad_p[:, 1:2], divergence

    def _residual_terms(
        self,
        points: torch.Tensor,
        alpha: torch.Tensor,
        mass_target: torch.Tensor,
        create_graph: bool = True,
    ):
        x = points.detach().clone().requires_grad_(True)
        pred = self.net(x)
        u, v, p, p_x, p_y, divergence = self._derivatives(
            pred, x, create_graph=create_graph
        )
        r_u = alpha * u + p_x
        r_v = alpha * v + p_y
        r_mass = divergence - mass_target
        return r_u, r_v, r_mass, p

    def _make_training_cloud(self, c_grid: np.ndarray):
        regular = self._uniform_points(self.cfg.pinn_num_interior, exclude_source_cells=True)
        source = self._source_points(self.cfg.pinn_num_source)
        return {
            "regular": regular,
            "regular_alpha": self._coefficient_alpha(regular, c_grid),
            "source": source,
            "source_alpha": self._coefficient_alpha(source, c_grid),
        }

    def _residual_scores(self, points: torch.Tensor, c_grid: np.ndarray) -> torch.Tensor:
        scores = []
        chunk_size = max(256, self.cfg.pinn_batch_interior)
        for start in range(0, points.shape[0], chunk_size):
            chunk = points[start : start + chunk_size]
            alpha = self._coefficient_alpha(chunk, c_grid)
            zeros = torch.zeros((chunk.shape[0], 1), device=self.device)
            r_u, r_v, r_mass, _ = self._residual_terms(
                chunk, alpha, zeros, create_graph=False
            )
            score = torch.sqrt(r_u.detach() ** 2 + r_v.detach() ** 2 + r_mass.detach() ** 2)
            scores.append(score.reshape(-1))
        return torch.cat(scores, dim=0)

    def _adaptive_resample_regular(self, c_grid: np.ndarray) -> Tuple[torch.Tensor, torch.Tensor]:
        total = int(self.cfg.pinn_num_interior)
        adaptive_count = int(round(total * self.cfg.pinn_adaptive_fraction))
        adaptive_count = min(max(adaptive_count, 0), total)
        uniform_count = total - adaptive_count
        if adaptive_count == 0:
            points = self._uniform_points(total, exclude_source_cells=True)
            return points, self._coefficient_alpha(points, c_grid)
        candidate_count = max(adaptive_count, self.cfg.pinn_candidate_factor * total)
        candidates = self._uniform_points(candidate_count, exclude_source_cells=True)
        scores = self._residual_scores(candidates, c_grid)
        selected = candidates[torch.topk(scores, k=adaptive_count, largest=True).indices]
        if uniform_count > 0:
            selected = torch.cat([
                selected,
                self._uniform_points(uniform_count, exclude_source_cells=True),
            ], dim=0)
        selected = selected[torch.randperm(selected.shape[0], device=self.device)]
        return selected, self._coefficient_alpha(selected, c_grid)

    def _sample_batch(self, values: torch.Tensor, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
        count = values.shape[0]
        size = min(max(1, int(batch_size)), count)
        indices = torch.randint(0, count, (size,), device=self.device)
        return values[indices], indices

    def _train(self, c_grid: np.ndarray, epochs: int, label: str):
        cloud = self._make_training_cloud(c_grid)
        optimizer = optim.Adam(self.net.parameters(), lr=self.cfg.pinn_lr)
        iterator = tqdm(range(max(0, epochs)), desc=label, ncols=125)
        last = {}
        for epoch in iterator:
            if (
                epoch > 0
                and self.cfg.pinn_resample_every > 0
                and epoch % self.cfg.pinn_resample_every == 0
            ):
                regular, regular_alpha = self._adaptive_resample_regular(c_grid)
                cloud["regular"] = regular
                cloud["regular_alpha"] = regular_alpha

            regular_pts, regular_idx = self._sample_batch(
                cloud["regular"], self.cfg.pinn_batch_interior
            )
            regular_alpha = cloud["regular_alpha"][regular_idx]
            source_pts, source_idx = self._sample_batch(
                cloud["source"], self.cfg.pinn_batch_source
            )
            source_alpha = cloud["source_alpha"][source_idx]
            optimizer.zero_grad()
            zeros = torch.zeros((regular_pts.shape[0], 1), device=self.device)
            r_u_reg, r_v_reg, r_mass_reg, _ = self._residual_terms(
                regular_pts, regular_alpha, zeros
            )
            source_zeros = torch.zeros((source_pts.shape[0], 1), device=self.device)
            r_u_src, r_v_src, _, _ = self._residual_terms(
                source_pts, source_alpha, source_zeros
            )

            loss_darcy = torch.mean(r_u_reg ** 2 + r_v_reg ** 2)
            loss_darcy = loss_darcy + torch.mean(r_u_src ** 2 + r_v_src ** 2)
            loss_mass = torch.mean(r_mass_reg ** 2)
            q_abs = max(abs(self.cfg.darcy_source_strength), 1.0e-12)
            injection_flux = self._cell_flux(self._inj_flux_rule)
            production_flux = self._cell_flux(self._prod_flux_rule)
            loss_source = (
                ((injection_flux - self.cfg.darcy_source_strength) / q_abs) ** 2
                + ((production_flux + self.cfg.darcy_source_strength) / q_abs) ** 2
            )
            p_mean = torch.mean(self.net(self._mean_points)[:, 2:3])
            loss_mean = p_mean ** 2
            loss = (
                self.cfg.pinn_loss_darcy * loss_darcy
                + self.cfg.pinn_loss_mass * loss_mass
                + self.cfg.pinn_loss_source * loss_source
                + self.cfg.pinn_loss_mean_pressure * loss_mean
            )
            loss.backward()
            if self.cfg.pinn_grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), self.cfg.pinn_grad_clip)
            optimizer.step()

            last = {
                "total": float(loss.detach().cpu()),
                "darcy": float(loss_darcy.detach().cpu()),
                "mass": float(loss_mass.detach().cpu()),
                "source": float(loss_source.detach().cpu()),
                "mean_pressure": float(loss_mean.detach().cpu()),
            }
            if epoch == 0 or (epoch + 1) % max(1, epochs // 20) == 0:
                iterator.set_postfix(
                    loss=f"{last['total']:.2e}",
                    mom=f"{last['darcy']:.2e}",
                    div=f"{last['mass']:.2e}",
                    src=f"{last['source']:.2e}",
                )
        self.last_losses = last

    def _evaluate_numpy(self, net: nn.Module, points: np.ndarray, chunk_size: int = 65536):
        pts = np.asarray(points, dtype=np.float32)
        original_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 2)
        outputs = []
        with torch.no_grad():
            for start in range(0, flat.shape[0], chunk_size):
                batch = torch.tensor(
                    flat[start : start + chunk_size], dtype=torch.float32, device=self.device
                )
                outputs.append(net(batch).detach().cpu().numpy())
        return np.concatenate(outputs, axis=0).reshape(*original_shape, 3)

    def _frozen_velocity_evaluator(self) -> Callable[[np.ndarray], np.ndarray]:
        frozen = copy.deepcopy(self.net).to(self.device).eval()
        for parameter in frozen.parameters():
            parameter.requires_grad = False

        def evaluator(points: np.ndarray) -> np.ndarray:
            pts = np.asarray(points, dtype=np.float64)
            if pts.ndim == 0 or pts.shape[-1] != 2:
                raise ValueError("points must have shape (..., 2).")
            clipped = np.minimum(np.maximum(pts, 0.0), self.cfg.L)
            prediction = self._evaluate_numpy(frozen, clipped)
            return prediction[..., :2].astype(np.float64)

        return evaluator

    def _mass_residual_diagnostic(self, c_grid: np.ndarray) -> float:
        diagnostic_points = self._uniform_points(
            min(max(4096, self.cfg.pinn_batch_interior), self.cfg.pinn_num_interior),
            exclude_source_cells=True,
        )
        alpha = self._coefficient_alpha(diagnostic_points, c_grid)
        zeros = torch.zeros((diagnostic_points.shape[0], 1), device=self.device)
        _, _, r_mass, _ = self._residual_terms(
            diagnostic_points, alpha, zeros, create_graph=False
        )
        return float(torch.sqrt(torch.mean(r_mass.detach() ** 2)).cpu())

    def solve(self, c_grid: np.ndarray):
        c_grid = np.asarray(c_grid, dtype=np.float64).reshape(self.cfg.N, self.cfg.N)
        epochs = (
            self.cfg.pinn_epochs_initial if self.solve_count == 0 else self.cfg.pinn_epochs_update
        )
        label = "Multiscale PINN Darcy init" if self.solve_count == 0 else "Multiscale PINN Darcy update"
        self.net.train()
        self._train(c_grid, epochs, label)
        self.net.eval()
        self.solve_count += 1

        x = np.linspace(0.0, self.cfg.L, self.cfg.N)
        y = np.linspace(0.0, self.cfg.L, self.cfg.N)
        X, Y = np.meshgrid(x, y, indexing="ij")
        points = np.stack([X, Y], axis=-1)
        prediction = self._evaluate_numpy(self.net, points)
        u_grid = prediction[..., 0].astype(np.float64)
        v_grid = prediction[..., 1].astype(np.float64)
        p_grid = prediction[..., 2].astype(np.float64)
        p_grid -= float(np.mean(p_grid))

        # Remove roundoff from the hard no-normal-flow representation.
        u_grid[0, :] = 0.0
        u_grid[-1, :] = 0.0
        v_grid[:, 0] = 0.0
        v_grid[:, -1] = 0.0
        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)
        mass_residual = self._mass_residual_diagnostic(c_grid)
        with torch.no_grad():
            injection_flux = float(self._cell_flux(self._inj_flux_rule).cpu())
            production_flux = float(self._cell_flux(self._prod_flux_rule).cpu())
        source_flux_residual = float(np.sqrt(
            (injection_flux - self.cfg.darcy_source_strength) ** 2
            + (production_flux + self.cfg.darcy_source_strength) ** 2
        ))

        return {
            "p_grid": p_grid,
            "u_grid": u_grid,
            "v_grid": v_grid,
            "speed_grid": speed_grid,
            "X": X,
            "Y": Y,
            "x": x,
            "y": y,
            "pressure_cell": None,
            "velocity_dofs": None,
            "pressure_mean_residual": float(np.mean(p_grid)),
            "mass_residual_norm": mass_residual,
            "physical_mass_residual_norm": mass_residual,
            "source_flux_residual_norm": source_flux_residual,
            "injection_cell_flux": injection_flux,
            "production_cell_flux": production_flux,
            "compatibility_multiplier": 0.0,
            "velocity_evaluator": self._frozen_velocity_evaluator(),
            "pinn_losses": dict(self.last_losses),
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
    """Save DCM/VEM nodal predictions using the baseline-compatible NPZ layout."""
    if not concentration_history:
        raise ValueError("No concentration data are available for saving.")
    os.makedirs(cfg.output_dir, exist_ok=True)
    output_path = os.path.join(cfg.output_dir, cfg.concentration_filename)
    concentration = np.stack(concentration_history, axis=0).astype(np.float64)
    np.savez_compressed(
        output_path,
        archive_version=np.asarray(3, dtype=np.int64),
        benchmark_id=np.asarray("random_multiscale_channel_point_source_quarter_power"),
        method=np.asarray("MultiscalePINN+DCM+VEM"),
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
        d_m=np.asarray(cfg.d_m, dtype=np.float64),
        mu_resident=np.asarray(cfg.mu_resident, dtype=np.float64),
        mu_injected=np.asarray(cfg.mu_injected, dtype=np.float64),
        permeability_value_min=np.asarray(cfg.permeability_value_min, dtype=np.float64),
        permeability_value_max=np.asarray(cfg.permeability_value_max, dtype=np.float64),
        permeability_offset=np.asarray(cfg.permeability_offset, dtype=np.float64),
        permeability_random_grid_res=np.asarray(cfg.permeability_random_grid_res, dtype=np.int64),
        permeability_random_octaves=np.asarray(cfg.permeability_random_octaves, dtype=np.int64),
        permeability_random_base_sigma_factor=np.asarray(
            cfg.permeability_random_base_sigma_factor, dtype=np.float64
        ),
        permeability_seed=np.asarray(cfg.permeability_seed, dtype=np.int64),
        channel_floor=np.asarray(cfg.channel_floor, dtype=np.float64),
        channel_center_y=np.asarray(cfg.channel_center_y, dtype=np.float64),
        channel_amplitude=np.asarray(cfg.channel_amplitude, dtype=np.float64),
        channel_frequency=np.asarray(cfg.channel_frequency, dtype=np.float64),
        channel_width=np.asarray(cfg.channel_width, dtype=np.float64),
        permeability=channel_permeability_np(
            np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1), cfg
        ).astype(np.float64),
        darcy_source_strength=np.asarray(cfg.darcy_source_strength, dtype=np.float64),
        concentration_source_strength=np.asarray(cfg.concentration_source_strength, dtype=np.float64),
        inj_xy=np.asarray([cfg.inj_x, cfg.inj_y], dtype=np.float64),
        prod_xy=np.asarray([cfg.prod_x, cfg.prod_y], dtype=np.float64),
        c_inj=np.asarray(cfg.c_inj, dtype=np.float64),
        viscosity_update_every=np.asarray(cfg.viscosity_update_every, dtype=np.int64),
        characteristic_scheme=np.asarray(cfg.characteristic_scheme),
        characteristic_boundary_tol=np.asarray(cfg.characteristic_boundary_tol, dtype=np.float64),
        data_save_every=np.asarray(cfg.data_save_every, dtype=np.int64),
        vem_order=np.asarray(cfg.vem_order, dtype=np.int64),
        vem_quad_order=np.asarray(cfg.vem_quad_order, dtype=np.int64),
        mass_stab_scale=np.asarray(cfg.mass_stab_scale, dtype=np.float64),
        enforce_concentration_bounds=np.asarray(cfg.enforce_concentration_bounds, dtype=np.bool_),
        concentration_lower_bound=np.asarray(cfg.concentration_lower_bound, dtype=np.float64),
        concentration_upper_bound=np.asarray(cfg.concentration_upper_bound, dtype=np.float64),
        bound_mass_tolerance=np.asarray(cfg.bound_mass_tolerance, dtype=np.float64),
        epochs_init=np.asarray(cfg.epochs_init, dtype=np.int64),
        epochs_adv=np.asarray(cfg.epochs_adv, dtype=np.int64),
        epochs_sync=np.asarray(cfg.epochs_sync, dtype=np.int64),
        lr_ncm=np.asarray(cfg.lr_ncm, dtype=np.float64),
        darcy_solver=np.asarray("MultiscalePINN"),
        pinn_scales=np.asarray(cfg.pinn_scales, dtype=np.float64),
        pinn_epochs_initial=np.asarray(cfg.pinn_epochs_initial, dtype=np.int64),
        pinn_epochs_update=np.asarray(cfg.pinn_epochs_update, dtype=np.int64),
        pinn_lr=np.asarray(cfg.pinn_lr, dtype=np.float64),
        pinn_num_interior=np.asarray(cfg.pinn_num_interior, dtype=np.int64),
        pinn_num_source=np.asarray(cfg.pinn_num_source, dtype=np.int64),
        pinn_adaptive_fraction=np.asarray(cfg.pinn_adaptive_fraction, dtype=np.float64),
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

    # Reuse a single live-window slot instead of accumulating one figure per
    # output time.  Saved PNG files are unaffected.
    if _ACTIVE_SNAPSHOT_FIGURE is not None:
        try:
            plt.close(_ACTIVE_SNAPSHOT_FIGURE)
        finally:
            _ACTIVE_SNAPSHOT_FIGURE = None

    mid_j = cfg.N // 2
    fig, axes, restore_interactive = _begin_populated_figure(
        2, 3, figsize=(18, 10)
    )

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

    fig.tight_layout()

    # Always save a real snapshot, including in non-interactive/batch runs.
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
# 9. Main program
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
    if cfg.viscosity_update_every < 0:
        raise ValueError("viscosity_update_every must be non-negative.")
    if cfg.data_save_every < 1:
        raise ValueError("data_save_every must be at least one.")
    if cfg.pinn_epochs_initial < 0 or cfg.pinn_epochs_update < 0:
        raise ValueError("PINN epoch counts must be non-negative.")
    if cfg.pinn_num_interior < 1 or cfg.pinn_num_source < 2:
        raise ValueError("PINN collocation counts are too small.")
    if not 0.0 <= cfg.pinn_adaptive_fraction <= 1.0:
        raise ValueError("pinn_adaptive_fraction must lie in [0,1].")
    if not cfg.pinn_scales:
        raise ValueError("At least one PINN coordinate scale is required.")
    plt.ion() if cfg.make_interactive_plots else plt.ioff()

    print("\n[Stage 1] Building p=1 VEM concentration space...")
    mesh_c = make_polygon_mesh_from_box(
        box=[0.0, cfg.L, 0.0, cfg.L], nx=cfg.N - 1, ny=cfg.N - 1
    )
    space_c = ConformingScalarVESpace2d(mesh_c, p=cfg.vem_order)
    c_dof_pts = dof_points(space_c)
    if cfg.vem_order != 1:
        raise NotImplementedError("This structured random-multiscale benchmark assumes vem_order=1.")

    print("\n[Stage 2] Building random-multiscale-permeability Multiscale PINN Darcy solver...")
    darcy_solver = MultiscalePINNDarcySolver(cfg)
    x = np.linspace(0.0, cfg.L, cfg.N)
    y = np.linspace(0.0, cfg.L, cfg.N)
    X, Y = np.meshgrid(x, y, indexing="ij")
    C_prev_dof = np.zeros(c_dof_pts.shape[0], dtype=np.float64)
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
    source_load_unit, source_cell, source_cell_dofs = make_vem_point_load_vector(
        space_c, np.array([cfg.inj_x, cfg.inj_y]), cfg.L, cfg.N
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
    C0_dof_torch = torch.zeros((c_dof_pts.shape[0], 1), dtype=torch.float32, device=local_device)
    train_to_values(net_c, optimizer_c, pts_dof, C0_dof_torch, cfg.epochs_init, "NCM init")

    saved_steps = [0]
    saved_times = [0.0]
    concentration_history = [C_prev_grid.copy()]
    with torch.no_grad():
        c0_grid = net_c(pts_grid).detach().cpu().numpy().reshape(cfg.N, cfg.N)
    save_snapshot(cfg, 0, 0.0, p_grid, u_grid, v_grid, c0_grid, X, Y, x)

    print(
        "\n[Stage 5] Time stepping: sequentially coupled Multiscale PINN + single-Euler DCM + VEM..."
    )
    main_bar = tqdm(range(1, local_num_steps + 1), desc="Time stepping", ncols=125)
    for step in main_bar:
        current_time = step * cfg.dt
        if (
            cfg.viscosity_update_every > 0
            and step > 1
            and (step - 1) % cfg.viscosity_update_every == 0
        ):
            darcy = darcy_solver.solve(C_prev_grid)
            p_grid, u_grid, v_grid = darcy["p_grid"], darcy["u_grid"], darcy["v_grid"]
            speed_grid = darcy["speed_grid"]
            vem_c_solver.update_velocity_evaluator(darcy["velocity_evaluator"])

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

        c_at_source = float(sample_grid_bilinear(
            C_prev_grid,
            np.array([[cfg.inj_x, cfg.inj_y]], dtype=float),
            cfg.L,
        )[0])
        point_amplitude = cfg.concentration_source_strength * (cfg.c_inj - c_at_source)
        point_source_vector = point_amplitude * source_load_unit

        C_prev_dof = vem_c_solver.step(
            c_char_dof=C_char_dof,
            source_fun=None,
            source_vector=point_source_vector,
        ).reshape(-1)
        C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)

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
                cmin=f"{C_prev_grid.min():.2e}",
                cmax=f"{C_prev_grid.max():.2e}",
                mass=f"{mass_c:.3e}",
                source=f"{point_amplitude:.2e}",
            )

        if step % cfg.vis_every == 0 or step == local_num_steps:
            save_snapshot(cfg, step, current_time, p_grid, u_grid, v_grid, C_prev_grid, X, Y, x)

    print("\n[Stage 6] Saving DCM concentration prediction data...")
    concentration_path = save_concentration_archive(
        cfg, x, y, saved_steps, saved_times, concentration_history
    )
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
    print("=" * 76)
    print("Method                                      : Multiscale PINN + DCM + VEM")
    print("Benchmark                                   : random multiscale K + sinuous channel + point source/sink")
    print(f"Characteristic scheme                      : {cfg.characteristic_scheme}")
    print(f"Darcy viscosity update every               : {cfg.viscosity_update_every} step(s)")
    print(f"Darcy source/sink strength                 : {cfg.darcy_source_strength:.6e}")
    permeability_grid = channel_permeability_np(
        np.stack([X, Y], axis=-1), cfg
    )
    print(
        "Permeability range                        : "
        f"[{permeability_grid.min():.6e}, {permeability_grid.max():.6e}]"
    )
    print(f"Random permeability seed                  : {cfg.permeability_seed}")
    print(f"Concentration source cell                  : {source_cell}")
    print(f"Concentration source cell dofs             : {source_cell_dofs.tolist()}")
    print(f"Final concentration range                  : [{C_prev_grid.min():.6e}, {C_prev_grid.max():.6e}]")
    print(f"Porosity-weighted concentration mass       : {mass_c:.6e}")
    print(f"Darcy PINN RMS mass residual               : {darcy['mass_residual_norm']:.6e}")
    print(f"Darcy source-cell flux residual            : {darcy['source_flux_residual_norm']:.6e}")
    print(f"Concentration archive                      : {concentration_path}")
    print("The random permeability realization is deterministic and stored in the NPZ archive.")
    print("=" * 76)

    fig, axes, restore_interactive = _begin_populated_figure(1, 4, figsize=(22, 4.5))
    fields = [p_grid, speed_grid, C_prev_grid]
    titles = ["Pressure p_h", "Projected speed |u_h|", f"Concentration c_h(T={cfg.T_end:.3f})"]
    cmaps = ["coolwarm", "viridis", "viridis"]
    for ax, field, title, cmap in zip(axes[:3], fields, titles, cmaps):
        im = ax.pcolormesh(X, Y, field, shading="auto", cmap=cmap)
        fig.colorbar(im, ax=ax)
        ax.set_title(title)
    permeability_grid = channel_permeability_np(np.stack([X, Y], axis=-1), cfg)
    im3 = axes[3].pcolormesh(
        X, Y, np.log10(permeability_grid), shading="auto", cmap="magma"
    )
    fig.colorbar(im3, ax=axes[3])
    axes[3].set_title(r"Random multiscale permeability $\log_{10} k$")
    channel_y = channel_centerline_np(x, cfg)
    for ax in axes:
        ax.plot(x, channel_y, "w--" if ax is not axes[0] else "k--", lw=1.0)
        ax.plot(cfg.inj_x, cfg.inj_y, "r*", markersize=9)
        ax.plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_aspect("equal")
    fig.tight_layout()
    final_figure_path = os.path.join(cfg.output_dir, "final_summary.png")
    fig.savefig(final_figure_path, dpi=180, bbox_inches="tight")
    _finish_populated_figure(
        fig,
        restore_interactive=restore_interactive,
        show=cfg.make_interactive_plots,
        pause_seconds=0.05,
    )


if __name__ == "__main__":
    main(CFG)
