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
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from fealpy.mesh import QuadrangleMesh, PolygonMesh
from fealpy.functionspace import ConformingScalarVESpace2d
from fealpy.vem import (
    BilinearForm,
    LinearForm,
    ScalarDiffusionIntegrator,
    ScalarSourceIntegrator,
    DirichletBC,
)
from fealpy.solver import spsolve as fealpy_spsolve

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"  # For macOS multiprocessing issues with OpenBLAS

# ============================================================
# 1. Configuration
# ============================================================
@dataclass
class Config:
    # Domain [0, L] x [0, L]
    L: float = 2.0
    N: int = 128

    # Darcy parameters
    mu: float = 1.0
    kappa_x: float = 1.0
    kappa_y: float = 10000.0

    # Advection-diffusion parameters
    D: float = 1e-2
    dt: float = 1e-2
    T_end: float = 1.0
    epochs_init: int = 1
    epochs_adv: int = 1
    epochs_sync: int = 1
    lr_ncm: float = 3e-4

    # VEM parameters
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # Generalization test set
    # Use 100 x 100 grid coordinates as an independent test set.
    test_grid_n: int = 100
    plot_test_generalization: bool = True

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
CFG.kappa_x = _env_override("VEM_DCM_KAPPA_X", float, CFG.kappa_x)
CFG.kappa_y = _env_override("VEM_DCM_KAPPA_Y", float, CFG.kappa_y)
CFG.D = _env_override("VEM_DCM_D", float, CFG.D)
CFG.dt = _env_override("VEM_DCM_DT", float, CFG.dt)
CFG.T_end = _env_override("VEM_DCM_TEND", float, CFG.T_end)
CFG.epochs_init = _env_override("VEM_DCM_EPOCHS_INIT", int, CFG.epochs_init)
CFG.epochs_adv = _env_override("VEM_DCM_EPOCHS_ADV", int, CFG.epochs_adv)
CFG.epochs_sync = _env_override("VEM_DCM_EPOCHS_SYNC", int, CFG.epochs_sync)
CFG.lr_ncm = _env_override("VEM_DCM_LR_NCM", float, CFG.lr_ncm)
CFG.vem_order = _env_override("VEM_DCM_VEM_ORDER", int, CFG.vem_order)
CFG.vem_quad_order = _env_override("VEM_DCM_VEM_Q", int, CFG.vem_quad_order)
CFG.mass_stab_scale = _env_override("VEM_DCM_MASS_STAB", float, CFG.mass_stab_scale)
CFG.vis_every = _env_override("VEM_DCM_VIS_EVERY", int, CFG.vis_every)
CFG.test_grid_n = _env_override("VEM_DCM_TEST_GRID_N", int, CFG.test_grid_n)

CFG.make_interactive_plots = bool(
    int(os.getenv("VEM_DCM_INTERACTIVE", "1" if CFG.make_interactive_plots else "0"))
)
CFG.plot_test_generalization = bool(
    int(os.getenv("VEM_DCM_PLOT_TEST", "1" if CFG.plot_test_generalization else "0"))
)


# ============================================================
# 2. Reproducibility and device
# ============================================================
def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(CFG.seed)
device = torch.device(CFG.device)
print(f"Using device: {device}")


# ============================================================
# 3. Manufactured solution
# ============================================================
L = CFG.L
N = CFG.N
h = L / (N - 1)
ax = CFG.kappa_x / CFG.mu
ay = CFG.kappa_y / CFG.mu
num_steps = int(round(CFG.T_end / CFG.dt))

# Scale pressure amplitude to keep Darcy velocity O(1) under strong anisotropy.
p_amp = L / (math.pi * max(ax, ay))


def exact_p_np(x, y):
    return p_amp * np.sin(np.pi * x / L) * np.sin(np.pi * y / L)


def exact_u_np(x, y):
    return -(ax) * p_amp * (np.pi / L) * np.cos(np.pi * x / L) * np.sin(np.pi * y / L)


def exact_v_np(x, y):
    return -(ay) * p_amp * (np.pi / L) * np.sin(np.pi * x / L) * np.cos(np.pi * y / L)


def exact_c_np(t, x, y):
    return np.exp(-t) * np.cos(np.pi * x / L) * np.cos(np.pi * y / L) + 2.0


def exact_p_torch(x, y):
    return p_amp * torch.sin(torch.pi * x / L) * torch.sin(torch.pi * y / L)


def exact_u_torch(x, y):
    return -(ax) * p_amp * (torch.pi / L) * torch.cos(torch.pi * x / L) * torch.sin(torch.pi * y / L)


def exact_v_torch(x, y):
    return -(ay) * p_amp * (torch.pi / L) * torch.sin(torch.pi * x / L) * torch.cos(torch.pi * y / L)


def exact_c_torch(t, x, y):
    if not torch.is_tensor(t):
        t = torch.tensor(t, dtype=torch.float32, device=x.device)
    return torch.exp(-t) * torch.cos(torch.pi * x / L) * torch.cos(torch.pi * y / L) + 2.0


def source_g_np(x, y):
    """Darcy pressure source: -div((K / mu) grad p) = g."""
    return p_amp * (np.pi / L) ** 2 * (ax + ay) * np.sin(np.pi * x / L) * np.sin(np.pi * y / L)


def source_S_np(t, x, y):
    """
    Concentration source satisfying
        c_t + u c_x + v c_y - D Delta c = S,
    where u, v are the exact Darcy velocities.
    """
    exp_term = np.exp(-t)
    cosx = np.cos(np.pi * x / L)
    cosy = np.cos(np.pi * y / L)
    sinx = np.sin(np.pi * x / L)
    siny = np.sin(np.pi * y / L)

    c_t = -exp_term * cosx * cosy
    c_x = -(np.pi / L) * exp_term * sinx * cosy
    c_y = -(np.pi / L) * exp_term * cosx * siny
    c_xx = -(np.pi / L) ** 2 * exp_term * cosx * cosy
    c_yy = -(np.pi / L) ** 2 * exp_term * cosx * cosy

    u = exact_u_np(x, y)
    v = exact_v_np(x, y)
    return c_t + u * c_x + v * c_y - CFG.D * (c_xx + c_yy)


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
# 5. 100 x 100 test-set helpers for generalization verification
# ============================================================
def make_coordinate_test_grid(test_grid_n: int, L: float):
    """
    Build a test set using test_grid_n x test_grid_n coordinate points.

    These points are not used as training targets for the neural concentration
    model. They are only used to evaluate generalization.
    """
    x_test = np.linspace(0.0, L, test_grid_n)
    y_test = np.linspace(0.0, L, test_grid_n)
    X_test, Y_test = np.meshgrid(x_test, y_test, indexing="ij")
    pts_test_np = np.stack([X_test.ravel(), Y_test.ravel()], axis=1)
    return X_test, Y_test, x_test, y_test, pts_test_np


def scalar_error_metrics(pred: np.ndarray, exact: np.ndarray):
    """Return MSE, relative L2, MAE and max absolute error."""
    pred = np.asarray(pred, dtype=np.float64)
    exact = np.asarray(exact, dtype=np.float64)
    err = pred - exact
    denom = np.linalg.norm(exact.reshape(-1)) + 1e-30
    return {
        "mse": float(np.mean(err ** 2)),
        "rel_l2": float(np.linalg.norm(err.reshape(-1)) / denom),
        "mae": float(np.mean(np.abs(err))),
        "max_abs": float(np.max(np.abs(err))),
    }


def print_scalar_metrics(prefix: str, metrics: dict):
    print(
        f"{prefix} "
        f"MSE={metrics['mse']:.6e}, "
        f"RelL2={metrics['rel_l2']:.6e}, "
        f"MAE={metrics['mae']:.6e}, "
        f"MaxAbs={metrics['max_abs']:.6e}"
    )


def evaluate_neural_concentration_on_test_grid(
    net: nn.Module,
    pts_test: torch.Tensor,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    t: float,
):
    """
    Evaluate neural concentration c_theta(x, y) on the 100 x 100 test grid.
    """
    was_training = net.training
    net.eval()

    with torch.no_grad():
        c_pred = net(pts_test).detach().cpu().numpy().reshape(X_test.shape)

    c_exact = exact_c_np(t, X_test, Y_test)
    metrics = scalar_error_metrics(c_pred, c_exact)

    if was_training:
        net.train()

    return metrics, c_pred, c_exact


def evaluate_vem_fields_on_test_grid(
    p_grid: np.ndarray,
    u_grid: np.ndarray,
    v_grid: np.ndarray,
    pts_test_np: np.ndarray,
    X_test: np.ndarray,
    Y_test: np.ndarray,
    L: float,
):
    """
    Evaluate VEM pressure and velocity on the same 100 x 100 test coordinates
    using bilinear sampling. This is for reference; the main neural
    generalization metric is concentration c_theta on the test grid.
    """
    p_test = sample_grid_bilinear(p_grid, pts_test_np, L).reshape(X_test.shape)
    u_test = sample_grid_bilinear(u_grid, pts_test_np, L).reshape(X_test.shape)
    v_test = sample_grid_bilinear(v_grid, pts_test_np, L).reshape(X_test.shape)

    p_exact = exact_p_np(X_test, Y_test)
    u_exact = exact_u_np(X_test, Y_test)
    v_exact = exact_v_np(X_test, Y_test)

    p_metrics = scalar_error_metrics(p_test, p_exact)

    vel_num = np.sqrt(
        np.linalg.norm(u_test - u_exact) ** 2
        + np.linalg.norm(v_test - v_exact) ** 2
    )
    vel_den = np.sqrt(
        np.linalg.norm(u_exact) ** 2
        + np.linalg.norm(v_exact) ** 2
    ) + 1e-30

    velocity_rel_l2 = float(vel_num / vel_den)

    return {
        "p_metrics": p_metrics,
        "velocity_rel_l2": velocity_rel_l2,
        "p_test": p_test,
        "u_test": u_test,
        "v_test": v_test,
    }


def plot_test_generalization_result(
    X_test: np.ndarray,
    Y_test: np.ndarray,
    x_test: np.ndarray,
    c_pred_test: np.ndarray,
    c_exact_test: np.ndarray,
    t: float,
    cfg: Config,
):
    """Plot predicted concentration, exact concentration and absolute error on test grid."""
    err = np.abs(c_pred_test - c_exact_test)
    mid_j = X_test.shape[1] // 2

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.5))

    im0 = axes[0].pcolormesh(X_test, Y_test, c_pred_test, shading="auto", cmap="viridis")
    axes[0].set_title(f"Neural c_theta on {cfg.test_grid_n}x{cfg.test_grid_n} test grid")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X_test, Y_test, c_exact_test, shading="auto", cmap="viridis")
    axes[1].set_title(f"Exact c on test grid, t={t:.3f}")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].pcolormesh(X_test, Y_test, err, shading="auto", cmap="magma")
    axes[2].set_title("Absolute test error |c_theta - c|")
    fig.colorbar(im2, ax=axes[2])

    axes[3].plot(x_test, c_pred_test[:, mid_j], label="Neural prediction")
    axes[3].plot(x_test, c_exact_test[:, mid_j], "--", label="Exact")
    axes[3].set_title("Test-grid centerline y = L/2")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    for axx in axes:
        axx.set_xlabel("x")
        axx.set_ylabel("y")

    plt.tight_layout()

    if cfg.make_interactive_plots:
        plt.show()
    else:
        plt.close(fig)


# ============================================================
# 6. VEM matrix assembly for the characteristic diffusion step
# ============================================================
def assemble_vem_mass_matrix(space, mass_stab_scale: float = 1.0) -> csr_matrix:
    """
    Assemble a conforming scalar VEM mass matrix.

    FEALPy's public VEM module exposes diffusion and source integrators in many
    versions. To keep the script self-contained, the mass matrix is assembled
    directly from FEALPy VEM projection matrices:

        M_K = PI0_K^T SM_K PI0_K + alpha |K| stab_K.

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

        a(c, v) = integral D(u) grad(c) · grad(v) dx.

    The coefficient D(u) is represented as a cellwise constant. If None,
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


def apply_dirichlet_bc_scipy(
    A: csr_matrix,
    b: np.ndarray,
    boundary_dof: np.ndarray,
    g_dof: np.ndarray,
) -> Tuple[csr_matrix, np.ndarray]:
    """
    Apply Dirichlet boundary conditions to a SciPy sparse linear system.

    The operation corresponds to eliminating boundary columns and rows while
    keeping identity rows for boundary dofs.
    """
    A = A.tocsr()
    b = np.asarray(b, dtype=np.float64).copy()
    boundary_dof = np.asarray(boundary_dof, dtype=bool)
    g_dof = np.asarray(g_dof, dtype=np.float64).reshape(-1)

    bd_idx = np.where(boundary_dof)[0]
    if bd_idx.size == 0:
        return A, b

    b -= A[:, bd_idx] @ g_dof[bd_idx]

    A = A.tolil()
    A[bd_idx, :] = 0.0
    A[:, bd_idx] = 0.0
    A[bd_idx, bd_idx] = 1.0
    b[bd_idx] = g_dof[bd_idx]
    return A.tocsr(), b


class VEMCharacteristicDiffusionSolver:
    """
    Time-difference + VEM solver for the characteristic-transformed equation:

        (c^{n+1} - c_char^n) / dt - div(D(u) grad c^{n+1}) = f^{n+1}.

    Weak form after VEM discretization:

        (M + dt K) C^{n+1} = M C_char + dt F^{n+1}.
    """

    def __init__(
        self,
        space,
        dt: float,
        L: float,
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
        self.u_grid = u_grid
        self.v_grid = v_grid
        self.diffusion_func = diffusion_func
        self.source_quad_order = source_quad_order

        self.points = dof_points(space)
        self.boundary_dof = to_numpy(space.is_boundary_dof()).astype(bool)

        self.u_dof = sample_grid_bilinear(u_grid, self.points, L)
        self.v_dof = sample_grid_bilinear(v_grid, self.points, L)

        cell_bc = get_cell_barycenters(self.mesh)
        u_cell = sample_grid_bilinear(u_grid, cell_bc, L)
        v_cell = sample_grid_bilinear(v_grid, cell_bc, L)
        cell_diffusion = diffusion_func(cell_bc, u_cell, v_cell)

        print("Assembling VEM mass matrix for concentration...")
        self.M = assemble_vem_mass_matrix(space, mass_stab_scale=mass_stab_scale)

        print("Assembling VEM diffusion matrix for concentration...")
        self.K = assemble_vem_diffusion_matrix(space, cell_diffusion=cell_diffusion)

        self.A_base = self.M + dt * self.K

    def departure_points(self):
        """
        Compute characteristic departure points with a fourth-order Runge-Kutta
        method for the backward characteristic ODE

            dX / dτ = -u(X),    X(0) = x^{n+1},    τ in [0, dt].

        The velocity field is sampled from the Darcy grid by bilinear
        interpolation at each RK stage.
        """
        x0 = self.points.copy()
        dt = self.dt

        def velocity_at(points):
            pts = np.asarray(points, dtype=np.float64)
            u = sample_grid_bilinear(self.u_grid, pts, self.L)
            v = sample_grid_bilinear(self.v_grid, pts, self.L)
            return np.stack([u, v], axis=1)

        k1 = velocity_at(x0)
        k2 = velocity_at(x0 - 0.5 * dt * k1)
        k3 = velocity_at(x0 - 0.5 * dt * k2)
        k4 = velocity_at(x0 - dt * k3)

        dep = x0 - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def step(
        self,
        c_char_dof: np.ndarray,
        source_fun: Callable[[np.ndarray], np.ndarray],
        dirichlet_fun: Callable[[np.ndarray], np.ndarray],
    ) -> np.ndarray:
        F = assemble_vem_source_vector(self.space, source_fun, q=self.source_quad_order)
        rhs = self.M @ c_char_dof.reshape(-1) + self.dt * F

        g_dof = dirichlet_fun(self.points).reshape(-1)
        A, rhs = apply_dirichlet_bc_scipy(self.A_base, rhs, self.boundary_dof, g_dof)
        return spsolve(A, rhs)


# ============================================================
# 7. Darcy solver by transformed-domain VEM
# ============================================================
def solve_darcy_by_transformed_vem(cfg: Config):
    print("\n[Stage 1] Solving Darcy pressure by FEALPy conforming VEM...")

    sx = math.sqrt(ax)
    sy = math.sqrt(ay)
    Lx_t = cfg.L / sx
    Ly_t = cfg.L / sy

    def q_exact_on_transformed(points):
        xi = points[..., 0]
        eta = points[..., 1]
        x = sx * xi
        y = sy * eta
        return exact_p_np(x, y)

    def rhs_on_transformed(points):
        xi = points[..., 0]
        eta = points[..., 1]
        x = sx * xi
        y = sy * eta
        return source_g_np(x, y)

    mesh_t = make_polygon_mesh_from_box(
        box=[0.0, Lx_t, 0.0, Ly_t],
        nx=cfg.N - 1,
        ny=cfg.N - 1,
    )
    space_t = ConformingScalarVESpace2d(mesh_t, p=cfg.vem_order)

    bform = BilinearForm(space_t)
    bform.add_integrator(ScalarDiffusionIntegrator(coef=1.0, q=cfg.vem_quad_order))
    A_vem = bform.assembly()

    lform = LinearForm(space_t)
    lform.add_integrator(ScalarSourceIntegrator(rhs_on_transformed, q=cfg.vem_quad_order))
    F_vem = lform.assembly()

    A_vem, F_vem = DirichletBC(space_t, q_exact_on_transformed).apply(A_vem, F_vem)

    uh_t = space_t.function()
    uh_t[:] = fealpy_spsolve(A_vem, F_vem, "scipy")

    node_t = get_mesh_nodes(mesh_t)
    uh_np = to_numpy(uh_t).reshape(-1)

    # For p=1, VEM dofs are mesh nodes. This script is written for p=1 output grids.
    if cfg.vem_order != 1:
        raise NotImplementedError(
            "This full-grid visualization and neural synchronization script currently assumes vem_order=1."
        )

    p_exact_node = q_exact_on_transformed(node_t)
    p_rel_err = np.linalg.norm(uh_np - p_exact_node) / np.linalg.norm(p_exact_node)
    print(f"VEM pressure relative nodal L2 error: {p_rel_err:.4e}")

    xt_vals = np.unique(np.round(node_t[:, 0], 12))
    yt_vals = np.unique(np.round(node_t[:, 1], 12))
    assert len(xt_vals) == cfg.N and len(yt_vals) == cfg.N, "VEM nodes do not match target grid."

    p_grid = np.zeros((cfg.N, cfg.N), dtype=np.float64)
    for idx, (xi, eta) in enumerate(node_t):
        i = int(np.argmin(np.abs(xt_vals - xi)))
        j = int(np.argmin(np.abs(yt_vals - eta)))
        p_grid[i, j] = uh_np[idx]

    x = np.linspace(0.0, cfg.L, cfg.N)
    y = np.linspace(0.0, cfg.L, cfg.N)
    X, Y = np.meshgrid(x, y, indexing="ij")

    h_xi = xt_vals[1] - xt_vals[0]
    h_eta = yt_vals[1] - yt_vals[0]
    q_xi, q_eta = np.gradient(p_grid, h_xi, h_eta, edge_order=2)

    u_grid = -sx * q_xi
    v_grid = -sy * q_eta
    speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)

    u_exact_grid = exact_u_np(X, Y)
    v_exact_grid = exact_v_np(X, Y)
    vel_rel_err = np.sqrt(
        np.linalg.norm(u_grid - u_exact_grid) ** 2
        + np.linalg.norm(v_grid - v_exact_grid) ** 2
    ) / np.sqrt(
        np.linalg.norm(u_exact_grid) ** 2 + np.linalg.norm(v_exact_grid) ** 2
    )
    print(f"VEM velocity relative L2 error: {vel_rel_err:.4e}")

    return {
        "mesh_t": mesh_t,
        "space_t": space_t,
        "p_grid": p_grid,
        "u_grid": u_grid,
        "v_grid": v_grid,
        "speed_grid": speed_grid,
        "X": X,
        "Y": Y,
        "x": x,
        "y": y,
        "u_exact_grid": u_exact_grid,
        "v_exact_grid": v_exact_grid,
    }


# ============================================================
# 8. Neural characteristic model
# ============================================================
class NCMNet(nn.Module):
    """Fully connected neural field for concentration c(x, y)."""

    def __init__(self, width=128, depth=4):
        super().__init__()
        layers = [nn.Linear(2, width), nn.Tanh()]
        for _ in range(depth - 2):
            layers += [nn.Linear(width, width), nn.Tanh()]
        layers += [nn.Linear(width, 1)]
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


# ============================================================
# 9. Visualization
# ============================================================
def save_snapshot(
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
    p_exact = exact_p_np(X, Y)
    c_exact = exact_c_np(current_time, X, Y)
    mid_j = N // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    im0 = axes[0, 0].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0, 0].set_title(f"Pressure p_h (Darcy VEM), t={current_time:.3f}")
    fig.colorbar(im0, ax=axes[0, 0])

    axes[0, 1].plot(x, p_grid[:, mid_j], label="VEM pressure")
    axes[0, 1].plot(x, p_exact[:, mid_j], "--", label="Exact pressure")
    axes[0, 1].set_title("Pressure centerline y = L/2")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)

    skip = max(1, N // 24)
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

    im2 = axes[1, 1].pcolormesh(X, Y, c_grid, shading="auto", cmap="viridis")
    axes[1, 1].set_title(f"Concentration c_h, t={current_time:.3f}")
    fig.colorbar(im2, ax=axes[1, 1])

    axes[1, 2].plot(x, c_grid[:, mid_j], label="Predicted concentration")
    axes[1, 2].plot(x, c_exact[:, mid_j], "--", label="Exact concentration")
    axes[1, 2].set_title("Concentration centerline y = L/2")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    for axx in axes.ravel():
        axx.set_xlabel("x")
        axx.set_ylabel("y")

    plt.tight_layout()


# ============================================================
# 10. Main program
# ============================================================
def main(cfg: Config):
    darcy = solve_darcy_by_transformed_vem(cfg)
    p_grid = darcy["p_grid"]
    u_grid = darcy["u_grid"]
    v_grid = darcy["v_grid"]
    speed_grid = darcy["speed_grid"]
    X = darcy["X"]
    Y = darcy["Y"]
    x = darcy["x"]
    y = darcy["y"]
    u_exact_grid = darcy["u_exact_grid"]
    v_exact_grid = darcy["v_exact_grid"]

    print("\n[Stage 2] Building physical-domain VEM space for concentration...")
    mesh_c = make_polygon_mesh_from_box(
        box=[0.0, cfg.L, 0.0, cfg.L],
        nx=cfg.N - 1,
        ny=cfg.N - 1,
    )
    space_c = ConformingScalarVESpace2d(mesh_c, p=cfg.vem_order)
    c_dof_pts = dof_points(space_c)

    # D(u) model. Replace this function if a nonlinear velocity-dependent diffusion is required.
    def diffusion_func(points, u, v):
        return cfg.D * np.ones(points.shape[0], dtype=float)

    vem_c_solver = VEMCharacteristicDiffusionSolver(
        space=space_c,
        dt=cfg.dt,
        L=cfg.L,
        u_grid=u_grid,
        v_grid=v_grid,
        diffusion_func=diffusion_func,
        mass_stab_scale=cfg.mass_stab_scale,
        source_quad_order=cfg.vem_quad_order,
    )

    print("\n[Stage 3] Preparing neural characteristic representation...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)
    pts_grid = torch.tensor(pts_grid_np, dtype=torch.float32, device=device)
    pts_dof = torch.tensor(c_dof_pts, dtype=torch.float32, device=device)

    # New: build 100 x 100 test-grid coordinates for generalization verification.
    X_test, Y_test, x_test, y_test, pts_test_np = make_coordinate_test_grid(
        test_grid_n=cfg.test_grid_n,
        L=cfg.L,
    )
    pts_test = torch.tensor(pts_test_np, dtype=torch.float32, device=device)

    print(
        f"Generalization test set: {cfg.test_grid_n} x {cfg.test_grid_n} "
        f"= {cfg.test_grid_n ** 2} coordinate points."
    )
    if cfg.test_grid_n == cfg.N:
        print(
            "Warning: test_grid_n equals training/VEM grid N. "
            "For a stricter generalization test, use a test_grid_n different from N."
        )

    net_c = NCMNet().to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=cfg.lr_ncm)

    print("\n[Stage 4] Pretraining neural concentration field at t = 0...")
    C0_dof_np = exact_c_np(0.0, c_dof_pts[:, 0], c_dof_pts[:, 1]).reshape(-1, 1)
    C0_dof_torch = torch.tensor(C0_dof_np, dtype=torch.float32, device=device)

    train_to_values(
        net=net_c,
        optimizer=optimizer_c,
        x_train=pts_dof,
        y_train=C0_dof_torch,
        epochs=cfg.epochs_init,
        desc="NCM init",
    )

    # New: test generalization after initial pretraining.
    init_test_metrics, c0_test_pred, c0_test_exact = evaluate_neural_concentration_on_test_grid(
        net=net_c,
        pts_test=pts_test,
        X_test=X_test,
        Y_test=Y_test,
        t=0.0,
    )
    print_scalar_metrics("[Generalization test after init, t=0]", init_test_metrics)

    with torch.no_grad():
        c0_grid = net_c(pts_grid).detach().cpu().numpy().reshape(cfg.N, cfg.N)

    save_snapshot(0, 0.0, p_grid, u_grid, v_grid, c0_grid, X, Y, x)

    print("\n[Stage 5] Time stepping: DCM characteristic tracing + VEM diffusion solve...")
    C_prev_dof = C0_dof_np.reshape(-1)
    C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)

    main_bar = tqdm(range(1, num_steps + 1), desc="Time stepping", ncols=125)

    for step in main_bar:
        current_time = step * cfg.dt

        # A. Deep characteristic tracing.
        # Use a frozen copy only for clarity. One may replace it with detached target evaluation.
        net_c_prev = copy.deepcopy(net_c).to(device)
        net_c_prev.eval()
        for p in net_c_prev.parameters():
            p.requires_grad = False

        dep_np = vem_c_solver.departure_points()
        dep_torch = torch.tensor(dep_np, dtype=torch.float32, device=device)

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

        # B. Time-difference + VEM solve for the characteristic-transformed equation.
        def source_current(points, t=current_time):
            return source_S_np(t, points[..., 0], points[..., 1])

        def dirichlet_current(points, t=current_time):
            return exact_c_np(t, points[..., 0], points[..., 1])

        C_new_dof = vem_c_solver.step(
            c_char_dof=C_char_dof,
            source_fun=source_current,
            dirichlet_fun=dirichlet_current,
        )

        C_prev_dof = C_new_dof.reshape(-1)
        C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, cfg.N, cfg.L)

        # C. Synchronize the VEM solution back to the neural field.
        C_new_torch = torch.tensor(C_prev_dof.reshape(-1, 1), dtype=torch.float32, device=device)

        loss_sync_value = train_to_values(
            net=net_c,
            optimizer=optimizer_c,
            x_train=pts_dof,
            y_train=C_new_torch,
            epochs=cfg.epochs_sync,
            desc=None,
        )

        if step == 1 or step % max(1, num_steps // 50) == 0 or step == num_steps:
            c_exact_now = exact_c_np(current_time, X, Y)
            c_rel_err_now = np.linalg.norm(C_prev_grid - c_exact_now) / np.linalg.norm(c_exact_now)

            # New: evaluate neural generalization on the 100 x 100 test set.
            test_metrics_now, _, _ = evaluate_neural_concentration_on_test_grid(
                net=net_c,
                pts_test=pts_test,
                X_test=X_test,
                Y_test=Y_test,
                t=current_time,
            )

            main_bar.set_postfix(
                t=f"{current_time:.3f}",
                adv=f"{loss_adv_value:.2e}",
                sync=f"{loss_sync_value:.2e}",
                cL2=f"{c_rel_err_now:.2e}",
                testL2=f"{test_metrics_now['rel_l2']:.2e}",
            )

        if step % cfg.vis_every == 0 or step == num_steps:
            save_snapshot(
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

    print("\n[Stage 6] Final error report...")
    P_exact_np = exact_p_np(X, Y)
    C_exact_np = exact_c_np(cfg.T_end, X, Y)

    pressure_rel_l2 = np.linalg.norm(p_grid - P_exact_np) / np.linalg.norm(P_exact_np)

    velocity_rel_l2 = np.sqrt(
        np.linalg.norm(u_grid - u_exact_grid) ** 2
        + np.linalg.norm(v_grid - v_exact_grid) ** 2
    ) / np.sqrt(
        np.linalg.norm(u_exact_grid) ** 2
        + np.linalg.norm(v_exact_grid) ** 2
    )

    concentration_rel_l2 = np.linalg.norm(C_prev_grid - C_exact_np) / np.linalg.norm(C_exact_np)

    # New: final neural generalization test on 100 x 100 grid coordinates.
    final_test_metrics, C_test_pred, C_test_exact = evaluate_neural_concentration_on_test_grid(
        net=net_c,
        pts_test=pts_test,
        X_test=X_test,
        Y_test=Y_test,
        t=cfg.T_end,
    )

    # Optional reference: VEM p/u/v sampled on the same 100 x 100 test grid.
    vem_test = evaluate_vem_fields_on_test_grid(
        p_grid=p_grid,
        u_grid=u_grid,
        v_grid=v_grid,
        pts_test_np=pts_test_np,
        X_test=X_test,
        Y_test=Y_test,
        L=cfg.L,
    )

    print("=" * 80)
    print("Errors on original VEM / training grid:")
    print(f"Final relative L2 error of pressure      p : {pressure_rel_l2:.6e}")
    print(f"Final relative L2 error of velocity   (u,v): {velocity_rel_l2:.6e}")
    print(f"Final relative L2 error of concentration c : {concentration_rel_l2:.6e}")
    print("-" * 80)
    print(f"Errors on {cfg.test_grid_n} x {cfg.test_grid_n} coordinate test set:")
    print_scalar_metrics("Neural concentration c_theta test error:", final_test_metrics)
    print_scalar_metrics("Sampled VEM pressure p_h test error:    ", vem_test["p_metrics"])
    print(f"Sampled VEM velocity (u_h,v_h) test RelL2: {vem_test['velocity_rel_l2']:.6e}")
    print("=" * 80)

    fig, axes = plt.subplots(1, 4, figsize=(22, 4.5))

    im0 = axes[0].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0].set_title("VEM Pressure p_h")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].pcolormesh(X, Y, speed_grid, shading="auto", cmap="viridis")
    axes[1].set_title("Velocity magnitude |u_h|")
    fig.colorbar(im1, ax=axes[1])

    im2 = axes[2].pcolormesh(X, Y, C_prev_grid, shading="auto", cmap="viridis")
    axes[2].set_title(f"Predicted concentration c_h(T={cfg.T_end:.3f})")
    fig.colorbar(im2, ax=axes[2])

    im3 = axes[3].pcolormesh(X, Y, np.abs(C_prev_grid - C_exact_np), shading="auto", cmap="magma")
    axes[3].set_title("Absolute error of concentration on VEM grid")
    fig.colorbar(im3, ax=axes[3])

    for axx in axes:
        axx.set_xlabel("x")
        axx.set_ylabel("y")

    plt.tight_layout()

    if cfg.make_interactive_plots:
        plt.show()
    else:
        plt.close(fig)

    # New: plot generalization result on the 100 x 100 test grid.
    if cfg.plot_test_generalization:
        plot_test_generalization_result(
            X_test=X_test,
            Y_test=Y_test,
            x_test=x_test,
            c_pred_test=C_test_pred,
            c_exact_test=C_test_exact,
            t=cfg.T_end,
            cfg=cfg,
        )


if __name__ == "__main__":
    main(CFG)