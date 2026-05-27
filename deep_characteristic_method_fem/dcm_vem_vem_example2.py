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
from scipy.sparse import lil_matrix, csr_matrix, bmat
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
    phi: float = 0.2
    kappa: float = 1.0
    d_m: float = 1e-2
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
    epochs_init: int = 80000
    epochs_adv: int = 70000
    epochs_sync: int = 1000
    lr_ncm: float = 2e-4

    # VEM parameters
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # Output
    vis_every: int = 40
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
CFG.vem_order = _env_override("VEM_DCM_VEM_ORDER", int, CFG.vem_order)
CFG.vem_quad_order = _env_override("VEM_DCM_VEM_Q", int, CFG.vem_quad_order)
CFG.mass_stab_scale = _env_override("VEM_DCM_MASS_STAB", float, CFG.mass_stab_scale)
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


set_seed(CFG.seed)
device = torch.device(CFG.device)
print(f"Using device: {device}")

# ============================================================
# 3. Smooth double-well miscible displacement data
# ============================================================
L = CFG.L
N = CFG.N
h = L / (N - 1)
num_steps = int(round(CFG.T_end / CFG.dt))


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


def mobility_np(c):
    return CFG.kappa / mu_np(c)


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


class DarcyNeumannVEMSolver:
    """
    VEM solver for the pressure equation in the miscible displacement example:

        -div(lambda(c) grad p) = q_I - q_P,
        lambda(c) = K / mu(c),
        lambda grad p · n = 0,
        integral p dx = 0.

    The Neumann nullspace is fixed by a one-constraint saddle-point system.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.mesh = make_polygon_mesh_from_box(
            box=[0.0, cfg.L, 0.0, cfg.L],
            nx=cfg.N - 1,
            ny=cfg.N - 1,
        )
        self.space = ConformingScalarVESpace2d(self.mesh, p=cfg.vem_order)
        if cfg.vem_order != 1:
            raise NotImplementedError(
                "This full-grid visualization and neural synchronization script currently assumes vem_order=1."
            )

        self.points = dof_points(self.space)
        self.cell_bc = get_cell_barycenters(self.mesh)
        self.mean_vec = assemble_vem_source_vector(
            self.space,
            lambda points: np.ones(points.shape[:-1], dtype=float),
            q=cfg.vem_quad_order,
        )
        self.source_vec = assemble_vem_source_vector(
            self.space,
            q_total_np,
            q=cfg.vem_quad_order,
        )

    def solve(self, c_grid: np.ndarray):
        c_cell = sample_grid_bilinear(c_grid, self.cell_bc, self.cfg.L)
        c_cell = np.clip(c_cell, 0.0, 1.0)
        lambda_cell = mobility_np(c_cell)

        A = assemble_vem_diffusion_matrix(self.space, cell_diffusion=lambda_cell)
        m_col = csr_matrix(self.mean_vec.reshape(-1, 1))
        m_row = csr_matrix(self.mean_vec.reshape(1, -1))
        A_aug = bmat([[A, m_col], [m_row, None]], format="csr")
        rhs_aug = np.concatenate([self.source_vec, np.array([0.0])])
        sol_aug = spsolve(A_aug, rhs_aug)
        p_dof = sol_aug[:-1]

        p_grid = grid_values_from_points(self.points, p_dof, self.cfg.N, self.cfg.L)
        x = np.linspace(0.0, self.cfg.L, self.cfg.N)
        y = np.linspace(0.0, self.cfg.L, self.cfg.N)
        X, Y = np.meshgrid(x, y, indexing="ij")

        hx = self.cfg.L / (self.cfg.N - 1)
        dpdx, dpdy = np.gradient(p_grid, hx, hx, edge_order=2)
        lambda_grid = mobility_np(np.clip(c_grid, 0.0, 1.0))
        u_grid = -lambda_grid * dpdx
        v_grid = -lambda_grid * dpdy

        # Enforce the no-flow condition on the structured velocity grid used by
        # characteristic tracing and plotting.
        u_grid[0, :] = 0.0
        u_grid[-1, :] = 0.0
        v_grid[:, 0] = 0.0
        v_grid[:, -1] = 0.0

        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)
        return {
            "p_grid": p_grid,
            "u_grid": u_grid,
            "v_grid": v_grid,
            "speed_grid": speed_grid,
            "X": X,
            "Y": Y,
            "x": x,
            "y": y,
        }


class VEMCharacteristicDiffusionSolver:
    """
    Time-difference + VEM solver for the characteristic-transformed equation:

        phi (c^{n+1} - c_char^n) / dt
        - div(d_m grad c^{n+1}) = f^{n+1}.

    The characteristic velocity for

        phi c_t + u · grad c

    is u / phi. The departure points are computed by RK4.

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

            dX / dτ = -u(X) / phi,    X(0) = x^{n+1},    τ in [0, dt].

        The Darcy velocity field is sampled from the grid by bilinear
        interpolation at each RK stage.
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
# 6. Neural characteristic model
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
    pts_t = torch.tensor(pts, dtype=torch.float32, device=device)
    with torch.no_grad():
        vals = net(pts_t).detach().cpu().numpy().reshape(shape)
    return vals


# ============================================================
# 7. Visualization
# ============================================================
if CFG.make_interactive_plots:
    plt.ion()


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
    mid_j = N // 2

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    im0 = axes[0, 0].pcolormesh(X, Y, p_grid, shading="auto", cmap="coolwarm")
    axes[0, 0].set_title(f"Pressure p_h, t={current_time:.3f}")
    axes[0, 0].plot(CFG.inj_x, CFG.inj_y, "ko", markersize=5, label="Injector")
    axes[0, 0].plot(CFG.prod_x, CFG.prod_y, "ks", markersize=5, label="Producer")
    axes[0, 0].legend(loc="best")
    fig.colorbar(im0, ax=axes[0, 0])

    axes[0, 1].contour(X, Y, p_grid, levels=20)
    axes[0, 1].set_title("Pressure contours")
    axes[0, 1].set_aspect("equal")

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
    if CFG.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)


# ============================================================
# 8. Main program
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

    print("\n[Stage 4] Preparing neural characteristic representation...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)
    pts_grid = torch.tensor(pts_grid_np, dtype=torch.float32, device=device)
    pts_dof = torch.tensor(c_dof_pts, dtype=torch.float32, device=device)

    net_c = NCMNet().to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=cfg.lr_ncm)

    print("\n[Stage 5] Pretraining neural concentration field at t = 0, c(x,y,0)=0...")
    C0_dof_np = np.zeros((c_dof_pts.shape[0], 1), dtype=np.float64)
    C0_dof_torch = torch.tensor(C0_dof_np, dtype=torch.float32, device=device)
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
    save_snapshot(0, 0.0, p_grid, u_grid, v_grid, c0_grid, X, Y, x)

    print("\n[Stage 6] Time stepping: Darcy update + RK4 DCM characteristic tracing + VEM diffusion solve...")
    main_bar = tqdm(range(1, num_steps + 1), desc="Time stepping", ncols=125)

    for step in main_bar:
        current_time = step * cfg.dt

        # A. Update Darcy pressure and velocity using the latest concentration.
        darcy = darcy_solver.solve(C_prev_grid)
        p_grid = darcy["p_grid"]
        u_grid = darcy["u_grid"]
        v_grid = darcy["v_grid"]
        speed_grid = darcy["speed_grid"]
        vem_c_solver.update_velocity(u_grid, v_grid)

        # B. Deep RK4 characteristic tracing.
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

        # C. Source term for miscible displacement:
        #       f(c) = (c^I - c) q_I, with c^I = 1.
        # The source is evaluated using the neural characteristic field after
        # the advection step.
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
            mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
            main_bar.set_postfix(
                t=f"{current_time:.3f}",
                adv=f"{loss_adv_value:.2e}",
                sync=f"{loss_sync_value:.2e}",
                cmin=f"{C_prev_grid.min():.2e}",
                cmax=f"{C_prev_grid.max():.2e}",
                mass=f"{mass_c:.3e}",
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

    print("\n[Stage 7] Final diagnostic report for the no-exact-solution example...")
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
    print("=" * 70)
    print(f"Final time                                   : {cfg.T_end:.6e}")
    print(f"Pressure range                              : [{p_grid.min():.6e}, {p_grid.max():.6e}]")
    print(f"Velocity magnitude range                    : [{speed_grid.min():.6e}, {speed_grid.max():.6e}]")
    print(f"Concentration range                         : [{C_prev_grid.min():.6e}, {C_prev_grid.max():.6e}]")
    print(f"Porosity-weighted total concentration mass  : {mass_c:.6e}")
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
