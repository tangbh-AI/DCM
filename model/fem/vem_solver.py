"""
Virtual Element Method (VEM) solvers wrapping FEALPy.

.. deprecated::
    The FEALPy-based VEM solvers are now optional.  For pure-Python VEM
    (no FEALPy), use :mod:`model.fem.mvem_solver` and
    :mod:`model.fem.vem_concentration` instead.

Provides clean interfaces for:
- Darcy flow via coordinate-transformed VEM
- Characteristic diffusion via VEM operator splitting

Usage:
    from model.fem import VEMDarcySolver, VEMDiffusionSolver
"""

import math
import warnings
import numpy as np
from scipy.sparse import lil_matrix, csr_matrix
from scipy.sparse.linalg import spsolve
from typing import Callable, Optional, Tuple

try:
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
    _HAS_FEALPY = True
except ImportError:
    _HAS_FEALPY = False
    warnings.warn(
        "FEALPy not installed. VEMDarcySolver and VEMDiffusionSolver "
        "are unavailable. Use model.fem.mvem_solver and "
        "model.fem.vem_concentration for pure-Python VEM instead.",
        ImportWarning,
    )


# ── internal helpers ───────────────────────────────────────────
def _to_numpy(a):
    if isinstance(a, np.ndarray):
        return a
    try:
        import torch
        if torch.is_tensor(a):
            return a.detach().cpu().numpy()
    except ImportError:
        pass
    return np.asarray(a)


def _get_cell_to_dof(space):
    try:
        c2d, loc = space.cell_to_dof()
    except Exception:
        c2d, loc = space.cell2dof, space.cell2dofLocation
    return _to_numpy(c2d).astype(np.int64), _to_numpy(loc).astype(np.int64)


def _split_cell_dofs(space):
    c2d, loc = _get_cell_to_dof(space)
    return np.split(c2d, loc[1:-1])


def _get_mesh_nodes(mesh):
    try:
        return _to_numpy(mesh.entity("node"))
    except Exception:
        return _to_numpy(mesh.node)


def _get_cell_measures(mesh, space=None):
    if space is not None and hasattr(space, "cellmeasure"):
        return _to_numpy(space.cellmeasure).astype(float)
    return _to_numpy(mesh.entity_measure("cell")).astype(float)


def _get_cell_barycenters(mesh):
    try:
        return _to_numpy(mesh.entity_barycenter("cell")).astype(float)
    except Exception:
        nodes = _get_mesh_nodes(mesh)
        cell, loc = mesh.entity("cell")
        cell = _to_numpy(cell).astype(np.int64)
        loc = _to_numpy(loc).astype(np.int64)
        cells = np.split(cell, loc[1:-1])
        return np.array([nodes[c].mean(axis=0) for c in cells])


def _dof_points(space):
    if hasattr(space, "interpolation_points"):
        return _to_numpy(space.interpolation_points()).astype(float)
    return _get_mesh_nodes(space.mesh).astype(float)


def _sample_grid_bilinear(field, points, L: float):
    """Bilinearly sample an N x N grid field at arbitrary points."""
    field = np.asarray(field)
    points = np.asarray(points)
    N = field.shape[0]
    hx = L / (N - 1)
    xp = np.clip(points[:, 0], 0.0, L) / hx
    yp = np.clip(points[:, 1], 0.0, L) / hx
    i0 = np.clip(np.floor(xp).astype(int), 0, N - 2)
    j0 = np.clip(np.floor(yp).astype(int), 0, N - 2)
    i1, j1 = i0 + 1, j0 + 1
    tx, ty = xp - i0, yp - j0
    return (
        (1.0 - tx) * (1.0 - ty) * field[i0, j0]
        + tx * (1.0 - ty) * field[i1, j0]
        + (1.0 - tx) * ty * field[i0, j1]
        + tx * ty * field[i1, j1]
    )


def _grid_values_from_points(points, values, N: int, L: float):
    points, values = np.asarray(points), np.asarray(values).reshape(-1)
    grid = np.zeros((N, N), dtype=float)
    xs, ys = np.linspace(0.0, L, N), np.linspace(0.0, L, N)
    for k, (px, py) in enumerate(points):
        grid[int(np.argmin(np.abs(xs - px))), int(np.argmin(np.abs(ys - py)))] = values[k]
    return grid


def _assemble_vem_mass(space, mass_stab_scale: float = 1.0) -> csr_matrix:
    gdof = space.number_of_global_dofs()
    cdofs_list = _split_cell_dofs(space)
    cell_area = _get_cell_measures(space.mesh, space)
    M = lil_matrix((gdof, gdof), dtype=np.float64)
    for icell, dofs in enumerate(cdofs_list):
        PI0 = _to_numpy(space.PI0[icell]).astype(float)
        SM = _to_numpy(space.SM[icell]).astype(float)
        stab = _to_numpy(space.stab[icell]).astype(float)
        MK = PI0.T @ SM @ PI0
        if mass_stab_scale != 0.0:
            MK += mass_stab_scale * cell_area[icell] * stab
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                M[a_global, b_global] += MK[a_local, b_local]
    return M.tocsr()


def _assemble_vem_diffusion(space, cell_diffusion: Optional[np.ndarray] = None) -> csr_matrix:
    gdof = space.number_of_global_dofs()
    cdofs_list = _split_cell_dofs(space)
    nc = len(cdofs_list)
    if cell_diffusion is None:
        cell_diffusion = np.ones(nc, dtype=float)
    else:
        cell_diffusion = np.asarray(cell_diffusion, dtype=float).reshape(nc)
    K = lil_matrix((gdof, gdof), dtype=np.float64)
    for icell, dofs in enumerate(cdofs_list):
        PI1 = _to_numpy(space.PI1[icell]).astype(float)
        SS = _to_numpy(space.SS[icell]).astype(float)
        stab = _to_numpy(space.stab[icell]).astype(float)
        KK = (PI1.T @ SS @ PI1 + stab) * cell_diffusion[icell]
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                K[a_global, b_global] += KK[a_local, b_local]
    return K.tocsr()


def _apply_dirichlet(A: csr_matrix, b: np.ndarray, boundary_dof: np.ndarray, g_dof: np.ndarray):
    A, b = A.tocsr(), np.asarray(b, dtype=np.float64).copy()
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


# ── public API ─────────────────────────────────────────────────

class VEMDarcySolver:
    """
    Solve anisotropic Darcy flow using coordinate-transformed VEM.

    Transforms:  -div(diag(ax, ay) grad p) = g
    into:       -Delta_{xi,eta} q = g_t

    via:  x = sqrt(ax)*xi,  y = sqrt(ay)*eta

    Usage:
        solver = VEMDarcySolver(L=2.0, N=128, kappa_x=1.0, kappa_y=10000.0, mu=1.0)
        result = solver.solve(p_exact_fn=..., rhs_fn=...)
        # result.p_grid, result.u_grid, result.v_grid
    """

    class Result:
        """Container for Darcy solution."""
        def __init__(self, p_grid, u_grid, v_grid, speed_grid,
                     X, Y, x, y, u_exact=None, v_exact=None, p_rel_err=None, vel_rel_err=None):
            self.p_grid = p_grid
            self.u_grid = u_grid
            self.v_grid = v_grid
            self.speed_grid = speed_grid
            self.X = X
            self.Y = Y
            self.x = x
            self.y = y
            self.u_exact = u_exact
            self.v_exact = v_exact
            self.p_rel_err = p_rel_err
            self.vel_rel_err = vel_rel_err

    def __init__(self, L: float = 2.0, N: int = 128,
                 kappa_x: float = 1.0, kappa_y: float = 1.0, mu: float = 1.0,
                 vem_order: int = 1, vem_quad_order: int = 4):
        if not _HAS_FEALPY:
            raise ImportError("FEALPy is required. Install: pip install fealpy")
        self.L = L
        self.N = N
        self.kappa_x = kappa_x
        self.kappa_y = kappa_y
        self.mu = mu
        self.ax = kappa_x / mu
        self.ay = kappa_y / mu
        self.vem_order = vem_order
        self.vem_quad_order = vem_quad_order
        self._p_amp = L / (math.pi * max(self.ax, self.ay))

    def solve(self,
              p_exact_fn: Callable = None,
              rhs_fn: Callable = None,
              u_exact_fn: Callable = None,
              v_exact_fn: Callable = None) -> 'VEMDarcySolver.Result':
        """
        Solve Darcy flow and return a Result with all fields.

        Args:
            p_exact_fn:  p(x,y) for Dirichlet BC
            rhs_fn:      g(x,y) = -div((K/mu) grad p)
            u_exact_fn:  exact u(x,y) for error reporting
            v_exact_fn:  exact v(x,y) for error reporting

        Returns:
            Result with p_grid, u_grid, v_grid, etc.
        """
        sx, sy = math.sqrt(self.ax), math.sqrt(self.ay)
        Lx_t, Ly_t = self.L / sx, self.L / sy
        N = self.N

        # Transform-domain reference functions
        def q_exact_trans(points):
            x = sx * points[..., 0]; y = sy * points[..., 1]
            return p_exact_fn(x, y) if p_exact_fn else np.zeros(points.shape[0])

        def rhs_trans(points):
            x = sx * points[..., 0]; y = sy * points[..., 1]
            return rhs_fn(x, y) if rhs_fn else np.zeros(points.shape[0])

        # Build mesh and VEM space
        quad_mesh = QuadrangleMesh.from_box(
            box=[0.0, Lx_t, 0.0, Ly_t], nx=N - 1, ny=N - 1)
        poly_mesh = PolygonMesh.from_mesh(quad_mesh)
        space = ConformingScalarVESpace2d(poly_mesh, p=self.vem_order)

        # Assemble stiffness
        bform = BilinearForm(space)
        bform.add_integrator(ScalarDiffusionIntegrator(coef=1.0, q=self.vem_quad_order))
        A = bform.assembly()

        # Assemble RHS
        lform = LinearForm(space)
        lform.add_integrator(ScalarSourceIntegrator(rhs_trans, q=self.vem_quad_order))
        F = lform.assembly()

        A, F = DirichletBC(space, q_exact_trans).apply(A, F)
        uh = space.function()
        uh[:] = fealpy_spsolve(A, F, "scipy")

        # Map back to physical grid
        node_t = _get_mesh_nodes(poly_mesh)
        uh_np = _to_numpy(uh).reshape(-1)
        xt_vals = np.unique(np.round(node_t[:, 0], 12))
        yt_vals = np.unique(np.round(node_t[:, 1], 12))

        p_grid = np.zeros((N, N), dtype=np.float64)
        for idx, (xi, eta) in enumerate(node_t):
            i = int(np.argmin(np.abs(xt_vals - xi)))
            j = int(np.argmin(np.abs(yt_vals - eta)))
            p_grid[i, j] = uh_np[idx]

        # Physical grid
        x = np.linspace(0.0, self.L, N)
        y = np.linspace(0.0, self.L, N)
        X, Y = np.meshgrid(x, y, indexing='ij')

        # Velocity from gradient
        h_xi, h_eta = xt_vals[1] - xt_vals[0], yt_vals[1] - yt_vals[0]
        q_xi, q_eta = np.gradient(p_grid, h_xi, h_eta, edge_order=2)
        u_grid = -sx * q_xi
        v_grid = -sy * q_eta
        speed_grid = np.sqrt(u_grid**2 + v_grid**2)

        # Error
        p_rel_err, vel_rel_err = None, None
        u_exact, v_exact = None, None
        if p_exact_fn is not None:
            p_exact = p_exact_fn(X, Y)
            p_rel_err = float(np.linalg.norm(p_grid - p_exact) / np.linalg.norm(p_exact))
            print(f"VEM pressure relative L2 error: {p_rel_err:.4e}")

        if u_exact_fn is not None and v_exact_fn is not None:
            u_exact = u_exact_fn(X, Y)
            v_exact = v_exact_fn(X, Y)
            vel_rel_err = float(
                np.sqrt(np.linalg.norm(u_grid - u_exact)**2 + np.linalg.norm(v_grid - v_exact)**2)
                / np.sqrt(np.linalg.norm(u_exact)**2 + np.linalg.norm(v_exact)**2)
            )
            print(f"VEM velocity relative L2 error: {vel_rel_err:.4e}")

        return VEMDarcySolver.Result(
            p_grid, u_grid, v_grid, speed_grid,
            X, Y, x, y, u_exact, v_exact, p_rel_err, vel_rel_err,
        )


class VEMDiffusionSolver:
    """
    Characteristic + VEM solver for time-dependent diffusion.

    Solves: (M + dt*K) C^{n+1} = M*C_char + dt*F

    with RK4 backward characteristic tracing for departure points.

    Usage:
        vems = VEMDiffusionSolver(L=2.0, N=128, dt=0.01, D=0.005,
                                  u_grid=..., v_grid=...)
        c_new = vems.step(c_char_dof, source_fn, dirichlet_fn)
        dep_pts = vems.departure_points()
    """

    def __init__(self, L: float, N: int, dt: float, D: float,
                 u_grid: np.ndarray, v_grid: np.ndarray,
                 mass_stab_scale: float = 1.0, quad_order: int = 4):
        if not _HAS_FEALPY:
            raise ImportError("FEALPy is required. Install: pip install fealpy")

        self.L = L
        self.N = N
        self.dt = dt
        self.D = D
        self.u_grid = np.asarray(u_grid)
        self.v_grid = np.asarray(v_grid)

        # Build VEM space on physical domain
        quad_mesh = QuadrangleMesh.from_box(
            box=[0.0, L, 0.0, L], nx=N - 1, ny=N - 1)
        self.mesh = PolygonMesh.from_mesh(quad_mesh)
        self.space = ConformingScalarVESpace2d(self.mesh, p=1)

        self.dof_pts = _dof_points(self.space)
        self.boundary_dof = _to_numpy(self.space.is_boundary_dof()).astype(bool)

        # Cell-wise diffusion coefficient
        cell_bc = _get_cell_barycenters(self.mesh)
        u_cell = _sample_grid_bilinear(u_grid, cell_bc, L)
        v_cell = _sample_grid_bilinear(v_grid, cell_bc, L)
        cell_diffusion = D * np.ones(cell_bc.shape[0], dtype=float)

        print("Assembling VEM mass matrix ...")
        self.M = _assemble_vem_mass(self.space, mass_stab_scale=mass_stab_scale)
        print("Assembling VEM diffusion matrix ...")
        self.K = _assemble_vem_diffusion(self.space, cell_diffusion=cell_diffusion)
        self.A_base = self.M + dt * self.K

    def departure_points(self) -> np.ndarray:
        """RK4 backward characteristic tracing."""
        x0 = self.dof_pts.copy()
        dt = self.dt

        def vel_at(pts):
            pts = np.asarray(pts, dtype=np.float64)
            return np.stack([
                _sample_grid_bilinear(self.u_grid, pts, self.L),
                _sample_grid_bilinear(self.v_grid, pts, self.L),
            ], axis=1)

        k1 = vel_at(x0)
        k2 = vel_at(x0 - 0.5 * dt * k1)
        k3 = vel_at(x0 - 0.5 * dt * k2)
        k4 = vel_at(x0 - dt * k3)
        dep = x0 - (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def step(self, c_char_dof: np.ndarray,
             source_fn: Callable[[np.ndarray], np.ndarray],
             dirichlet_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        """One time step: (M + dt*K) C = M*C_char + dt*F."""
        # Wrap source function to handle arbitrary FEALPy quadrature point shapes
        def _wrapped_src(pts):
            s = pts.shape
            return source_fn(pts.reshape(-1, s[-1])).reshape(s[:-1])

        lform = LinearForm(self.space)
        lform.add_integrator(ScalarSourceIntegrator(_wrapped_src, q=4))
        F = _to_numpy(lform.assembly()).astype(float)

        rhs = self.M @ c_char_dof.reshape(-1) + self.dt * F
        g_dof = dirichlet_fn(self.dof_pts).reshape(-1)
        A, rhs = _apply_dirichlet(self.A_base, rhs, self.boundary_dof, g_dof)
        return spsolve(A, rhs)


def vem_grid_to_dof_values(grid_values: np.ndarray, N: int, L: float,
                           dof_pts: np.ndarray) -> np.ndarray:
    """Map an N x N grid field to DOF locations via bilinear sampling."""
    return _sample_grid_bilinear(grid_values, dof_pts, L)


def vem_dof_to_grid_values(dof_values: np.ndarray, N: int, L: float,
                           dof_pts: np.ndarray) -> np.ndarray:
    """Map DOF values back to an N x N grid."""
    return _grid_values_from_points(dof_pts, dof_values, N, L)
