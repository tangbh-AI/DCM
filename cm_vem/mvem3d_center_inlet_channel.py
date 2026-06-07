"""
3d_mvem_center_inlet_channel.py

3D mixed-VEM + characteristic method + conforming VEM
for Darcy miscible displacement in a 3D heterogeneous channel.

Solves the 3D Darcy-transport system on [0, L]³:

    K⁻¹ u + ∇p = g_f      in Ω
    ∇·u = f                in Ω
    u·n = g                on ∂Ω
    mean(p) = 0

    φ ∂_t c + u·∇c - ∇·(d_m ∇c) = s

The velocity is computed with a lowest-order mixed VEM (mVEM) on a
structured hexahedral mesh.  The convection term is treated by backward
RK4 characteristic tracing, and the diffusion step uses a linear
conforming VEM on the same polyhedral mesh.

The permeability field is a high-conductivity channel that snakes in 3D:

    k(x,y,z) = max(exp(-dist² / w²), 0.01)
    dist²   = (y - y_c(x))² + (z - z_c(x))²
    y_c(x)  = 0.5 + 0.1 sin(10 x)
    z_c(x)  = 0.5 + 0.08 sin(8 x + π/3)

Flux boundary conditions: smooth 2D-Gaussian inflow on left face (x=0)
and matching outflow on right face (x=L).  Other faces are impermeable.

Dependencies: numpy, scipy, matplotlib.
Uses the DCM model library (model.fem).
"""

from __future__ import annotations

import os
import sys
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

import numpy as np
from scipy.sparse import csr_matrix
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d  # noqa: F401 — registers 3D projection

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"

# --- ensure DCM root is on sys.path ---
_DCM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _DCM_ROOT not in sys.path:
    sys.path.insert(0, _DCM_ROOT)

# --- model library imports ---
from model.fem.vem_core import (
    Array,
    make_hex_mesh_with_face_idx,
    build_mesh_data_3d,
    tri_quad_rule_degree5,
)
from model.fem.mvem_solver import (
    ProblemData,
    DarcyResult3D,
    solve_darcy_mixed_vem_3d,
    projected_velocity_at_cell_centers_3d,
    cell_center_sampler_3d,
    departure_points_rk4_3d,
)
from model.fem.vem_concentration import (
    ScalarVEM3D,
    assemble_scalar_vem_3d,
    nodal_interpolator_3d,
    assemble_scalar_load_3d,
    solve_transport_characteristic_vem_3d,
    left_boundary_nodes_3d,
)

# tqdm fallback
try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []


# ===========================================================================
# 3D channel permeability
# ===========================================================================

def channel_permeability_scalar_3d(pts: Array) -> Array:
    """Scalar permeability for the 3D heterogeneous channel benchmark.

    k(x,y,z) = max(exp(-((y - y_c(x))² + (z - z_c(x))²) / w²), 0.01)

    where y_c and z_c are sinusoidal centerlines.

    Parameters
    ----------
    pts : (n, 3) array
        Spatial coordinates.

    Returns
    -------
    k : (n,) array
    """
    pts = np.atleast_2d(pts)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    y_center = 0.5 + 0.1 * np.sin(10.0 * x)
    z_center = 0.5 + 0.08 * np.sin(8.0 * x + math.pi / 3.0)
    dist2 = (y - y_center) ** 2 + (z - z_center) ** 2
    k = np.exp(-dist2 / (0.1 ** 2))
    return np.maximum(k, 0.01)


# ===========================================================================
# Default 3D channel problem
# ===========================================================================

def default_3d_channel_problem(
    L: float = 1.0,
    inflow_flux: float = 1.0,
    phi: float = 1.0,
    d_m: float = 5e-5,
    inlet_center_y: float = 0.5,
    inlet_center_z: float = 0.5,
    outlet_center_y: float = 0.5,
    outlet_center_z: float = 0.5,
    flux_width: float = 0.085,
    concentration_width: float = 0.045,
    inlet_concentration: float = 1.0,
) -> ProblemData:
    """Build a 3D channel-flow Darcy-transport problem.

    The velocity boundary condition is a narrow 2D Gaussian inflow on the
    left face (x=0) and an equal outflow on the right face (x=L).  The
    injected concentration is a narrow 2D Gaussian on the left face.
    """

    def K_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar_3d(pts)
        out = np.zeros((pts.shape[0], 3, 3), dtype=float)
        out[:, 0, 0] = k
        out[:, 1, 1] = k
        out[:, 2, 2] = k
        return out

    def K_inv_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar_3d(pts)
        out = np.zeros((pts.shape[0], 3, 3), dtype=float)
        out[:, 0, 0] = 1.0 / k
        out[:, 1, 1] = 1.0 / k
        out[:, 2, 2] = 1.0 / k
        return out

    def gaussian_2d(yz: Array, cy: float, cz: float, width: float) -> Array:
        """2D Gaussian on the y-z plane."""
        return np.exp(-((yz[:, 0] - cy) ** 2 + (yz[:, 1] - cz) ** 2) / width ** 2)

    def div_u(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def g_f(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros((pts.shape[0], 3), dtype=float)

    def boundary_flux(pts: Array) -> Array:
        """Localized left-center inflow and right-center outflow (3D).

        Outward-normal convention:
        - left boundary x=0: negative value = inflow
        - right boundary x=L: positive value = outflow
        - other faces: impermeable (zero flux)
        """
        pts = np.atleast_2d(pts)
        x = pts[:, 0]
        yz = pts[:, 1:]  # (n, 2)
        out = np.zeros(pts.shape[0], dtype=float)
        tol = 1e-12 * max(1.0, L)
        left = np.abs(x - 0.0) <= tol
        right = np.abs(x - L) <= tol
        out[left] = -inflow_flux * gaussian_2d(
            yz[left], inlet_center_y, inlet_center_z, flux_width)
        out[right] = inflow_flux * gaussian_2d(
            yz[right], outlet_center_y, outlet_center_z, flux_width)
        return out

    def c_initial(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def c_inlet(pts: Array, t: float) -> Array:
        """Narrow tracer injection on the left face."""
        pts = np.atleast_2d(pts)
        yz = pts[:, 1:]  # (n, 2)
        return inlet_concentration * gaussian_2d(
            yz, inlet_center_y, inlet_center_z, concentration_width)

    def c_source(pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    return ProblemData(
        K_fun, K_inv_fun, div_u, g_f, boundary_flux,
        c_initial, c_inlet, c_source, source_is_zero=True,
        phi=phi, d_m=d_m, L=L,
    )


# ===========================================================================
# 3D visualization helpers
# ===========================================================================

def _mesh_grid_dims(n_nodes: int) -> int:
    """Infer n (elems per direction) from structured node count (n+1)^3."""
    n_float = round(n_nodes ** (1.0 / 3.0) - 1.0)
    n = int(n_float)
    if (n + 1) ** 3 != n_nodes:
        raise ValueError(f"Cannot infer structured grid dims from {n_nodes} nodes")
    return n


def _extract_slice_structured(node, values, n, slice_axis, slice_index):
    """Extract a 2D slice from the structured 3D grid.

    Node ordering: node(i,j,k) = k*npx*npy + j*npx + i  (i=x fastest).

    Parameters
    ----------
    node : (NN, 3) array
    values : (NN,) array
    n : int
        Number of elements per direction.
    slice_axis : {0, 1, 2}
        Axis normal to the slice: 0→yz-plane, 1→xz-plane, 2→xy-plane.
    slice_index : int
        Grid index along slice_axis (0..n).

    Returns
    -------
    X, Y : 2D arrays
        Meshgrid coordinates for the two free axes.
    Z_vals : 2D array
        Values reshaped on the slice.
    """
    npx = npy = npz = n + 1
    NN = npx * npy * npz
    idx_3d = np.arange(NN).reshape(npz, npy, npx)  # [k, j, i]

    if slice_axis == 0:  # yz-plane at fixed i
        idx_slice = idx_3d[:, :, slice_index]  # (npz, npy)
        Y = node[idx_slice.ravel(), 1].reshape(npz, npy)
        X = node[idx_slice.ravel(), 2].reshape(npz, npy)
        Z_vals = values[idx_slice.ravel()].reshape(npz, npy)
    elif slice_axis == 1:  # xz-plane at fixed j
        idx_slice = idx_3d[:, slice_index, :]  # (npz, npx)
        X = node[idx_slice.ravel(), 0].reshape(npz, npx)
        Y = node[idx_slice.ravel(), 2].reshape(npz, npx)
        Z_vals = values[idx_slice.ravel()].reshape(npz, npx)
    else:  # xy-plane at fixed k
        idx_slice = idx_3d[slice_index, :, :]  # (npy, npx)
        X = node[idx_slice.ravel(), 0].reshape(npy, npx)
        Y = node[idx_slice.ravel(), 1].reshape(npy, npx)
        Z_vals = values[idx_slice.ravel()].reshape(npy, npx)
    return X, Y, Z_vals


def plot_concentration_3d(
    mesh,
    C: Array,
    t: float,
    step: int,
    output_dir: str,
    pde: ProblemData,
) -> str:
    """Plot concentration on three orthogonal mid-slices in a single 3D view.

    Shows x=L/2, y=L/2, z=L/2 planes as semi-transparent coloured surfaces
    inside the domain box, giving a volumetric understanding of the
    concentration field.

    Parameters
    ----------
    mesh : MeshData3D
    C : (NN,) array    Nodal concentration.
    t : float          Current simulation time.
    step : int         Time step number.
    output_dir : str   Directory for output images.
    pde : ProblemData

    Returns
    -------
    path : str
    """
    os.makedirs(output_dir, exist_ok=True)
    node = mesh.node
    L = pde.L
    n = _mesh_grid_dims(len(node))
    mid = n // 2

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(projection="3d")

    vmin, vmax = 0.0, 1.0
    alpha = 0.55
    aa = n <= 32  # antialiasing only for smaller meshes

    # --- slice x = L/2 (yz-plane, fixed i=mid) ---
    Y_yz, Z_yz, C_yz = _extract_slice_structured(node, C, n, 0, mid)
    ax.plot_surface(
        np.full_like(Y_yz, L * mid / n), Y_yz, Z_yz,
        facecolors=plt.cm.viridis((C_yz - vmin) / (vmax - vmin + 1e-16)),
        alpha=alpha, shade=False, antialiased=aa, rstride=1, cstride=1,
    )

    # --- slice y = L/2 (xz-plane, fixed j=mid) ---
    X_xz, Z_xz, C_xz = _extract_slice_structured(node, C, n, 1, mid)
    ax.plot_surface(
        X_xz, np.full_like(X_xz, L * mid / n), Z_xz,
        facecolors=plt.cm.viridis((C_xz - vmin) / (vmax - vmin + 1e-16)),
        alpha=alpha, shade=False, antialiased=aa, rstride=1, cstride=1,
    )

    # --- slice z = L/2 (xy-plane, fixed k=mid) ---
    X_xy, Y_xy, C_xy = _extract_slice_structured(node, C, n, 2, mid)
    ax.plot_surface(
        X_xy, Y_xy, np.full_like(X_xy, L * mid / n),
        facecolors=plt.cm.viridis((C_xy - vmin) / (vmax - vmin + 1e-16)),
        alpha=alpha, shade=False, antialiased=aa, rstride=1, cstride=1,
    )

    # --- colorbar ---
    sm = plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(vmin, vmax))
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.08)
    cbar.set_label("concentration")

    # --- wireframe box ---
    corners = np.array([[0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0],
                        [0, 0, L], [L, 0, L], [L, L, L], [0, L, L]])
    edges = [(0, 1), (1, 2), (2, 3), (3, 0),
             (4, 5), (5, 6), (6, 7), (7, 4),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    for i, j in edges:
        ax.plot3D(*zip(corners[i], corners[j]), color="gray", lw=0.6, alpha=0.5)

    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.set_xlim(0, L); ax.set_ylim(0, L); ax.set_zlim(0, L)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=22, azim=-55)
    ax.set_title(f"Concentration 3D, step={step}, t={t:.4f}")

    fig.tight_layout()
    path = os.path.join(output_dir, f"C3d_step_{step:05d}.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_permeability_velocity_3d(
    mesh,
    pde: ProblemData,
    darcy: DarcyResult3D,
    output_dir: str,
) -> str:
    """3D visualisation of permeability field and Darcy velocity.

    Renders the log-permeability on a z=L/2 slice plane in 3D, with a
    few transect slices to reveal the 3D structure of the channel.
    The projected Darcy velocity is shown as 3D quiver arrows together
    with the channel centreline curve.

    Parameters
    ----------
    mesh : MeshData3D
    pde : ProblemData
    darcy : DarcyResult3D
    output_dir : str

    Returns
    -------
    path : str
    """
    os.makedirs(output_dir, exist_ok=True)
    node = mesh.node
    L = pde.L
    n = _mesh_grid_dims(len(node))
    mid = n // 2

    k_node = channel_permeability_scalar_3d(node)
    u_cell = projected_velocity_at_cell_centers_3d(darcy)
    speed = np.linalg.norm(u_cell, axis=1)

    fig = plt.figure(figsize=(14, 6))

    # ---- Subplot 1: log-permeability slices in 3D ----
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")

    log_k = np.log10(np.maximum(k_node, 1e-16))
    vmin_p, vmax_p = -2.0, 0.0
    alpha = 0.5
    aa = n <= 32

    # z mid-slice
    Xz, Yz, Kz = _extract_slice_structured(node, log_k, n, 2, mid)
    ax1.plot_surface(
        Xz, Yz, np.full_like(Xz, L * mid / n),
        facecolors=plt.cm.magma((Kz - vmin_p) / (vmax_p - vmin_p + 1e-16)),
        alpha=alpha, shade=False, antialiased=aa, rstride=1, cstride=1,
    )
    # x mid-slice
    Yx, Zx, Kx = _extract_slice_structured(node, log_k, n, 0, mid)
    ax1.plot_surface(
        np.full_like(Yx, L * mid / n), Yx, Zx,
        facecolors=plt.cm.magma((Kx - vmin_p) / (vmax_p - vmin_p + 1e-16)),
        alpha=alpha, shade=False, antialiased=aa, rstride=1, cstride=1,
    )

    # channel centreline in 3D
    xs = np.linspace(0.0, L, 400)
    y_center = 0.5 + 0.1 * np.sin(10.0 * xs)
    z_center = 0.5 + 0.08 * np.sin(8.0 * xs + math.pi / 3.0)
    ax1.plot3D(xs, y_center, z_center, "c-", lw=1.8, label="channel centre")

    sm1 = plt.cm.ScalarMappable(cmap="magma", norm=plt.Normalize(vmin_p, vmax_p))
    sm1.set_array([])
    cbar1 = fig.colorbar(sm1, ax=ax1, shrink=0.55, pad=0.08)
    cbar1.set_label("log₁₀ k")

    # wireframe box
    corners = np.array([[0, 0, 0], [L, 0, 0], [L, L, 0], [0, L, 0],
                        [0, 0, L], [L, 0, L], [L, L, L], [0, L, L]])
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),(0,4),(1,5),(2,6),(3,7)]
    for i, j in edges:
        ax1.plot3D(*zip(corners[i], corners[j]), color="gray", lw=0.5, alpha=0.4)

    ax1.legend(loc="upper left", frameon=True, fontsize=7)
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("z")
    ax1.set_xlim(0, L); ax1.set_ylim(0, L); ax1.set_zlim(0, L)
    ax1.set_box_aspect((1, 1, 1))
    ax1.view_init(elev=20, azim=-50)
    ax1.set_title("Permeability (log₁₀ k)")

    # ---- Subplot 2: 3D velocity quiver ----
    ax2 = fig.add_subplot(1, 2, 2, projection="3d")

    # Down-sample for clarity: at most ~600 arrows, preferring larger speed
    n_quiver = min(600, len(mesh.centroid))
    if n_quiver > 0:
        top_idx = np.argsort(speed)[-n_quiver * 2:]  # pick from faster half
        keep = np.random.default_rng(42).choice(top_idx, size=n_quiver, replace=False)
        ax2.quiver(
            mesh.centroid[keep, 0], mesh.centroid[keep, 1], mesh.centroid[keep, 2],
            u_cell[keep, 0], u_cell[keep, 1], u_cell[keep, 2],
            length=0.08, normalize=True, color="steelblue",
            alpha=0.65, linewidth=0.3,
        )

    ax2.plot3D(xs, y_center, z_center, "c-", lw=1.8, label="channel centre")

    for i, j in edges:
        ax2.plot3D(*zip(corners[i], corners[j]), color="gray", lw=0.5, alpha=0.4)

    ax2.legend(loc="upper left", frameon=True, fontsize=7)
    ax2.set_xlabel("x"); ax2.set_ylabel("y"); ax2.set_zlabel("z")
    ax2.set_xlim(0, L); ax2.set_ylim(0, L); ax2.set_zlim(0, L)
    ax2.set_box_aspect((1, 1, 1))
    ax2.view_init(elev=20, azim=-50)
    ax2.set_title("Darcy velocity (3D)")

    fig.suptitle("Permeability field and Darcy velocity (3D)", fontsize=12, y=0.98)
    fig.tight_layout()
    path = os.path.join(output_dir, "permeability_velocity_3d.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


# ===========================================================================
# Transport solver (custom visualisation wrapper)
# ===========================================================================

def solve_transport_with_frames(
    mesh,
    pde: ProblemData,
    darcy: DarcyResult3D,
    T_end: float = 0.8,
    dt_cfl: float = 0.4,
    every_vis: int = 10,
    output_dir: str = "outputs_3d_channel/frames",
) -> Dict[str, object]:
    """Solve 3D tracer transport with RK4 characteristics and VEM diffusion.

    Also saves concentration slice images at regular intervals.

    Parameters
    ----------
    mesh : MeshData3D
    pde : ProblemData
    darcy : DarcyResult3D
    T_end : float
    dt_cfl : float
    every_vis : int
    output_dir : str

    Returns
    -------
    result : dict
    """
    from scipy.sparse.linalg import factorized, cg
    from scipy.sparse import diags

    scalar = assemble_scalar_vem_3d(mesh, pde.d_m)
    h_mean = np.mean(mesh.volume) ** (1.0 / 3.0)

    u_cell = projected_velocity_at_cell_centers_3d(darcy)
    # Check for invalid velocity
    if np.any(~np.isfinite(u_cell)):
        print("Warning: NaN/Inf in velocity; using zero velocity for transport.")
        u_cell = np.nan_to_num(u_cell, nan=0.0, posinf=0.0, neginf=0.0)
    speed = np.linalg.norm(u_cell, axis=1)
    umax = float(np.max(speed))
    if umax < 1e-14:
        umax = 1e-14
    dt0 = dt_cfl * h_mean / umax
    dt = 0.01
    nsteps = T_end / dt
    print(f"  Transport: dt={dt:.6e}, nsteps={nsteps}, umax={umax:.4e}")

    vel = cell_center_sampler_3d(mesh, u_cell)
    C = pde.c_initial(mesh.node)
    bd_left = left_boundary_nodes_3d(mesh, pde.L)
    is_dirichlet = np.zeros(mesh.node.shape[0], dtype=bool)
    is_dirichlet[bd_left] = True
    free = ~is_dirichlet

    C[bd_left] = pde.c_inlet(mesh.node[bd_left], 0.0)

    A_mat = pde.phi * scalar.M + dt * scalar.K
    A_ff = A_mat[free][:, free].tocsc()
    A_fd = A_mat[free][:, is_dirichlet].tocsr()

    # Use iterative CG for large systems, direct LU for small ones
    N_free_trans = A_ff.shape[0]
    if N_free_trans <= 50000:
        solve_free = factorized(A_ff)
    else:
        diag_ff = A_ff.diagonal()
        diag_ff[diag_ff == 0] = 1.0
        M_prec = diags(1.0 / diag_ff)
        print(f"  Transport system: {N_free_trans} free DOFs, using CG solver")
        solve_free = factorized(A_ff)  # try LU first; fallback below
        # We keep solve_free as callable; CG used if LU fails
        _cg_prec = M_prec
        _use_cg = False  # will be set True if LU runs out of memory
        _solve_lu = solve_free
        def solve_free(rhs):
            nonlocal _use_cg
            if _use_cg:
                x, info = cg(A_ff, rhs, M=_cg_prec, atol=1e-12, rtol=1e-10, maxiter=1000)
                return x
            try:
                return _solve_lu(rhs)
            except Exception:
                print("  LU solve failed, switching to CG...")
                _use_cg = True
                x, info = cg(A_ff, rhs, M=_cg_prec, atol=1e-12, rtol=1e-10, maxiter=1000)
                return x

    zero_load = np.zeros(mesh.node.shape[0])
    mass_history: List[Tuple[float, float, float]] = []
    frame_paths: List[str] = []

    if every_vis and every_vis > 0:
        frame_paths.append(
            plot_concentration_3d(mesh, C, 0.0, 0, output_dir, pde))

    for n in tqdm(range(1, int(nsteps) + 1), desc="3D Transport"):
        t_np1 = n * dt
        dep = departure_points_rk4_3d(mesh.node, vel, dt, pde.phi, L=pde.L)
        C_old = nodal_interpolator_3d(mesh.node, C)(dep)

        if getattr(pde, "source_is_zero", False):
            F = zero_load
        else:
            F = assemble_scalar_load_3d(
                mesh, lambda pts, tt=t_np1: pde.c_source(pts, tt))

        rhs = pde.phi * (scalar.M @ C_old) + dt * F

        C_new = np.zeros_like(C)
        gD = pde.c_inlet(mesh.node[is_dirichlet], t_np1)
        C_new[is_dirichlet] = gD
        rhs_free = rhs[free] - A_fd @ gD
        C_new[free] = solve_free(rhs_free)
        C = np.clip(C_new, 0.0, 1.0)

        mass = float(np.sum(scalar.M.diagonal() * C))
        mass_history.append((t_np1, mass, float(np.max(C))))

        if every_vis and every_vis > 0 and (n % every_vis == 0 or n == nsteps):
            frame_paths.append(
                plot_concentration_3d(mesh, C, t_np1, n, output_dir, pde))

    return {
        "C": C, "dt": dt, "nsteps": nsteps,
        "u_cell": u_cell, "umax": umax,
        "mass_history": np.asarray(mass_history),
        "frames": frame_paths,
    }


# ===========================================================================
# Experiment driver
# ===========================================================================

def save_summary_csv(output_dir: str, trans: Dict[str, object]) -> str:
    """Write mass history CSV."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "transport_summary_3d.csv")
    mass_history = np.asarray(trans["mass_history"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,total_concentration_mass,max_concentration\n")
        for row in mass_history:
            f.write(f"{row[0]},{row[1]},{row[2]}\n")
    return path


def run_experiment_3d(
    n: int = 16,
    T_end: float = 1.2,
    every_vis: int = 10,
    output_dir: str = "outputs_3d_center_inlet_channel",
    inflow_flux: float = 1.0,
    d_m: float = 1e-4,
    inlet_width: float = 0.35,
    flux_width: float = 0.075,
    dt_cfl: float = 0.4,
):
    """Run one 3D heterogeneous-permeability tracer experiment.

    Parameters
    ----------
    n : int
        Number of hex elements per direction.  Total elements = n³.
        Recommended: n=8 for debugging, n=16 for a reasonable result.
    T_end : float
        Final simulation time.
    every_vis : int
        Save an image every `every_vis` time steps.
    output_dir : str
        Output directory.
    inflow_flux : float
        Magnitude of the prescribed boundary flux.
    d_m : float
        Molecular diffusion coefficient.
    inlet_width : float
        Width of the injected concentration Gaussian.
    flux_width : float
        Width of the boundary flux Gaussian.
    dt_cfl : float
        CFL factor for convective time step.

    Returns
    -------
    mesh, darcy, trans
    """
    os.makedirs(output_dir, exist_ok=True)
    frames_dir = os.path.join(output_dir, "frames")

    # --- problem ---
    pde = default_3d_channel_problem(
        inflow_flux=inflow_flux,
        d_m=d_m,
        concentration_width=inlet_width,
        flux_width=flux_width,
        inlet_center_y=0.5, inlet_center_z=0.5,
        outlet_center_y=0.5, outlet_center_z=0.5,
    )

    # --- mesh ---
    node, elem, faces_of_elem, faces_of_elem_idx = make_hex_mesh_with_face_idx(
        n, n, n, L=pde.L)
    mesh = build_mesh_data_3d(node, elem, faces_of_elem,
                              faces_of_elem_idx=faces_of_elem_idx)
    print(f"3D mesh: {n}×{n}×{n} → {len(mesh.elem)} hex elements, "
          f"{len(mesh.node)} nodes, {len(mesh.face)} global faces")

    # --- Darcy solve ---
    print("Solving 3D Darcy flow with heterogeneous permeability ...")
    darcy = solve_darcy_mixed_vem_3d(mesh, pde, verbose=True)

    pv_path = plot_permeability_velocity_3d(mesh, pde, darcy, output_dir)
    print(f"  permeability/velocity figure : {pv_path}")

    # --- Transport solve ---
    print("Solving 3D tracer transport ...")
    trans = solve_transport_with_frames(
        mesh, pde, darcy, T_end=T_end, dt_cfl=dt_cfl,
        every_vis=every_vis, output_dir=frames_dir,
    )

    csv_path = save_summary_csv(output_dir, trans)

    # --- summary ---
    print("\n" + "=" * 56)
    print("  3D Experiment finished.")
    print("=" * 56)
    print(f"  n per direction       = {n}")
    print(f"  total hex elements    = {n ** 3}")
    print(f"  T_end                 = {T_end}")
    print(f"  dt                    = {trans['dt']:.6e}")
    print(f"  time steps            = {trans['nsteps']}")
    print(f"  max |u_h|             = {trans['umax']:.6e}")
    print(f"  diffusion d_m         = {d_m:.6e}")
    print(f"  concentration width   = {inlet_width:.6e}")
    print(f"  flux width            = {flux_width:.6e}")
    print(f"  K / velocity figure   : {pv_path}")
    print(f"  frames directory      : {frames_dir}")
    print(f"  summary CSV           : {csv_path}")
    return mesh, darcy, trans


# ===========================================================================
# __main__
# ===========================================================================

if __name__ == "__main__":
    # Adjust these parameters as needed.
    #   n=8  : fast test (~a few minutes)
    #   n=16 : moderate resolution
    #   n=32 : fine resolution (needs 8+ GB RAM)
    #   n=64 : very fine resolution (needs 16+ GB RAM)
    n = 64
    run_experiment_3d(
        n=32,
        T_end=1,
        every_vis=max(1, 20 * 64 // n),  # fewer frames for larger n
        inflow_flux=0.05,
        d_m=0.5,
        dt_cfl=0.4,
    )
