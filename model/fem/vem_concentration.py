"""
Linear conforming VEM for scalar concentration transport.

Solves:

    φ ∂_t c + u·∇c - ∇·(d_m ∇c) = s

using operator splitting:
  - Convection: backward RK4 characteristic tracing
  - Diffusion: implicit VEM solve

The stiffness follows the standard p=1 VEM H¹ projection.  The mass
matrix is diagonal (vertex-lumped).  No FEALPy dependency.

References
----------
.. [1] A. Cangiani et al., "The conforming virtual element method for
       elliptic and parabolic problems," Math. Models Methods Appl. Sci., 2017.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve, factorized

from .vem_core import Array, MeshData, integral_polygon
from .mvem_solver import (
    DarcyResult,
    cell_center_sampler,
    departure_points_rk4,
    projected_velocity_at_cell_centers,
)


# ---------------------------------------------------------------------------
# Scalar VEM data structure
# ---------------------------------------------------------------------------

@dataclass
class ScalarVEM:
    """
    Mass and stiffness matrices for linear conforming VEM on a polygon mesh.

    Attributes
    ----------
    mesh : MeshData
    M : csr_matrix
        Diagonal (vertex-lumped) mass matrix.
    K : csr_matrix
        VEM stiffness matrix scaled by diffusion coefficient.
    """
    mesh: MeshData
    M: csr_matrix
    K: csr_matrix


# ---------------------------------------------------------------------------
# Assembly
# ---------------------------------------------------------------------------

def assemble_scalar_vem(mesh: MeshData, diffusion: float) -> ScalarVEM:
    """
    Assemble vertex-lumped mass and VEM stiffness on a polygonal mesh.

    Parameters
    ----------
    mesh : MeshData
    diffusion : float
        Diffusion coefficient d_m.

    Returns
    -------
    ScalarVEM
    """
    NN = mesh.node.shape[0]
    Mdiag = np.zeros(NN)
    ii: List[int] = []
    jj: List[int] = []
    ss: List[float] = []

    for iel, ids in enumerate(mesh.elem):
        ids_arr = np.array(ids, dtype=int)
        poly = mesh.node[ids_arr]
        Nv = len(ids)
        xK, yK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        areaK = mesh.area[iel]
        x, y = poly[:, 0], poly[:, 1]
        v1 = np.arange(Nv)
        v2 = np.roll(v1, -1)
        Ne = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])

        D = np.column_stack([np.ones(Nv), (x - xK) / hK, (y - yK) / hK])
        B = np.zeros((3, Nv))
        B[0, :] = 1.0 / Nv

        # Integral of each boundary nodal basis against outward normal
        int_phi_n = np.zeros((Nv, 2))
        for e in range(Nv):
            a = e
            b = (e + 1) % Nv
            int_phi_n[a] += 0.5 * Ne[e]
            int_phi_n[b] += 0.5 * Ne[e]
        B[1, :] = int_phi_n[:, 0] / hK
        B[2, :] = int_phi_n[:, 1] / hK

        G = B @ D
        try:
            Pis = np.linalg.solve(G, B)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(G) @ B

        Pi = D @ Pis
        Ggrad = G.copy()
        Ggrad[0, :] = 0.0
        Ggrad[:, 0] = 0.0
        Acons = Pis.T @ Ggrad @ Pis
        alpha = max(float(np.trace(Acons)) / max(Nv, 1), 1.0)
        Astab = alpha * ((np.eye(Nv) - Pi).T @ (np.eye(Nv) - Pi))
        AK = diffusion * (Acons + Astab)

        for a, ia in enumerate(ids_arr):
            Mdiag[ia] += areaK / Nv
            for b, ib in enumerate(ids_arr):
                ii.append(ia)
                jj.append(ib)
                ss.append(AK[a, b])

    M = csr_matrix(
        (Mdiag, (np.arange(NN), np.arange(NN))), shape=(NN, NN)
    )
    K = coo_matrix((ss, (ii, jj)), shape=(NN, NN)).tocsr()
    return ScalarVEM(mesh, M, K)


def nodal_interpolator(
    node: Array, values: Array
) -> Callable[[Array], Array]:
    """
    Piecewise linear nodal interpolation with nearest-neighbour fallback.

    Parameters
    ----------
    node : ndarray of shape (NN, 2)
        Mesh nodes.
    values : ndarray of shape (NN,)
        Nodal values.

    Returns
    -------
    interp : callable
        Function (n, 2) → (n,).
    """
    vals = np.asarray(values, dtype=float)

    try:
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        if len(node) >= 3:
            lin = LinearNDInterpolator(node, vals, fill_value=np.nan)
            near = NearestNDInterpolator(node, vals)

            def interp(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                out = np.asarray(lin(pts2), dtype=float)
                bad = ~np.isfinite(out)
                if np.any(bad):
                    out[bad] = near(pts2[bad])
                return out

            return interp
    except ImportError:
        pass

    def interp(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - node[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]

    return interp


def assemble_scalar_load(
    mesh: MeshData, source: Callable[[Array], Array]
) -> Array:
    """
    Vertex-lumped load vector from a scalar source term.

    Element integral is distributed equally to vertices.

    Parameters
    ----------
    mesh : MeshData
    source : callable
        Source function s(x, y) → (n,).

    Returns
    -------
    F : ndarray of shape (NN,)
        Load vector.
    """
    F = np.zeros(mesh.node.shape[0])
    for iel, ids in enumerate(mesh.elem):
        poly = mesh.node[np.array(ids, dtype=int)]
        val = float(integral_polygon(lambda pts: source(pts), poly))
        for i in ids:
            F[i] += val / len(ids)
    return F


def left_boundary_nodes(mesh: MeshData, L: float = 1.0) -> Array:
    """
    Indices of nodes on the left boundary x = 0.

    Parameters
    ----------
    mesh : MeshData
    L : float
        Domain size (used for tolerance).

    Returns
    -------
    idx : ndarray of int
    """
    tol = 1e-12 * max(1.0, L)
    return np.where(np.abs(mesh.node[:, 0]) <= tol)[0]


# ---------------------------------------------------------------------------
# Transport solver
# ---------------------------------------------------------------------------

def solve_transport_characteristic_vem(
    mesh: MeshData,
    pde,
    darcy: DarcyResult,
    T_end: float = 0.8,
    dt_cfl: float = 0.4,
    fixed_dt: Optional[float] = None,
    viscosity_update_every: int = 0,
    darcy_update_callback: Optional[Callable] = None,
    point_sources: Optional[
        Dict[Tuple[float, float], Callable[[float, float], float]]
    ] = None,
    output_dir: Optional[str] = None,
    every_vis: int = 0,
) -> Dict[str, object]:
    """
    Tracer transport with RK4 characteristics and scalar VEM diffusion.

    Supports CFL-based or fixed time stepping, viscosity-coupled Darcy
    updates, point sources, and optional frame output.

    Parameters
    ----------
    mesh : MeshData
    pde : ProblemData
        Problem data with c_initial, c_inlet, c_source, phi, d_m, L.
    darcy : DarcyResult
        Darcy solution providing the velocity field.
    T_end : float
        Final simulation time.
    dt_cfl : float
        CFL-like factor for convective time-step selection (ignored if
        fixed_dt is given).
    fixed_dt : float, optional
        If provided, use this fixed time step.
    viscosity_update_every : int
        If > 0, re-solve Darcy every N steps for viscosity coupling.
    darcy_update_callback : callable, optional
        Called as ``darcy_update_callback(C)`` to refresh Darcy velocity.
        Must return (darcy_result, u_cell, vel_interpolator, umax).
    point_sources : dict, optional
        Mapping {(x,y): strength_fn(c_at_source, t) -> float} for
        point source/sink terms in the concentration equation.
    output_dir : str, optional
        Directory for saving concentration frame images.
    every_vis : int
        If > 0, save a frame every N steps.

    Returns
    -------
    result : dict
        Keys: C, dt, nsteps, u_cell, umax, mass_history, frames.
    """
    import os

    from .mvem_solver import find_cell_containing_point

    scalar = assemble_scalar_vem(mesh, pde.d_m)
    NN = mesh.node.shape[0]

    u_cell = projected_velocity_at_cell_centers(darcy)
    speed = np.linalg.norm(u_cell, axis=1)
    umax = max(float(np.max(speed)), 1e-14)
    vel = cell_center_sampler(mesh, u_cell)

    if fixed_dt is not None:
        dt = float(fixed_dt)
        nsteps = max(1, int(math.ceil(T_end / dt)))
    else:
        h = math.sqrt(np.mean(mesh.area))
        dt0 = dt_cfl * h / umax
        nsteps = max(1, int(math.ceil(T_end / dt0)))
        dt = T_end / nsteps

    # Initial concentration
    C = pde.c_initial(mesh.node)

    # Dirichlet BC discovery
    bd_left = left_boundary_nodes(mesh, pde.L)
    has_dirichlet = len(bd_left) > 0
    is_dirichlet = np.zeros(NN, dtype=bool)
    if has_dirichlet:
        is_dirichlet[bd_left] = True
        C[bd_left] = pde.c_inlet(mesh.node[bd_left], 0.0)

    A_mat = pde.phi * scalar.M + dt * scalar.K

    if has_dirichlet:
        free = ~is_dirichlet
        A_ff = A_mat[free][:, free].tocsc()
        A_fd = A_mat[free][:, is_dirichlet].tocsr()
        solve_free = factorized(A_ff)
    else:
        # No-flow: factorise the full matrix
        solve_full = factorized(A_mat.tocsc())

    # Pre-compute point source cell info
    point_source_info = None
    if point_sources is not None:
        point_source_info = []
        for (px, py), strength_fn in point_sources.items():
            src_pt = np.array([px, py])
            src_cell = find_cell_containing_point(mesh, src_pt)
            src_nodes = np.array(mesh.elem[src_cell], dtype=int)
            n_loc = len(src_nodes)
            point_source_info.append(
                (src_pt, src_cell, src_nodes, n_loc, strength_fn)
            )

    zero_load = np.zeros(NN)
    mass_history: List[Tuple[float, float, float]] = []
    frame_paths: List[str] = []

    # Initial frame
    if every_vis > 0 and output_dir is not None:
        # Defer import to avoid circular dependency
        pass  # plot function called below if needed

    for n in range(1, nsteps + 1):
        t_np1 = n * dt
        dep = departure_points_rk4(mesh.node, vel, dt, pde.phi, L=pde.L)
        C_old = nodal_interpolator(mesh.node, C)(dep)

        # Distributed source term
        if getattr(pde, "source_is_zero", False):
            F = zero_load
        else:
            F = assemble_scalar_load(
                mesh, lambda pts, tt=t_np1: pde.c_source(pts, tt)
            )

        rhs = pde.phi * (scalar.M @ C_old) + dt * F

        # Add point source contributions
        if point_source_info is not None:
            for (
                src_pt, src_cell, src_nodes, n_loc, strength_fn
            ) in point_source_info:
                c_at_src = float(
                    nodal_interpolator(mesh.node, C)(
                        src_pt.reshape(1, 2)
                    )[0]
                )
                src_val = strength_fn(c_at_src, t_np1)
                rhs[src_nodes] += dt * src_val / n_loc

        if has_dirichlet:
            C_new = np.zeros_like(C)
            gD = pde.c_inlet(mesh.node[is_dirichlet], t_np1)
            C_new[is_dirichlet] = gD
            rhs_free = rhs[free] - A_fd @ gD
            C_new[free] = solve_free(rhs_free)
        else:
            C_new = solve_full(rhs)

        C = np.clip(C_new, 0.0, 1.0)

        # Viscosity coupling: periodic Darcy update
        if (
            viscosity_update_every > 0
            and darcy_update_callback is not None
            and n % viscosity_update_every == 0
        ):
            darcy, u_cell, vel, umax = darcy_update_callback(C)

        mass = float(np.sum(scalar.M.diagonal() * C))
        mass_history.append((t_np1, mass, float(np.max(C))))

        if (
            every_vis > 0
            and output_dir is not None
            and (n % every_vis == 0 or n == nsteps)
        ):
            try:
                from ..visualization.plot_utils import plot_concentration_frame
                fp = plot_concentration_frame(
                    mesh, C, t_np1, n, output_dir, pde
                )
                frame_paths.append(fp)
            except Exception:
                pass

    return {
        "C": C,
        "dt": dt,
        "nsteps": nsteps,
        "u_cell": u_cell,
        "umax": umax,
        "mass_history": np.asarray(mass_history),
        "frames": frame_paths,
    }


# ---------------------------------------------------------------------------
# Exact-solution error checks
# ---------------------------------------------------------------------------

def darcy_errors(
    mesh: MeshData,
    pde,
    result: DarcyResult,
    u_exact_fn: Optional[Callable[[Array], Array]] = None,
    p_exact_fn: Optional[Callable[[Array], Array]] = None,
) -> Dict[str, float]:
    """
    Compute Darcy velocity and pressure L² errors on cell centroids.

    Parameters
    ----------
    mesh : MeshData
    pde : ProblemData
        Must have u_exact and p_exact attributes.
    result : DarcyResult
    u_exact_fn : callable, optional
        Exact velocity (n, 2) → (n, 2).  Falls back to pde.u_exact.
    p_exact_fn : callable, optional
        Exact pressure (n, 2) → (n,).  Falls back to pde.p_exact.

    Returns
    -------
    errors : dict
        Keys: u_L2_cell, p_L2_cell.
    """
    if u_exact_fn is None:
        u_exact_fn = getattr(pde, "u_exact", None)
    if p_exact_fn is None:
        p_exact_fn = getattr(pde, "p_exact", None)

    u_proj = projected_velocity_at_cell_centers(result)

    errors = {}
    if u_exact_fn is not None:
        u_ex = u_exact_fn(mesh.centroid)
        ue = u_proj - u_ex
        errors["u_L2_cell"] = math.sqrt(
            float(np.sum(mesh.area * np.sum(ue * ue, axis=1)))
        )
    if p_exact_fn is not None:
        p_ex = p_exact_fn(mesh.centroid)
        p_ex = p_ex - np.sum(p_ex * mesh.area) / np.sum(mesh.area)
        pe = result.ph - p_ex
        errors["p_L2_cell"] = math.sqrt(
            float(np.sum(mesh.area * pe * pe))
        )

    return errors


def concentration_error(
    mesh: MeshData,
    scalar: ScalarVEM,
    C: Array,
    C_exact: Array,
) -> Dict[str, float]:
    """
    Compute concentration L² and L∞ errors.

    Parameters
    ----------
    mesh : MeshData
    scalar : ScalarVEM
    C : ndarray of shape (NN,)
        Computed concentration.
    C_exact : ndarray of shape (NN,)
        Exact concentration.

    Returns
    -------
    errors : dict
        Keys: C_L2, C_Linf.
    """
    err = C - C_exact
    L2 = math.sqrt(max(float(err @ (scalar.M @ err)), 0.0))
    Linf = float(np.max(np.abs(err)))
    return {"C_L2": L2, "C_Linf": Linf}


# ============================================================================
# 3D extensions: scalar VEM for concentration
# ============================================================================


@dataclass
class ScalarVEM3D:
    """Mass and stiffness matrices for linear conforming VEM on a 3D polyhedral mesh.

    Attributes
    ----------
    mesh : MeshData3D
    M : csr_matrix
        Diagonal (vertex-lumped) mass matrix.
    K : csr_matrix
        VEM stiffness matrix scaled by diffusion coefficient.
    """
    mesh: object
    M: csr_matrix
    K: csr_matrix


def assemble_scalar_vem_3d(mesh, diffusion: float) -> ScalarVEM3D:
    """
    Assemble vertex-lumped mass and VEM stiffness on a 3D polyhedral mesh.

    Parameters
    ----------
    mesh : MeshData3D
    diffusion : float

    Returns
    -------
    ScalarVEM3D
    """
    from .vem_core import integral_polyhedron, cross3d, polygon_face_normal_area

    NN = mesh.node.shape[0]
    Mdiag = np.zeros(NN)
    ii: List[int] = []
    jj: List[int] = []
    ss: List[float] = []

    for iel, ids in enumerate(mesh.elem):
        ids_arr = np.array(ids, dtype=int)
        Nv = len(ids_arr)
        verts = mesh.node[ids_arr]
        xK, yK, zK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        volK = mesh.volume[iel]

        # Monomial basis of degree ≤ 1: {1, x̂, ŷ, ẑ}
        x = verts[:, 0]; y = verts[:, 1]; z = verts[:, 2]
        D = np.column_stack([
            np.ones(Nv),
            (x - xK) / hK,
            (y - yK) / hK,
            (z - zK) / hK,
        ])  # (Nv, 4)

        # B matrix: consistency from face normal integrals
        B = np.zeros((4, Nv))
        B[0, :] = 1.0 / Nv

        # Face integrals of vertex basis against outward normal
        int_phi_n = np.zeros((Nv, 3))
        face_ids = mesh.elem2face[iel]
        for j, fid in enumerate(face_ids):
            fverts = mesh.faces_of_elem[iel][j]
            fv = np.asarray(fverts, dtype=float)
            nfv = len(fv)
            _, farea, _ = polygon_face_normal_area(fv)

            # Outward face normal (from element perspective)
            ecent = mesh.centroid[iel]
            fcent = mesh.face_centroid[fid]
            outward_dir = fcent - ecent
            fnrm_global = mesh.face_normal[fid]
            if np.dot(fnrm_global, outward_dir) < 0:
                fnrm_global = -fnrm_global

            # Determine vertex indices on this face
            for vi in range(nfv):
                fv_pt = fv[vi]
                dist = np.sum((verts - fv_pt.reshape(1, 3)) ** 2, axis=1)
                idx_match = int(np.argmin(dist))
                int_phi_n[idx_match] += (1.0 / nfv) * farea * fnrm_global

        B[1, :] = int_phi_n[:, 0] / hK
        B[2, :] = int_phi_n[:, 1] / hK
        B[3, :] = int_phi_n[:, 2] / hK

        G = B @ D
        try:
            Pis = np.linalg.solve(G, B)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(G) @ B

        Pi = D @ Pis
        Ggrad = G.copy()
        Ggrad[0, :] = 0.0
        Ggrad[:, 0] = 0.0
        Acons = Pis.T @ Ggrad @ Pis
        alpha = max(float(np.trace(Acons)) / max(Nv, 1), 1.0)
        Astab = alpha * ((np.eye(Nv) - Pi).T @ (np.eye(Nv) - Pi))
        AK = diffusion * (Acons + Astab)

        # Assemble
        for a, ia in enumerate(ids_arr):
            Mdiag[ia] += volK / Nv
            for b, ib in enumerate(ids_arr):
                ii.append(ia)
                jj.append(ib)
                ss.append(AK[a, b])

    M = csr_matrix(
        (Mdiag, (np.arange(NN), np.arange(NN))), shape=(NN, NN)
    )
    K = coo_matrix((ss, (ii, jj)), shape=(NN, NN)).tocsr()
    return ScalarVEM3D(mesh, M, K)


def nodal_interpolator_3d(
    node: Array, values: Array
) -> Callable[[Array], Array]:
    """Piecewise linear nodal interpolation in 3D with nearest-neighbour fallback.

    Parameters
    ----------
    node : ndarray of shape (NN, 3)
    values : ndarray of shape (NN,)

    Returns
    -------
    interp : callable (n, 3) → (n,)
    """
    vals = np.asarray(values, dtype=float)
    NN = len(node)

    # For large meshes, KDTree nearest-neighbour is much faster than
    # LinearNDInterpolator (which builds a 3D Delaunay triangulation).
    if NN > 50000:
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(node)
            def interp(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                _, idx = tree.query(pts2, k=1, workers=-1)
                return vals[idx]
            return interp
        except ImportError:
            pass

    try:
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
        if NN >= 4:
            lin = LinearNDInterpolator(node, vals, fill_value=np.nan)
            near = NearestNDInterpolator(node, vals)

            def interp(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                out = np.asarray(lin(pts2), dtype=float)
                bad = ~np.isfinite(out)
                if np.any(bad):
                    out[bad] = near(pts2[bad])
                return out
            return interp
    except ImportError:
        pass

    def interp(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - node[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]
    return interp


def assemble_scalar_load_3d(
    mesh,   # MeshData3D
    source: Callable[[Array], Array],
) -> Array:
    """Vertex-lumped load vector in 3D.

    Element integral is distributed equally to vertices.
    Returns (NN,) array.
    """
    from .vem_core import integral_polyhedron

    F = np.zeros(mesh.node.shape[0])
    for iel, ids in enumerate(mesh.elem):
        verts = mesh.node[np.array(ids, dtype=int)]
        val = float(integral_polyhedron(lambda pts: source(pts), verts, mesh.faces_of_elem[iel]))
        for i in ids:
            F[i] += val / len(ids)
    return F


def left_boundary_nodes_3d(mesh, L: float = 1.0) -> Array:
    """Indices of nodes on the left boundary x = 0 in 3D.

    Parameters
    ----------
    mesh : MeshData3D
    L : float

    Returns
    -------
    idx : ndarray of int
    """
    tol = 1e-12 * max(1.0, L)
    return np.where(np.abs(mesh.node[:, 0]) <= tol)[0]


def solve_transport_characteristic_vem_3d(
    mesh,       # MeshData3D
    pde,        # ProblemData (3D)
    darcy,      # DarcyResult3D
    T_end: float = 0.8,
    dt_cfl: float = 0.4,
) -> Dict[str, object]:
    """3D tracer transport with RK4 characteristics and scalar VEM diffusion.

    Parameters
    ----------
    mesh : MeshData3D
    pde : ProblemData
    darcy : DarcyResult3D
    T_end : float
    dt_cfl : float

    Returns
    -------
    result : dict
        Keys: C, dt, nsteps, u_cell, umax.
    """
    from .mvem_solver import (
        projected_velocity_at_cell_centers_3d,
        cell_center_sampler_3d,
        departure_points_rk4_3d,
    )

    scalar = assemble_scalar_vem_3d(mesh, pde.d_m)
    h = np.mean(mesh.volume) ** (1.0 / 3.0)

    u_cell = projected_velocity_at_cell_centers_3d(darcy)
    speed = np.linalg.norm(u_cell, axis=1)
    umax = max(float(np.max(speed)), 1e-14)
    dt0 = dt_cfl * h / umax
    nsteps = max(1, int(math.ceil(T_end / dt0)))
    dt_dyn = T_end / nsteps

    # Use a fixed moderate dt for 3D (characteristic method is stable)
    dt = min(dt_dyn, 0.01)
    if dt < dt_dyn:
        nsteps = max(1, int(math.ceil(T_end / dt)))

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
    solve_free = factorized(A_ff)

    zero_load = np.zeros(mesh.node.shape[0])
    mass_history: List[Tuple[float, float, float]] = []

    for n in range(1, nsteps + 1):
        t_np1 = n * dt
        dep = departure_points_rk4_3d(mesh.node, vel, dt, pde.phi, L=pde.L)
        C_old = nodal_interpolator_3d(mesh.node, C)(dep)

        if getattr(pde, "source_is_zero", False):
            F = zero_load
        else:
            F = assemble_scalar_load_3d(
                mesh, lambda pts, tt=t_np1: pde.c_source(pts, tt)
            )

        rhs = pde.phi * (scalar.M @ C_old) + dt * F

        C_new = np.zeros_like(C)
        gD = pde.c_inlet(mesh.node[is_dirichlet], t_np1)
        C_new[is_dirichlet] = gD
        rhs_free = rhs[free] - A_fd @ gD
        C_new[free] = solve_free(rhs_free)
        C = np.clip(C_new, 0.0, 1.0)

        mass = float(np.sum(scalar.M.diagonal() * C))
        mass_history.append((t_np1, mass, float(np.max(C))))

    return {
        "C": C,
        "dt": dt,
        "nsteps": nsteps,
        "u_cell": u_cell,
        "umax": umax,
        "mass_history": np.asarray(mass_history),
    }
