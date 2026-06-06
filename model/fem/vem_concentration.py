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
) -> Dict[str, object]:
    """
    Tracer transport with RK4 characteristics and scalar VEM diffusion.

    The time step is chosen from a convective scale; diffusion is fully
    implicit.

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
        CFL-like factor for convective time-step selection.

    Returns
    -------
    result : dict
        Keys: C (final concentration), dt, nsteps, u_cell, umax.
    """
    scalar = assemble_scalar_vem(mesh, pde.d_m)
    h = math.sqrt(np.mean(mesh.area))

    u_cell = projected_velocity_at_cell_centers(darcy)
    speed = np.linalg.norm(u_cell, axis=1)
    umax = max(float(np.max(speed)), 1e-14)
    dt0 = dt_cfl * h / umax
    nsteps = max(1, int(math.ceil(T_end / dt0)))
    dt = T_end / nsteps

    vel = cell_center_sampler(mesh, u_cell)
    C = pde.c_initial(mesh.node)
    bd_left = left_boundary_nodes(mesh, pde.L)
    is_dirichlet = np.zeros(mesh.node.shape[0], dtype=bool)
    is_dirichlet[bd_left] = True
    free = ~is_dirichlet

    # Enforce inlet at t=0
    C[bd_left] = pde.c_inlet(mesh.node[bd_left], 0.0)

    A_mat = pde.phi * scalar.M + dt * scalar.K
    A_ff = A_mat[free][:, free].tocsc()
    A_fd = A_mat[free][:, is_dirichlet].tocsr()
    solve_free = factorized(A_ff)

    zero_load = np.zeros(mesh.node.shape[0])

    for n in range(1, nsteps + 1):
        t_np1 = n * dt
        dep = departure_points_rk4(mesh.node, vel, dt, pde.phi, L=pde.L)
        C_old = nodal_interpolator(mesh.node, C)(dep)

        if getattr(pde, "source_is_zero", False):
            F = zero_load
        else:
            F = assemble_scalar_load(
                mesh, lambda pts, tt=t_np1: pde.c_source(pts, tt)
            )

        rhs = pde.phi * (scalar.M @ C_old) + dt * F

        C_new = np.zeros_like(C)
        gD = pde.c_inlet(mesh.node[is_dirichlet], t_np1)
        C_new[is_dirichlet] = gD
        rhs_free = rhs[free] - A_fd @ gD
        C_new[free] = solve_free(rhs_free)
        C = np.clip(C_new, 0.0, 1.0)

    return {
        "C": C,
        "dt": dt,
        "nsteps": nsteps,
        "u_cell": u_cell,
        "umax": umax,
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
