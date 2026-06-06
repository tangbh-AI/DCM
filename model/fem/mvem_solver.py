"""
Lowest-order mixed Virtual Element Method (mVEM) for Darcy flow.

Solves the mixed Darcy system on polygonal meshes:

    K⁻¹ u + ∇p = g_f    in Ω
    ∇·u = f             in Ω
    u·n = g             on ∂Ω
    ∫_Ω p dx = 0

using pure NumPy/SciPy.  No FEALPy dependency.

References
----------
.. [1] L. Beirão da Veiga et al., "Mixed Virtual Element Methods for
       general second order elliptic problems on polygonal meshes,"
       ESAIM: M2AN, 2016.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve

from .vem_core import (
    Array,
    MeshData,
    integral_polygon,
    cross2d,
)

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []


# ---------------------------------------------------------------------------
# Problem data
# ---------------------------------------------------------------------------

@dataclass
class ProblemData:
    """
    Problem specification for Darcy + transport.

    Attributes
    ----------
    K_fun : callable
        Full permeability tensor K(x, y) → (n, 2, 2).
    K_inv_fun : callable
        Inverse permeability tensor K⁻¹(x, y) → (n, 2, 2).
    div_u : callable
        Divergence of velocity (source) f(x, y) → (n,).
    g_f : callable
        Body-force term g_f(x, y) → (n, 2).
    boundary_flux : callable
        Prescribed normal flux g = u·n on boundary, (n,) → (n,).
    c_initial : callable
        Initial concentration c₀(x, y) → (n,).
    c_inlet : callable
        Inlet concentration c_inlet(x, y, t) → (n,).
    c_source : callable
        Concentration source term s(x, y, t) → (n,).
    source_is_zero : bool
        If True, skip source assembly for speed.
    phi : float
        Porosity.
    d_m : float
        Molecular diffusion coefficient.
    L : float
        Domain size.
    """

    K_fun: Callable[[Array], Array]
    K_inv_fun: Callable[[Array], Array]
    div_u: Callable[[Array], Array]
    g_f: Callable[[Array], Array]
    boundary_flux: Callable[[Array], Array]
    c_initial: Callable[[Array], Array]
    c_inlet: Callable[[Array, float], Array]
    c_source: Callable[[Array, float], Array]
    source_is_zero: bool = True
    phi: float = 1.0
    d_m: float = 2e-4
    L: float = 1.0


@dataclass
class DarcyResult:
    """
    Solution of the mixed VEM Darcy problem.

    Attributes
    ----------
    uh : ndarray of shape (NNdofA,)
        Velocity DOF vector.
    ph : ndarray of shape (NT,)
        Piecewise-constant pressure (one value per element).
    info : dict
        Solver internals (mesh, projection matrices, DOF maps, system).
    """
    uh: Array
    ph: Array
    info: Dict[str, object]


# ---------------------------------------------------------------------------
# Local basis helpers
# ---------------------------------------------------------------------------

def local_K_at_cell(pde: ProblemData, xK: Array) -> Tuple[Array, Array]:
    """
    Evaluate permeability tensor K and its inverse at cell centroid.

    Parameters
    ----------
    pde : ProblemData
    xK : ndarray of shape (2,)
        Cell centroid.

    Returns
    -------
    K : ndarray of shape (2, 2)
    Ki : ndarray of shape (2, 2)
    """
    K = np.asarray(pde.K_fun(xK.reshape(1, 2))[0], dtype=float)
    Ki = np.asarray(pde.K_inv_fun(xK.reshape(1, 2))[0], dtype=float)
    return K, Ki


def mh_eval_factory(K: Array, xK: float, yK: float, hK: float) -> Callable[[Array], Array]:
    """
    Factory for the scaled velocity basis K·∇(h·m_{α+1}) on a cell.

    Parameters
    ----------
    K : ndarray of shape (2, 2)
        Permeability tensor.
    xK, yK : float
        Cell centroid.
    hK : float
        Cell diameter.

    Returns
    -------
    mh : callable
        Function mapping points (n, 2) → (n, 5, 2).
    """
    def mh(points: Array) -> Array:
        pts = np.atleast_2d(points)
        x, y = pts[:, 0], pts[:, 1]
        m2 = (x - xK) / hK
        m3 = (y - yK) / hK
        out = np.zeros((pts.shape[0], 5, 2), dtype=float)
        out[:, 0, :] = K @ np.array([1.0, 0.0])
        out[:, 1, :] = K @ np.array([0.0, 1.0])
        out[:, 2, :] = np.outer(2.0 * m2, K @ np.array([1.0, 0.0]))
        out[:, 3, 0] = K[0, 0] * m3 + K[0, 1] * m2
        out[:, 3, 1] = K[1, 0] * m3 + K[1, 1] * m2
        out[:, 4, :] = np.outer(2.0 * m3, K @ np.array([0.0, 1.0]))
        return out
    return mh


def scaled_m_eval(points: Array, xK: float, yK: float, hK: float) -> Array:
    """
    Evaluate scaled monomial basis on a cell.

    m = [m₂, m₃, m₂², m₂m₃, m₃²]

    Parameters
    ----------
    points : ndarray of shape (n, 2)
    xK, yK : float
    hK : float

    Returns
    -------
    out : ndarray of shape (n, 5)
    """
    pts = np.atleast_2d(points)
    x, y = pts[:, 0], pts[:, 1]
    m2 = (x - xK) / hK
    m3 = (y - yK) / hK
    return np.column_stack([m2, m3, m2 ** 2, m2 * m3, m3 ** 2])


# ---------------------------------------------------------------------------
# Darcy mVEM solver
# ---------------------------------------------------------------------------

def solve_darcy_mixed_vem(
    mesh: MeshData,
    pde: ProblemData,
    verbose: bool = True,
) -> DarcyResult:
    """
    Solve Darcy flow using lowest-order mixed VEM.

    Assembles the discrete saddle-point system

        [A   B   0] [u]   [g]
        [Bᵀ  0   d] [p] = [f]
        [0  dᵀ  0] [λ]   [0]

    and solves it with sparse direct factorisation.

    Parameters
    ----------
    mesh : MeshData
        Polygon mesh.
    pde : ProblemData
        Darcy problem definition.
    verbose : bool
        If True, show progress bar during assembly.

    Returns
    -------
    DarcyResult
    """
    node, elem = mesh.node, mesh.elem
    NT, NE = len(elem), len(mesh.edge)
    NNdofA = 2 * NE + NT
    NNdofB = NT
    NNdof = NNdofA + NNdofB

    bd_set = set(mesh.bd_edge_idx.tolist())

    # Element-wise signs
    sgn_base: List[Array] = []
    for ids, eids in zip(elem, mesh.elem2edge):
        Nv = len(ids)
        sgnedge = np.array(
            [1.0 if ids[i] < ids[(i + 1) % Nv] else -1.0 for i in range(Nv)]
        )
        for j, eid in enumerate(eids):
            if eid in bd_set:
                sgnedge[j] = 1.0
        sgnelem = np.ones(2 * Nv + 1)
        sgnelem[:Nv] = sgnedge
        sgn_base.append(sgnelem)

    iiA: List[int] = []
    jjA: List[int] = []
    ssA: List[float] = []
    iiB: List[int] = []
    jjB: List[int] = []
    ssB: List[float] = []
    rhs_u = np.zeros(NNdofA)
    rhs_p = np.zeros(NNdofB)
    Ph: List[Array] = []
    elem2dof: List[Array] = []
    local_meta: List[Dict[str, object]] = []

    iterator = enumerate(elem)
    if verbose:
        iterator = tqdm(iterator, total=NT, desc="Assembling Darcy mVEM")

    for iel, ids in iterator:
        ids = list(ids)
        Nv = len(ids)
        NdofA = 2 * Nv + 1
        poly = node[ids]
        xK, yK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        areaK = mesh.area[iel]
        K, K_inv = local_K_at_cell(pde, mesh.centroid[iel])
        mh_fun = mh_eval_factory(K, xK, yK, hK)

        v1 = np.arange(Nv)
        v2 = np.roll(v1, -1)
        x = poly[:, 0]
        y = poly[:, 1]
        xe = 0.5 * (x[v1] + x[v2])
        ye = 0.5 * (y[v1] + y[v2])
        Ne_loc = np.column_stack(
            [y[v2] - y[v1], x[v1] - x[v2]]
        )  # h_e n_e, outward for CCW
        Te_loc = np.column_stack([-Ne_loc[:, 1], Ne_loc[:, 0]])

        # Transition matrix D
        D = np.zeros((NdofA, 5))
        for j in range(Nv):
            pa = poly[v1[j]].reshape(1, 2)
            pb = poly[v2[j]].reshape(1, 2)
            va = mh_fun(pa)[0]
            vb = mh_fun(pb)[0]
            D[j, :] = 0.5 * ((va + vb) @ Ne_loc[j])
            D[Nv + j, :] = (1.0 / 12.0) * ((vb - va) @ Ne_loc[j])
            D[-1, :] += 0.5 * ((va + vb) @ Te_loc[j])

        # Elliptic projection: Bs = hK * (-I1 + I2), Gs = Bs @ D
        ci = np.zeros(NdofA)
        ci[:Nv] = 1.0 / areaK
        Intm = integral_polygon(lambda pts: scaled_m_eval(pts, xK, yK, hK), poly)
        I1 = np.outer(Intm, ci)  # (5, NdofA)

        rij = np.zeros((NdofA, Nv))
        rij[:Nv, :] = np.eye(Nv)
        sij = np.zeros((NdofA, Nv))
        sij[Nv:2 * Nv, :] = np.eye(Nv)
        rija = rij - 6.0 * sij
        rije = rij
        rijb = rij + 6.0 * sij

        I2 = np.zeros((5, NdofA))
        for j in range(Nv):
            ma = scaled_m_eval(poly[v1[j]].reshape(1, 2), xK, yK, hK)[0]
            me = scaled_m_eval(
                np.array([[xe[j], ye[j]]]), xK, yK, hK
            )[0]
            mb = scaled_m_eval(poly[v2[j]].reshape(1, 2), xK, yK, hK)[0]
            I2 += (
                np.outer(ma, rija[:, j])
                + 4.0 * np.outer(me, rije[:, j])
                + np.outer(mb, rijb[:, j])
            ) / 6.0

        Bs = hK * (-I1 + I2)
        Gs = Bs @ D

        try:
            Pis = np.linalg.solve(Gs, Bs)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(Gs) @ Bs

        Pi = D @ Pis
        I = np.eye(NdofA)

        AK = Pis.T @ Gs @ Pis + np.linalg.norm(K_inv, ord="fro") * (
            (I - Pi).T @ (I - Pi)
        )
        sgnelem = sgn_base[iel]
        AK *= np.outer(sgnelem, sgnelem)

        BK = np.zeros(NdofA)
        BK[:Nv] = 1.0
        BK *= sgnelem

        # Momentum RHS: (g_f, v)
        def gf_dot_mh(pts: Array) -> Array:
            gf = pde.g_f(pts)
            mhv = mh_fun(pts)
            return np.einsum("ni,nai->na", gf, mhv)

        gf_mh = np.asarray(
            integral_polygon(gf_dot_mh, poly), dtype=float
        ).reshape(5)
        gK = Pis.T @ gf_mh
        gK *= sgnelem

        # Continuity RHS: (f, q)
        fK = float(integral_polygon(lambda pts: pde.div_u(pts), poly))

        indexDofA = np.array(
            mesh.elem2edge[iel]
            + [eid + NE for eid in mesh.elem2edge[iel]]
            + [iel + 2 * NE],
            dtype=int,
        )
        indexDofB = iel

        for a_loc, a_glob in enumerate(indexDofA):
            rhs_u[a_glob] += gK[a_loc]
            iiB.append(a_glob)
            jjB.append(indexDofB)
            ssB.append(BK[a_loc])
            for b_loc, b_glob in enumerate(indexDofA):
                iiA.append(a_glob)
                jjA.append(b_glob)
                ssA.append(AK[a_loc, b_loc])
        rhs_p[indexDofB] += fK

        sgnPis = Pis * sgnelem.reshape(1, -1)
        Ph.append(sgnPis)
        elem2dof.append(indexDofA)
        local_meta.append(
            {
                "D": D,
                "Pis": sgnPis,
                "centroid": mesh.centroid[iel],
                "diameter": hK,
                "K": K,
                "poly": poly,
            }
        )

    # Global matrices
    A = coo_matrix((ssA, (iiA, jjA)), shape=(NNdofA, NNdofA)).tocsr()
    B = coo_matrix((ssB, (iiB, jjB)), shape=(NNdofA, NNdofB)).tocsr()
    d = mesh.area.reshape(-1, 1)
    zeroBB = csr_matrix((NNdofB, NNdofB))
    zeroA1 = csr_matrix((NNdofA, 1))

    system = bmat(
        [
            [A, B, zeroA1],
            [B.T, zeroBB, csr_matrix(d)],
            [zeroA1.T, csr_matrix(d.T), csr_matrix((1, 1))],
        ],
        format="csr",
    )
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

    # Boundary conditions
    is_bd = np.zeros(NNdof + 1, dtype=bool)
    is_bd[mesh.bd_edge_idx] = True
    is_bd[mesh.bd_edge_idx + NE] = True
    sol = np.zeros(NNdof + 1)

    boundary_values_1 = np.zeros(NE)
    boundary_values_2 = np.zeros(NE)
    seen_bd = set()

    for iel, ids in enumerate(elem):
        ids = list(ids)
        Nv = len(ids)
        poly = node[ids]
        for j, eid in enumerate(mesh.elem2edge[iel]):
            if eid not in bd_set or eid in seen_bd:
                continue
            a = poly[j]
            b = poly[(j + 1) % Nv]
            m = 0.5 * (a + b)
            edge_len = float(np.linalg.norm(b - a))
            ga = float(pde.boundary_flux(a.reshape(1, 2))[0])
            gm = float(pde.boundary_flux(m.reshape(1, 2))[0])
            gb = float(pde.boundary_flux(b.reshape(1, 2))[0])
            boundary_values_1[eid] = edge_len * (ga + 4.0 * gm + gb) / 6.0
            boundary_values_2[eid] = edge_len * (gb - ga) / 12.0
            seen_bd.add(eid)

    sol[mesh.bd_edge_idx] = boundary_values_1[mesh.bd_edge_idx]
    sol[mesh.bd_edge_idx + NE] = boundary_values_2[mesh.bd_edge_idx]

    ff2 = ff - system @ sol
    free = ~is_bd
    sol[free] = spsolve(system[free][:, free], ff2[free])

    uh = sol[:NNdofA]
    ph = -sol[NNdofA:NNdofA + NNdofB]
    # Remove residual mean drift
    ph -= float(np.sum(ph * mesh.area) / np.sum(mesh.area))

    info = {
        "mesh": mesh,
        "Ph": Ph,
        "elem2dof": elem2dof,
        "local_meta": local_meta,
        "A": A,
        "B": B,
        "system": system,
        "rhs": ff,
        "bd_dofs": np.where(is_bd)[0],
    }

    return DarcyResult(uh=uh, ph=ph, info=info)


# ---------------------------------------------------------------------------
# Velocity post-processing
# ---------------------------------------------------------------------------

def projected_velocity_at_cell_centers(result: DarcyResult) -> Array:
    """
    Recover projected mVEM velocity at element centroids.

    u_K = Π₀ u_h = Ph @ u_h|_{K}  evaluated via the local basis mh.

    Parameters
    ----------
    result : DarcyResult

    Returns
    -------
    vel : ndarray of shape (NT, 2)
        Velocity vector at each element centroid.
    """
    mesh: MeshData = result.info["mesh"]
    vel = np.zeros((len(mesh.elem), 2))
    for iel, meta in enumerate(result.info["local_meta"]):
        xK, yK = meta["centroid"]
        hK = meta["diameter"]
        K = meta["K"]
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[
            result.info["elem2dof"][iel]
        ]
        mhv = mh_fun(np.array([[xK, yK]]))[0]
        vel[iel, :] = coeff @ mhv
    return vel


# ---------------------------------------------------------------------------
# Velocity sampling and characteristic tracing
# ---------------------------------------------------------------------------

def cell_center_sampler(
    mesh: MeshData, values: Array
) -> Callable[[Array], Array]:
    """
    Build a cell-centred velocity field interpolator.

    Uses LinearNDInterpolator with NearestNDInterpolator fallback.

    Parameters
    ----------
    mesh : MeshData
    values : ndarray of shape (NT, 2)
        Vector values at element centroids.

    Returns
    -------
    sampler : callable
        Function (n, 2) → (n, 2) returning interpolated vectors.
    """
    centers = mesh.centroid
    vals = np.asarray(values, dtype=float)

    try:
        from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

        if len(centers) >= 3:
            lin0 = LinearNDInterpolator(centers, vals[:, 0], fill_value=np.nan)
            lin1 = LinearNDInterpolator(centers, vals[:, 1], fill_value=np.nan)
            near0 = NearestNDInterpolator(centers, vals[:, 0])
            near1 = NearestNDInterpolator(centers, vals[:, 1])

            def sample(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                u = np.asarray(lin0(pts2), dtype=float)
                v = np.asarray(lin1(pts2), dtype=float)
                bad = ~np.isfinite(u)
                if np.any(bad):
                    u[bad] = near0(pts2[bad])
                bad = ~np.isfinite(v)
                if np.any(bad):
                    v[bad] = near1(pts2[bad])
                return np.column_stack([u, v])

            return sample
    except ImportError:
        pass

    def sample(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]

    return sample


def departure_points_rk4(
    points: Array,
    velocity: Callable[[Array], Array],
    dt: float,
    phi: float = 1.0,
    L: float = 1.0,
) -> Array:
    """
    Backward RK4 characteristic tracing for transport.

    Computes X* = Xⁿ - Δt * v(X*) using 4-stage Runge-Kutta.

    Parameters
    ----------
    points : ndarray of shape (n, 2)
        Current positions (grid nodes).
    velocity : callable
        Velocity field (n, 2) → (n, 2).
    dt : float
        Time step.
    phi : float
        Porosity (divides velocity).
    L : float
        Domain size for clipping.

    Returns
    -------
    dep : ndarray of shape (n, 2)
        Departure point coordinates.
    """
    x0 = np.asarray(points, dtype=float)

    def a(p: Array) -> Array:
        return velocity(p) / phi

    k1 = a(x0)
    k2 = a(x0 - 0.5 * dt * k1)
    k3 = a(x0 - 0.5 * dt * k2)
    k4 = a(x0 - dt * k3)
    dep = x0 - (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    dep[:, 0] = np.clip(dep[:, 0], 0.0, L)
    dep[:, 1] = np.clip(dep[:, 1], 0.0, L)
    return dep


# ---------------------------------------------------------------------------
# Heterogeneous permeability example
# ---------------------------------------------------------------------------

def channel_permeability_scalar(pts: Array) -> Array:
    """
    Scalar permeability for the heterogeneous channel benchmark.

    k(x,y) = max(exp(-((y - 0.5 - 0.1·sin(10x)) / 0.1)²), 0.01)

    Parameters
    ----------
    pts : ndarray of shape (n, 2)
        Spatial coordinates.

    Returns
    -------
    k : ndarray of shape (n,)
        Permeability values.
    """
    pts = np.atleast_2d(pts)
    x, y = pts[:, 0], pts[:, 1]
    centerline = 0.5 + 0.1 * np.sin(10.0 * x)
    k = np.exp(-((y - centerline) / 0.1) ** 2)
    return np.maximum(k, 0.01)
