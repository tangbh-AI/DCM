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
    mu_resident : float
        Viscosity of resident fluid (for viscosity coupling).
    mu_injected : float
        Viscosity of injected fluid (for viscosity coupling).
    concentration_sampler : callable or None
        Interpolant c(x, y) → (n,) used for viscosity-dependent K_eff.
    point_source_strengths : dict or None
        Point source/sink locations and strengths {(x,y): strength, ...}.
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
    mu_resident: float = 1.0
    mu_injected: float = 0.2
    concentration_sampler: Optional[Callable[[Array], Array]] = None
    point_source_strengths: Optional[Dict[Tuple[float, float], float]] = None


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

def viscosity_from_concentration(
    c: Array,
    mu_resident: float = 1.0,
    mu_injected: float = 0.2,
) -> Array:
    """
    Quarter-power viscosity mixing rule for miscible displacement.

    μ(c) = ((1-c)·μ_res^(-1/4) + c·μ_inj^(-1/4))^(-4)

    Parameters
    ----------
    c : ndarray
        Concentration values.
    mu_resident : float
        Viscosity of resident fluid.
    mu_injected : float
        Viscosity of injected fluid.

    Returns
    -------
    mu : ndarray
        Effective viscosity at each point.
    """
    c = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    a = np.power(max(mu_resident, 1e-14), -0.25)
    b = np.power(max(mu_injected, 1e-14), -0.25)
    return np.power((1.0 - c) * a + c * b, -4.0)


def local_K_at_cell(pde: ProblemData, xK: Array) -> Tuple[Array, Array]:
    """
    Evaluate effective permeability tensor K_eff = K / μ(c) and its
    inverse at a cell centroid, optionally with viscosity coupling.

    Parameters
    ----------
    pde : ProblemData
    xK : ndarray of shape (2,)
        Cell centroid.

    Returns
    -------
    K_eff : ndarray of shape (2, 2)
    Ki_eff : ndarray of shape (2, 2)
    """
    K = np.asarray(pde.K_fun(xK.reshape(1, 2))[0], dtype=float)
    Ki = np.asarray(pde.K_inv_fun(xK.reshape(1, 2))[0], dtype=float)
    mu = 1.0
    if pde.concentration_sampler is not None:
        cK = float(
            np.asarray(pde.concentration_sampler(xK.reshape(1, 2)))
            .reshape(-1)[0]
        )
        mu = float(
            viscosity_from_concentration(cK, pde.mu_resident, pde.mu_injected)
        )
    return K / mu, Ki * mu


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

    # Add point source/sink contributions to rhs_p
    if pde.point_source_strengths is not None:
        for (px, py), strength in pde.point_source_strengths.items():
            cell_idx = find_cell_containing_point(mesh, np.array([px, py]))
            rhs_p[cell_idx] += strength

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

def channel_permeability_scalar(
    pts: Array,
    perm_sampler: Optional[Callable[[Array], Array]] = None,
) -> Array:
    """
    Scalar permeability for the heterogeneous channel benchmark.

    k(x,y) = a * max(exp(-((y - 0.5 - 0.1·sin(10x)) / 0.1)²), 0.01) + 0.01

    where a is optionally modulated by a spatial permeability sampler.

    Parameters
    ----------
    pts : ndarray of shape (n, 2)
        Spatial coordinates.
    perm_sampler : callable, optional
        If given, evaluates a(x,y) → (n,) to modulate the channel amplitude.

    Returns
    -------
    k : ndarray of shape (n,)
        Permeability values.
    """
    pts = np.atleast_2d(pts)
    x, y = pts[:, 0], pts[:, 1]
    centerline = 0.5 + 0.1 * np.sin(10.0 * x)
    k = np.exp(-((y - centerline) / 0.1) ** 2)
    k = np.maximum(k, 0.01)
    if perm_sampler is not None:
        a = np.asarray(perm_sampler(pts), dtype=float)
        return a * k + 0.01
    return k


# ---------------------------------------------------------------------------
# Point location utilities
# ---------------------------------------------------------------------------

def point_in_polygon(pt: Array, poly: Array) -> bool:
    """
    Ray-casting test: is a point inside a polygon?

    Parameters
    ----------
    pt : ndarray of shape (2,)
        Query point.
    poly : ndarray of shape (Nv, 2)
        Polygon vertices in CCW order.

    Returns
    -------
    inside : bool
    """
    x, y = pt[0], pt[1]
    n = len(poly)
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = poly[i, 0], poly[i, 1]
        xj, yj = poly[j, 0], poly[j, 1]
        if ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / max(yj - yi, 1e-16) + xi
        ):
            inside = not inside
        j = i
    return inside


def find_cell_containing_point(mesh: MeshData, point: Array) -> int:
    """
    Locate the element index containing a given point.

    Uses ray-casting on each element; falls back to nearest centroid.

    Parameters
    ----------
    mesh : MeshData
    point : ndarray of shape (2,)
        Point coordinates.

    Returns
    -------
    cell_idx : int
        Index of the element containing the point.
    """
    pt = np.asarray(point, dtype=float).reshape(-1)
    for iel, ids in enumerate(mesh.elem):
        poly = mesh.node[np.array(ids, dtype=int)]
        if point_in_polygon(pt, poly):
            return iel
    # Fallback: nearest centroid
    d2 = np.sum((mesh.centroid - pt.reshape(1, 2)) ** 2, axis=1)
    return int(np.argmin(d2))


# ---------------------------------------------------------------------------
# Permeability random field generator (Perlin-like)
# ---------------------------------------------------------------------------

def make_perlin_like_field_sampler(
    L: float = 1.0,
    grid_res: int = 128,
    value_range: Tuple[float, float] = (1.0, 1000.0),
    octaves: int = 8,
    base_sigma_factor: float = 12.0,
    seed: int = 42,
) -> Callable[[Array], Array]:
    """
    Build a spatially-coherent random permeability field sampler.

    Uses multi-octave Gaussian-smoothed noise to mimic geological
    heterogeneity.  The resulting callable accepts (n, 2) spatial
    coordinates and returns (n,) permeability multiplier values.

    Parameters
    ----------
    L : float
        Domain size [0, L]².
    grid_res : int
        Number of grid cells per dimension for the random field.
    value_range : tuple (low, high)
        Range of output values.
    octaves : int
        Number of frequency octaves.
    base_sigma_factor : float
        Gaussian smoothing sigma for the finest octave (in grid cells).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    sampler : callable
        Function (n, 2) → (n,) returning permeability multipliers.
    """
    from scipy.ndimage import gaussian_filter
    from scipy.interpolate import RegularGridInterpolator

    rng = np.random.RandomState(seed)
    v_low, v_high = value_range
    x_lin = np.linspace(0.0, L, grid_res)
    y_lin = np.linspace(0.0, L, grid_res)
    field = np.zeros((grid_res, grid_res), dtype=float)

    amp = 1.0
    sigma = base_sigma_factor
    for o in range(octaves):
        raw = rng.uniform(0.0, 1.0, size=(grid_res, grid_res))
        raw = (raw - 0.5) * 2.0  # zero-mean
        smoothed = gaussian_filter(raw, sigma=sigma, mode="wrap")
        std = float(np.std(smoothed))
        if std > 1e-14:
            smoothed /= std
        field += amp * smoothed
        amp *= 0.5
        sigma *= 0.5

    # Normalise to value_range
    f_min = float(np.min(field))
    f_max = float(np.max(field))
    if f_max - f_min > 1e-14:
        field = v_low + (v_high - v_low) * (field - f_min) / (f_max - f_min)
    else:
        field[:] = 0.5 * (v_low + v_high)

    interp = RegularGridInterpolator(
        (x_lin, y_lin),
        field,
        bounds_error=False,
        fill_value=None,
    )

    def sampler(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        return np.asarray(interp(pts2), dtype=float).reshape(-1)

    return sampler


# ============================================================================
# 3D extensions: mixed VEM Darcy solver
# ============================================================================


@dataclass
class DarcyResult3D:
    """Solution of the 3D mixed VEM Darcy problem.

    Attributes
    ----------
    uh : ndarray of shape (NNdofA,)
        Velocity DOF vector (3*NFglobal).
    ph : ndarray of shape (NT,)
        Piecewise-constant pressure (one value per element).
    info : dict
        Solver internals.
    """
    uh: Array
    ph: Array
    info: Dict[str, object]


# ---------------------------------------------------------------------------
# 3D velocity basis
# ---------------------------------------------------------------------------

def mh_eval_factory_3d(
    K: Array, xK: float, yK: float, zK: float, hK: float
) -> Callable[[Array], Array]:
    """
    Factory for the 3D scaled velocity basis K·∇(h·m_α) on a cell.

    Monomials (9): x̂, ŷ, ẑ, x̂², x̂ŷ, x̂ẑ, ŷ², ŷẑ, ẑ²
    where x̂ = (x-xK)/hK, etc.

    Returns mh(points) → (n, 9, 3).
    """
    def mh(points: Array) -> Array:
        pts = np.atleast_2d(points)
        n = pts.shape[0]
        xh = (pts[:, 0] - xK) / hK
        yh = (pts[:, 1] - yK) / hK
        zh = (pts[:, 2] - zK) / hK

        # Compute K @ grad(m_α) for each monomial
        # grad(x̂) = (1/hK, 0, 0) → K @ (1,0,0)
        # grad(ŷ) = (0, 1/hK, 0) → K @ (0,1,0)
        # etc. (the 1/hK factor cancels with hK in h·m_α)
        # Actually m̂_α = K @ ∇(hK·m_α) where m_α is scaled monomial
        # ∇(hK·x̂) = ∇(x-xK) = (1,0,0)
        # ∇(hK·ŷ) = (0,1,0)
        # ∇(hK·ẑ) = (0,0,1)
        # ∇(hK·x̂²) = ∇((x-xK)²/hK) = (2(x-xK)/hK, 0, 0) = (2x̂, 0, 0)
        # ∇(hK·x̂ŷ) = ((y-yK)/hK, (x-xK)/hK, 0) = (ŷ, x̂, 0)
        # ∇(hK·x̂ẑ) = ((z-zK)/hK, 0, (x-xK)/hK) = (ẑ, 0, x̂)
        # ∇(hK·ŷ²) = (0, 2ŷ, 0)
        # ∇(hK·ŷẑ) = (0, (z-zK)/hK, (y-yK)/hK) = (0, ẑ, ŷ)
        # ∇(hK·ẑ²) = (0, 0, 2ẑ)

        out = np.zeros((n, 9, 3), dtype=float)

        # m0: ∇(h·x̂) = (1, 0, 0)
        out[:, 0, 0] = K[0, 0]; out[:, 0, 1] = K[1, 0]; out[:, 0, 2] = K[2, 0]
        # m1: ∇(h·ŷ) = (0, 1, 0)
        out[:, 1, 0] = K[0, 1]; out[:, 1, 1] = K[1, 1]; out[:, 1, 2] = K[2, 1]
        # m2: ∇(h·ẑ) = (0, 0, 1)
        out[:, 2, 0] = K[0, 2]; out[:, 2, 1] = K[1, 2]; out[:, 2, 2] = K[2, 2]
        # m3: ∇(h·x̂²) = (2x̂, 0, 0)
        out[:, 3, 0] = 2.0 * xh * K[0, 0]
        out[:, 3, 1] = 2.0 * xh * K[1, 0]
        out[:, 3, 2] = 2.0 * xh * K[2, 0]
        # m4: ∇(h·x̂ŷ) = (ŷ, x̂, 0)
        out[:, 4, 0] = yh * K[0, 0] + xh * K[0, 1]
        out[:, 4, 1] = yh * K[1, 0] + xh * K[1, 1]
        out[:, 4, 2] = yh * K[2, 0] + xh * K[2, 1]
        # m5: ∇(h·x̂ẑ) = (ẑ, 0, x̂)
        out[:, 5, 0] = zh * K[0, 0] + xh * K[0, 2]
        out[:, 5, 1] = zh * K[1, 0] + xh * K[1, 2]
        out[:, 5, 2] = zh * K[2, 0] + xh * K[2, 2]
        # m6: ∇(h·ŷ²) = (0, 2ŷ, 0)
        out[:, 6, 0] = 2.0 * yh * K[0, 1]
        out[:, 6, 1] = 2.0 * yh * K[1, 1]
        out[:, 6, 2] = 2.0 * yh * K[2, 1]
        # m7: ∇(h·ŷẑ) = (0, ẑ, ŷ)
        out[:, 7, 0] = zh * K[0, 1] + yh * K[0, 2]
        out[:, 7, 1] = zh * K[1, 1] + yh * K[1, 2]
        out[:, 7, 2] = zh * K[2, 1] + yh * K[2, 2]
        # m8: ∇(h·ẑ²) = (0, 0, 2ẑ)
        out[:, 8, 0] = 2.0 * zh * K[0, 2]
        out[:, 8, 1] = 2.0 * zh * K[1, 2]
        out[:, 8, 2] = 2.0 * zh * K[2, 2]

        return out
    return mh


def scaled_m_eval_3d(
    points: Array, xK: float, yK: float, zK: float, hK: float
) -> Array:
    """
    Evaluate 9 scaled monomials in 3D on a cell.

    m = [x̂, ŷ, ẑ, x̂², x̂ŷ, x̂ẑ, ŷ², ŷẑ, ẑ²]

    Returns (n, 9).
    """
    pts = np.atleast_2d(points)
    xh = (pts[:, 0] - xK) / hK
    yh = (pts[:, 1] - yK) / hK
    zh = (pts[:, 2] - zK) / hK
    return np.column_stack([
        xh, yh, zh,
        xh * xh, xh * yh, xh * zh,
        yh * yh, yh * zh,
        zh * zh,
    ])


# ---------------------------------------------------------------------------
# 3D Darcy mVEM solver
# ---------------------------------------------------------------------------

def solve_darcy_mixed_vem_3d(
    mesh,   # MeshData3D
    pde,    # ProblemData (3D version)
    verbose: bool = True,
) -> DarcyResult3D:
    """
    Solve 3D Darcy flow using lowest-order mixed VEM.

    Parameters
    ----------
    mesh : MeshData3D
    pde : ProblemData
        3D problem specification with K_fun → (n,3,3) etc.
    verbose : bool

    Returns
    -------
    DarcyResult3D
    """
    from .vem_core import (
        integral_face, integral_polyhedron, face_local_coords,
        tri_quad_rule_degree5, cross3d,
    )

    node, elem = mesh.node, mesh.elem
    NT, NF = len(elem), len(mesh.face)
    NNdofA = 3 * NF
    NNdofB = NT
    NNdof = NNdofA + NNdofB

    bd_set = set(mesh.bd_face_idx.tolist())

    # Element-wise signs: determine if global face normal points outward
    sgn_base: List[Array] = []
    for iel in range(NT):
        ecent = mesh.centroid[iel]
        face_ids = mesh.elem2face[iel]
        NdofA_local = 3 * len(face_ids)
        sgnelem = np.ones(NdofA_local)
        for j, fid in enumerate(face_ids):
            fcent = mesh.face_centroid[fid]
            nrm = mesh.face_normal[fid]
            outward = fcent - ecent
            sign = 1.0 if np.dot(outward, nrm) >= 0 else -1.0
            if fid in bd_set:
                sign = 1.0
            sgnelem[3 * j] = sign
            sgnelem[3 * j + 1] = sign
            sgnelem[3 * j + 2] = sign
        sgn_base.append(sgnelem)

    # Sparse matrix builders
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
        try:
            from tqdm.auto import tqdm as _tqdm
            iterator = _tqdm(iterator, total=NT, desc="Assembling Darcy mVEM 3D")
        except ImportError:
            pass

    for iel, ids in iterator:
        ids = list(ids)
        face_ids = mesh.elem2face[iel]
        NF_loc = len(face_ids)
        NdofA_local = 3 * NF_loc
        verts = node[ids]
        xK, yK, zK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        volK = mesh.volume[iel]

        K_full = np.asarray(pde.K_fun(mesh.centroid[iel].reshape(1, 3))[0], dtype=float)
        K_inv = np.asarray(pde.K_inv_fun(mesh.centroid[iel].reshape(1, 3))[0], dtype=float)
        mh_fun = mh_eval_factory_3d(K_full, xK, yK, zK, hK)

        # --- Transition matrix D: (NdofA_local, 9) ---
        D = np.zeros((NdofA_local, 9))
        # Face geometry for ξ, η computation
        face_xi_eta_norms: List[Tuple[float, float]] = []
        face_outward_normals: List[Array] = []

        for j, fid in enumerate(face_ids):
            fverts = mesh.faces_of_elem[iel][j]
            fnrm_global = mesh.face_normal[fid]
            fcent = mesh.face_centroid[fid]
            farea = mesh.face_area[fid]
            hf = mesh.face_diameter[fid]
            t1 = mesh.face_tangents[fid, 0]
            t2 = mesh.face_tangents[fid, 1]
            # Use LOCAL outward normal for this element, not global normal
            ecent = mesh.centroid[iel]
            outward_vec = fcent - ecent
            if np.dot(fnrm_global, outward_vec) >= 0:
                fnrm = fnrm_global
            else:
                fnrm = -fnrm_global
            face_outward_normals.append(fnrm)

            # Face quadrature
            bary_f, w_f = tri_quad_rule_degree5()
            face_vals = np.zeros((3, 9))  # 3 DOFs × 9 basis
            xi2_sum = 0.0
            eta2_sum = 0.0

            fv = np.asarray(fverts, dtype=float)
            nfv = len(fv)
            for ti in range(nfv):
                a = fcent
                b = fv[ti]
                d = fv[(ti + 1) % nfv]
                v1 = b - a
                v2 = d - a
                detJ = float(np.linalg.norm(cross3d(v1, v2)))
                if detJ < 1e-16:
                    continue
                pts = (bary_f[:, [0]] * a.reshape(1, 3)
                       + bary_f[:, [1]] * b.reshape(1, 3)
                       + bary_f[:, [2]] * d.reshape(1, 3))
                xi_pts, eta_pts = face_local_coords(pts, fcent, t1, t2, hf)
                mhv = mh_fun(pts)  # (nq, 9, 3)
                mh_dot_n = np.einsum("qia,a->qi", mhv, fnrm)

                for q in range(len(w_f)):
                    wq = detJ * w_f[q]
                    face_vals[0, :] += wq * mh_dot_n[q, :]
                    face_vals[1, :] += wq * mh_dot_n[q, :] * xi_pts[q]
                    face_vals[2, :] += wq * mh_dot_n[q, :] * eta_pts[q]
                    xi2_sum += wq * xi_pts[q] * xi_pts[q]
                    eta2_sum += wq * eta_pts[q] * eta_pts[q]

            D[3 * j, :] = face_vals[0, :]
            D[3 * j + 1, :] = face_vals[1, :]
            D[3 * j + 2, :] = face_vals[2, :]
            face_xi_eta_norms.append((xi2_sum, eta2_sum))

        # --- I1 matrix (volume integral contribution): (9, NdofA_local) ---
        ci = np.zeros(NdofA_local)
        ci[0:NF_loc] = 1.0 / volK
        Intm = integral_polyhedron(
            lambda pts: scaled_m_eval_3d(pts, xK, yK, zK, hK),
            verts,
            mesh.faces_of_elem[iel],
        )  # (9,) or scalar
        Intm_arr = np.atleast_1d(np.asarray(Intm, dtype=float))
        I1 = np.outer(Intm_arr, ci)  # (9, NdofA_local)

        # --- I2 matrix (face boundary integral): (9, NdofA_local) ---
        I2 = np.zeros((9, NdofA_local))
        for j, fid in enumerate(face_ids):
            fverts = mesh.faces_of_elem[iel][j]
            fnrm = mesh.face_normal[fid]
            fcent = mesh.face_centroid[fid]
            farea = mesh.face_area[fid]
            hf = mesh.face_diameter[fid]
            t1 = mesh.face_tangents[fid, 0]
            t2 = mesh.face_tangents[fid, 1]
            xi2_sum, eta2_sum = face_xi_eta_norms[j]

            bary_f, w_f = tri_quad_rule_degree5()
            fv = np.asarray(fverts, dtype=float)
            nfv = len(fv)

            i2_face = np.zeros((9, 3))  # 9 monomials × 3 DOFs per face
            for ti in range(nfv):
                a = fcent
                b = fv[ti]
                d = fv[(ti + 1) % nfv]
                v1 = b - a
                v2 = d - a
                detJ = float(np.linalg.norm(cross3d(v1, v2)))
                if detJ < 1e-16:
                    continue
                pts = (bary_f[:, [0]] * a.reshape(1, 3)
                       + bary_f[:, [1]] * b.reshape(1, 3)
                       + bary_f[:, [2]] * d.reshape(1, 3))
                xi_pts, eta_pts = face_local_coords(pts, fcent, t1, t2, hf)
                sm = scaled_m_eval_3d(pts, xK, yK, zK, hK)  # (nq, 9)

                for q in range(len(w_f)):
                    wq = detJ * w_f[q]
                    mq = sm[q, :]  # (9,)
                    i2_face[:, 0] += wq * mq / max(farea, 1e-16)
                    i2_face[:, 1] += wq * mq * xi_pts[q] / max(xi2_sum, 1e-16)
                    i2_face[:, 2] += wq * mq * eta_pts[q] / max(eta2_sum, 1e-16)

            for d in range(3):
                I2[:, 3 * j + d] = i2_face[:, d]

        # --- Projection ---
        Bs = hK * (-I1 + I2)
        Gs = Bs @ D
        try:
            Pis = np.linalg.solve(Gs, Bs)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(Gs) @ Bs
        Pi = D @ Pis
        I_eye = np.eye(NdofA_local)

        AK = Pis.T @ Gs @ Pis + np.linalg.norm(K_inv, ord="fro") * (
            (I_eye - Pi).T @ (I_eye - Pi)
        )
        sgnelem = sgn_base[iel]
        AK *= np.outer(sgnelem, sgnelem)

        # B matrix (divergence)
        BK = np.zeros(NdofA_local)
        BK[0:NF_loc] = 1.0
        BK *= sgnelem

        # Momentum RHS: (g_f, v)
        def gf_dot_mh_3d(pts: Array) -> Array:
            gf = pde.g_f(pts)  # (n, 3)
            mhv = mh_fun(pts)  # (n, 9, 3)
            return np.einsum("ni,nai->na", gf, mhv)  # (n, 9)

        gf_mh = np.asarray(
            integral_polyhedron(gf_dot_mh_3d, verts, mesh.faces_of_elem[iel]),
            dtype=float,
        ).reshape(9)
        gK = Pis.T @ gf_mh
        gK *= sgnelem

        # Continuity RHS: (f, q)
        def div_u_fun(pts: Array) -> Array:
            return pde.div_u(pts)
        fK = float(integral_polyhedron(div_u_fun, verts, mesh.faces_of_elem[iel]))

        # Global DOF indices
        indexDofA = np.array(
            [int(f) for f in face_ids]
            + [int(f) + NF for f in face_ids]
            + [int(f) + 2 * NF for f in face_ids],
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
        local_meta.append({
            "D": D,
            "Pis": sgnPis,
            "centroid": mesh.centroid[iel],
            "diameter": hK,
            "K": K_full,
            "verts": verts,
            "faces_of_elem": mesh.faces_of_elem[iel],
        })

    # --- Global assembly ---
    A = coo_matrix((ssA, (iiA, jjA)), shape=(NNdofA, NNdofA)).tocsr()
    B_mat = coo_matrix((ssB, (iiB, jjB)), shape=(NNdofA, NNdofB)).tocsr()
    d_vec = mesh.volume.reshape(-1, 1)
    zeroBB = csr_matrix((NNdofB, NNdofB))
    zeroA1 = csr_matrix((NNdofA, 1))

    system = bmat(
        [
            [A, B_mat, zeroA1],
            [B_mat.T, zeroBB, csr_matrix(d_vec)],
            [zeroA1.T, csr_matrix(d_vec.T), csr_matrix((1, 1))],
        ],
        format="csr",
    )
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

    # --- Boundary conditions ---
    is_bd = np.zeros(NNdof + 1, dtype=bool)
    is_bd[mesh.bd_face_idx] = True
    is_bd[mesh.bd_face_idx + NF] = True
    is_bd[mesh.bd_face_idx + 2 * NF] = True
    sol = np.zeros(NNdof + 1)

    boundary_vals = np.zeros(3 * NF)
    seen_bd = set()
    for iel in range(NT):
        face_ids = mesh.elem2face[iel]
        for j, fid in enumerate(face_ids):
            if fid not in bd_set or fid in seen_bd:
                continue
            fverts = mesh.faces_of_elem[iel][j]
            fcent = mesh.face_centroid[fid]
            hf = mesh.face_diameter[fid]
            t1 = mesh.face_tangents[fid, 0]
            t2 = mesh.face_tangents[fid, 1]

            bary_f, w_f = tri_quad_rule_degree5()
            fv = np.asarray(fverts, dtype=float)
            nfv = len(fv)
            bv0 = 0.0; bv1 = 0.0; bv2 = 0.0
            for ti in range(nfv):
                a = fcent
                b = fv[ti]
                d = fv[(ti + 1) % nfv]
                v1 = b - a; v2 = d - a
                detJ = float(np.linalg.norm(cross3d(v1, v2)))
                if detJ < 1e-16:
                    continue
                pts = (bary_f[:, [0]] * a.reshape(1, 3)
                       + bary_f[:, [1]] * b.reshape(1, 3)
                       + bary_f[:, [2]] * d.reshape(1, 3))
                xi_pts, eta_pts = face_local_coords(pts, fcent, t1, t2, hf)
                g_vals = pde.boundary_flux(pts)
                for q in range(len(w_f)):
                    wq = detJ * w_f[q]
                    bv0 += wq * g_vals[q]
                    bv1 += wq * g_vals[q] * xi_pts[q]
                    bv2 += wq * g_vals[q] * eta_pts[q]
            boundary_vals[fid] = bv0
            boundary_vals[fid + NF] = bv1
            boundary_vals[fid + 2 * NF] = bv2
            seen_bd.add(fid)

    sol[mesh.bd_face_idx] = boundary_vals[mesh.bd_face_idx]
    sol[mesh.bd_face_idx + NF] = boundary_vals[mesh.bd_face_idx + NF]
    sol[mesh.bd_face_idx + 2 * NF] = boundary_vals[mesh.bd_face_idx + 2 * NF]

    ff2 = ff - system @ sol
    free = ~is_bd
    system_free = system[free][:, free]
    N_free = system_free.shape[0]
    print(f"  Darcy system: {N_free} free DOFs, solving ...")
    try:
        if N_free <= 50000:
            sol[free] = spsolve(system_free, ff2[free])
        else:
            # Large system — use iterative solver
            from scipy.sparse.linalg import cg, gmres, LinearOperator, spilu
            from scipy.sparse import diags
            # Simple diagonal preconditioner
            diag = system_free.diagonal()
            diag[diag == 0] = 1.0
            M_inv = diags(1.0 / diag)
            try:
                sol[free], info = gmres(
                    system_free, ff2[free], M=M_inv,
                    atol=1e-10, rtol=1e-8, maxiter=2000,
                    restart=100,
                )
                if info > 0:
                    print(f"  GMRES converged in {info} iterations")
                else:
                    print(f"  GMRES did not converge (info={info}), trying CG on normal eq...")
                    from scipy.sparse.linalg import lsqr
                    sol[free] = lsqr(system_free, ff2[free], atol=1e-10, btol=1e-10)[0]
            except Exception:
                from scipy.sparse.linalg import lsqr
                sol[free] = lsqr(system_free, ff2[free], atol=1e-10, btol=1e-10)[0]
    except Exception:
        from scipy.sparse.linalg import lsqr
        sol[free] = lsqr(system_free, ff2[free])[0]

    uh = sol[:NNdofA]
    ph = -sol[NNdofA:NNdofA + NNdofB]
    ph -= float(np.sum(ph * mesh.volume) / np.sum(mesh.volume))

    info = {
        "mesh": mesh,
        "Ph": Ph,
        "elem2dof": elem2dof,
        "local_meta": local_meta,
        "A": A,
        "B": B_mat,
        "system": system,
        "rhs": ff,
        "bd_dofs": np.where(is_bd)[0],
    }
    return DarcyResult3D(uh=uh, ph=ph, info=info)


# ---------------------------------------------------------------------------
# 3D velocity post-processing
# ---------------------------------------------------------------------------

def projected_velocity_at_cell_centers_3d(result: DarcyResult3D) -> Array:
    """Recover projected mVEM velocity at element centroids (3D).

    Returns (NT, 3).
    """
    mesh = result.info["mesh"]
    vel = np.zeros((len(mesh.elem), 3))
    for iel, meta in enumerate(result.info["local_meta"]):
        xK, yK, zK = meta["centroid"]
        hK = meta["diameter"]
        K_full = meta["K"]
        mh_fun = mh_eval_factory_3d(K_full, xK, yK, zK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[result.info["elem2dof"][iel]]
        mhv = mh_fun(np.array([[xK, yK, zK]]))[0]
        vel[iel, :] = coeff @ mhv
    return vel


# ---------------------------------------------------------------------------
# 3D velocity sampling and characteristic tracing
# ---------------------------------------------------------------------------

def cell_center_sampler_3d(
    mesh,   # MeshData3D
    values: Array,
) -> Callable[[Array], Array]:
    """Build cell-centred velocity field interpolator for 3D.

    Uses KDTree for efficient nearest-neighbour lookup on large meshes.
    Returns (n, 3) → (n, 3).
    """
    centers = mesh.centroid
    vals = np.asarray(values, dtype=float)
    NT = len(centers)

    # For large meshes, use KDTree (much faster than LinearNDInterpolator)
    if NT > 10000:
        try:
            from scipy.spatial import cKDTree
            tree = cKDTree(centers)
            def sample(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                _, idx = tree.query(pts2, k=1, workers=-1)
                return vals[idx]
            return sample
        except ImportError:
            pass
    elif NT >= 4:
        try:
            from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
            lin0 = LinearNDInterpolator(centers, vals[:, 0], fill_value=np.nan)
            lin1 = LinearNDInterpolator(centers, vals[:, 1], fill_value=np.nan)
            lin2 = LinearNDInterpolator(centers, vals[:, 2], fill_value=np.nan)
            near0 = NearestNDInterpolator(centers, vals[:, 0])
            near1 = NearestNDInterpolator(centers, vals[:, 1])
            near2 = NearestNDInterpolator(centers, vals[:, 2])

            def sample(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                u = np.asarray(lin0(pts2), dtype=float)
                v = np.asarray(lin1(pts2), dtype=float)
                w = np.asarray(lin2(pts2), dtype=float)
                bad = ~np.isfinite(u)
                if np.any(bad):
                    u[bad] = near0(pts2[bad])
                bad = ~np.isfinite(v)
                if np.any(bad):
                    v[bad] = near1(pts2[bad])
                bad = ~np.isfinite(w)
                if np.any(bad):
                    w[bad] = near2(pts2[bad])
                return np.column_stack([u, v, w])
            return sample
        except ImportError:
            pass

    # Fallback: brute-force nearest neighbor
    def sample(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]
    return sample


def departure_points_rk4_3d(
    points: Array,
    velocity: Callable[[Array], Array],
    dt: float,
    phi: float = 1.0,
    L: float = 1.0,
) -> Array:
    """Backward RK4 characteristic tracing in 3D.

    Parameters
    ----------
    points : ndarray of shape (n, 3)
    velocity : callable (n, 3) → (n, 3)
    dt : float
    phi : float
    L : float

    Returns
    -------
    dep : ndarray of shape (n, 3)
    """
    x0 = np.asarray(points, dtype=float)

    def a(p: Array) -> Array:
        return velocity(p) / phi

    k1 = a(x0)
    k2 = a(x0 - 0.5 * dt * k1)
    k3 = a(x0 - 0.5 * dt * k2)
    k4 = a(x0 - dt * k3)
    dep = x0 - (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    for d in range(3):
        dep[:, d] = np.clip(dep[:, d], 0.0, L)
    return dep
