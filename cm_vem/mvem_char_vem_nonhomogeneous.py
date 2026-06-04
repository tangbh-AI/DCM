"""
pure_mvem_char_vem.py

Pure-Python lowest-order mixed VEM (mVEM) Darcy solver + traditional
characteristic method + self-coded linear conforming VEM concentration solver.

Dependencies: numpy, scipy, matplotlib.
No FEALPy is used in the Darcy solver. The scalar concentration solver is also
self-coded by default. It is intentionally written close to the mVEM MATLAB
implementation style: node/elem polygon mesh, edge/elem2edge structures,
local transition matrix D, elliptic projection Pis, and global block assembly.

Darcy model solved here:
    K^{-1} u + grad p = g_f     in Omega
    div u = f                   in Omega
    u . n = g                   on boundary
    p[0] = 0                    (fix constant-pressure nullspace)

For a homogeneous Darcy equation, set g_f_fun = lambda pts: zeros_like(pts).

Concentration model:
    phi c_t + u . grad c - div(d_m grad c) = source
The convection term is treated by backward RK4 characteristic tracing.
The diffusion/source solve uses a linear conforming VEM-like polygon solver.

This is an MVP research code, not an optimized production package.
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat, lil_matrix
from scipy.sparse.linalg import spsolve, factorized
try:
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
except Exception:  # pragma: no cover
    LinearNDInterpolator = None
    NearestNDInterpolator = None
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

Array = np.ndarray

# -----------------------------------------------------------------------------
# Basic polygon quadrature and mesh helpers
# -----------------------------------------------------------------------------

def tri_quad_rule_degree5():
    """Dunavant 7-point rule on reference triangle, weights sum to 1/2."""
    r = math.sqrt(15.0)
    a1 = (6.0 - r) / 21.0
    b1 = (9.0 + 2.0 * r) / 21.0
    a2 = (6.0 + r) / 21.0
    b2 = (9.0 - 2.0 * r) / 21.0
    bary = np.array([
        [1/3, 1/3, 1/3],
        [a1, a1, b1], [a1, b1, a1], [b1, a1, a1],
        [a2, a2, b2], [a2, b2, a2], [b2, a2, a2],
    ], dtype=float)
    w = np.array([
        9.0/80.0,
        (155.0 + r)/2400.0, (155.0 + r)/2400.0, (155.0 + r)/2400.0,
        (155.0 - r)/2400.0, (155.0 - r)/2400.0, (155.0 - r)/2400.0,
    ], dtype=float)
    return bary, w


def polygon_area_centroid(poly: Array) -> Tuple[float, Array]:
    """Signed area and centroid of a simple polygon."""
    x = poly[:, 0]
    y = poly[:, 1]
    xp = np.roll(x, -1)
    yp = np.roll(y, -1)
    cross = x * yp - xp * y
    A = 0.5 * np.sum(cross)
    if abs(A) < 1e-14:
        raise ValueError("Degenerate polygon with near-zero area.")
    Cx = np.sum((x + xp) * cross) / (6.0 * A)
    Cy = np.sum((y + yp) * cross) / (6.0 * A)
    return A, np.array([Cx, Cy], dtype=float)


def polygon_diameter(poly: Array) -> float:
    d2 = 0.0
    for i in range(len(poly)):
        diff = poly[i+1:] - poly[i]
        if diff.size:
            d2 = max(d2, float(np.max(np.sum(diff * diff, axis=1))))
    return math.sqrt(d2)

def cross2d(u, v):
    return u[0] * v[1] - u[1] * v[0]

def integral_polygon(fun: Callable[[Array], Array], poly: Array) -> Array:
    """Integrate vectorized fun(points) over a polygon by centroid triangulation."""
    A_signed, c = polygon_area_centroid(poly)
    if A_signed < 0:
        poly = poly[::-1].copy()
        A_signed, c = polygon_area_centroid(poly)
    bary, w = tri_quad_rule_degree5()
    out = None
    n = len(poly)
    for i in range(n):
        a = c
        b = poly[i]
        d = poly[(i + 1) % n]
        detJ = abs(cross2d(b - a, d - a))
        pts = bary[:, [0]] * a + bary[:, [1]] * b + bary[:, [2]] * d
        vals = np.asarray(fun(pts), dtype=float)
        if vals.ndim == 0:
            vals = vals.reshape(1, 1)
        elif vals.ndim == 1:
            vals = vals.reshape(-1, 1) if vals.shape[0] == len(w) else vals.reshape(1, -1)
        contrib = detJ * np.tensordot(w, vals, axes=(0, 0))
        out = contrib if out is None else out + contrib
    return np.asarray(out).squeeze()


def make_quad_mesh(nx: int, ny: int, L: float = 1.0) -> Tuple[Array, List[List[int]]]:
    """Structured quadrilateral polygon mesh on [0,L]^2. Elements are CCW."""
    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append([L * i / nx, L * j / ny])
    node = np.asarray(nodes, dtype=float)
    def vid(i: int, j: int) -> int:
        return j * (nx + 1) + i
    elem: List[List[int]] = []
    for j in range(ny):
        for i in range(nx):
            elem.append([vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)])
    return node, elem


@dataclass
class MeshData:
    node: Array
    elem: List[List[int]]
    edge: Array                         # sorted global endpoints, shape (NE,2)
    elem2edge: List[List[int]]
    edge2elem: List[List[int]]
    bd_edge_idx: Array
    centroid: Array
    area: Array
    diameter: Array


def build_mesh_data(node: Array, elem: List[List[int]]) -> MeshData:
    node = np.asarray(node, dtype=float)
    # Ensure CCW elements.
    elem_ccw: List[List[int]] = []
    centroid = []
    area = []
    diameter = []
    for ids in elem:
        ids2 = list(ids)
        poly = node[ids2]
        A, c = polygon_area_centroid(poly)
        if A < 0:
            ids2 = ids2[::-1]
            poly = node[ids2]
            A, c = polygon_area_centroid(poly)
        elem_ccw.append(ids2)
        centroid.append(c)
        area.append(abs(A))
        diameter.append(polygon_diameter(poly))

    edge_dict: Dict[Tuple[int, int], int] = {}
    elem2edge: List[List[int]] = []
    edge2elem: List[List[int]] = []
    edges: List[Tuple[int, int]] = []
    for k, ids in enumerate(elem_ccw):
        n = len(ids)
        loc = []
        for i in range(n):
            a = ids[i]
            b = ids[(i + 1) % n]
            key = (a, b) if a < b else (b, a)
            if key not in edge_dict:
                edge_dict[key] = len(edges)
                edges.append(key)
                edge2elem.append([])
            eid = edge_dict[key]
            loc.append(eid)
            edge2elem[eid].append(k)
        elem2edge.append(loc)
    bd = [i for i, cells in enumerate(edge2elem) if len(cells) == 1]
    return MeshData(
        node=node,
        elem=elem_ccw,
        edge=np.asarray(edges, dtype=int),
        elem2edge=elem2edge,
        edge2elem=edge2elem,
        bd_edge_idx=np.asarray(bd, dtype=int),
        centroid=np.asarray(centroid, dtype=float),
        area=np.asarray(area, dtype=float),
        diameter=np.asarray(diameter, dtype=float),
    )

# -----------------------------------------------------------------------------
# Manufactured data used by default
# -----------------------------------------------------------------------------

@dataclass
class ProblemData:
    K_fun: Callable[[Array], Array]
    K_inv_fun: Callable[[Array], Array]
    div_u: Callable[[Array], Array]
    g_f: Callable[[Array], Array]
    boundary_flux: Callable[[Array], Array]
    c_initial: Callable[[Array], Array]
    c_inlet: Callable[[Array, float], Array]
    c_source: Callable[[Array, float], Array]
    source_is_zero: bool = True
    phi: float = 0.1
    d_m: float = 1e-4
    L: float = 1.0


def channel_permeability_scalar(pts: Array) -> Array:
    """Scalar permeability used in the heterogeneous channel experiment.

    k(x,y) = max(exp(-((y - 0.5 - 0.1 sin(10x))/0.1)^2), 0.01)
    """
    pts = np.atleast_2d(pts)
    x, y = pts[:, 0], pts[:, 1]
    centerline = 0.5 + 0.1 * np.sin(10.0 * x)
    k = np.exp(-((y - centerline) / 0.1) ** 2)
    return np.maximum(k, 0.01)


def default_channel_problem(
    L: float = 1.0,
    inflow_flux: float = 1.0,
    phi: float = 0.1,
    d_m: float = 1e-4,
    inlet_center: float = 0.5,
    inlet_width: float = 0.075,
    f_amp: float = 0.65,
    gf_amp: float = 0.25,
    source_amp: float = 0.85,
    sigma_source: float = 0.005,
    source_strength: float = 0.001,
) -> ProblemData:
    """Non-homogeneous Darcy miscible-displacement benchmark.

    The permeability is kept fixed as

        k(x,y) = max(exp(-((y - 0.5 - 0.1 sin(10x))/0.1)^2), 0.01).

    Darcy part:
        K^{-1} u + grad p = g_f,
        div u = f,
        u.n = g on boundary.

    The pressure is fixed at zero in the first element (p[0] = 0) to remove
    the constant-pressure nullspace.

    Point sources:  +source_strength at (0,0.5), -source_strength at (1,0.5).
    The default source_strength = 0.001 gives a crossing time of ~8-10 s.
    Decrease it further to slow down the flow.
    """

    def K_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts)
        out = np.zeros((pts.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = k
        out[:, 1, 1] = k
        return out

    def K_inv_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts)
        out = np.zeros((pts.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = 1.0 / k
        out[:, 1, 1] = 1.0 / k
        return out

    def channel_y(x: Array) -> Array:
        return 0.5 + 0.1 * np.sin(10.0 * x)

    # Shared narrow-Gaussian approximating a 2D Dirac delta.
    # The integral over R^2 is normalised to 1.
    def _point_source(pts: Array, x0: float, y0: float, sigma: float) -> Array:
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        r2 = (x - x0) ** 2 + (y - y0) ** 2
        norm = 1.0 / (2.0 * np.pi * sigma ** 2)
        return norm * np.exp(-r2 / (2.0 * sigma ** 2))

    def div_u(pts: Array) -> Array:
        """Point source +1 at (0, 0.5) and point sink -1 at (1, 0.5).

        The two point sources have zero total integral, so the Darcy
        compatibility condition ``integral_Omega f = integral_boundary g``
        is satisfied when the boundary flux is zero.
        """
        return source_strength * (_point_source(pts, 0.0, 0.5, sigma_source)
                - _point_source(pts, 1.0, 0.5, sigma_source))

    def g_f(pts: Array) -> Array:
        """Nonzero body-force term in the Darcy momentum equation."""
        pts = np.atleast_2d(pts)
        out = np.zeros((pts.shape[0], 2), dtype=float)
        return out

    def boundary_flux(pts: Array) -> Array:
        """Prescribed nonzero normal flux g = u.n on the boundary.

        Outward-normal convention:
        - left boundary x=0: negative value means inflow;
        - right boundary x=L: positive value means outflow;
        - top/bottom are impermeable.

        A mild y-dependent modulation is included but has zero boundary average,
        so the net inflow and outflow still balance.
        """
        pts = np.atleast_2d(pts)
        out = np.zeros(pts.shape[0], dtype=float)
        return out

    def c_initial(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        # A very small seed near the left part of the high-permeability channel
        # makes the first frames less empty while still representing an injected tracer.
        x, y = pts[:, 0], pts[:, 1]
        return 0 * np.exp(-((x - 0.08 * L) / (0.06 * L)) ** 2
                             -((y - channel_y(x)) / 0.055) ** 2)

    def c_inlet(pts: Array, t: float) -> Array:
        """Left-boundary injected tracer concentration."""
        pts = np.atleast_2d(pts)
        y = pts[:, 1]
        pulse = 0.85 + 0.15 * np.sin(2.0 * np.pi * t / 0.8)
        return pulse * np.exp(-((y - inlet_center) / inlet_width) ** 2)

    def c_source(pts: Array, t: float, c: Optional[Array] = None) -> Array:
        """Concentration source s(x,y,t) = (1-c)*q at the left point source.

        At (x,y) = (0, 0.5) the Darcy mass source is q = div_u = +1
        (fluid injection).  The injected fluid carries tracer at concentration 1,
        giving a tracer source f = (1 - c) * q = 1 - c at that point.

        At (x,y) = (1, 0.5) the Darcy mass sink q = div_u = -1 removes fluid
        but adds no tracer, so f = 0 there.

        Outside these two points both q = 0 and f = 0.
        """
        pts = np.atleast_2d(pts)
        if c is None:
            return np.zeros(pts.shape[0], dtype=float)
        c_arr = np.atleast_1d(np.asarray(c, dtype=float))
        # f = (1-c) * q, with q = source_strength localised at (0, 0.5)
        return source_strength * (1.0 - c_arr) * _point_source(pts, 0.0, 0.5, sigma_source)

    return ProblemData(K_fun, K_inv_fun, div_u, g_f, boundary_flux,
                       c_initial, c_inlet, c_source, source_is_zero=False,
                       phi=phi, d_m=d_m, L=L)

# -----------------------------------------------------------------------------
# Lowest-order mixed VEM Darcy solver
# -----------------------------------------------------------------------------

@dataclass
class DarcyResult:
    uh: Array
    ph: Array
    info: Dict[str, object]


def local_K_at_cell(pde: ProblemData, xK: Array) -> Tuple[Array, Array]:
    K = np.asarray(pde.K_fun(xK.reshape(1, 2))[0], dtype=float)
    Ki = np.asarray(pde.K_inv_fun(xK.reshape(1, 2))[0], dtype=float)
    return K, Ki


def mh_eval_factory(K: Array, xK: float, yK: float, hK: float):
    """Return function mh(points)->(npts,5,2), basis K*grad(h*m_{a+1})."""
    def mh(points: Array) -> Array:
        pts = np.atleast_2d(points)
        x, y = pts[:, 0], pts[:, 1]
        m2 = (x - xK) / hK
        m3 = (y - yK) / hK
        out = np.zeros((pts.shape[0], 5, 2), dtype=float)
        out[:, 0, :] = K @ np.array([1.0, 0.0])
        out[:, 1, :] = K @ np.array([0.0, 1.0])
        out[:, 2, :] = np.outer(2.0 * m2, K @ np.array([1.0, 0.0]))
        # K*[m3, m2]^T
        out[:, 3, 0] = K[0, 0] * m3 + K[0, 1] * m2
        out[:, 3, 1] = K[1, 0] * m3 + K[1, 1] * m2
        out[:, 4, :] = np.outer(2.0 * m3, K @ np.array([0.0, 1.0]))
        return out
    return mh


def scaled_m_eval(points: Array, xK: float, yK: float, hK: float) -> Array:
    pts = np.atleast_2d(points)
    x, y = pts[:, 0], pts[:, 1]
    m2 = (x - xK) / hK
    m3 = (y - yK) / hK
    return np.column_stack([m2, m3, m2**2, m2*m3, m3**2])


def solve_darcy_mixed_vem(mesh: MeshData, pde: ProblemData) -> DarcyResult:
    """Pure lowest-order mixed VEM for Darcy, following the mVEM MATLAB layout."""
    node, elem = mesh.node, mesh.elem
    NT, NE = len(elem), len(mesh.edge)
    NNdofA = 2 * NE + NT
    NNdofB = NT
    NNdof = NNdofA + NNdofB

    bd_set = set(mesh.bd_edge_idx.tolist())

    # Element-wise signs: first edge moment flips with normal orientation;
    # second edge moment does not flip because both normal and edge parameter flip.
    sgn_base: List[Array] = []
    for ids, eids in zip(elem, mesh.elem2edge):
        Nv = len(ids)
        sgnedge = np.array([1.0 if ids[i] < ids[(i+1) % Nv] else -1.0 for i in range(Nv)])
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

    for iel, ids in tqdm(enumerate(elem), total=NT, desc="Assembling Darcy mVEM"):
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
        Ne_loc = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])  # h_e n_e, outward for CCW polygon
        Te_loc = np.column_stack([-Ne_loc[:, 1], Ne_loc[:, 0]])

        # Transition matrix D: local polynomial projection basis -> local VEM dofs.
        D = np.zeros((NdofA, 5))
        for j in range(Nv):
            pa = poly[v1[j]].reshape(1, 2)
            pb = poly[v2[j]].reshape(1, 2)
            va = mh_fun(pa)[0]  # (5,2)
            vb = mh_fun(pb)[0]
            D[j, :] = 0.5 * ((va + vb) @ Ne_loc[j])
            D[Nv + j, :] = (1.0 / 12.0) * ((vb - va) @ Ne_loc[j])
            D[-1, :] += 0.5 * ((va + vb) @ Te_loc[j])

        # Elliptic projection matrix: Bs = hK*(-I1+I2), Gs=Bs*D.
        ci = np.zeros(NdofA)
        ci[:Nv] = 1.0 / areaK
        Intm = integral_polygon(lambda pts: scaled_m_eval(pts, xK, yK, hK), poly)  # 5
        I1 = np.outer(Intm, ci)  # (5,NdofA)

        rij = np.zeros((NdofA, Nv)); rij[:Nv, :] = np.eye(Nv)
        sij = np.zeros((NdofA, Nv)); sij[Nv:2*Nv, :] = np.eye(Nv)
        rija = rij - 6.0 * sij
        rije = rij
        rijb = rij + 6.0 * sij
        I2 = np.zeros((5, NdofA))
        for j in range(Nv):
            ma = scaled_m_eval(poly[v1[j]].reshape(1, 2), xK, yK, hK)[0]
            me = scaled_m_eval(np.array([[xe[j], ye[j]]]), xK, yK, hK)[0]
            mb = scaled_m_eval(poly[v2[j]].reshape(1, 2), xK, yK, hK)[0]
            I2 += (np.outer(ma, rija[:, j]) + 4.0*np.outer(me, rije[:, j]) + np.outer(mb, rijb[:, j])) / 6.0

        Bs = hK * (-I1 + I2)
        Gs = Bs @ D
        # A small regularization is not usually needed; pinv fallback prevents a hard crash on distorted meshes.
        try:
            Pis = np.linalg.solve(Gs, Bs)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(Gs) @ Bs
        Pi = D @ Pis
        I = np.eye(NdofA)

        AK = Pis.T @ Gs @ Pis + np.linalg.norm(K_inv, ord="fro") * ((I - Pi).T @ (I - Pi))
        sgnelem = sgn_base[iel]
        AK *= np.outer(sgnelem, sgnelem)

        BK = np.zeros(NdofA)
        BK[:Nv] = 1.0
        BK *= sgnelem

        # Nonhomogeneous momentum rhs: (g_f, v) approximated through projection basis mh.
        def gf_dot_mh(pts: Array) -> Array:
            gf = pde.g_f(pts)                       # (n,2)
            mhv = mh_fun(pts)                       # (n,5,2)
            return np.einsum("ni,nai->na", gf, mhv) # (n,5)
        gf_mh = np.asarray(integral_polygon(gf_dot_mh, poly), dtype=float).reshape(5)
        gK = Pis.T @ gf_mh
        gK *= sgnelem

        # Continuity rhs: (f,q), q=1 on the element.
        fK = float(integral_polygon(lambda pts: pde.div_u(pts), poly))

        indexDofA = np.array(mesh.elem2edge[iel] + [eid + NE for eid in mesh.elem2edge[iel]] + [iel + 2*NE], dtype=int)
        indexDofB = iel
        for a_loc, a_glob in enumerate(indexDofA):
            rhs_u[a_glob] += gK[a_loc]
            iiB.append(a_glob); jjB.append(indexDofB); ssB.append(BK[a_loc])
            for b_loc, b_glob in enumerate(indexDofA):
                iiA.append(a_glob); jjA.append(b_glob); ssA.append(AK[a_loc, b_loc])
        rhs_p[indexDofB] += fK

        sgnPis = Pis * sgnelem.reshape(1, -1)
        Ph.append(sgnPis)
        elem2dof.append(indexDofA)
        local_meta.append({"D": D, "Pis": sgnPis, "centroid": mesh.centroid[iel], "diameter": hK, "K": K, "poly": poly})

    A = coo_matrix((ssA, (iiA, jjA)), shape=(NNdofA, NNdofA)).tocsr()
    B = coo_matrix((ssB, (iiB, jjB)), shape=(NNdofA, NNdofB)).tocsr()
    # Fix p[0] = 0 to remove the constant-pressure nullspace (instead of mean(p)=0).
    e0 = np.zeros((NNdofB, 1))
    e0[0, 0] = 1.0
    zeroBB = csr_matrix((NNdofB, NNdofB))
    zeroA1 = csr_matrix((NNdofA, 1))
    system = bmat([
        [A, B, zeroA1],
        [B.T, zeroBB, csr_matrix(e0)],
        [zeroA1.T, csr_matrix(e0.T), csr_matrix((1, 1))]
    ], format="csr")
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

    # Strongly impose boundary velocity dofs on both edge moments.
    is_bd = np.zeros(NNdof + 1, dtype=bool)
    is_bd[mesh.bd_edge_idx] = True
    is_bd[mesh.bd_edge_idx + NE] = True
    sol = np.zeros(NNdof + 1)

    # Boundary values are computed with the local outward normal of the boundary element.
    # For a scalar normal flux g = u.n per unit edge length, the two edge moments are
    #     dof_1 ~= integral_e g ds,
    #     dof_2 ~= the same first-order edge moment used by the lowest-order mVEM code.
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

    info = {
        "mesh": mesh, "Ph": Ph, "elem2dof": elem2dof, "local_meta": local_meta,
        "A": A, "B": B, "system": system, "rhs": ff, "bd_dofs": np.where(is_bd)[0],
    }
    return DarcyResult(uh=uh, ph=ph, info=info)


def projected_velocity_at_cell_centers(result: DarcyResult) -> Array:
    """Evaluate projected mVEM velocity at element centroids via Ph*local dofs."""
    mesh: MeshData = result.info["mesh"]
    vel = np.zeros((len(mesh.elem), 2))
    for iel, meta in enumerate(result.info["local_meta"]):
        xK, yK = meta["centroid"]
        hK = meta["diameter"]
        K = meta["K"]
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[result.info["elem2dof"][iel]]  # 5 coeffs
        mhv = mh_fun(np.array([[xK, yK]]))[0]  # (5,2)
        vel[iel, :] = coeff @ mhv
    return vel

# -----------------------------------------------------------------------------
# Velocity sampling and characteristic tracing
# -----------------------------------------------------------------------------

def cell_center_sampler(mesh: MeshData, values: Array) -> Callable[[Array], Array]:
    """Interpolate cell-centered vector values. Uses LinearNDInterpolator with nearest fallback."""
    centers = mesh.centroid
    vals = np.asarray(values, dtype=float)
    if LinearNDInterpolator is not None and NearestNDInterpolator is not None and len(centers) >= 3:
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
    def sample(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]
    return sample


def departure_points_rk4(points: Array, velocity: Callable[[Array], Array], dt: float, phi: float, L: float = 1.0) -> Array:
    x0 = np.asarray(points, dtype=float)
    def a(p): return velocity(p) / phi
    k1 = a(x0)
    k2 = a(x0 - 0.5 * dt * k1)
    k3 = a(x0 - 0.5 * dt * k2)
    k4 = a(x0 - dt * k3)
    dep = x0 - (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    dep[:, 0] = np.clip(dep[:, 0], 0.0, L)
    dep[:, 1] = np.clip(dep[:, 1], 0.0, L)
    return dep

# -----------------------------------------------------------------------------
# Self-coded linear conforming VEM for concentration
# -----------------------------------------------------------------------------

@dataclass
class ScalarVEM:
    mesh: MeshData
    M: csr_matrix
    K: csr_matrix


def assemble_scalar_vem(mesh: MeshData, diffusion: float) -> ScalarVEM:
    """Linear conforming VEM-like stiffness + lumped mass on polygonal mesh.

    The stiffness follows the standard p=1 VEM H1 projection idea. The mass is a
    diagonal vertex-lumped mass. For publication-level transient VEM, replace this
    by a consistent enhanced VEM mass matrix or FEALPy's scalar VEM mass.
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
        v1 = np.arange(Nv); v2 = np.roll(v1, -1)
        Ne = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])

        D = np.column_stack([np.ones(Nv), (x - xK)/hK, (y - yK)/hK])
        B = np.zeros((3, Nv))
        B[0, :] = 1.0 / Nv  # vertex-average constraint for the constant mode
        # Integral of each boundary nodal basis against outward normal.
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
            Pis = np.linalg.solve(G, B)   # polynomial coefficients of projection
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
                ii.append(ia); jj.append(ib); ss.append(AK[a, b])
    M = csr_matrix((Mdiag, (np.arange(NN), np.arange(NN))), shape=(NN, NN))
    K = coo_matrix((ss, (ii, jj)), shape=(NN, NN)).tocsr()
    return ScalarVEM(mesh, M, K)


def nodal_interpolator(node: Array, values: Array) -> Callable[[Array], Array]:
    """Piecewise linear nodal interpolation with nearest fallback outside the convex hull."""
    vals = np.asarray(values, dtype=float)
    if LinearNDInterpolator is not None and NearestNDInterpolator is not None and len(node) >= 3:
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
    def interp(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - node[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]
    return interp


def assemble_scalar_load(mesh: MeshData, source: Callable[[Array], Array]) -> Array:
    """Simple vertex-lumped load: element integral distributed equally to vertices."""
    F = np.zeros(mesh.node.shape[0])
    for iel, ids in enumerate(mesh.elem):
        poly = mesh.node[np.array(ids, dtype=int)]
        val = float(integral_polygon(lambda pts: source(pts), poly))
        for i in ids:
            F[i] += val / len(ids)
    return F


def left_boundary_nodes(mesh: MeshData, L: float = 1.0) -> Array:
    tol = 1e-12 * max(1.0, L)
    return np.where(np.abs(mesh.node[:, 0]) <= tol)[0]


def plot_concentration_frame(mesh: MeshData, C: Array, t: float, step: int,
                             output_dir: str, pde: ProblemData,
                             overlay_channel: bool = True) -> str:
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tripcolor(mesh.node[:, 0], mesh.node[:, 1], C, shading="gouraud",
                       vmin=0.0, vmax=1.0, cmap="viridis")
    cb = fig.colorbar(tri, ax=ax)
    cb.set_label("Injected-fluid concentration")
    if overlay_channel:
        xs = np.linspace(0.0, pde.L, 400)
        ys = 0.5 + 0.1 * np.sin(10.0 * xs)
        ax.plot(xs, ys, "w--", lw=1.5, label="high-K channel center")
        ax.legend(loc="upper right", frameon=True)
    ax.set_title(f"Concentration, step={step}, t={t:.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(0.0, pde.L)
    ax.set_ylim(0.0, pde.L)
    ax.set_aspect("equal")
    fig.tight_layout()
    path = os.path.join(output_dir, f"C_step_{step:05d}.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_permeability_velocity(mesh: MeshData, pde: ProblemData, darcy: DarcyResult,
                               output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    k_node = channel_permeability_scalar(mesh.node)
    u_cell = projected_velocity_at_cell_centers(darcy)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tripcolor(mesh.node[:, 0], mesh.node[:, 1], k_node, shading="gouraud", cmap="magma")
    cb = fig.colorbar(tri, ax=ax)
    cb.set_label("permeability k(x,y)")
    skip = max(1, len(mesh.centroid) // 900)
    ax.quiver(mesh.centroid[::skip, 0], mesh.centroid[::skip, 1],
              u_cell[::skip, 0], u_cell[::skip, 1], color="white", alpha=0.75)
    xs = np.linspace(0.0, pde.L, 400)
    ys = 0.5 + 0.1 * np.sin(10.0 * xs)
    ax.plot(xs, ys, "c--", lw=1.2)
    ax.set_title("Permeability field and projected Darcy velocity")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(0.0, pde.L)
    ax.set_ylim(0.0, pde.L)
    ax.set_aspect("equal")
    fig.tight_layout()
    path = os.path.join(output_dir, "permeability_velocity.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def solve_transport_characteristic_vem(mesh: MeshData, pde: ProblemData, darcy: DarcyResult,
                                       T_end: float = 0.8, dt_cfl: float = 0.4,
                                       every_vis: int = 10,
                                       output_dir: str = "outputs_channel_mvem/frames") -> Dict[str, object]:
    """Solve tracer transport with RK4 characteristics and scalar VEM diffusion.

    The time step is chosen from a convective scale because the diffusion part is
    implicit and the characteristic method is not restricted by an explicit CFL in
    the same way as a standard Eulerian upwind method.
    """
    scalar = assemble_scalar_vem(mesh, pde.d_m)
    h = math.sqrt(np.mean(mesh.area))

    u_cell = projected_velocity_at_cell_centers(darcy)
    speed = np.linalg.norm(u_cell, axis=1)
    umax = max(float(np.max(speed)), 1e-14)
    dt0 = dt_cfl * h / umax
    nsteps = max(1, int(math.ceil(T_end / dt0)))
    # dt = T_end / nsteps
    dt = T_end / 100

    vel = cell_center_sampler(mesh, u_cell)
    C = pde.c_initial(mesh.node)
    bd_left = left_boundary_nodes(mesh, pde.L)
    is_dirichlet = np.zeros(mesh.node.shape[0], dtype=bool)
    is_dirichlet[bd_left] = True
    free = ~is_dirichlet

    # Enforce inlet value at t=0.
    C[bd_left] = pde.c_inlet(mesh.node[bd_left], 0.0)

    A = pde.phi * scalar.M + dt * scalar.K
    A_ff = A[free][:, free].tocsc()
    A_fd = A[free][:, is_dirichlet].tocsr()
    solve_free = factorized(A_ff)

    frame_paths: List[str] = []
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(mesh, C, 0.0, 0, output_dir, pde))

    zero_load = np.zeros(mesh.node.shape[0])
    mass_history: List[Tuple[float, float, float]] = []
    for n in tqdm(range(1, nsteps + 1), desc="Transport time stepping"):
        t_np1 = n * dt
        dep = departure_points_rk4(mesh.node, vel, dt, pde.phi, L=pde.L)
        C_old = nodal_interpolator(mesh.node, C)(dep)
        if getattr(pde, "source_is_zero", False):
            F = zero_load
        else:
            c_interp = nodal_interpolator(mesh.node, C)
            F = assemble_scalar_load(mesh, lambda pts, tt=t_np1, ci=c_interp: pde.c_source(pts, tt, ci(pts)))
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
            frame_paths.append(plot_concentration_frame(mesh, C, t_np1, n, output_dir, pde))

    return {"C": C, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths}

# -----------------------------------------------------------------------------
# Experiment driver
# -----------------------------------------------------------------------------

def save_summary_csv(output_dir: str, trans: Dict[str, object]) -> str:
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "transport_summary.csv")
    mass_history = np.asarray(trans["mass_history"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,total_concentration_mass,max_concentration\n")
        for t, mass, cmax in mass_history:
            f.write(f"{t},{mass},{cmax}\n")
    return path


def run_experiment(n: int = 64,
                   T_end: float = 1,
                   every_vis: int = 10,
                   output_dir: str = "outputs_channel_mvem",
                   inflow_flux: float = 1.0,
                   d_m: float = 2e-4,
                   inlet_width: float = 0.075,
                   dt_cfl: float = 0.4):
    """Run one heterogeneous-permeability tracer experiment.

    Recommended first run:
        run_experiment(n=32, every_vis=5)

    Higher-resolution run:
        run_experiment(n=64, every_vis=10)
    """
    os.makedirs(output_dir, exist_ok=True)
    frames_dir = os.path.join(output_dir, "frames")
    pde = default_channel_problem(inflow_flux=inflow_flux, d_m=d_m, inlet_width=inlet_width)

    node, elem = make_quad_mesh(n, n, L=pde.L)
    mesh = build_mesh_data(node, elem)

    print("Solving non-homogeneous Darcy flow with heterogeneous permeability...")
    darcy = solve_darcy_mixed_vem(mesh, pde)

    pv_path = plot_permeability_velocity(mesh, pde, darcy, output_dir)

    print("Solving tracer transport...")
    trans = solve_transport_characteristic_vem(
        mesh, pde, darcy, T_end=T_end, dt_cfl=dt_cfl,
        every_vis=every_vis, output_dir=frames_dir,
    )
    csv_path = save_summary_csv(output_dir, trans)

    print("\nExperiment finished.")
    print(f"n                 = {n}")
    print(f"T_end             = {T_end}")
    print(f"dt                = {trans['dt']:.6e}")
    print(f"time steps        = {trans['nsteps']}")
    print(f"max |u_h|         = {trans['umax']:.6e}")
    print(f"diffusion d_m     = {d_m:.6e}")
    print(f"inlet width       = {inlet_width:.6e}")
    print(f"fig: K and u      = {pv_path}")
    print(f"frames directory  = {frames_dir}")
    print(f"summary csv       = {csv_path}")
    return mesh, darcy, trans


if __name__ == "__main__":
    # Change these parameters as needed.  n=32 is faster for debugging;
    run_experiment(n=32, T_end=5, every_vis=10)