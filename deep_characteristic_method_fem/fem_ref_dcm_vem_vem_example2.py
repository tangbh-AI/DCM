"""
mVEM Darcy + FEM/DCM concentration + traditional CM reference
for the smooth double-well miscible displacement problem.

Changes compared to dcm_vem_vem_example2.py:
  - Darcy: lowest-order mixed VEM (mVEM) replaces scalar VEM + gradient velocity.
  - Concentration: Q1 FEM replaces scalar VEM after characteristic tracing.
  - Traditional CM reference solver (mVEM + CM + FEM) for direct comparison.
  - Enhanced visualisation from random_k_mvem_dcm_mu_c_quarter.py.

Mathematical model (unchanged):
  - Darcy flow:  u = -λ(c) ∇p,  div(u) = q_I - q_P,
                 λ(c) = κ / μ(c),  no-flux BCs.
  - Transport:   φ ∂c/∂t + u·∇c - div(d_m ∇c) = (c^I - c) q_I,
                 no-flux BCs.
  - Viscosity:   quarter-power mixing rule μ(c).

Dependencies: numpy, scipy, matplotlib, torch (no fealpy required at runtime).
"""

from __future__ import annotations

import os
import copy
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat, lil_matrix
from scipy.sparse.linalg import spsolve, factorized
from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

Array = np.ndarray

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Avoid MKL error on macOS

# ============================================================
# 1. Configuration
# ============================================================
@dataclass
class Config:
    # Domain [0, L] x [0, L]
    L: float = 1.0

    # h = 1 / (N-1), number of grid nodes per dimension.
    N: int = 128

    # Miscible displacement model parameters
    T_end: float = 2.0
    dt: float = 1e-2
    phi: float = 0.1
    kappa: float = 1.0
    d_m: float = 1e-3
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

    # Neural characteristic model parameters
    epochs_init: int = 50000
    epochs_adv: int = 25000
    epochs_sync: int = 600
    lr_ncm: float = 2e-4

    # mVEM parameters
    vem_order: int = 1

    # Output
    vis_every: int = 40
    make_interactive_plots: bool = False
    output_dir: str = "fem_ref_dcm_results"

    # CM comparison
    run_traditional_cm: bool = True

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
    """Viscosity law mu(c) on c in [0, 1]."""
    c = np.asarray(c, dtype=float)
    ratio = (CFG.mu0 / CFG.mu1) ** 0.25
    return CFG.mu0 * (ratio * c + (1.0 - c)) ** (-4.0)


def mobility_np(c):
    return CFG.kappa / mu_np(c)


# ============================================================
# 4. Mesh utilities
# ============================================================

def make_quad_mesh(nx: int, ny: int, L: float = 1.0) -> Tuple[Array, List[List[int]]]:
    """Structured quadrilateral mesh on [0,L]^2. Elements are CCW."""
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
    edge: Array
    elem2edge: List[List[int]]
    edge2elem: List[List[int]]
    bd_edge_idx: Array
    centroid: Array
    area: Array
    diameter: Array


def build_mesh_data(node: Array, elem: List[List[int]]) -> MeshData:
    node = np.asarray(node, dtype=float)
    elem_ccw: List[List[int]] = []
    centroid = []
    area = []
    diameter = []

    for ids in elem:
        ids2 = list(ids)
        poly = node[ids2]
        # polygon_area_centroid defined below
        xp = np.roll(poly[:, 0], -1)
        yp = np.roll(poly[:, 1], -1)
        cross = poly[:, 0] * yp - xp * poly[:, 1]
        A = 0.5 * np.sum(cross)
        if A < 0:
            ids2 = ids2[::-1]
            poly = node[ids2]
            cross = -cross
            A = -A
        elem_ccw.append(ids2)
        Cx = np.sum((poly[:, 0] + xp) * cross) / (6.0 * A)
        Cy = np.sum((poly[:, 1] + yp) * cross) / (6.0 * A)
        centroid.append([Cx, Cy])
        area.append(abs(A))
        d2 = 0.0
        for idx in range(len(ids2)):
            diff = poly[idx + 1:] - poly[idx]
            if diff.size:
                d2 = max(d2, float(np.max(np.sum(diff * diff, axis=1))))
        diameter.append(math.sqrt(d2))

    edge_dict: Dict[Tuple[int, int], int] = {}
    elem2edge: List[List[int]] = []
    edge2elem: List[List[int]] = []
    edges: List[Tuple[int, int]] = []
    for k, ids in enumerate(elem_ccw):
        nv = len(ids)
        loc = []
        for i in range(nv):
            a = ids[i]
            b = ids[(i + 1) % nv]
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


# ============================================================
# 5. Polygon quadrature helpers (for mVEM)
# ============================================================

def tri_quad_rule_degree5():
    """Dunavant 7-point rule on reference triangle, weights sum to 1/2."""
    r = math.sqrt(15.0)
    a1 = (6.0 - r) / 21.0
    b1 = (9.0 + 2.0 * r) / 21.0
    a2 = (6.0 + r) / 21.0
    b2 = (9.0 - 2.0 * r) / 21.0
    bary = np.array([
        [1 / 3, 1 / 3, 1 / 3],
        [a1, a1, b1], [a1, b1, a1], [b1, a1, a1],
        [a2, a2, b2], [a2, b2, a2], [b2, a2, a2],
    ], dtype=float)
    w = np.array([
        9.0 / 80.0,
        (155.0 + r) / 2400.0, (155.0 + r) / 2400.0, (155.0 + r) / 2400.0,
        (155.0 - r) / 2400.0, (155.0 - r) / 2400.0, (155.0 - r) / 2400.0,
    ], dtype=float)
    return bary, w


def polygon_area_centroid(poly: Array) -> Tuple[float, Array]:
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
        diff = poly[i + 1:] - poly[i]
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


# ============================================================
# 6. Lowest-order mixed VEM Darcy solver
# ============================================================

@dataclass
class DarcyResult:
    uh: Array
    ph: Array
    info: Dict[str, object]


def local_K_at_cell(kappa: float, concentration_sampler, xK: Array,
                    mu_resident: float, mu_injected: float) -> Tuple[Array, Array]:
    """Effective permeability tensor K_eff = kappa/mu(c) * I at cell centre."""
    if concentration_sampler is not None:
        cK = float(np.asarray(concentration_sampler(xK.reshape(1, 2))).reshape(-1)[0])
        mu_val = float(mu_np(cK))
    else:
        mu_val = mu_resident
    k_eff = kappa / mu_val
    K = np.array([[k_eff, 0.0], [0.0, k_eff]], dtype=float)
    Ki = np.array([[1.0 / k_eff, 0.0], [0.0, 1.0 / k_eff]], dtype=float)
    return K, Ki


def mh_eval_factory(K: Array, xK: float, yK: float, hK: float):
    """Return function mh(points) -> (npts, 5, 2), basis K*grad(h*m_{a+1})."""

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
    pts = np.atleast_2d(points)
    x, y = pts[:, 0], pts[:, 1]
    m2 = (x - xK) / hK
    m3 = (y - yK) / hK
    return np.column_stack([m2, m3, m2 ** 2, m2 * m3, m3 ** 2])


def solve_darcy_mixed_vem(mesh: MeshData, kappa: float,
                          mu_resident: float, mu_injected: float,
                          concentration_sampler=None,
                          source_fun: Callable[[Array], Array] = None) -> DarcyResult:
    """Pure lowest-order mixed VEM for Darcy flow with smooth source term."""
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
        sgnedge = np.array([1.0 if ids[i] < ids[(i + 1) % Nv] else -1.0 for i in range(Nv)])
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

        K, K_inv = local_K_at_cell(kappa, concentration_sampler,
                                   mesh.centroid[iel], mu_resident, mu_injected)
        mi_fun = mh_eval_factory(K, xK, yK, hK)
        v1 = np.arange(Nv)
        v2 = np.roll(v1, -1)
        x = poly[:, 0]
        y = poly[:, 1]
        xe = 0.5 * (x[v1] + x[v2])
        ye = 0.5 * (y[v1] + y[v2])
        Ne_loc = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])
        Te_loc = np.column_stack([-Ne_loc[:, 1], Ne_loc[:, 0]])

        # Transition matrix D
        D = np.zeros((NdofA, 5))
        for j in range(Nv):
            pa = poly[v1[j]].reshape(1, 2)
            pb = poly[v2[j]].reshape(1, 2)
            va = mi_fun(pa)[0]
            vb = mi_fun(pb)[0]
            D[j, :] = 0.5 * ((va + vb) @ Ne_loc[j])
            D[Nv + j, :] = (1.0 / 12.0) * ((vb - va) @ Ne_loc[j])
            D[-1, :] += 0.5 * ((va + vb) @ Te_loc[j])

        # Elliptic projection matrix
        ci = np.zeros(NdofA)
        ci[:Nv] = 1.0 / areaK
        Intm = integral_polygon(lambda pts: scaled_m_eval(pts, xK, yK, hK), poly)
        I1 = np.outer(Intm, ci)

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
            me = scaled_m_eval(np.array([[xe[j], ye[j]]]), xK, yK, hK)[0]
            mb = scaled_m_eval(poly[v2[j]].reshape(1, 2), xK, yK, hK)[0]
            I2 += (np.outer(ma, rija[:, j]) + 4.0 * np.outer(me, rije[:, j])
                   + np.outer(mb, rijb[:, j])) / 6.0

        Bs = hK * (-I1 + I2)
        Gs = Bs @ D
        try:
            Pis = np.linalg.solve(Gs, Bs)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(Gs) @ Bs
        Pi = D @ Pis
        I_ = np.eye(NdofA)

        AK = Pis.T @ Gs @ Pis + np.linalg.norm(K_inv, ord="fro") * ((I_ - Pi).T @ (I_ - Pi))
        sgnelem = sgn_base[iel]
        AK *= np.outer(sgnelem, sgnelem)

        BK = np.zeros(NdofA)
        BK[:Nv] = 1.0
        BK *= sgnelem

        # momentum rhs (g = 0 -> zero)
        gK = np.zeros(NdofA)

        # continuity rhs: integrate source function over cell
        if source_fun is not None:
            fK = float(integral_polygon(lambda pts: source_fun(pts), poly))
        else:
            fK = 0.0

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
        local_meta.append({
            "D": D, "Pis": sgnPis, "centroid": mesh.centroid[iel],
            "diameter": hK, "K": K, "poly": poly,
        })

    A = coo_matrix((ssA, (iiA, jjA)), shape=(NNdofA, NNdofA)).tocsr()
    B = coo_matrix((ssB, (iiB, jjB)), shape=(NNdofA, NNdofB)).tocsr()
    d = mesh.area.reshape(-1, 1)
    zeroBB = csr_matrix((NNdofB, NNdofB))
    zeroA1 = csr_matrix((NNdofA, 1))
    system = bmat([
        [A, B, zeroA1],
        [B.T, zeroBB, csr_matrix(d)],
        [zeroA1.T, csr_matrix(d.T), csr_matrix((1, 1))],
    ], format="csr")
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

    # Boundary condition: no-flow -> all boundary velocity DOFs = 0
    is_bd = np.zeros(NNdof + 1, dtype=bool)
    is_bd[mesh.bd_edge_idx] = True
    is_bd[mesh.bd_edge_idx + NE] = True
    sol = np.zeros(NNdof + 1)
    ff2 = ff - system @ sol
    free = ~is_bd
    sol[free] = spsolve(system[free][:, free], ff2[free])

    uh = sol[:NNdofA]
    ph = -sol[NNdofA:NNdofA + NNdofB]
    ph -= float(np.sum(ph * mesh.area) / np.sum(mesh.area))

    info = {
        "mesh": mesh, "Ph": Ph, "elem2dof": elem2dof, "local_meta": local_meta,
        "A": A, "B": B, "system": system, "rhs": ff, "bd_dofs": np.where(is_bd)[0],
    }
    return DarcyResult(uh=uh, ph=ph, info=info)


def projected_velocity_at_cell_centers(result: DarcyResult) -> Array:
    mesh: MeshData = result.info["mesh"]
    vel = np.zeros((len(mesh.elem), 2))
    for iel, meta in enumerate(result.info["local_meta"]):
        xK, yK = meta["centroid"]
        hK = meta["diameter"]
        K = meta["K"]
        mi_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[result.info["elem2dof"][iel]]
        mhv = mi_fun(np.array([[xK, yK]]))[0]
        vel[iel, :] = coeff @ mhv
    return vel


def pressure_at_cell_centers(result: DarcyResult) -> Array:
    """Piecewise-constant pressure at cell centres."""
    return result.ph


# ============================================================
# 7. Velocity sampling and characteristic tracing (RK4)
# ============================================================

def cell_center_sampler(mesh: MeshData, values: Array) -> Callable[[Array], Array]:
    """Create a velocity sampler from cell-centred values."""
    centers = mesh.centroid
    vals = np.asarray(values, dtype=float)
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
    # Fallback: nearest-neighbour
    def sample(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]

    return sample


def departure_points_rk4(points: Array, velocity: Callable[[Array], Array],
                          dt: float, phi: float, L_val: float = 1.0) -> Array:
    """RK4 backward characteristic tracing for dX/dτ = -u(X)/φ, X(0)=x^{n+1}."""
    x0 = np.asarray(points, dtype=float)

    def a(p):
        return velocity(p) / phi

    k1 = a(x0)
    k2 = a(x0 - 0.5 * dt * k1)
    k3 = a(x0 - 0.5 * dt * k2)
    k4 = a(x0 - dt * k3)
    dep = x0 - (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    dep[:, 0] = np.clip(dep[:, 0], 0.0, L_val)
    dep[:, 1] = np.clip(dep[:, 1], 0.0, L_val)
    return dep


# ============================================================
# 8. FEM Q1 (bilinear quadrilateral) for concentration
# ============================================================

def q1_shape_functions(xi: float, eta: float) -> Tuple[Array, Array, Array]:
    """Q1 shape functions and derivatives on reference element [-1,1]^2."""
    N = np.array([
        (1.0 - xi) * (1.0 - eta) * 0.25,
        (1.0 + xi) * (1.0 - eta) * 0.25,
        (1.0 + xi) * (1.0 + eta) * 0.25,
        (1.0 - xi) * (1.0 + eta) * 0.25,
    ])
    dN_dxi = np.array([
        -(1.0 - eta) * 0.25, (1.0 - eta) * 0.25,
        (1.0 + eta) * 0.25, -(1.0 + eta) * 0.25,
    ])
    dN_deta = np.array([
        -(1.0 - xi) * 0.25, -(1.0 + xi) * 0.25,
        (1.0 + xi) * 0.25, (1.0 - xi) * 0.25,
    ])
    return N, dN_dxi, dN_deta


def q1_element_matrices(poly: Array, diffusion: float) -> Tuple[Array, Array]:
    """
    Compute element mass and stiffness matrices for a Q1 quadrilateral.
    Uses 2×2 Gauss-Legendre quadrature.
    """
    gp = 1.0 / math.sqrt(3.0)
    quad_pts = np.array([[-gp, -gp], [gp, -gp], [gp, gp], [-gp, gp]])
    quad_w = np.array([1.0, 1.0, 1.0, 1.0])

    Me = np.zeros((4, 4))
    Ke = np.zeros((4, 4))

    for (xi, eta), w in zip(quad_pts, quad_w):
        N, dN_dxi, dN_deta = q1_shape_functions(xi, eta)

        # Jacobian: dx/dξ = Σ dN_a/dξ * x_a, etc.
        dx_dxi = np.dot(dN_dxi, poly[:, 0])
        dx_deta = np.dot(dN_deta, poly[:, 0])
        dy_dxi = np.dot(dN_dxi, poly[:, 1])
        dy_deta = np.dot(dN_deta, poly[:, 1])

        detJ = dx_dxi * dy_deta - dx_deta * dy_dxi
        if detJ <= 0:
            raise ValueError(f"Negative Jacobian determinant: {detJ}")

        inv_detJ = 1.0 / detJ
        # dN/dx = (dN/dξ * dy/dη - dN/dη * dy/dξ) / detJ
        # dN/dy = (dN/dη * dx/dξ - dN/dξ * dx/dη) / detJ
        dN_dx = (dN_dxi * dy_deta - dN_deta * dy_dxi) * inv_detJ
        dN_dy = (dN_deta * dx_dxi - dN_dxi * dx_deta) * inv_detJ

        Me += np.outer(N, N) * (detJ * w)
        Ke += (np.outer(dN_dx, dN_dx) + np.outer(dN_dy, dN_dy)) * (diffusion * detJ * w)

    return Me, Ke


def q1_element_source(poly: Array, source_fun: Callable[[Array], Array]) -> Array:
    """Integrate source_fun(x) * N_i(x) over a Q1 element using 2×2 Gauss."""
    gp = 1.0 / math.sqrt(3.0)
    quad_pts = np.array([[-gp, -gp], [gp, -gp], [gp, gp], [-gp, gp]])
    quad_w = np.array([1.0, 1.0, 1.0, 1.0])

    Fe = np.zeros(4)
    for (xi, eta), w in zip(quad_pts, quad_w):
        N, dN_dxi, dN_deta = q1_shape_functions(xi, eta)

        # Physical coordinate of quadrature point
        x_q = np.dot(N, poly[:, 0])
        y_q = np.dot(N, poly[:, 1])
        pt = np.array([[x_q, y_q]])

        dx_dxi = np.dot(dN_dxi, poly[:, 0])
        dx_deta = np.dot(dN_deta, poly[:, 0])
        dy_dxi = np.dot(dN_dxi, poly[:, 1])
        dy_deta = np.dot(dN_deta, poly[:, 1])
        detJ = dx_dxi * dy_deta - dx_deta * dy_dxi

        f_val = float(source_fun(pt))
        Fe += N * (f_val * detJ * w)

    return Fe


class FEMQ1ConcentrationSolver:
    """
    FEM (Q1) solver for the characteristic-transformed concentration equation:

        φ (c^{n+1} - c_char) / dt  -  div(d_m ∇c^{n+1})  =  f_char

    with no-flux natural BC.  The system is:

        (φ M + dt·K) C_new  =  φ M · C_char  +  dt · F_char

    where M = mass matrix, K = stiffness matrix.
    """

    def __init__(self, node: Array, elem: List[List[int]],
                 dt: float, porosity: float, diffusion: float,
                 L_val: float):
        self.node = node
        self.elem = elem
        self.dt = dt
        self.porosity = porosity
        self.diffusion = diffusion
        self.L = L_val
        self.NN = node.shape[0]
        self.NE = len(elem)

        print("Assembling FEM Q1 mass and diffusion matrices...")
        self.M, self.K = self._assemble_matrices()

        # Pre-factorize the constant system matrix
        self.A_sys = porosity * self.M + dt * self.K
        print("Factorizing FEM system matrix...")
        self.solver = factorized(self.A_sys.tocsc())

    def _assemble_matrices(self) -> Tuple[csr_matrix, csr_matrix]:
        M = lil_matrix((self.NN, self.NN), dtype=float)
        K = lil_matrix((self.NN, self.NN), dtype=float)

        for iel, ids in enumerate(self.elem):
            ids_arr = np.array(ids, dtype=int)
            poly = self.node[ids_arr]
            Me, Ke = q1_element_matrices(poly, self.diffusion)
            for a, ia in enumerate(ids_arr):
                for b, ib in enumerate(ids_arr):
                    M[ia, ib] += Me[a, b]
                    K[ia, ib] += Ke[a, b]

        return M.tocsr(), K.tocsr()

    def assemble_source(self, source_fun: Callable[[Array], Array]) -> Array:
        """Assemble source vector ∫ f(x) N_i(x) dx."""
        F = np.zeros(self.NN)
        for iel, ids in enumerate(self.elem):
            ids_arr = np.array(ids, dtype=int)
            poly = self.node[ids_arr]
            Fe = q1_element_source(poly, source_fun)
            for a, ia in enumerate(ids_arr):
                F[ia] += Fe[a]
        return F

    def step(self, c_char_dof: Array,
             source_fun: Callable[[Array], Array]) -> Array:
        """One implicit Euler step."""
        F = self.assemble_source(source_fun)
        rhs = self.porosity * (self.M @ c_char_dof.reshape(-1)) + self.dt * F
        return self.solver(rhs)


# ============================================================
# 9. Grid utility functions
# ============================================================

def grid_values_from_points(points, values, N_val: int, L_val: float):
    """Map nodal values on a structured box mesh back to an N x N grid.

    grid[i, j] corresponds to (x_i, y_j) — consistent with
    np.meshgrid(..., indexing="ij") used for pcolormesh.
    """
    points = np.asarray(points)
    values = np.asarray(values).reshape(-1)
    grid = np.zeros((N_val, N_val), dtype=float)
    xs = np.linspace(0.0, L_val, N_val)
    ys = np.linspace(0.0, L_val, N_val)
    for k, (px, py) in enumerate(points):
        i = int(np.argmin(np.abs(xs - px)))
        j = int(np.argmin(np.abs(ys - py)))
        grid[i, j] = values[k]
    return grid


def sample_grid_bilinear(field, points, L_val: float):
    """Bilinearly sample an N x N grid field at arbitrary points in [0, L]^2.

    field[i, j] stores the value at (x_i, y_j) — the first index is x,
    the second is y, consistent with grid_values_from_points and
    np.meshgrid(..., indexing="ij").
    """
    field = np.asarray(field)
    points = np.asarray(points, dtype=float)
    original_shape = points.shape[:-1]
    pts = points.reshape(-1, 2)
    N0, N1 = field.shape
    assert N0 == N1
    Ng = N0
    hx = L_val / (Ng - 1)

    xp = np.clip(pts[:, 0], 0.0, L_val) / hx
    yp = np.clip(pts[:, 1], 0.0, L_val) / hx

    i0 = np.floor(xp).astype(int)
    j0 = np.floor(yp).astype(int)
    i0 = np.clip(i0, 0, Ng - 2)
    j0 = np.clip(j0, 0, Ng - 2)
    i1 = i0 + 1
    j1 = j0 + 1

    tx = xp - i0
    ty = yp - j0

    # field[i, j] convention
    v00 = field[i0, j0]
    v10 = field[i1, j0]
    v01 = field[i0, j1]
    v11 = field[i1, j1]

    vals = (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )
    return vals.reshape(original_shape)


def nodal_interpolator(node: Array, values: Array) -> Callable[[Array], Array]:
    """Create a nodal interpolator from scattered data."""
    vals = np.asarray(values, dtype=float)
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

    def interp(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - node[None, :, :]) ** 2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]

    return interp


# ============================================================
# 10. Neural characteristic model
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


def train_to_values(net: nn.Module, optimizer: optim.Optimizer,
                    x_train: torch.Tensor, y_train: torch.Tensor,
                    epochs: int, desc: Optional[str] = None):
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
# 11. Visualization (enhanced, from random_k reference)
# ============================================================

if CFG.make_interactive_plots:
    plt.ion()


def plot_concentration_frame(node: Array, elem: List[List[int]],
                             C: Array, t: float, step: int,
                             cfg: Config, tag: str = "") -> str:
    """Plot a single concentration field."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tricontourf(node[:, 0], node[:, 1], C, levels=15,
                         vmin=0.0, vmax=1.0, cmap="viridis")
    cb = fig.colorbar(tri, ax=ax)
    cb.set_label("Concentration")
    ax.plot(cfg.inj_x, cfg.inj_y, "ko", markersize=8, label="Injector")
    ax.plot(cfg.prod_x, cfg.prod_y, "ks", markersize=8, label="Producer")
    ax.legend(loc="upper right", frameon=True)
    suffix = f"_{tag}" if tag else ""
    ax.set_title(f"Concentration [{tag}], step={step}, t={t:.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(0.0, cfg.L)
    ax.set_ylim(0.0, cfg.L)
    ax.set_aspect("equal")
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, f"C{suffix}_step_{step:05d}.png")
    fig.savefig(path, dpi=180)
    if cfg.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)
    return path


def plot_concentration_comparison(node: Array, elem: List[List[int]],
                                  c_dcm: Array, c_cm: Array,
                                  t: float, step: int, cfg: Config,
                                  metrics: Optional[Dict[str, float]] = None) -> str:
    """Side-by-side comparison: DCM, CM, and difference field."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    diff = c_dcm - c_cm

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))

    im0 = axes[0].tricontourf(node[:, 0], node[:, 1], c_dcm,
                              levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[0].set_title("DCM (PINN+FEM) concentration")
    axes[0].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5)
    axes[0].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5)
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].tricontourf(node[:, 0], node[:, 1], c_cm,
                              levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[1].set_title("CM (traditional) concentration")
    axes[1].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5)
    axes[1].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5)
    fig.colorbar(im1, ax=axes[1])

    vmax = max(float(np.max(np.abs(diff))), 1e-14)
    im2 = axes[2].tricontourf(node[:, 0], node[:, 1], diff,
                              levels=15, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    title2 = f"Difference (DCM - CM), t={t:.4f}"
    if metrics is not None:
        title2 += f"\nL2={metrics['l2']:.3e}, relL2={metrics['rel_l2']:.3e}, Linf={metrics['linf']:.3e}"
    axes[2].set_title(title2)
    fig.colorbar(im2, ax=axes[2])

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(0.0, cfg.L)
        ax.set_ylim(0.0, cfg.L)
        ax.set_aspect("equal")

    fig.suptitle(f"Step {step}, t = {t:.4f}")
    fig.tight_layout()
    path = os.path.join(cfg.output_dir, f"comparison_step_{step:05d}.png")
    fig.savefig(path, dpi=180)
    if cfg.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)
    return path


def plot_velocity_pressure(node: Array, elem: List[List[int]],
                           mesh: MeshData, darcy: DarcyResult,
                           cfg: Config, tag: str = "") -> str:
    """Plot pressure field and Darcy velocity."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    u_cell = projected_velocity_at_cell_centers(darcy)
    p_cell = darcy.ph

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.0))

    # Pressure (piecewise constant per cell)
    im0 = axes[0].tripcolor(mesh.centroid[:, 0], mesh.centroid[:, 1],
                            p_cell, shading="gouraud", cmap="coolwarm")
    axes[0].set_title("Pressure (mVEM)")
    axes[0].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=8, label="Injector")
    axes[0].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=8, label="Producer")
    axes[0].legend(loc="best")
    fig.colorbar(im0, ax=axes[0])

    # Velocity
    skip = max(1, len(mesh.centroid) // 900)
    axes[1].quiver(mesh.centroid[::skip, 0], mesh.centroid[::skip, 1],
                   u_cell[::skip, 0], u_cell[::skip, 1], color="black", alpha=0.7)
    speed = np.linalg.norm(u_cell, axis=1)
    im1 = axes[1].tripcolor(mesh.centroid[:, 0], mesh.centroid[:, 1],
                            speed, shading="gouraud", cmap="viridis")
    axes[1].set_title("Darcy velocity |u_h| (mVEM)")
    fig.colorbar(im1, ax=axes[1])

    for ax in axes:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_xlim(0.0, cfg.L)
        ax.set_ylim(0.0, cfg.L)
        ax.set_aspect("equal")

    fig.tight_layout()
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(cfg.output_dir, f"darcy{suffix}.png")
    fig.savefig(path, dpi=200)
    if cfg.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)
    return path


def plot_error_history(error_history: List[Dict[str, float]], cfg: Config) -> str:
    """Plot L2, relative L2, and Linf error vs time."""
    if not error_history:
        return ""
    os.makedirs(cfg.output_dir, exist_ok=True)

    # Save CSV
    csv_path = os.path.join(cfg.output_dir, "error_history.csv")
    keys = ["time", "l2", "rel_l2", "linf", "mass_dcm", "mass_cm",
            "mass_abs_err", "mass_rel_err"]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in error_history:
            f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")

    t_arr = np.array([row["time"] for row in error_history], dtype=float)
    l2 = np.array([row["l2"] for row in error_history], dtype=float)
    rel_l2 = np.array([row["rel_l2"] for row in error_history], dtype=float)
    linf = np.array([row["linf"] for row in error_history], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    axes[0].semilogy(t_arr, l2, "o-", markersize=2, label="L2 error")
    axes[0].semilogy(t_arr, rel_l2, "s-", markersize=2, label="Relative L2 error")
    axes[0].semilogy(t_arr, linf, "^-", markersize=2, label="Linf error")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("error")
    axes[0].set_title("Error history: DCM vs CM")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    mass_dcm = np.array([row["mass_dcm"] for row in error_history], dtype=float)
    mass_cm = np.array([row["mass_cm"] for row in error_history], dtype=float)
    axes[1].plot(t_arr, mass_dcm, "o-", markersize=2, label="DCM mass")
    axes[1].plot(t_arr, mass_cm, "s-", markersize=2, label="CM mass")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("total mass")
    axes[1].set_title("Mass conservation comparison")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    path = os.path.join(cfg.output_dir, "error_history.png")
    fig.savefig(path, dpi=200)
    if cfg.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)
    return path


def save_snapshot(step, current_time, darcy, u_cell, c_grid, node, X, Y, x, cfg):
    """Rich snapshot: pressure, velocity, concentration, and centreline."""
    os.makedirs(cfg.output_dir, exist_ok=True)
    mid_j = cfg.N // 2
    p_cell = darcy.ph

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))

    # Pressure
    im0 = axes[0, 0].tripcolor(
        darcy.info["mesh"].centroid[:, 0], darcy.info["mesh"].centroid[:, 1],
        p_cell, shading="gouraud", cmap="coolwarm")
    axes[0, 0].set_title(f"Pressure p_h, t={current_time:.3f}")
    axes[0, 0].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5, label="Injector")
    axes[0, 0].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5, label="Producer")
    axes[0, 0].legend(loc="best")
    fig.colorbar(im0, ax=axes[0, 0])

    # Pressure contours
    axes[0, 1].tricontourf(
        darcy.info["mesh"].centroid[:, 0], darcy.info["mesh"].centroid[:, 1],
        p_cell, levels=20, cmap="coolwarm")
    axes[0, 1].set_title("Pressure contours")
    axes[0, 1].set_aspect("equal")

    # Velocity quiver
    skip = max(1, cfg.N // 24)
    speed = np.linalg.norm(u_cell, axis=1)
    axes[0, 2].quiver(
        darcy.info["mesh"].centroid[::skip, 0],
        darcy.info["mesh"].centroid[::skip, 1],
        u_cell[::skip, 0], u_cell[::skip, 1],
    )
    axes[0, 2].set_title("Darcy velocity field u_h")
    axes[0, 2].set_aspect("equal")

    # Speed
    im1 = axes[1, 0].tripcolor(
        darcy.info["mesh"].centroid[:, 0], darcy.info["mesh"].centroid[:, 1],
        speed, shading="gouraud", cmap="viridis")
    axes[1, 0].set_title("Velocity magnitude |u_h|")
    fig.colorbar(im1, ax=axes[1, 0])

    # Concentration
    im2 = axes[1, 1].pcolormesh(X, Y, c_grid, shading="auto", cmap="viridis",
                                vmin=0.0, vmax=1.0)
    axes[1, 1].plot(cfg.inj_x, cfg.inj_y, "ko", markersize=5)
    axes[1, 1].plot(cfg.prod_x, cfg.prod_y, "ks", markersize=5)
    axes[1, 1].set_title(f"Concentration c_h, t={current_time:.3f}")
    fig.colorbar(im2, ax=axes[1, 1])

    # Centreline
    axes[1, 2].plot(x, c_grid[:, mid_j], label="Predicted concentration")
    axes[1, 2].set_ylim(-0.05, 1.05)
    axes[1, 2].set_title("Concentration centreline y = L/2")
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)

    for axx in axes.ravel():
        axx.set_xlabel("x")
        axx.set_ylabel("y")

    plt.tight_layout()

    path = os.path.join(cfg.output_dir, f"snapshot_step_{step:05d}.png")
    fig.savefig(path, dpi=200)
    print(f"  Snapshot saved to {path}")

    if cfg.make_interactive_plots:
        fig.canvas.draw_idle()
        plt.show(block=False)
        plt.pause(0.05)
    else:
        plt.close(fig)


# ============================================================
# 12. Error metrics
# ============================================================

def compute_dcm_cm_error(c_dcm_dof: Array, c_cm_dof: Array,
                         M_mass: csr_matrix, phi: float) -> Dict[str, float]:
    """Compute L2, relative L2, Linf and mass errors between DCM and CM."""
    diff = c_dcm_dof - c_cm_dof
    l2 = math.sqrt(float(diff @ (M_mass @ diff)))
    norm_cm = math.sqrt(float(c_cm_dof @ (M_mass @ c_cm_dof)))
    rel_l2 = l2 / max(norm_cm, 1e-14)
    linf = float(np.max(np.abs(diff)))
    mass_dcm = float(np.sum(M_mass.diagonal() * c_dcm_dof))
    mass_cm = float(np.sum(M_mass.diagonal() * c_cm_dof))
    return {
        "l2": l2, "rel_l2": rel_l2, "linf": linf,
        "mass_dcm": mass_dcm, "mass_cm": mass_cm,
        "mass_abs_err": abs(mass_dcm - mass_cm),
        "mass_rel_err": abs(mass_dcm - mass_cm) / (abs(mass_cm) + 1e-14),
    }


# ============================================================
# 13. DCM Transport Solver (mVEM Darcy + NCM + FEM concentration)
# ============================================================

def solve_transport_dcm(
    mesh: MeshData, node: Array, elem: List[List[int]],
    cfg: Config, darcy_initial: DarcyResult,
    fem_solver: FEMQ1ConcentrationSolver,
    net_c: NCMNet, optimizer_c: optim.Optimizer,
    dof_pts: Array, pts_dof_t: torch.Tensor,
) -> Dict[str, object]:
    """DCM transport: neural network characteristic tracing + FEM diffusion."""
    nsteps = int(round(cfg.T_end / cfg.dt))

    u_cell = projected_velocity_at_cell_centers(darcy_initial)
    vel = cell_center_sampler(mesh, u_cell)
    darcy_current = darcy_initial

    # Concentration tracking
    C_dof = np.zeros(node.shape[0], dtype=float)

    mass_history: List[Tuple[float, float, float]] = []

    def refresh_darcy(net: NCMNet):
        def conc_sampler(pts: Array) -> Array:
            return eval_net_numpy(net, np.atleast_2d(pts))

        result = solve_darcy_mixed_vem(
            mesh, cfg.kappa, cfg.mu0, cfg.mu1,
            concentration_sampler=conc_sampler,
            source_fun=q_total_np,
        )
        u_cell_new = projected_velocity_at_cell_centers(result)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return result, u_cell_new, vel_new

    for n in tqdm(range(1, nsteps + 1), desc="DCM transport"):
        t_np1 = n * cfg.dt

        # A. Deep RK4 characteristic tracing via frozen network
        dep = departure_points_rk4(dof_pts, vel, cfg.dt, cfg.phi, L_val=cfg.L)
        net_c_frozen = copy.deepcopy(net_c)
        for param in net_c_frozen.parameters():
            param.requires_grad = False
        C_target_np = eval_net_numpy(net_c_frozen, dep).reshape(-1, 1)
        C_target_t = torch.tensor(C_target_np.astype(np.float32), device=device)

        # B. Train network to C_target (advection step)
        loss_adv = train_to_values(
            net=net_c, optimizer=optimizer_c,
            x_train=pts_dof_t, y_train=C_target_t,
            epochs=cfg.epochs_adv,
        )

        # C. Evaluate network at DOF points for FEM diffusion
        C_char_dof = eval_net_numpy(net_c, dof_pts).reshape(-1)

        # D. FEM implicit Euler diffusion solve
        def source_current(points):
            c_eval = eval_net_numpy(net_c, points)
            return (cfg.c_inj - c_eval) * qI_np(points)

        C_new = fem_solver.step(c_char_dof=C_char_dof, source_fun=source_current)
        C_dof = C_new.reshape(-1)

        # E. Sync: train network to FEM solution
        C_new_t = torch.tensor(C_dof.astype(np.float32).reshape(-1, 1), device=device)
        loss_sync = train_to_values(
            net=net_c, optimizer=optimizer_c,
            x_train=pts_dof_t, y_train=C_new_t,
            epochs=cfg.epochs_sync,
        )

        # F. Update Darcy velocity (concentration-dependent viscosity)
        darcy_current, u_cell, vel = refresh_darcy(net_c)

        # G. Mass tracking
        mass_val = cfg.phi * float(fem_solver.M.diagonal() @ C_dof)
        mass_history.append((t_np1, mass_val, float(np.max(C_dof))))

        if n == 1 or n % max(1, nsteps // 50) == 0 or n == nsteps:
            desc_str = f"t={t_np1:.3f} adv={loss_adv:.2e} sync={loss_sync:.2e} mass={mass_val:.4f}"
            if hasattr(tqdm, "write"):
                pass  # updated via set_postfix in outer loop

    return {
        "C_dof": C_dof, "darcy": darcy_current, "u_cell": u_cell,
        "mass_history": np.asarray(mass_history), "net_c": net_c,
    }


# ============================================================
# 14. Traditional CM Transport Solver (mVEM + CM + FEM)
# ============================================================

def solve_transport_cm(
    mesh: MeshData, node: Array, elem: List[List[int]],
    cfg: Config, darcy_initial: DarcyResult,
    fem_solver: FEMQ1ConcentrationSolver,
    dof_pts: Array,
) -> Dict[str, object]:
    """Traditional CM: nodal interpolation characteristic tracing + FEM diffusion."""
    nsteps = int(round(cfg.T_end / cfg.dt))

    C_dof = np.zeros(node.shape[0], dtype=float)

    u_cell = projected_velocity_at_cell_centers(darcy_initial)
    vel = cell_center_sampler(mesh, u_cell)
    darcy_current = darcy_initial

    mass_history: List[Tuple[float, float, float]] = []

    def refresh_darcy(C_cur: Array):
        conc_sampler = nodal_interpolator(node, C_cur)

        def conc_fun(pts: Array) -> Array:
            return np.clip(conc_sampler(pts), 0.0, 1.0)

        result = solve_darcy_mixed_vem(
            mesh, cfg.kappa, cfg.mu0, cfg.mu1,
            concentration_sampler=conc_fun,
            source_fun=q_total_np,
        )
        u_cell_new = projected_velocity_at_cell_centers(result)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return result, u_cell_new, vel_new

    for n in tqdm(range(1, nsteps + 1), desc="CM transport"):
        t_np1 = n * cfg.dt

        # A. RK4 characteristic tracing
        dep = departure_points_rk4(dof_pts, vel, cfg.dt, cfg.phi, L_val=cfg.L)

        # B. Interpolate concentration at departure points
        interp = nodal_interpolator(node, C_dof)
        C_char_dof = np.clip(interp(dep), 0.0, 1.0)

        # C. FEM implicit Euler diffusion solve
        def source_current(points):
            c_eval = nodal_interpolator(node, C_char_dof)(points)
            return (cfg.c_inj - c_eval) * qI_np(points)

        C_new = fem_solver.step(c_char_dof=C_char_dof, source_fun=source_current)
        C_dof = np.clip(C_new.reshape(-1), 0.0, 1.0)

        # D. Update Darcy velocity
        darcy_current, u_cell, vel = refresh_darcy(C_dof)

        # E. Mass tracking
        mass_val = cfg.phi * float(fem_solver.M.diagonal() @ C_dof)
        mass_history.append((t_np1, mass_val, float(np.max(C_dof))))

    return {
        "C_dof": C_dof, "darcy": darcy_current, "u_cell": u_cell,
        "mass_history": np.asarray(mass_history),
    }


# ============================================================
# 15. Main program
# ============================================================

def main(cfg: Config):
    os.makedirs(cfg.output_dir, exist_ok=True)

    print("\n" + "=" * 70)
    print("mVEM Darcy + FEM/DCM concentration + CM reference")
    print("Double-well miscible displacement problem")
    print("=" * 70)
    print(f"  N = {cfg.N},  h = {cfg.L / (cfg.N - 1):.6e}")
    print(f"  T_end = {cfg.T_end},  dt = {cfg.dt},  steps = {num_steps}")
    print(f"  phi = {cfg.phi},  kappa = {cfg.kappa},  d_m = {cfg.d_m}")
    print(f"  mu0 = {cfg.mu0},  mu1 = {cfg.mu1}")
    print(f"  epochs_init = {cfg.epochs_init}, epochs_adv = {cfg.epochs_adv}, epochs_sync = {cfg.epochs_sync}")

    # -----------------------------------------------------------------
    # Mesh
    # -----------------------------------------------------------------
    print("\n[Stage 1] Building structured quadrilateral mesh...")
    nx = cfg.N - 1
    ny = cfg.N - 1
    node, elem = make_quad_mesh(nx, ny, cfg.L)
    mesh = build_mesh_data(node, elem)
    print(f"  Elements: {len(mesh.elem)}, Nodes: {mesh.node.shape[0]}, Edges: {len(mesh.edge)}")

    x = np.linspace(0.0, cfg.L, cfg.N)
    y = np.linspace(0.0, cfg.L, cfg.N)
    X, Y = np.meshgrid(x, y, indexing="ij")

    # -----------------------------------------------------------------
    # FEM concentration solver (shared between DCM and CM)
    # -----------------------------------------------------------------
    print("\n[Stage 2] Building FEM Q1 concentration solver...")
    fem_solver = FEMQ1ConcentrationSolver(
        node=node, elem=elem,
        dt=cfg.dt, porosity=cfg.phi, diffusion=cfg.d_m,
        L_val=cfg.L,
    )
    # Separate FEM solver for CM (same structure, separate instance for clarity)
    fem_solver_cm = FEMQ1ConcentrationSolver(
        node=node, elem=elem,
        dt=cfg.dt, porosity=cfg.phi, diffusion=cfg.d_m,
        L_val=cfg.L,
    )

    # -----------------------------------------------------------------
    # Initial Darcy solve (c = 0 everywhere)
    # -----------------------------------------------------------------
    print("\n[Stage 3] Solving initial Darcy flow (c = 0)...")
    darcy_initial = solve_darcy_mixed_vem(
        mesh, cfg.kappa, cfg.mu0, cfg.mu1,
        concentration_sampler=None,  # c = 0 → mu = mu0
        source_fun=q_total_np,
    )
    u_cell_initial = projected_velocity_at_cell_centers(darcy_initial)
    speed_initial = np.linalg.norm(u_cell_initial, axis=1)
    print(f"  Pressure range: [{darcy_initial.ph.min():.6e}, {darcy_initial.ph.max():.6e}]")
    print(f"  Velocity range: [{speed_initial.min():.6e}, {speed_initial.max():.6e}]")

    # Plot initial Darcy field
    plot_velocity_pressure(node, elem, mesh, darcy_initial, cfg, tag="initial")

    # -----------------------------------------------------------------
    # DOF points
    # -----------------------------------------------------------------
    dof_pts = node.copy()
    pts_dof_t = torch.tensor(dof_pts, dtype=torch.float32, device=device)

    # -----------------------------------------------------------------
    # Initial concentration visualisation
    # -----------------------------------------------------------------
    C0_dof = np.zeros(node.shape[0], dtype=float)
    C0_grid = grid_values_from_points(dof_pts, C0_dof, cfg.N, cfg.L)
    save_snapshot(0, 0.0, darcy_initial, u_cell_initial, C0_grid, node, X, Y, x, cfg)

    # =================================================================
    # DCM Branch
    # =================================================================
    print("\n[Stage 4] Initializing PINN concentration network...")
    net_c = NCMNet().to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=cfg.lr_ncm)

    print("  Pretraining at c = 0...")
    C0_t = torch.zeros((dof_pts.shape[0], 1), dtype=torch.float32, device=device)
    loss_init = train_to_values(net_c, optimizer_c, pts_dof_t, C0_t,
                                cfg.epochs_init, desc="NCM init")
    print(f"  Initial fit MSE: {loss_init:.3e}")

    print("\n[Stage 5] Running DCM transport solver...")
    result_dcm = solve_transport_dcm(
        mesh=mesh, node=node, elem=elem,
        cfg=cfg, darcy_initial=darcy_initial,
        fem_solver=fem_solver,
        net_c=net_c, optimizer_c=optimizer_c,
        dof_pts=dof_pts, pts_dof_t=pts_dof_t,
    )

    C_dcm = result_dcm["C_dof"]
    C_dcm_grid = grid_values_from_points(dof_pts, C_dcm, cfg.N, cfg.L)

    # =================================================================
    # CM Branch (traditional reference)
    # =================================================================
    result_cm = None
    error_history: List[Dict[str, float]] = []

    if cfg.run_traditional_cm:
        print("\n[Stage 6] Running traditional CM transport solver (reference)...")
        result_cm = solve_transport_cm(
            mesh=mesh, node=node, elem=elem,
            cfg=cfg, darcy_initial=darcy_initial,
            fem_solver=fem_solver_cm,
            dof_pts=dof_pts,
        )

        C_cm = result_cm["C_dof"]
        C_cm_grid = grid_values_from_points(dof_pts, C_cm, cfg.N, cfg.L)

        # -----------------------------------------------------------------
        # Error metrics and comparison
        # -----------------------------------------------------------------
        print("\n[Stage 7] Computing DCM vs CM error metrics...")
        final_metrics = compute_dcm_cm_error(C_dcm, C_cm, fem_solver.M, cfg.phi)
        final_metrics["time"] = cfg.T_end
        final_metrics["step"] = num_steps
        error_history.append(final_metrics)

        # Also compute errors at intermediate times from mass history
        # (using final-state concentrations; intermediate states require checkpointing)
        for i, (t_val, mass_d, mass_c) in enumerate(
            zip(result_dcm["mass_history"][:, 0],
                result_dcm["mass_history"][:, 1],
                result_cm["mass_history"][:, 1])
        ):
            pass  # mass history already tracked

        # Comparison plot at final time
        print("  Saving final comparison plot...")
        plot_concentration_comparison(
            node, elem, C_dcm, C_cm, cfg.T_end, num_steps, cfg,
            metrics=final_metrics,
        )

        # Error history plot
        plot_error_history(error_history, cfg)

        # Save mass history CSV
        mass_csv = os.path.join(cfg.output_dir, "mass_history.csv")
        with open(mass_csv, "w") as f:
            f.write("time,mass_dcm,max_dcm,mass_cm,max_cm\n")
            for i in range(min(len(result_dcm["mass_history"]), len(result_cm["mass_history"]))):
                t_m = result_dcm["mass_history"][i, 0]
                md = result_dcm["mass_history"][i, 1]
                mx_d = result_dcm["mass_history"][i, 2]
                mc = result_cm["mass_history"][i, 1]
                mx_c = result_cm["mass_history"][i, 2]
                f.write(f"{t_m},{md},{mx_d},{mc},{mx_c}\n")

    # =================================================================
    # Final visualisation
    # =================================================================
    print("\n[Stage 8] Generating final visualisation...")

    # DCM concentration frame
    plot_concentration_frame(node, elem, C_dcm, cfg.T_end, num_steps, cfg, tag="dcm")
    if result_cm is not None:
        plot_concentration_frame(node, elem, result_cm["C_dof"], cfg.T_end, num_steps, cfg, tag="cm")

    # Darcy at final state
    plot_velocity_pressure(node, elem, mesh, result_dcm["darcy"], cfg, tag="final")

    # Final snapshot
    save_snapshot(
        num_steps, cfg.T_end, result_dcm["darcy"],
        result_dcm["u_cell"], C_dcm_grid,
        node, X, Y, x, cfg,
    )

    # =================================================================
    # Summary
    # =================================================================
    print("\n" + "=" * 70)
    print("Simulation finished.")
    print("=" * 70)
    print(f"  N                      = {cfg.N}")
    print(f"  T_end                  = {cfg.T_end}")
    print(f"  dt                     = {cfg.dt:.6e}")
    print(f"  time steps             = {num_steps}")
    print(f"  d_m                    = {cfg.d_m:.6e}")
    print(f"  phi                    = {cfg.phi}")
    print(f"  kappa                  = {cfg.kappa}")
    print(f"  mu(c=0)                = {cfg.mu0}")
    print(f"  mu(c=1)                = {cfg.mu1}")
    print(f"  DCM concentration range = [{C_dcm.min():.6e}, {C_dcm.max():.6e}]")
    mass_dcm_final = cfg.phi * float(fem_solver.M.diagonal() @ C_dcm)
    print(f"  DCM total mass          = {mass_dcm_final:.6e}")
    if result_cm is not None:
        print(f"  CM concentration range  = [{result_cm['C_dof'].min():.6e}, {result_cm['C_dof'].max():.6e}]")
        mass_cm_final = cfg.phi * float(fem_solver.M.diagonal() @ result_cm["C_dof"])
        print(f"  CM total mass           = {mass_cm_final:.6e}")
        if error_history:
            m = error_history[-1]
            print(f"  Final L2 error          = {m['l2']:.6e}")
            print(f"  Final rel L2 error      = {m['rel_l2']:.6e}")
            print(f"  Final Linf error        = {m['linf']:.6e}")
            print(f"  Mass abs error          = {m['mass_abs_err']:.6e}")

    print(f"\nResults saved to: {cfg.output_dir}")

    # Keep plots open if interactive
    if cfg.make_interactive_plots:
        plt.ioff()
        plt.show()

    return mesh, result_dcm, result_cm, net_c, error_history


# ============================================================
# 16. Entry point
# ============================================================

if __name__ == "__main__":
    main(CFG)
