from __future__ import annotations

import os
import math
from types import SimpleNamespace
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

import numpy as np
from tqdm import tqdm
from scipy.sparse import coo_matrix, csr_matrix, bmat, lil_matrix
from scipy.sparse.linalg import spsolve
try:
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
except Exception:  # pragma: no cover
    LinearNDInterpolator = None
    NearestNDInterpolator = None

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

Array = np.ndarray

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # for macOS with Intel MKL

# =============================================================================
# 0. Reproducibility
# =============================================================================

def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =============================================================================
# 1. Polygon mesh, quadrature and utilities
# =============================================================================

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


def cross2d(u, v):
    return u[0] * v[1] - u[1] * v[0]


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
        diff = poly[i+1:] - poly[i]
        if diff.size:
            d2 = max(d2, float(np.max(np.sum(diff * diff, axis=1))))
    return math.sqrt(d2)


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
        loc = []
        Nv = len(ids)
        for i in range(Nv):
            a = ids[i]
            b = ids[(i + 1) % Nv]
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


# =============================================================================
# 2. Manufactured high-contrast Darcy miscible displacement problem
# =============================================================================

@dataclass
class ProblemData:
    K: Array
    K_inv: Array
    phi: float
    d_m: float
    amp_c: float

    def K_fun(self, pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.broadcast_to(self.K, (pts.shape[0], 2, 2)).copy()

    def K_inv_fun(self, pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.broadcast_to(self.K_inv, (pts.shape[0], 2, 2)).copy()

    def p_exact(self, pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return np.sin(np.pi * x) * np.sin(np.pi * y) - 4.0 / (np.pi ** 2)

    def grad_p_exact(self, pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([
            np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
            np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
        ])

    def u_exact(self, pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([
            np.sin(np.pi * x) * np.cos(np.pi * y),
            -np.cos(np.pi * x) * np.sin(np.pi * y),
        ])

    def div_u(self, pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0])

    def g_f(self, pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        u = self.u_exact(pts)
        gp = self.grad_p_exact(pts)
        return u @ self.K_inv.T + gp

    def c_exact(self, pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return 2.0 + self.amp_c * np.exp(-t) * np.cos(np.pi * x) * np.cos(np.pi * y)

    def grad_c_exact(self, pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        a = self.amp_c * np.exp(-t)
        return np.column_stack([
            -a * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
            -a * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
        ])

    def c_source(self, pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        a = self.amp_c * np.exp(-t)
        coscos = np.cos(np.pi * x) * np.cos(np.pi * y)
        c_t = -a * coscos
        lap_c = -2.0 * np.pi ** 2 * a * coscos
        adv = np.sum(self.u_exact(pts) * self.grad_c_exact(pts, t), axis=1)
        return self.phi * c_t + adv - self.d_m * lap_c


# torch versions for PINN
class TorchProblem:
    def __init__(self, pde: ProblemData, device: torch.device):
        self.pde = pde
        self.device = device
        self.Kinv_x = float(pde.K_inv[0, 0])
        self.Kinv_y = float(pde.K_inv[1, 1])

    def p_exact(self, x, y):
        return torch.sin(torch.pi * x) * torch.sin(torch.pi * y) - 4.0 / (math.pi ** 2)

    def u_exact(self, x, y):
        return torch.sin(torch.pi * x) * torch.cos(torch.pi * y)

    def v_exact(self, x, y):
        return -torch.cos(torch.pi * x) * torch.sin(torch.pi * y)

    def div_u(self, x, y):
        return torch.zeros_like(x)

    def gf_x(self, x, y):
        u = self.u_exact(x, y)
        dpdx = torch.pi * torch.cos(torch.pi * x) * torch.sin(torch.pi * y)
        return self.Kinv_x * u + dpdx

    def gf_y(self, x, y):
        v = self.v_exact(x, y)
        dpdy = torch.pi * torch.sin(torch.pi * x) * torch.cos(torch.pi * y)
        return self.Kinv_y * v + dpdy


# =============================================================================
# 3. Lowest-order mixed VEM Darcy solver
# =============================================================================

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
    """Return mh(points)->(npts,5,2), basis K*grad(h*m_{a+1})."""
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
    return np.column_stack([m2, m3, m2**2, m2*m3, m3**2])


def solve_darcy_mixed_vem(mesh: MeshData, pde: ProblemData) -> DarcyResult:
    node, elem = mesh.node, mesh.elem
    NT, NE = len(elem), len(mesh.edge)
    NNdofA = 2 * NE + NT
    NNdofB = NT
    NNdof = NNdofA + NNdofB

    bd_set = set(mesh.bd_edge_idx.tolist())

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

    for iel, ids in enumerate(elem):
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
        Ne_loc = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])
        Te_loc = np.column_stack([-Ne_loc[:, 1], Ne_loc[:, 0]])

        D = np.zeros((NdofA, 5))
        for j in range(Nv):
            pa = poly[v1[j]].reshape(1, 2)
            pb = poly[v2[j]].reshape(1, 2)
            va = mh_fun(pa)[0]
            vb = mh_fun(pb)[0]
            D[j, :] = 0.5 * ((va + vb) @ Ne_loc[j])
            D[Nv + j, :] = (1.0 / 12.0) * ((vb - va) @ Ne_loc[j])
            D[-1, :] += 0.5 * ((va + vb) @ Te_loc[j])

        ci = np.zeros(NdofA)
        ci[:Nv] = 1.0 / areaK
        Intm = integral_polygon(lambda pts: scaled_m_eval(pts, xK, yK, hK), poly)
        I1 = np.outer(Intm, ci)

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

        def gf_dot_mh(pts: Array) -> Array:
            gf = pde.g_f(pts)
            mhv = mh_fun(pts)
            return np.einsum("ni,nai->na", gf, mhv)

        gf_mh = np.asarray(integral_polygon(gf_dot_mh, poly), dtype=float).reshape(5)
        gK = Pis.T @ gf_mh
        gK *= sgnelem

        fK = float(integral_polygon(lambda pts: pde.div_u(pts), poly))

        indexDofA = np.array(mesh.elem2edge[iel]
                             + [eid + NE for eid in mesh.elem2edge[iel]]
                             + [iel + 2*NE], dtype=int)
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
        local_meta.append({"D": D, "Pis": sgnPis, "centroid": mesh.centroid[iel],
                           "diameter": hK, "K": K, "poly": poly})

    A = coo_matrix((ssA, (iiA, jjA)), shape=(NNdofA, NNdofA)).tocsr()
    B = coo_matrix((ssB, (iiB, jjB)), shape=(NNdofA, NNdofB)).tocsr()
    d = mesh.area.reshape(-1, 1)
    system = bmat([
        [A, B, csr_matrix((NNdofA, 1))],
        [B.T, csr_matrix((NNdofB, NNdofB)), csr_matrix(d)],
        [csr_matrix((1, NNdofA)), csr_matrix(d.T), csr_matrix((1, 1))]
    ], format="csr")
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

    # Strongly impose boundary velocity moments from exact flux.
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
            Ne = np.array([b[1] - a[1], a[0] - b[0]])
            ua = pde.u_exact(a.reshape(1, 2))[0]
            um = pde.u_exact(m.reshape(1, 2))[0]
            ub = pde.u_exact(b.reshape(1, 2))[0]
            boundary_values_1[eid] = np.dot((ua + 4.0*um + ub) / 6.0, Ne)
            boundary_values_2[eid] = np.dot((ub - ua) / 12.0, Ne)
            seen_bd.add(eid)
    sol[mesh.bd_edge_idx] = boundary_values_1[mesh.bd_edge_idx]
    sol[mesh.bd_edge_idx + NE] = boundary_values_2[mesh.bd_edge_idx]

    ff2 = ff - system @ sol
    free = ~is_bd
    sol[free] = spsolve(system[free][:, free], ff2[free])

    uh = sol[:NNdofA]
    ph = -sol[NNdofA:NNdofA + NNdofB]
    ph -= float(np.sum(ph * mesh.area) / np.sum(mesh.area))

    info = {
        "mesh": mesh, "Ph": Ph, "elem2dof": elem2dof, "local_meta": local_meta,
        "A": A, "B": B, "system": system, "rhs": ff,
    }
    return DarcyResult(uh=uh, ph=ph, info=info)


def projected_velocity_at_cell_centers(result: DarcyResult) -> Array:
    mesh: MeshData = result.info["mesh"]
    vel = np.zeros((len(mesh.elem), 2))
    for iel, meta in enumerate(result.info["local_meta"]):
        xK, yK = meta["centroid"]
        hK = meta["diameter"]
        K = meta["K"]
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[result.info["elem2dof"][iel]]
        mhv = mh_fun(np.array([[xK, yK]]))[0]
        vel[iel, :] = coeff @ mhv
    return vel


# =============================================================================
# 4. Multi-scale PINN Darcy solver
# =============================================================================

class SubNet(nn.Module):
    def __init__(self, k: float, width: int = 32, feat: int = 32):
        super().__init__()
        self.k = float(k)
        self.net = nn.Sequential(
            nn.Linear(2, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, feat), nn.Tanh(),
        )

    def forward(self, x):
        return self.net(self.k * x)


class MultiScalePINN(nn.Module):
    def __init__(self, scales=(1.0, 4.0, 16.0, 100.0), width: int = 32, feat: int = 32):
        super().__init__()
        self.subnets = nn.ModuleList([SubNet(k, width=width, feat=feat) for k in scales])
        self.combiner = nn.Sequential(
            nn.Linear(feat * len(scales), 128), nn.Tanh(),
            nn.Linear(128, 128), nn.Tanh(),
            nn.Linear(128, 3),  # u, v, p
        )

    def forward(self, x):
        return self.combiner(torch.cat([s(x) for s in self.subnets], dim=-1))


class AdaptiveSampler:
    """Simple adaptive sampler; used only when --adaptive-pinn is enabled."""
    def __init__(self, L: float, sigmas=(0.5, 10.0, 500.0), stage_ratio=0.25, threshold=0.75):
        self.L = float(L)
        self.sigmas = sigmas
        self.stage_ratio = float(stage_ratio)
        self.threshold = float(threshold)

    def generate_points(self, Nc: int, device: torch.device) -> torch.Tensor:
        selected = []
        max_stage_points = max(1, int(Nc * self.stage_ratio))
        for sigma in self.sigmas:
            cand = torch.rand(10 * Nc, 2, device=device) * self.L
            x, y = cand[:, 0], cand[:, 1]
            du_dx = torch.pi * torch.cos(torch.pi*x) * torch.cos(torch.pi*y)
            du_dy = -torch.pi * torch.sin(torch.pi*x) * torch.sin(torch.pi*y)
            dv_dx = torch.pi * torch.sin(torch.pi*x) * torch.sin(torch.pi*y)
            dv_dy = -torch.pi * torch.cos(torch.pi*x) * torch.cos(torch.pi*y)
            dp_dx = torch.pi * torch.cos(torch.pi*x) * torch.sin(torch.pi*y)
            dp_dy = torch.pi * torch.sin(torch.pi*x) * torch.cos(torch.pi*y)
            grad_norm = torch.sqrt(du_dx**2 + du_dy**2 + dv_dx**2 + dv_dy**2 + dp_dx**2 + dp_dy**2 + 1e-12)
            f = 1.0 / grad_norm
            weights = torch.exp(-f**2 / (2.0 * sigma**2))
            good = cand[weights > self.threshold]
            if good.numel() > 0:
                n_keep = min(good.shape[0], max_stage_points)
                selected.append(good[torch.randperm(good.shape[0], device=device)[:n_keep]])
        if selected:
            pts = torch.cat(selected, dim=0)
        else:
            pts = torch.empty(0, 2, device=device)
        if pts.shape[0] < Nc:
            pts = torch.cat([pts, torch.rand(Nc - pts.shape[0], 2, device=device) * self.L], dim=0)
        return pts[:Nc].detach()


def boundary_points(num_per_side: int, L: float, device: torch.device) -> torch.Tensor:
    r = torch.rand(num_per_side, device=device) * L
    pts = torch.cat([
        torch.stack([r, torch.zeros_like(r)], dim=1),
        torch.stack([r, torch.ones_like(r) * L], dim=1),
        torch.stack([torch.zeros_like(r), r], dim=1),
        torch.stack([torch.ones_like(r) * L, r], dim=1),
    ], dim=0)
    return pts


def train_multiscale_pinn(
    pde: ProblemData,
    epochs: int,
    num_f: int,
    num_bc: int,
    lr: float,
    device: torch.device,
    adaptive: bool = False,
    print_every: int = 500,
    pressure_bc_weight: float = 1.0,
    lbfgs_steps: int = 0,
) -> MultiScalePINN:
    tp = TorchProblem(pde, device)
    net = MultiScalePINN(scales=(1.0, 2.0, 8.0, 16.0), width=16, feat=16).to(device)
    opt = optim.Adam(net.parameters(), lr=lr)

    if adaptive:
        f_pts_base = AdaptiveSampler(1.0).generate_points(num_f, device)
    else:
        f_pts_base = torch.rand(num_f, 2, device=device)
    bc_pts = boundary_points(max(1, num_bc // 4), 1.0, device)

    def closure_loss() -> Tuple[torch.Tensor, Dict[str, float]]:
        f_pts = f_pts_base.detach().clone().requires_grad_(True)
        pred = net(f_pts)
        u = pred[:, 0:1]
        v = pred[:, 1:2]
        p = pred[:, 2:3]

        du = torch.autograd.grad(u, f_pts, grad_outputs=torch.ones_like(u), create_graph=True)[0]
        dv = torch.autograd.grad(v, f_pts, grad_outputs=torch.ones_like(v), create_graph=True)[0]
        dp = torch.autograd.grad(p, f_pts, grad_outputs=torch.ones_like(p), create_graph=True)[0]
        du_dx = du[:, 0:1]
        dv_dy = dv[:, 1:2]
        dp_dx = dp[:, 0:1]
        dp_dy = dp[:, 1:2]
        x = f_pts[:, 0:1]
        y = f_pts[:, 1:2]

        res_div = du_dx + dv_dy - tp.div_u(x, y)
        res_mom_x = tp.Kinv_x * u + dp_dx - tp.gf_x(x, y)
        res_mom_y = tp.Kinv_y * v + dp_dy - tp.gf_y(x, y)
        loss_pde = torch.mean(res_div**2 + res_mom_x**2 + res_mom_y**2)

        pred_bc = net(bc_pts)
        xb = bc_pts[:, 0:1]
        yb = bc_pts[:, 1:2]
        u_ex = tp.u_exact(xb, yb)
        v_ex = tp.v_exact(xb, yb)
        p_ex = tp.p_exact(xb, yb)
        loss_bc_uv = torch.mean((pred_bc[:, 0:1] - u_ex)**2 + (pred_bc[:, 1:2] - v_ex)**2)
        loss_bc_p = torch.mean((pred_bc[:, 2:3] - p_ex)**2)

        loss_mean = torch.mean(p)**2
        loss = loss_pde + 10.0 * loss_bc_uv + pressure_bc_weight * loss_bc_p + 0.1 * loss_mean
        info = {"pde": float(loss_pde.detach().cpu()),
                "bc_uv": float(loss_bc_uv.detach().cpu()),
                "bc_p": float(loss_bc_p.detach().cpu()),
                "mean": float(loss_mean.detach().cpu())}
        return loss, info

    pbar = tqdm(range(1, epochs + 1), desc="[PINN Adam]", unit="ep", ncols=120)
    for ep in pbar:
        opt.zero_grad()
        loss, info = closure_loss()
        loss.backward()
        opt.step()
        if print_every > 0 and (ep % print_every == 0 or ep == 1 or ep == epochs):
            pbar.write(f"[PINN Adam] epoch={ep:6d}/{epochs}, loss={loss.item():.3e}, "
                       f"pde={info['pde']:.3e}, bc_uv={info['bc_uv']:.3e}, bc_p={info['bc_p']:.3e}")
        pbar.set_postfix({"loss": f"{loss.item():.3e}", "pde": f"{info['pde']:.3e}"})

    if lbfgs_steps > 0:
        lbfgs = optim.LBFGS(net.parameters(), max_iter=lbfgs_steps, tolerance_grad=1e-10,
                            tolerance_change=1e-12, line_search_fn="strong_wolfe")
        counter = {"n": 0}
        pbar_lbfgs = tqdm(total=lbfgs_steps, desc="[PINN LBFGS]", unit="it", ncols=120)

        def lbfgs_closure():
            lbfgs.zero_grad()
            loss, info = closure_loss()
            loss.backward()
            counter["n"] += 1
            pbar_lbfgs.update(1)
            pbar_lbfgs.set_postfix({"loss": f"{loss.item():.3e}", "pde": f"{info['pde']:.3e}"})
            if print_every > 0 and counter["n"] % print_every == 0:
                pbar_lbfgs.write(f"[PINN LBFGS] iter={counter['n']:6d}/{lbfgs_steps}, loss={loss.item():.3e}, pde={info['pde']:.3e}")
            return loss

        lbfgs.step(lbfgs_closure)
        pbar_lbfgs.close()

    return net


def eval_pinn_on_points(net: MultiScalePINN, pts: Array, device: torch.device, batch: int = 65536) -> Tuple[Array, Array]:
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, pts.shape[0], batch):
            xb = torch.tensor(pts[i:i+batch], dtype=torch.float32, device=device)
            outs.append(net(xb).detach().cpu().numpy())
    out = np.vstack(outs)
    u = out[:, 0:2]
    p = out[:, 2]
    return u, p


def make_pinn_velocity_sampler(net: MultiScalePINN, device: torch.device) -> Callable[[Array], Array]:
    def vel(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        u, _ = eval_pinn_on_points(net, pts2, device)
        return u
    return vel


# =============================================================================
# 5. Scalar conforming VEM concentration solver and DCM characteristic mapping
# =============================================================================

@dataclass
class ScalarVEM:
    mesh: MeshData
    M: csr_matrix
    K: csr_matrix


def assemble_scalar_vem(mesh: MeshData, diffusion: float) -> ScalarVEM:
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
        B[0, :] = 1.0 / Nv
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
                ii.append(ia); jj.append(ib); ss.append(AK[a, b])
    M = csr_matrix((Mdiag, (np.arange(NN), np.arange(NN))), shape=(NN, NN))
    K = coo_matrix((ss, (ii, jj)), shape=(NN, NN)).tocsr()
    return ScalarVEM(mesh, M, K)


def nodal_interpolator(node: Array, values: Array) -> Callable[[Array], Array]:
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
    F = np.zeros(mesh.node.shape[0])
    for ids in mesh.elem:
        poly = mesh.node[np.array(ids, dtype=int)]
        val = float(integral_polygon(lambda pts: source(pts), poly))
        for i in ids:
            F[i] += val / len(ids)
    return F


def cell_center_sampler(mesh: MeshData, values: Array) -> Callable[[Array], Array]:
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
    def a(p):
        return velocity(p) / phi
    k1 = a(x0)
    k2 = a(x0 - 0.5 * dt * k1)
    k3 = a(x0 - 0.5 * dt * k2)
    k4 = a(x0 - dt * k3)
    dep = x0 - (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    dep[:, 0] = np.clip(dep[:, 0], 0.0, L)
    dep[:, 1] = np.clip(dep[:, 1], 0.0, L)
    return dep


class DCMNet(nn.Module):
    """Deep Characteristic Mapping: x_{n+1} -> c^n(X_d(x_{n+1}))."""
    def __init__(self, width: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, width), nn.Tanh(),
            nn.Linear(width, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def fit_dcm_to_characteristic(
    dcm: DCMNet,
    nodes: Array,
    target: Array,
    epochs: int,
    lr: float,
    device: torch.device,
    batch_size: int = 4096,
) -> Array:
    if epochs <= 0:
        return target.copy()
    dcm.train()
    opt = optim.Adam(dcm.parameters(), lr=lr)
    X = torch.tensor(nodes, dtype=torch.float32, device=device)
    Y = torch.tensor(target.reshape(-1, 1), dtype=torch.float32, device=device)
    n = X.shape[0]
    pbar = tqdm(range(epochs), desc="[DCM fit]", unit="ep", ncols=120)
    for _ in pbar:
        if batch_size >= n:
            xb, yb = X, Y
        else:
            idx = torch.randint(0, n, (batch_size,), device=device)
            xb, yb = X[idx], Y[idx]
        opt.zero_grad()
        pred = dcm(xb)
        loss = torch.mean((pred - yb) ** 2)
        loss.backward()
        opt.step()
        pbar.set_postfix({"loss": f"{loss.item():.3e}"})
    dcm.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, n, batch_size):
            outs.append(dcm(X[i:i+batch_size]).detach().cpu().numpy().reshape(-1))
    return np.concatenate(outs)


def solve_transport_dcm_vem(
    mesh: MeshData,
    pde: ProblemData,
    velocity: Callable[[Array], Array],
    T_end: float,
    dt: float,
    dcm_epochs: int,
    dcm_lr: float,
    adv_epochs: int,
    adv_lr: float,
    sys_epochs: int,
    sys_lr: float,
    device: torch.device,
    label: str = "method",
) -> Dict[str, object]:
    """Solve transport with DCM + VEM using a fixed time step dt.

    Deep Characteristic Method (DCM) with three training phases per step:
      A. Convection training: fit net_c(x) to net_c_prev(X_d(x)) on mesh nodes,
         where X_d(x) are departure points traced back along characteristics.
      B. VEM diffusion + source solve to obtain c^{n+1}.
      C. Sync training: fine-tune net_c to match the post-diffusion result,
         keeping a single continuous network across all time steps.

    Reference: dcm_fem_vem_for_darcy.py (Stages 3–4).
    """

    import copy

    if T_end <= 0:
        raise ValueError("T_end must be positive.")
    if dt <= 0:
        raise ValueError("dt must be positive.")

    scalar = assemble_scalar_vem(mesh, pde.d_m)
    nsteps = max(1, int(math.ceil(T_end / dt)))

    # --- Phase 0: initial condition training (fit net_c to c(0) on nodes) ---
    C0_exact = pde.c_exact(mesh.node, 0.0)
    net_c = DCMNet(width=64).to(device)
    _ = fit_dcm_to_characteristic(net_c, mesh.node, C0_exact,
                                  epochs=dcm_epochs, lr=dcm_lr, device=device)
    # net_c now represents the concentration at t=0; it will be reused and
    # continuously updated across all time steps (no re-initialisation).

    C = C0_exact.copy()   # nodal values, overwritten each step
    t_old = 0.0
    actual_steps: List[float] = []
    batch_size = 65536

    pbar = tqdm(range(1, nsteps + 1), desc=f"[{label} DCM+VEM]", unit="step", ncols=140)
    for n in pbar:
        step_dt = min(dt, T_end - t_old)
        if step_dt <= 0:
            break
        t_np1 = t_old + step_dt

        # ================================================================
        # A.  CONVECTION TRAINING  (特征线对流训练)
        #     Deep-copy the current network, trace departure points,
        #     then train net_c so that  net_c(x) ≈ net_c_prev(X_d(x)).
        # ================================================================
        net_c_prev = copy.deepcopy(net_c).to(device)
        net_c_prev.eval()
        for p in net_c_prev.parameters():
            p.requires_grad = False

        dep = departure_points_rk4(mesh.node, velocity, step_dt, pde.phi, L=1.0)

        # Evaluate frozen previous network at departure points → target C_char
        with torch.no_grad():
            dep_tensor = torch.tensor(dep, dtype=torch.float32, device=device)
            C_char_chunks = []
            for i in range(0, dep_tensor.shape[0], batch_size):
                C_char_chunks.append(
                    net_c_prev(dep_tensor[i:i + batch_size]).detach().cpu().numpy().reshape(-1)
                )
            C_char = np.concatenate(C_char_chunks)

        # Train net_c on mesh nodes to reproduce the characteristic values
        loss_adv_value = None
        if adv_epochs > 0:
            _ = fit_dcm_to_characteristic(net_c, mesh.node, C_char,
                                          epochs=adv_epochs, lr=adv_lr, device=device)
            # After this, net_c(mesh.node) ≈ c^n(X_d(x)) — the convected field

        # Evaluate the (now convected) network at mesh nodes for diffusion RHS
        net_c.eval()
        with torch.no_grad():
            node_tensor = torch.tensor(mesh.node, dtype=torch.float32, device=device)
            C_star_chunks = []
            for i in range(0, node_tensor.shape[0], batch_size):
                C_star_chunks.append(
                    net_c(node_tensor[i:i + batch_size]).detach().cpu().numpy().reshape(-1)
                )
            C_star = np.concatenate(C_star_chunks)

        # ================================================================
        # B.  VEM DIFFUSION + SOURCE SOLVE  (VEM求解扩散+源项)
        # ================================================================
        A_mat = pde.phi * scalar.M + step_dt * scalar.K
        F = assemble_scalar_load(mesh, lambda pts, tt=t_np1: pde.c_source(pts, tt))
        rhs = pde.phi * (scalar.M @ C_star) + step_dt * F
        C = spsolve(A_mat, rhs)

        # ================================================================
        # C.  SYNC TRAINING  (同步训练：将VEM结果回归到网络)
        #     Fine-tune the SAME net_c to match the post-diffusion result.
        # ================================================================
        loss_sync_value = None
        if sys_epochs > 0:
            _ = fit_dcm_to_characteristic(net_c, mesh.node, C,
                                          epochs=sys_epochs, lr=sys_lr, device=device)

        actual_steps.append(step_dt)
        t_old = t_np1

        # compute current concentration error vs exact solution
        Cex_cur = pde.c_exact(mesh.node, t_np1)
        err_cur = C - Cex_cur
        L2_cur = math.sqrt(max(float(err_cur @ (scalar.M @ err_cur)), 0.0))
        relL2_cur = L2_cur / math.sqrt(max(float(Cex_cur @ (scalar.M @ Cex_cur)), 1e-30))
        Linf_cur = float(np.max(np.abs(err_cur)))

        pbar.set_postfix({"L2": f"{L2_cur:.3e}", "Linf": f"{Linf_cur:.3e}"})

        if n == 1 or n == nsteps or n % max(1, nsteps // 5) == 0:
            pbar.write(f"[{label} DCM+VEM] step={n:4d}/{nsteps}, t={t_np1:.4e}, dt={step_dt:.4e}, "
                       f"L2={L2_cur:.4e}, relL2={relL2_cur:.4e}, Linf={Linf_cur:.4e}")

    # final errors
    Cex = pde.c_exact(mesh.node, T_end)
    err = C - Cex
    L2 = math.sqrt(max(float(err @ (scalar.M @ err)), 0.0))
    relL2 = L2 / math.sqrt(max(float(Cex @ (scalar.M @ Cex)), 1e-30))
    Linf = float(np.max(np.abs(err)))
    return {"C": C, "C_exact": Cex, "L2": L2, "relL2": relL2, "Linf": Linf,
            "dt": dt, "nsteps": len(actual_steps), "M": scalar.M,
            "actual_steps": actual_steps}


# =============================================================================
# 6. Error measurement and plotting
# =============================================================================

def darcy_errors_mvem(mesh: MeshData, pde: ProblemData, result: DarcyResult) -> Dict[str, float]:
    u_h = projected_velocity_at_cell_centers(result)
    u_ex = pde.u_exact(mesh.centroid)
    p_ex = pde.p_exact(mesh.centroid)
    p_ex -= np.sum(p_ex * mesh.area) / np.sum(mesh.area)
    p_h = result.ph.copy()
    p_h -= np.sum(p_h * mesh.area) / np.sum(mesh.area)

    ue = u_h - u_ex
    pe = p_h - p_ex
    u_L2 = math.sqrt(float(np.sum(mesh.area * np.sum(ue * ue, axis=1))))
    p_L2 = math.sqrt(float(np.sum(mesh.area * pe * pe)))
    u_rel = u_L2 / math.sqrt(float(np.sum(mesh.area * np.sum(u_ex * u_ex, axis=1))))
    p_rel = p_L2 / math.sqrt(float(np.sum(mesh.area * p_ex * p_ex)))
    return {"u_L2": u_L2, "p_L2": p_L2, "u_relL2": u_rel, "p_relL2": p_rel}


def darcy_errors_pinn(mesh: MeshData, pde: ProblemData, net: MultiScalePINN, device: torch.device) -> Dict[str, float]:
    u_h, p_h = eval_pinn_on_points(net, mesh.centroid, device)
    u_ex = pde.u_exact(mesh.centroid)
    p_ex = pde.p_exact(mesh.centroid)
    p_ex -= np.sum(p_ex * mesh.area) / np.sum(mesh.area)
    p_h -= np.sum(p_h * mesh.area) / np.sum(mesh.area)

    ue = u_h - u_ex
    pe = p_h - p_ex
    u_L2 = math.sqrt(float(np.sum(mesh.area * np.sum(ue * ue, axis=1))))
    p_L2 = math.sqrt(float(np.sum(mesh.area * pe * pe)))
    u_rel = u_L2 / math.sqrt(float(np.sum(mesh.area * np.sum(u_ex * u_ex, axis=1))))
    p_rel = p_L2 / math.sqrt(float(np.sum(mesh.area * p_ex * p_ex)))
    return {"u_L2": u_L2, "p_L2": p_L2, "u_relL2": u_rel, "p_relL2": p_rel}


def save_comparison_plots(outdir: str, mesh: MeshData, pde: ProblemData,
                          pinn_c: Array, mvem_c: Array, T_end: float) -> None:
    os.makedirs(outdir, exist_ok=True)
    x = mesh.node[:, 0]
    y = mesh.node[:, 1]
    cex = pde.c_exact(mesh.node, T_end)
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    data = [pinn_c, cex, np.abs(pinn_c - cex), mvem_c, cex, np.abs(mvem_c - cex)]
    titles = ["PINN-DCM-VEM c", "Exact c", "PINN |error|",
              "mVEM-DCM-VEM c", "Exact c", "mVEM |error|"]
    for ax, z, title in zip(axes.ravel(), data, titles):
        im = ax.tripcolor(x, y, z, shading="gouraud")
        ax.set_aspect("equal")
        ax.set_title(title)
        fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "concentration_comparison.png"), dpi=200)
    plt.close(fig)


def write_csv(outdir: str, rows: List[Dict[str, object]]) -> str:
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "errors_high_contrast_darcy_dcm_vem.csv")
    keys = ["method", "p_L2", "u_L2", "c_L2", "p_relL2", "u_relL2", "c_relL2", "c_Linf", "dt", "nsteps"]
    with open(path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for r in rows:
            f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
    return path


# =============================================================================
# 7. Main driver
# =============================================================================

def main(config: Optional[Dict[str, object]] = None):
    """Main driver.

    所有常用可调参数均放在文件最后的 USER_CONFIG 中。
    需要修改算例时，优先只改 USER_CONFIG，不需要再改 main 内部代码。
    """
    if config is None:
        config = USER_CONFIG

    default_config = {
        "mesh": 8,
        "T": 2.0,
        "dt": 1.0e-3,
        "dm": 5e-3,
        "amp_c": 0.2,

        "pinn_epochs": 800,
        "pinn_lr": 2e-4,
        "num_f": 8000,
        "num_bc": 2000,
        "adaptive_pinn": False,
        "pressure_bc_weight": 1.0,
        "lbfgs_steps": 0,

        "dcm_epochs": 10000,
        "dcm_lr": 5e-4,
        "adv_epochs": 2000,
        "adv_lr": 5e-4,
        "sys_epochs": 200,
        "sys_lr": 1e-3,

        "seed": 1234,
        "outdir": "outputs_high_contrast_darcy_dcm_vem",
        "device": "auto",
        "torch_threads": 1,

        "K_diag": (1.0, 10000.0),
        "phi": 1.0,
    }
    default_config.update(config)
    args = SimpleNamespace(**default_config)

    set_seed(int(args.seed))
    if int(args.torch_threads) > 0:
        torch.set_num_threads(int(args.torch_threads))
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(str(args.device))
    print(f"Using device: {device}")

    K = np.diag([float(args.K_diag[0]), float(args.K_diag[1])])
    pde = ProblemData(K=K, K_inv=np.linalg.inv(K), phi=float(args.phi), d_m=float(args.dm), amp_c=float(args.amp_c))

    node, elem = make_quad_mesh(int(args.mesh), int(args.mesh), L=1.0)
    mesh = build_mesh_data(node, elem)
    print(f"Mesh: {args.mesh} x {args.mesh}, nodes={mesh.node.shape[0]}, cells={len(mesh.elem)}, edges={len(mesh.edge)}")
    print(f"K = diag({args.K_diag[0]}, {args.K_diag[1]})")
    print(f"Fixed dt = {args.dt}, T = {args.T}")

    # -------------------------------------------------------------------------
    # A. Multi-scale PINN Darcy
    # -------------------------------------------------------------------------
    print("\n===== A. Multi-scale PINN Darcy =====")
    pinn_net = train_multiscale_pinn(
        pde=pde,
        epochs=int(args.pinn_epochs),
        num_f=int(args.num_f),
        num_bc=int(args.num_bc),
        lr=float(args.pinn_lr),
        device=device,
        adaptive=bool(args.adaptive_pinn),
        print_every=max(1, int(args.pinn_epochs) // 5),
        pressure_bc_weight=float(args.pressure_bc_weight),
        lbfgs_steps=int(args.lbfgs_steps),
    )
    pinn_darcy_err = darcy_errors_pinn(mesh, pde, pinn_net, device)
    pinn_vel = make_pinn_velocity_sampler(pinn_net, device)
    print(f"PINN Darcy errors: p_L2={pinn_darcy_err['p_L2']:.4e}, u_L2={pinn_darcy_err['u_L2']:.4e}, "
          f"p_rel={pinn_darcy_err['p_relL2']:.4e}, u_rel={pinn_darcy_err['u_relL2']:.4e}")

    print("\n===== A. PINN velocity -> DCM + VEM concentration =====")
    pinn_trans = solve_transport_dcm_vem(
        mesh=mesh, pde=pde, velocity=pinn_vel, T_end=float(args.T),
        dt=float(args.dt), dcm_epochs=int(args.dcm_epochs), dcm_lr=float(args.dcm_lr),
        adv_epochs=int(args.adv_epochs), adv_lr=float(args.adv_lr),
        sys_epochs=int(args.sys_epochs), sys_lr=float(args.sys_lr),
        device=device, label="PINN"
    )

    # -------------------------------------------------------------------------
    # B. Mixed VEM Darcy
    # -------------------------------------------------------------------------
    print("\n===== B. mixed VEM Darcy =====")
    mvem_result = solve_darcy_mixed_vem(mesh, pde)
    mvem_darcy_err = darcy_errors_mvem(mesh, pde, mvem_result)
    mvem_vel_cell = projected_velocity_at_cell_centers(mvem_result)
    mvem_vel = cell_center_sampler(mesh, mvem_vel_cell)
    print(f"mVEM Darcy errors: p_L2={mvem_darcy_err['p_L2']:.4e}, u_L2={mvem_darcy_err['u_L2']:.4e}, "
          f"p_rel={mvem_darcy_err['p_relL2']:.4e}, u_rel={mvem_darcy_err['u_relL2']:.4e}")

    print("\n===== B. mVEM velocity -> DCM + VEM concentration =====")
    mvem_trans = solve_transport_dcm_vem(
        mesh=mesh, pde=pde, velocity=mvem_vel, T_end=float(args.T),
        dt=float(args.dt), dcm_epochs=int(args.dcm_epochs), dcm_lr=float(args.dcm_lr),
        adv_epochs=int(args.adv_epochs), adv_lr=float(args.adv_lr),
        sys_epochs=int(args.sys_epochs), sys_lr=float(args.sys_lr),
        device=device, label="mVEM"
    )

    rows = [
        {"method": "MultiScalePINN + DCM-VEM",
         "p_L2": pinn_darcy_err["p_L2"], "u_L2": pinn_darcy_err["u_L2"], "c_L2": pinn_trans["L2"],
         "p_relL2": pinn_darcy_err["p_relL2"], "u_relL2": pinn_darcy_err["u_relL2"], "c_relL2": pinn_trans["relL2"],
         "c_Linf": pinn_trans["Linf"], "dt": pinn_trans["dt"], "nsteps": pinn_trans["nsteps"]},
        {"method": "mixed VEM + DCM-VEM",
         "p_L2": mvem_darcy_err["p_L2"], "u_L2": mvem_darcy_err["u_L2"], "c_L2": mvem_trans["L2"],
         "p_relL2": mvem_darcy_err["p_relL2"], "u_relL2": mvem_darcy_err["u_relL2"], "c_relL2": mvem_trans["relL2"],
         "c_Linf": mvem_trans["Linf"], "dt": mvem_trans["dt"], "nsteps": mvem_trans["nsteps"]},
    ]

    csv_path = write_csv(str(args.outdir), rows)
    save_comparison_plots(str(args.outdir), mesh, pde, pinn_trans["C"], mvem_trans["C"], float(args.T))

    print("\n================ Error summary ================")
    header = f"{'Method':<28s} {'p_L2':>12s} {'u_L2':>12s} {'c_L2':>12s} {'p_rel':>12s} {'u_rel':>12s} {'c_rel':>12s}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(f"{r['method']:<28s} {r['p_L2']:12.4e} {r['u_L2']:12.4e} {r['c_L2']:12.4e} "
              f"{r['p_relL2']:12.4e} {r['u_relL2']:12.4e} {r['c_relL2']:12.4e}")
    print("================================================")
    print(f"Saved CSV: {csv_path}")
    print(f"Saved figure: {os.path.join(str(args.outdir), 'concentration_comparison.png')}")


# =============================================================================
# 8. User parameters
# =============================================================================
# 后续一般只需要修改本区参数即可。
# dt 是固定时间步长。建议使 T / dt 为整数；如果不是整数，程序会自动缩短最后一步以准确到达 T。
USER_CONFIG: Dict[str, object] = {
    # ---- 网格与物理参数 ----
    "mesh": 128,                 # 结构四边形网格：mesh x mesh
    "T": 1.0,                  # 终止时间
    "dt": 1.0e-2,              # 固定时间步长，可直接修改
    "K_diag": (1.0, 10000.0),  # 渗透率张量 K = diag(Kx, Ky)
    "phi": 1.0,                # 孔隙度
    "dm": 5e-3,                # 分子扩散系数
    "amp_c": 1,              # 浓度精确解振幅

    # ---- PINN Darcy 参数 ----
    "pinn_epochs": 30000,        # PINN Adam 训练轮数
    "pinn_lr": 2e-4,           # PINN Adam 学习率
    "num_f": 20000,             # PINN 内部配置点数量
    "num_bc": 4000,            # PINN 边界点数量
    "adaptive_pinn": False,    # 是否启用自适应采样
    "pressure_bc_weight": 1.0, # 压力边界监督权重
    "lbfgs_steps": 0,          # Adam 后是否追加 LBFGS 步数，0 表示不追加

    # ---- DCM + VEM 浓度求解参数 ----
    "dcm_epochs": 50000,          # 初始条件预训练轮数 (Phase 0: IC fit)
    "dcm_lr": 2e-4,            # 初始条件预训练学习率
    "adv_epochs": 25000,         # 每步对流训练轮数 (Phase A: convection training)
    "adv_lr": 3e-4,            # 对流训练学习率
    "sys_epochs": 800,          # 每步同步训练轮数 (Phase C: sync after VEM diffusion)
    "sys_lr": 5e-4,             # 同步训练学习率

    # ---- 运行与输出参数 ----
    "seed": 42,              # 随机种子
    "outdir": "outputs_high_contrast_darcy_dcm_vem",
    "device": "auto",          # "auto" / "cpu" / "cuda"
    "torch_threads": 1,        # CPU torch 线程数
}


if __name__ == "__main__":
    main(USER_CONFIG)