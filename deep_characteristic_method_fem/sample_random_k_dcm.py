"""
sample_random_k_dcm.py

基于 random_k_mvem_dcm_mu_c_quarter.py 修改：
  - DCM 训练使用区域内连续随机采样点（非网格节点）
  - 网格剖分 N=128 仅用于 VEM 扩散求解和最终测试
  - 先运行 CM 得到参考解，再运行 DCM
  - 自适应采样：梯度大的区域多采（连续坐标）+ 均匀随机采样混合

核心思路：
  损失函数 |c^{n+1}(x) - c^n(X(x, t^n))| 在随机采样点上训练，
  VEM 扩散步在网格节点上进行，测试用网格节点。

修改部分：
  1. 新增连续随机采样函数（替代仅能采样网格节点的旧函数）
  2. solve_transport_dcm_vem 中训练点改为随机连续采样
  3. run_dcm_experiment 改为先 CM 后 DCM
  4. 可调节参数集中在文件顶部

Dependencies: numpy, scipy, matplotlib, torch (no fealpy).
"""

from __future__ import annotations

import os
import copy
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat, lil_matrix
from scipy.sparse.linalg import spsolve, factorized
try:
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
except Exception:  # pragma: no cover
    LinearNDInterpolator = None
    NearestNDInterpolator = None
    RegularGridInterpolator = None
try:
    from scipy.ndimage import gaussian_filter
except Exception:  # pragma: no cover
    gaussian_filter = None
import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# ==========================================
# ★ 可调节参数 —— 随机采样配置（随时修改此处调试）
# ==========================================
N_TRAIN_RANDOM = 5000           # 每个时间步随机训练点总数（连续坐标）
ADAPTIVE_FRACTION = 0.7         # 梯度自适应采样比例（梯度大的区域多采）
UNIFORM_FRACTION = 0.3          # 均匀随机采样比例（保证全域覆盖）
RANDOM_SEED_SAMPLING = 123      # 随机采样的随机种子（None=不固定）
# ==========================================

Array = np.ndarray

# =============================================================================
# 1. Basic polygon quadrature and mesh helpers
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


# =============================================================================
# 2. Mesh construction
# =============================================================================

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


# =============================================================================
# 3. Ray-casting point-in-polygon test (for point sources)
# =============================================================================

def point_in_polygon(pt: Array, poly: Array) -> bool:
    """Test if a 2D point lies inside a polygon (including boundary)."""
    x, y = pt[0], pt[1]
    inside = False
    n = len(poly)
    p1 = poly[0]
    for i in range(n + 1):
        p2 = poly[i % n]
        if (p1[1] > y) != (p2[1] > y):
            if x < (p2[0] - p1[0]) * (y - p1[1]) / (p2[1] - p1[1]) + p1[0]:
                inside = not inside
        p1 = p2
    return inside


def find_cell_containing_point(mesh: MeshData, point: Array) -> int:
    """Return the index of the first element that contains the given point."""
    for iel, ids in enumerate(mesh.elem):
        poly = mesh.node[np.array(ids)]
        if point_in_polygon(point, poly):
            return iel
    dists = np.linalg.norm(mesh.centroid - point.reshape(1, 2), axis=1)
    return int(np.argmin(dists))


# =============================================================================
# 4. Perlin-like spatially coherent permeability field
# =============================================================================

def make_perlin_like_field_sampler(
    L: float = 1.0,
    grid_res: int = 128,
    value_range: Tuple[float, float] = (1.0, 1000.0),
    octaves: int = 3,
    base_sigma_factor: float = 6.0,
    seed: int = 42,
) -> Callable[[Array], Array]:
    if gaussian_filter is None or RegularGridInterpolator is None:
        rng = np.random.RandomState(seed)
        def fallback(pts: Array) -> Array:
            pts = np.atleast_2d(pts)
            return rng.uniform(value_range[0], value_range[1], size=pts.shape[0])
        return fallback

    rng = np.random.RandomState(seed)
    field = np.zeros((grid_res, grid_res), dtype=float)
    x_grid = np.linspace(0.0, L, grid_res)
    y_grid = np.linspace(0.0, L, grid_res)

    for octave in range(octaves):
        octave_seed = seed + octave * 997 + octave * octave * 31
        rng_oct = np.random.RandomState(octave_seed)
        raw = rng_oct.uniform(0.0, 1.0, size=(grid_res, grid_res))
        sigma = grid_res / (base_sigma_factor * (2 ** octave))
        sigma = max(sigma, 0.6)
        smoothed = gaussian_filter(raw, sigma=sigma, mode='wrap')
        s_min, s_max = smoothed.min(), smoothed.max()
        if s_max - s_min > 1e-14:
            smoothed = (smoothed - s_min) / (s_max - s_min)
        weight = 0.5 ** octave
        field += smoothed * weight

    f_min, f_max = field.min(), field.max()
    if f_max - f_min > 1e-14:
        field = (field - f_min) / (f_max - f_min)
    field = value_range[0] + field * (value_range[1] - value_range[0])

    interp = RegularGridInterpolator(
        (x_grid, y_grid), field.T,
        method='cubic',
        bounds_error=False,
        fill_value=None,
    )

    def sampler(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        pts_clipped = np.clip(pts, 0.0, L)
        values = interp(pts_clipped)
        return np.clip(np.asarray(values, dtype=float), value_range[0], value_range[1])

    return sampler


# =============================================================================
# 5. Problem data and physics functions
# =============================================================================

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
    phi: float = 1.0
    d_m: float = 2e-4
    L: float = 1.0
    mu_resident: float = 1.0
    mu_injected: float = 0.2
    concentration_sampler: Optional[Callable[[Array], Array]] = None
    point_source_strengths: Optional[Dict[Tuple[float, float], float]] = None
    perm_sampler: Optional[Callable[[Array], Array]] = None


def channel_permeability_scalar(
    pts: Array,
    perm_sampler: Optional[Callable[[Array], Array]] = None,
) -> Array:
    pts = np.atleast_2d(pts)
    if perm_sampler is not None:
        a = perm_sampler(pts)
    else:
        a = np.random.uniform(1.0, 1000, size=pts.shape[0])
    x, y = pts[:, 0], pts[:, 1]
    centerline = 0.5 + 0.1 * np.sin(10.0 * x)
    k = np.exp(-((y - centerline) / 0.1) ** 2)
    return a * np.maximum(k, 0.01) + 0.01


def viscosity_from_concentration(c: Array,
                                 mu_resident: float = 0.9,
                                 mu_injected: float = 1.2) -> Array:
    if mu_resident <= 0.0 or mu_injected <= 0.0:
        raise ValueError("Viscosities must be positive.")
    c_arr = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    inv_quarter_mix = ((1.0 - c_arr) * mu_resident ** (-0.25)
                       + c_arr * mu_injected ** (-0.25))
    return inv_quarter_mix ** (-4.0)


def default_point_source_problem(
    L: float = 1.0,
    phi: float = 1.0,
    d_m: float = 5e-5,
    mu_resident: float = 1.0,
    mu_injected: float = 0.2,
    perm_noise_grid_res: int = 128,
    perm_noise_octaves: int = 3,
    perm_noise_base_sigma: float = 6.0,
    perm_noise_seed: int = 42,
    perm_value_range: Tuple[float, float] = (1.0, 1000.0),
) -> ProblemData:
    perm_sampler = make_perlin_like_field_sampler(
        L=L,
        grid_res=perm_noise_grid_res,
        value_range=perm_value_range,
        octaves=perm_noise_octaves,
        base_sigma_factor=perm_noise_base_sigma,
        seed=perm_noise_seed,
    )

    def K_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
        out = np.zeros((pts.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = k
        out[:, 1, 1] = k
        return out

    def K_inv_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
        out = np.zeros((pts.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = 1.0 / k
        out[:, 1, 1] = 1.0 / k
        return out

    def div_u(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def g_f(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros((pts.shape[0], 2), dtype=float)

    def boundary_flux(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def c_initial(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def c_inlet(pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def c_source(pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    return ProblemData(
        K_fun=K_fun,
        K_inv_fun=K_inv_fun,
        div_u=div_u,
        g_f=g_f,
        boundary_flux=boundary_flux,
        c_initial=c_initial,
        c_inlet=c_inlet,
        c_source=c_source,
        source_is_zero=True,
        phi=phi,
        d_m=d_m,
        L=L,
        mu_resident=mu_resident,
        mu_injected=mu_injected,
        point_source_strengths={
            (0.0, 0.5):  0.05,
            (1.0, 0.5): -0.05
        },
        perm_sampler=perm_sampler,
    )


# =============================================================================
# 6. Lowest-order mixed VEM Darcy solver
# =============================================================================

@dataclass
class DarcyResult:
    uh: Array
    ph: Array
    info: Dict[str, object]


def local_K_at_cell(pde: ProblemData, xK: Array) -> Tuple[Array, Array]:
    K_base = np.asarray(pde.K_fun(xK.reshape(1, 2))[0], dtype=float)
    Ki_base = np.asarray(pde.K_inv_fun(xK.reshape(1, 2))[0], dtype=float)
    mu = 1.0
    concentration_sampler = getattr(pde, "concentration_sampler", None)
    if concentration_sampler is not None:
        cK = float(np.asarray(concentration_sampler(xK.reshape(1, 2))).reshape(-1)[0])
        mu = float(viscosity_from_concentration(cK, pde.mu_resident, pde.mu_injected))
    K_eff = K_base / mu
    Ki_eff = Ki_base * mu
    return K_eff, Ki_eff


def mh_eval_factory(K: Array, xK: float, yK: float, hK: float):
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
        local_meta.append({"D": D, "Pis": sgnPis, "centroid": mesh.centroid[iel],
                           "diameter": hK, "K": K, "poly": poly})

    if pde.point_source_strengths is not None:
        for (px, py), strength in pde.point_source_strengths.items():
            cell_idx = find_cell_containing_point(mesh, np.array([px, py]))
            rhs_p[cell_idx] += strength

    A = coo_matrix((ssA, (iiA, jjA)), shape=(NNdofA, NNdofA)).tocsr()
    B = coo_matrix((ssB, (iiB, jjB)), shape=(NNdofA, NNdofB)).tocsr()
    d = mesh.area.reshape(-1, 1)
    zeroBB = csr_matrix((NNdofB, NNdofB))
    zeroA1 = csr_matrix((NNdofA, 1))
    system = bmat([
        [A, B, zeroA1],
        [B.T, zeroBB, csr_matrix(d)],
        [zeroA1.T, csr_matrix(d.T), csr_matrix((1,1))]
    ], format="csr")
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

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
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[result.info["elem2dof"][iel]]
        mhv = mh_fun(np.array([[xK, yK]]))[0]
        vel[iel, :] = coeff @ mhv
    return vel


# =============================================================================
# 7. Velocity sampling and characteristic tracing (RK4)
# =============================================================================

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


def departure_points_rk4(points: Array, velocity: Callable[[Array], Array],
                          dt: float, phi: float, L: float = 1.0) -> Array:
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


# =============================================================================
# 8. Self-coded linear conforming VEM for concentration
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
    for _, ids in enumerate(mesh.elem):
        poly = mesh.node[np.array(ids, dtype=int)]
        val = float(integral_polygon(lambda pts: source(pts), poly))
        for i in ids:
            F[i] += val / len(ids)
    return F


# =============================================================================
# 9. Grid utility functions
# =============================================================================

def grid_values_from_points(points, values, N: int, L: float):
    points = np.asarray(points)
    values = np.asarray(values).reshape(-1)
    grid = np.zeros((N, N), dtype=float)
    xs = np.linspace(0.0, L, N)
    ys = np.linspace(0.0, L, N)
    for k, (px, py) in enumerate(points):
        i = int(np.argmin(np.abs(xs - px)))
        j = int(np.argmin(np.abs(ys - py)))
        grid[j, i] = values[k]
    return grid


def sample_grid_bilinear(field, points, L: float):
    """Bilinearly sample an N x N grid field at arbitrary points in [0, L]^2."""
    field = np.asarray(field)
    points = np.asarray(points, dtype=float)
    original_shape = points.shape[:-1]
    pts = points.reshape(-1, 2)

    N0, N1 = field.shape
    assert N0 == N1, "Only square grids are supported."
    Ng = N0
    hx = L / (Ng - 1)

    xp = np.clip(pts[:, 0], 0.0, L) / hx
    yp = np.clip(pts[:, 1], 0.0, L) / hx

    i0 = np.floor(xp).astype(int)
    j0 = np.floor(yp).astype(int)
    i0 = np.clip(i0, 0, Ng - 2)
    j0 = np.clip(j0, 0, Ng - 2)
    i1 = i0 + 1
    j1 = j0 + 1

    tx = xp - i0
    ty = yp - j0

    v00 = field[j0, i0]
    v10 = field[j0, i1]
    v01 = field[j1, i0]
    v11 = field[j1, i1]

    vals = (
        (1.0 - tx) * (1.0 - ty) * v00
        + tx * (1.0 - ty) * v10
        + (1.0 - tx) * ty * v01
        + tx * ty * v11
    )
    return vals.reshape(original_shape)


# ---------------------------------------------------------------------------
# 9b. 梯度计算工具（用于自适应采样）
# ---------------------------------------------------------------------------

def compute_gradient_on_vem_grid(C_nodal: np.ndarray, n: int, L: float) -> np.ndarray:
    """
    在 VEM 节点网格上计算浓度梯度幅值 |∇C|。

    Args:
        C_nodal: 网格节点上的浓度值，长度 (n+1)²。
        n: 每维单元数（网格为 n×n 个四边形）。
        L: 物理域尺寸 [0, L]²。

    Returns:
        grad_norm: (n+1, n+1) 形状的梯度幅值数组。
    """
    N = n + 1
    C_grid = np.asarray(C_nodal, dtype=float).reshape(N, N)
    h = L / n
    grad_x = np.zeros_like(C_grid)
    grad_y = np.zeros_like(C_grid)

    # 内部点：中心差分
    grad_x[1:-1, 1:-1] = (C_grid[1:-1, 2:] - C_grid[1:-1, :-2]) / (2.0 * h)
    grad_y[1:-1, 1:-1] = (C_grid[2:, 1:-1] - C_grid[:-2, 1:-1]) / (2.0 * h)

    # 边界：单侧差分
    grad_x[:, 0] = (C_grid[:, 1] - C_grid[:, 0]) / h
    grad_x[:, -1] = (C_grid[:, -1] - C_grid[:, -2]) / h
    grad_y[0, :] = (C_grid[1, :] - C_grid[0, :]) / h
    grad_y[-1, :] = (C_grid[-1, :] - C_grid[-2, :]) / h

    grad_norm = np.sqrt(grad_x**2 + grad_y**2)
    return grad_norm


# ---------------------------------------------------------------------------
# 9c. ★ 新增：连续随机采样函数（核心改动）
# ---------------------------------------------------------------------------

def continuous_adaptive_sample_from_gradient(
    grad_norm: np.ndarray,
    n_points: int,
    n_vem: int,
    L: float,
    rng: Optional[np.random.RandomState] = None,
) -> np.ndarray:
    """
    根据梯度幅值在区域内进行连续坐标的加权随机采样。

    与旧函数 adaptive_sample_from_grid 不同，本函数采样的是单元内的
    连续坐标点，而非仅限网格节点。

    算法：
      1. 将 (n+1)×(n+1) 梯度场按单元聚合为 n×n 个单元权重
         （每单元取其4个角点的梯度均值）
      2. 按单元权重概率采样 n_points 个单元（可重复）
      3. 在选中的每个单元内均匀随机生成一个连续坐标点

    Args:
        grad_norm: (n_vem+1, n_vem+1) 梯度幅值。
        n_points: 要采样的点数。
        n_vem: 每维单元数。
        L: 物理域尺寸。
        rng: 可选随机状态。

    Returns:
        points: (n_points, 2) 连续坐标数组。
    """
    if rng is None:
        rng = np.random.RandomState()

    N = n_vem + 1
    h = L / n_vem  # 单元尺寸

    # 1. 计算每个单元的梯度权重（4个角点均值）
    n_cells = n_vem * n_vem
    cell_weights = np.zeros(n_cells)
    for j in range(n_vem):       # j = 行索引（y向）
        for i in range(n_vem):   # i = 列索引（x向）
            avg_grad = 0.25 * (
                grad_norm[j, i] + grad_norm[j, i + 1] +
                grad_norm[j + 1, i] + grad_norm[j + 1, i + 1]
            )
            cell_weights[j * n_vem + i] = avg_grad

    # 全零梯度时退化为均匀采样
    if cell_weights.sum() < 1e-14:
        cell_weights = np.ones(n_cells)

    # 归一化为概率
    probs = cell_weights / cell_weights.sum()
    probs = np.maximum(probs, 1e-12)
    probs /= probs.sum()

    # 2. 按权重采样单元
    cell_indices = rng.choice(n_cells, size=n_points, p=probs, replace=True)

    # 3. 在单元内均匀随机采样 → 连续坐标
    cell_j = cell_indices // n_vem  # y方向单元索引
    cell_i = cell_indices % n_vem   # x方向单元索引

    x_offset = rng.uniform(0.0, 1.0, size=n_points)
    y_offset = rng.uniform(0.0, 1.0, size=n_points)

    x_coords = (cell_i + x_offset) * h
    y_coords = (cell_j + y_offset) * h

    return np.column_stack([x_coords, y_coords])


# =============================================================================
# 10. Visualization functions
# =============================================================================

def plot_concentration_frame(mesh: MeshData, C: Array, t: float, step: int,
                             output_dir: str, pde: ProblemData,
                             overlay_channel: bool = True,
                             tag: str = "") -> str:
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tricontourf(mesh.node[:, 0], mesh.node[:, 1], C, levels=15,
                       vmin=0.0, vmax=1.0, cmap="viridis")
    cb = fig.colorbar(tri, ax=ax)
    cb.set_label("Injected-fluid concentration")
    if overlay_channel:
        xs = np.linspace(0.0, pde.L, 400)
        ys = 0.5 + 0.1 * np.sin(10.0 * xs)
        ax.plot(xs, ys, "w--", lw=1.5, label="high-K channel center")
        ax.scatter([0.0, pde.L], [0.5, 0.5], s=64, c=["red", "white"],
                   edgecolors="black", linewidths=0.8, zorder=5,
                   marker="*", label="source / sink")
        ax.legend(loc="upper right", frameon=True)
    ax.set_title(f"Concentration [{tag}], step={step}, t={t:.4f}")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_xlim(0.0, pde.L)
    ax.set_ylim(0.0, pde.L)
    ax.set_aspect("equal")
    fig.tight_layout()
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(output_dir, f"C{suffix}_step_{step:05d}.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_concentration_comparison(mesh: MeshData, c_dcm: Array, c_cm: Array,
                                   t: float, step: int, output_dir: str,
                                   pde: ProblemData,
                                   metrics: Optional[Dict[str, float]] = None) -> str:
    os.makedirs(output_dir, exist_ok=True)
    diff = c_dcm - c_cm

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))

    im0 = axes[0].tricontourf(mesh.node[:, 0], mesh.node[:, 1], c_dcm,
                               levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[0].set_title("DCM (PINN random-sample + VEM) concentration")
    fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].tricontourf(mesh.node[:, 0], mesh.node[:, 1], c_cm,
                               levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[1].set_title("CM (traditional) concentration")
    fig.colorbar(im1, ax=axes[1])

    vmax = max(float(np.max(np.abs(diff))), 1e-14)
    im2 = axes[2].tricontourf(mesh.node[:, 0], mesh.node[:, 1], diff,
                               levels=15, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    title2 = f"Difference (DCM - CM), t={t:.4f}"
    if metrics is not None:
        title2 += f"\nL2={metrics['l2']:.3e}, relL2={metrics['rel_l2']:.3e}, Linf={metrics['linf']:.3e}"
    axes[2].set_title(title2)
    fig.colorbar(im2, ax=axes[2])

    for ax in axes:
        xs = np.linspace(0.0, pde.L, 400)
        ys = 0.5 + 0.1 * np.sin(10.0 * xs)
        ax.plot(xs, ys, "w--", lw=1.0, alpha=0.6)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_xlim(0.0, pde.L); ax.set_ylim(0.0, pde.L)
        ax.set_aspect("equal")

    fig.suptitle(f"Step {step}, t = {t:.4f}")
    fig.tight_layout()
    path = os.path.join(output_dir, f"comparison_step_{step:05d}.png")
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_permeability_velocity(mesh: MeshData, pde: ProblemData, darcy: DarcyResult,
                               output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    perm_sampler = getattr(pde, "perm_sampler", None)
    k_node = channel_permeability_scalar(mesh.node, perm_sampler=perm_sampler)
    u_cell = projected_velocity_at_cell_centers(darcy)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tripcolor(mesh.node[:, 0], mesh.node[:, 1], k_node, shading="gouraud", cmap="magma")
    cb = fig.colorbar(tri, ax=ax)
    cb.set_label("permeability k(x,y)  [Perlin-like field]")
    skip = max(1, len(mesh.centroid) // 900)
    ax.quiver(mesh.centroid[::skip, 0], mesh.centroid[::skip, 1],
              u_cell[::skip, 0], u_cell[::skip, 1], color="white", alpha=0.75)
    xs = np.linspace(0.0, pde.L, 400)
    ys = 0.5 + 0.1 * np.sin(10.0 * xs)
    ax.plot(xs, ys, "c--", lw=1.2, label="high-K channel center")
    ax.scatter([0.0, pde.L], [0.5, 0.5], s=80, c=["red", "white"],
               edgecolors="black", linewidths=0.8, zorder=5,
               marker="*", label="source / sink")
    ax.legend(loc="upper right", frameon=True)
    ax.set_title("Permeability field (Perlin-like) and projected Darcy velocity")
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


# =============================================================================
# 11. PINNConcentrationNet - PINN 形式的 MLP 浓度场
# =============================================================================

class PINNConcentrationNet(nn.Module):
    """
    PINN 形式的 MLP 表示浓度场 c(x, y)。

    4 层全连接网络，Tanh/Sigmoid 激活。
    最后层 Sigmoid 保证输出 ∈ [0, 1]。
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        activation: str = "tanh",
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)
        act = nn.Tanh if activation == "tanh" else nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, 1), nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 11b. ★ DeltaCNet —— 学习 VEM 扩散修正量 Δc 的 MLP
# =============================================================================

class DeltaCNet(nn.Module):
    """
    用于代替 sync 步骤的 MLP，学习从特征线解到 VEM 解的修正量 Δc。

    输入: 网格点坐标 (x, y)
    输出: Δc（无约束，可正可负，表示扩散步骤对浓度的修正）

    与 PINNConcentrationNet 的区别：
      - 最后一层没有 Sigmoid（Δc 不限于 [0,1]）
      - 物理含义不同：学习的是"扩散修正"而非完整浓度场

    最终浓度: c_final = c_char + Δc
    损失函数: ||c' - c_final||  其中 c' 是 VEM 扩散解
    """

    def __init__(
        self,
        hidden_dim: int = 32,
        activation: str = "tanh",
        seed: int = 42,
    ):
        super().__init__()
        torch.manual_seed(seed)
        act = nn.Tanh if activation == "tanh" else nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, 1),  # ★ 无 Sigmoid：Δc 可正可负
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------------------------
# Helper: 训练 PINN 网络
# ---------------------------------------------------------------------------

def _train_pinn_network(
    net: PINNConcentrationNet,
    optimizer: torch.optim.Optimizer,
    pts_t: torch.Tensor,
    target: torch.Tensor,
    epochs: int,
    verbose: bool = False,
) -> float:
    net.train()
    loss_fn = nn.MSELoss()
    final_loss = 0.0
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = net(pts_t)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())
    return final_loss


# ---------------------------------------------------------------------------
# Helper: NumPy <-> Torch 转换
# ---------------------------------------------------------------------------

def _to_torch(pts: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(
        np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    ).to(device)


def predict_numpy(net: PINNConcentrationNet, pts: np.ndarray) -> np.ndarray:
    net.eval()
    with torch.no_grad():
        x = _to_torch(pts)
        out = net(x)
        return out.cpu().numpy().astype(np.float64).reshape(-1)


def predict_delta_numpy(delta_net: DeltaCNet, pts: np.ndarray) -> np.ndarray:
    """用 DeltaCNet 在给定点上预测 Δc（NumPy → NumPy）。"""
    delta_net.eval()
    with torch.no_grad():
        x = _to_torch(pts)
        out = delta_net(x)
        return out.cpu().numpy().astype(np.float64).reshape(-1)


def _train_delta_network(
    delta_net: DeltaCNet,
    optimizer: torch.optim.Optimizer,
    dof_pts_t: torch.Tensor,
    C_char_dof_t: torch.Tensor,
    C_vem_t: torch.Tensor,
    epochs: int,
    verbose: bool = False,
) -> Tuple[float, torch.Tensor]:
    """
    训练 DeltaCNet：学习从特征线解 c_char 到 VEM 解 c' 的修正量 Δc。

    损失函数: MSE(C_vem, C_char_dof + Δc)

    Args:
        delta_net: 要训练的 DeltaCNet。
        optimizer: 优化器。
        dof_pts_t: 网格节点坐标 (N, 2)。
        C_char_dof_t: 特征线网络在网格节点上的输出 c_char (N, 1)。
        C_vem_t: VEM 扩散解 c' (N, 1)。
        epochs: 训练轮数。
        verbose: 是否打印每轮损失。

    Returns:
        (final_loss, c_final_t): 最终损失值和最终浓度 c_final = c_char + Δc。
    """
    delta_net.train()
    loss_fn = nn.MSELoss()
    final_loss = 0.0
    c_final_t = C_char_dof_t  # fallback

    for epoch in range(epochs):
        optimizer.zero_grad()
        delta_c = delta_net(dof_pts_t)           # Δc
        c_pred = C_char_dof_t + delta_c           # c = c_char + Δc
        loss = loss_fn(c_pred, C_vem_t)           # ||c' - c||
        loss.backward()
        optimizer.step()
        final_loss = float(loss.item())

    # 训练结束后计算最终的 c_final
    delta_net.eval()
    with torch.no_grad():
        delta_c_final = delta_net(dof_pts_t)
        c_final_t = C_char_dof_t + delta_c_final

    return final_loss, c_final_t


# =============================================================================
# 12. ★ DCM 输运求解器（核心改动：随机连续采样训练）
# =============================================================================

def solve_transport_dcm_vem(
    mesh: MeshData,
    pde: ProblemData,
    darcy: DarcyResult,
    T_end: float,
    dt: float,
    every_vis: int,
    output_dir: str,
    viscosity_update_every: int,
    net_c: PINNConcentrationNet,
    optimizer_c: optim.Adam,
    epochs_ncm: int = 10000,
    epochs_sync: int = 100,
    # ★ DeltaC MLP 参数（替代原 sync 步骤）
    epochs_delta: int = 500,
    delta_hidden_dim: int = 32,
    delta_lr: float = 1e-3,
    source_point: Array = np.array([0.0, 0.5]),
    # ★ 随机采样参数（可在此处或文件顶部修改）
    n_train_random: int = N_TRAIN_RANDOM,
    adaptive_fraction: float = ADAPTIVE_FRACTION,
    uniform_fraction: float = UNIFORM_FRACTION,
    sampling_seed: Optional[int] = RANDOM_SEED_SAMPLING,
) -> Dict[str, object]:
    """
    使用 DCM + 随机连续采样训练 + VEM 扩散求解输运方程。

    每个时间步的流程：
      A. 随机生成训练点（梯度自适应 + 均匀混合，连续坐标）
      B. RK4 反向追踪 → departure points（特征线出发点）
      C. 冻结网络求 departure points 上的浓度 → C_target
      D. 在随机训练点上训练网络拟合 C_target（对流步）
      E. 训练好的网络在网格节点上求值 → C_char_dof（特征线解）
      F. VEM 隐式 Euler 扩散求解（在网格节点上进行）→ C_new
      G. ★ DeltaC MLP：学习扩散修正量 Δc，使得 c_char + Δc ≈ C_new
         损失 = ||C_new - (C_char_dof + Δc)||
         最终浓度 c_final = C_char_dof + Δc
      H. Sync：将 net_c 同步到 c_final（用于下一时间步的特征线追踪）
      I. 更新梯度场用于下一步的自适应采样
    """
    scalar = assemble_scalar_vem(mesh, pde.d_m)

    def refresh_darcy_velocity(net: PINNConcentrationNet) -> Tuple[DarcyResult, Array, Callable[[Array], Array], float]:
        def conc_sampler(pts: Array) -> Array:
            return predict_numpy(net, np.atleast_2d(pts))
        pde.concentration_sampler = conc_sampler
        darcy_new = solve_darcy_mixed_vem(mesh, pde)
        u_cell_new = projected_velocity_at_cell_centers(darcy_new)
        speed_new = np.linalg.norm(u_cell_new, axis=1)
        umax_new = max(float(np.max(speed_new)), 1e-14)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return darcy_new, u_cell_new, vel_new, umax_new

    # 初始 Darcy 速度场（c=0 时）
    darcy, u_cell, vel, umax = refresh_darcy_velocity(net_c)

    nsteps = max(1, int(math.ceil(T_end / dt)))

    # 点源配置
    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)
    n_loc = len(source_cell_nodes)

    # 扩散算子 + 源项隐式处理
    A_diff = pde.phi * scalar.M + dt * scalar.K
    src_diag = coo_matrix(
        (np.full(n_loc, dt / n_loc), (source_cell_nodes, source_cell_nodes)),
        shape=(A_diff.shape[0], A_diff.shape[0])
    )
    A_diff = A_diff + src_diag
    solve_free = factorized(A_diff.tocsc())

    # 网格节点（用于 VEM 扩散和测试）
    dof_pts = mesh.node.copy()
    dof_pts_t = _to_torch(dof_pts)

    # ★ DeltaC MLP：学习扩散修正量 Δc（每个时间步重新训练）
    delta_net = DeltaCNet(
        hidden_dim=delta_hidden_dim,
        activation="tanh",
        seed=42,
    ).to(device)
    optimizer_delta = optim.Adam(delta_net.parameters(), lr=delta_lr)

    # 网格维度
    N_nodes_per_dim = int(np.sqrt(mesh.node.shape[0]) + 0.5)
    n_vem = N_nodes_per_dim - 1

    # ★ 随机数生成器（可复现）
    rng = np.random.RandomState(sampling_seed) if sampling_seed is not None else np.random.RandomState()

    # 初始梯度场（全零 → 第一步退化到全均匀随机）
    grad_norm_prev = np.zeros((n_vem + 1, n_vem + 1))

    frame_paths: List[str] = []
    C_init = predict_numpy(net_c, dof_pts).reshape(-1)
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(
            mesh, C_init, 0.0, 0, output_dir, pde, tag="dcm"))

    mass_history: List[Tuple[float, float, float]] = []

    print(f"  DCM training: RANDOM CONTINUOUS sampling "
          f"(adaptive={adaptive_fraction:.0%}, uniform={uniform_fraction:.0%}, "
          f"total={n_train_random} pts/step)")

    for n in tqdm(range(1, nsteps + 1), desc="DCM transport time stepping"):
        t_np1 = n * dt

        # ---- A. 生成随机训练点（连续坐标，非网格节点） ----
        n_adaptive = int(n_train_random * adaptive_fraction)
        n_uniform = int(n_train_random * uniform_fraction)

        # 梯度自适应采样：梯度大的单元内采样更多连续点
        adaptive_pts = continuous_adaptive_sample_from_gradient(
            grad_norm_prev, n_adaptive, n_vem, pde.L, rng=rng
        )
        # 均匀随机采样：全域覆盖
        uniform_pts = rng.uniform(0.0, pde.L, size=(n_uniform, 2))

        train_pts_np = np.vstack([adaptive_pts, uniform_pts])

        # ---- B. RK4 特征线反向追踪（从随机训练点出发） ----
        dep = departure_points_rk4(train_pts_np, vel, dt, pde.phi, L=pde.L)

        # ---- C. 冻结网络 → 求 departure points 上的 C_target ----
        net_c_frozen = copy.deepcopy(net_c)
        for param in net_c_frozen.parameters():
            param.requires_grad = False
        C_target_np = predict_numpy(net_c_frozen, dep).reshape(-1, 1)
        C_target_t = torch.from_numpy(
            C_target_np.astype(np.float32)
        ).to(device)

        # ---- D. 在随机训练点上训练网络（DCM 对流步） ----
        train_pts_t = _to_torch(train_pts_np)
        loss_adv = _train_pinn_network(
            net_c, optimizer_c, train_pts_t, C_target_t, epochs_ncm
        )

        # ---- E. 训练好的网络在网格节点上求值 → VEM 扩散输入 ----
        C_char_dof = predict_numpy(net_c, dof_pts).reshape(-1)

        # ---- F. VEM 隐式 Euler 扩散求解（在网格节点上） ----
        rhs = pde.phi * (scalar.M @ C_char_dof)
        rhs[source_cell_nodes] += dt / n_loc
        C_new = solve_free(rhs)
        C_new = np.clip(C_new, 0.0, 1.0)

        # ---- G. ★ DeltaC MLP：学习扩散修正量 Δc ----
        # 将特征线解和 VEM 解转为 torch 张量
        C_char_dof_t = torch.from_numpy(
            C_char_dof.astype(np.float32).reshape(-1, 1)
        ).to(device)
        C_vem_t = torch.from_numpy(
            C_new.astype(np.float32).reshape(-1, 1)
        ).to(device)

        # 训练 DeltaC MLP：损失 = ||C_new - (C_char_dof + Δc)||
        loss_delta, c_final_t = _train_delta_network(
            delta_net, optimizer_delta,
            dof_pts_t, C_char_dof_t, C_vem_t,
            epochs_delta,
        )

        # ---- H. Sync：将 net_c 同步到最终浓度 c_final = c_char + Δc ----
        loss_sync = _train_pinn_network(
            net_c, optimizer_c, dof_pts_t, c_final_t, epochs_sync
        )

        # 最终浓度（NumPy，用于可视化和梯度更新）
        C_final = c_final_t.cpu().numpy().astype(np.float64).reshape(-1)
        C_final = np.clip(C_final, 0.0, 1.0)

        # ---- I. 更新梯度场用于下一步自适应采样 ----
        grad_norm_prev = compute_gradient_on_vem_grid(C_final, n_vem, pde.L)

        # ---- J. 顺序显式耦合：更新 Darcy 速度 ----
        if viscosity_update_every and viscosity_update_every > 0 and n % viscosity_update_every == 0:
            darcy, u_cell, vel, umax = refresh_darcy_velocity(net_c)

        # ---- K. 质量追踪 ----
        mass = float(np.sum(scalar.M.diagonal() * C_final))
        mass_history.append((t_np1, mass, float(np.max(C_final))))

        # ---- L. 可视化 ----
        if every_vis and every_vis > 0 and (n % every_vis == 0 or n == nsteps):
            frame_paths.append(plot_concentration_frame(
                mesh, C_final, t_np1, n, output_dir, pde, tag="dcm"))

    return {"C_dof": C_final, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths, "darcy": darcy, "net_c": net_c}


# =============================================================================
# 13. 传统 CM 输运求解器（与原始代码一致）
# =============================================================================

def solve_transport_characteristic_vem(
    mesh: MeshData, pde: ProblemData, darcy: DarcyResult,
    T_end: float = 0.8, dt: float = 0.01,
    every_vis: int = 10,
    output_dir: str = "outputs_channel_mvem/frames",
    viscosity_update_every: int = 20,
    source_point: Array = np.array([0.0, 0.5]),
) -> Dict[str, object]:
    """传统特征线法 + VEM 求解浓度输运。"""
    scalar = assemble_scalar_vem(mesh, pde.d_m)

    C = pde.c_initial(mesh.node)

    def refresh_darcy_velocity(C_current: Array) -> Tuple[DarcyResult, Array, Callable[[Array], Array], float]:
        pde.concentration_sampler = nodal_interpolator(mesh.node, C_current)
        darcy_new = solve_darcy_mixed_vem(mesh, pde)
        u_cell_new = projected_velocity_at_cell_centers(darcy_new)
        speed_new = np.linalg.norm(u_cell_new, axis=1)
        umax_new = max(float(np.max(speed_new)), 1e-14)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return darcy_new, u_cell_new, vel_new, umax_new

    if viscosity_update_every and viscosity_update_every > 0 and getattr(pde, "concentration_sampler", None) is None:
        darcy, u_cell, vel, umax = refresh_darcy_velocity(C)
    else:
        u_cell = projected_velocity_at_cell_centers(darcy)
        speed = np.linalg.norm(u_cell, axis=1)
        umax = max(float(np.max(speed)), 1e-14)
        vel = cell_center_sampler(mesh, u_cell)

    nsteps = max(1, int(math.ceil(T_end / dt)))

    A = pde.phi * scalar.M + dt * scalar.K

    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)
    n_loc = len(source_cell_nodes)
    src_diag = coo_matrix(
        (np.full(n_loc, dt / n_loc), (source_cell_nodes, source_cell_nodes)),
        shape=(A.shape[0], A.shape[0])
    )
    A = A + src_diag
    solve_free = factorized(A.tocsc())

    frame_paths: List[str] = []
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(
            mesh, C, 0.0, 0, output_dir, pde, tag="cm"))

    mass_history: List[Tuple[float, float, float]] = []
    for n in tqdm(range(1, nsteps + 1), desc="CM transport time stepping"):
        t_np1 = n * dt
        dep = departure_points_rk4(mesh.node, vel, dt, pde.phi, L=pde.L)
        C_old = nodal_interpolator(mesh.node, C)(dep)

        rhs = pde.phi * (scalar.M @ C_old)
        rhs[source_cell_nodes] += dt / n_loc

        C_new = solve_free(rhs)
        C = np.clip(C_new, 0.0, 1.0)

        if viscosity_update_every and viscosity_update_every > 0 and n % viscosity_update_every == 0:
            darcy, u_cell, vel, umax = refresh_darcy_velocity(C)

        mass = float(np.sum(scalar.M.diagonal() * C))
        mass_history.append((t_np1, mass, float(np.max(C))))

        if every_vis and every_vis > 0 and (n % every_vis == 0 or n == nsteps):
            frame_paths.append(plot_concentration_frame(
                mesh, C, t_np1, n, output_dir, pde, tag="cm"))

    return {"C": C, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths, "darcy": darcy}


# =============================================================================
# 14. Error metrics
# =============================================================================

def compute_dcm_cm_error(
    c_dcm_dof: Array,
    c_cm_dof: Array,
    M_mass: csr_matrix,
    phi: float,
) -> Dict[str, float]:
    diff = c_dcm_dof - c_cm_dof
    l2 = math.sqrt(float(diff @ (M_mass @ diff)))
    norm_cm = math.sqrt(float(c_cm_dof @ (M_mass @ c_cm_dof)))
    rel_l2 = l2 / max(norm_cm, 1e-14)
    linf = float(np.max(np.abs(diff)))
    mass_dcm = float(np.sum(M_mass.diagonal() * c_dcm_dof))
    mass_cm = float(np.sum(M_mass.diagonal() * c_cm_dof))

    return {
        "l2": l2,
        "rel_l2": rel_l2,
        "linf": linf,
        "mass_dcm": mass_dcm,
        "mass_cm": mass_cm,
        "mass_abs_err": abs(mass_dcm - mass_cm),
        "mass_rel_err": abs(mass_dcm - mass_cm) / (abs(mass_cm) + 1e-14),
    }


def plot_error_history(error_history: List[Dict[str, float]], output_dir: str) -> str:
    if not error_history:
        return ""
    os.makedirs(output_dir, exist_ok=True)

    csv_path = os.path.join(output_dir, "error_history.csv")
    keys = ["time", "l2", "rel_l2", "linf", "mass_dcm", "mass_cm", "mass_abs_err", "mass_rel_err"]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in error_history:
            f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")

    t = np.array([row["time"] for row in error_history], dtype=float)
    l2 = np.array([row["l2"] for row in error_history], dtype=float)
    rel_l2 = np.array([row["rel_l2"] for row in error_history], dtype=float)
    linf = np.array([row["linf"] for row in error_history], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))

    axes[0].semilogy(t, l2, "o-", markersize=2, label="L2 error")
    axes[0].semilogy(t, rel_l2, "s-", markersize=2, label="Relative L2 error")
    axes[0].semilogy(t, linf, "^-", markersize=2, label="Linf error")
    axes[0].set_xlabel("time")
    axes[0].set_ylabel("error")
    axes[0].set_title("Error history: DCM vs CM")
    axes[0].grid(True, which="both", alpha=0.3)
    axes[0].legend()

    mass_dcm = np.array([row["mass_dcm"] for row in error_history], dtype=float)
    mass_cm = np.array([row["mass_cm"] for row in error_history], dtype=float)
    axes[1].plot(t, mass_dcm, "o-", markersize=2, label="DCM mass")
    axes[1].plot(t, mass_cm, "s-", markersize=2, label="CM mass")
    axes[1].set_xlabel("time")
    axes[1].set_ylabel("total mass")
    axes[1].set_title("Mass conservation comparison")
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.tight_layout()
    path = os.path.join(output_dir, "error_history.png")
    fig.savefig(path, dpi=200)
    plt.close(fig)
    return path


def save_summary_csv(output_dir: str, trans: Dict[str, object], tag: str = "") -> str:
    os.makedirs(output_dir, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(output_dir, f"transport_summary{suffix}.csv")
    mass_history = np.asarray(trans["mass_history"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,total_concentration_mass,max_concentration\n")
        for t, mass, cmax in mass_history:
            f.write(f"{t},{mass},{cmax}\n")
    return path


# =============================================================================
# 15. ★ 主实验函数（改动：先 CM 后 DCM）
# =============================================================================

def run_dcm_experiment(
    n: int = 128,
    T_end: float = 5.0,
    every_vis: int = 50,
    output_dir: str = "sample_random_k_dcm_results",
    d_m: float = 1e-4,
    phi: float = 1.0,
    dt: float = 0.001,
    mu_resident: float = 0.6,
    mu_injected: float = 1.2,
    viscosity_update_every: int = 50,
    # Perlin-like permeability field parameters
    perm_noise_grid_res: int = 150,
    perm_noise_octaves: int = 60,
    perm_noise_base_sigma: float = 50.0,
    perm_noise_seed: int = 42,
    # PINN hyperparameters
    pinn_hidden_dim: int = 64,
    pinn_activation: str = "tanh",
    pinn_lr: float = 1e-3,
    pinn_epochs_init: int = 50000,
    pinn_epochs_ncm: int = 10000,
    pinn_epochs_sync: int = 100,
    # ★ DeltaC MLP 参数（替代原 sync 步骤）
    epochs_delta: int = 500,
    delta_hidden_dim: int = 32,
    delta_lr: float = 1e-3,
    # ★ 随机采样参数（可在此修改）
    n_train_random: int = N_TRAIN_RANDOM,
    adaptive_fraction: float = ADAPTIVE_FRACTION,
    uniform_fraction: float = UNIFORM_FRACTION,
    sampling_seed: int = RANDOM_SEED_SAMPLING,
    # ★ 运行顺序控制
    run_cm_first: bool = True,
):
    """
    可选择先运行 CM 还是 DCM，最后对比误差。

    参数:
        run_cm_first: True  → 先 CM 后 DCM（默认）
                      False → 先 DCM 后 CM

    流程（run_cm_first=True）:
      Stage 1: 创建 PDE + 网格 + 初始 Darcy
      Stage 2: ★ 先运行 CM（参考解）
      Stage 3: 初始化 PINN 网络
      Stage 4: 运行 DCM（随机连续采样）
      Stage 5: 最终对比 + 画图

    流程（run_cm_first=False）:
      Stage 1: 创建 PDE + 网格 + 初始 Darcy
      Stage 2: 初始化 PINN 网络 + ★ 先运行 DCM
      Stage 3: 运行 CM（参考解）
      Stage 4: 最终对比 + 画图
    """
    os.makedirs(output_dir, exist_ok=True)
    dcm_frames_dir = os.path.join(output_dir, "frames_dcm")
    cm_frames_dir = os.path.join(output_dir, "frames_cm")

    # -----------------------------------------------------------------
    # Stage 1: 创建问题数据和网格（DCM 和 CM 各自独立 PDE）
    # -----------------------------------------------------------------
    print("=" * 70)
    print("Creating problem data (Perlin-like permeability, quarter five-spot)...")
    print("=" * 70)
    pde_dcm = default_point_source_problem(
        d_m=d_m, phi=phi,
        mu_resident=mu_resident, mu_injected=mu_injected,
        perm_noise_grid_res=perm_noise_grid_res,
        perm_noise_octaves=perm_noise_octaves,
        perm_noise_base_sigma=perm_noise_base_sigma,
        perm_noise_seed=perm_noise_seed,
    )
    pde_cm = default_point_source_problem(
        d_m=d_m, phi=phi,
        mu_resident=mu_resident, mu_injected=mu_injected,
        perm_noise_grid_res=perm_noise_grid_res,
        perm_noise_octaves=perm_noise_octaves,
        perm_noise_base_sigma=perm_noise_base_sigma,
        perm_noise_seed=perm_noise_seed,
    )

    node, elem = make_quad_mesh(n, n, L=pde_dcm.L)
    mesh = build_mesh_data(node, elem)

    print(f"Mesh: {n}x{n} = {len(mesh.elem)} elements, {mesh.node.shape[0]} nodes")
    print(f"Time: T_end={T_end}, dt={dt}, steps={max(1, int(math.ceil(T_end/dt)))}")
    print(f"Physics: phi={phi}, d_m={d_m}, mu_r={mu_resident}, mu_i={mu_injected}")
    print(f"PINN: hidden={pinn_hidden_dim}, activation={pinn_activation}, lr={pinn_lr}, "
          f"epochs_init={pinn_epochs_init}, epochs_ncm={pinn_epochs_ncm}, epochs_sync={pinn_epochs_sync}")
    print(f"DeltaC MLP: hidden={delta_hidden_dim}, lr={delta_lr}, epochs_delta={epochs_delta}")
    print(f"Random sampling: n_train={n_train_random}, adaptive={adaptive_fraction:.0%}, "
          f"uniform={uniform_fraction:.0%}, seed={sampling_seed}")

    # -----------------------------------------------------------------
    # 初始 Darcy 求解（c=0 时两者相同）
    # -----------------------------------------------------------------
    print("\n[Stage 1] Solving initial Darcy flow (c=0 everywhere)...")
    C0 = pde_dcm.c_initial(mesh.node)
    pde_dcm.concentration_sampler = nodal_interpolator(mesh.node, C0)
    pde_cm.concentration_sampler = nodal_interpolator(mesh.node, C0)
    darcy_initial = solve_darcy_mixed_vem(mesh, pde_dcm)

    pv_path = plot_permeability_velocity(mesh, pde_dcm, darcy_initial, output_dir)
    print(f"  Permeability + velocity plot: {pv_path}")

    # -----------------------------------------------------------------
    # Stage 2 & 3: 根据 run_cm_first 选择运行顺序
    # -----------------------------------------------------------------
    print(f"\n[Run Order] run_cm_first = {run_cm_first}")
    print(f"  → Will run {'CM first, then DCM' if run_cm_first else 'DCM first, then CM'}")

    # ---- PINN 初始化（无论顺序，DCM 之前都需要初始化） ----
    print("\n[PINN Init] Initializing PINN concentration network...")
    dof_pts = mesh.node.copy()

    net_c = PINNConcentrationNet(
        hidden_dim=pinn_hidden_dim,
        activation=pinn_activation,
        seed=perm_noise_seed,
    ).to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=pinn_lr)

    # 预训练到 c=0
    print("  Training initial concentration c=0...")
    dof_pts_t = _to_torch(dof_pts)
    C0_t = torch.zeros((dof_pts.shape[0], 1), dtype=torch.float32).to(device)
    loss_init = _train_pinn_network(net_c, optimizer_c, dof_pts_t, C0_t, pinn_epochs_init)
    print(f"  Initial fit MSE: {loss_init:.3e}")

    if run_cm_first:
        # ====== 先运行 CM ======
        print("\n[Stage 2] Running traditional CM (reference solution)...")
        result_cm = solve_transport_characteristic_vem(
            mesh=mesh,
            pde=pde_cm,
            darcy=darcy_initial,
            T_end=T_end,
            dt=dt,
            every_vis=every_vis,
            output_dir=cm_frames_dir,
            viscosity_update_every=viscosity_update_every,
        )
        csv_cm = save_summary_csv(output_dir, result_cm, tag="cm")
        print(f"  CM summary CSV: {csv_cm}")

        # ====== 再运行 DCM ======
        print("\n[Stage 3] Running DCM transport solver (random continuous sampling)...")
        result_dcm = solve_transport_dcm_vem(
            mesh=mesh,
            pde=pde_dcm,
            darcy=darcy_initial,
            T_end=T_end,
            dt=dt,
            every_vis=every_vis,
            output_dir=dcm_frames_dir,
            viscosity_update_every=viscosity_update_every,
            net_c=net_c,
            optimizer_c=optimizer_c,
            epochs_ncm=pinn_epochs_ncm,
            epochs_sync=pinn_epochs_sync,
            epochs_delta=epochs_delta,
            delta_hidden_dim=delta_hidden_dim,
            delta_lr=delta_lr,
            n_train_random=n_train_random,
            adaptive_fraction=adaptive_fraction,
            uniform_fraction=uniform_fraction,
            sampling_seed=sampling_seed,
        )
        csv_dcm = save_summary_csv(output_dir, result_dcm, tag="dcm")
    else:
        # ====== 先运行 DCM ======
        print("\n[Stage 2] Running DCM transport solver (random continuous sampling)...")
        result_dcm = solve_transport_dcm_vem(
            mesh=mesh,
            pde=pde_dcm,
            darcy=darcy_initial,
            T_end=T_end,
            dt=dt,
            every_vis=every_vis,
            output_dir=dcm_frames_dir,
            viscosity_update_every=viscosity_update_every,
            net_c=net_c,
            optimizer_c=optimizer_c,
            epochs_ncm=pinn_epochs_ncm,
            epochs_sync=pinn_epochs_sync,
            epochs_delta=epochs_delta,
            delta_hidden_dim=delta_hidden_dim,
            delta_lr=delta_lr,
            n_train_random=n_train_random,
            adaptive_fraction=adaptive_fraction,
            uniform_fraction=uniform_fraction,
            sampling_seed=sampling_seed,
        )
        csv_dcm = save_summary_csv(output_dir, result_dcm, tag="dcm")

        # ====== 再运行 CM ======
        print("\n[Stage 3] Running traditional CM (reference solution)...")
        result_cm = solve_transport_characteristic_vem(
            mesh=mesh,
            pde=pde_cm,
            darcy=darcy_initial,
            T_end=T_end,
            dt=dt,
            every_vis=every_vis,
            output_dir=cm_frames_dir,
            viscosity_update_every=viscosity_update_every,
        )
        csv_cm = save_summary_csv(output_dir, result_cm, tag="cm")
        print(f"  CM summary CSV: {csv_cm}")

    # -----------------------------------------------------------------
    # ★ Final Stage: 最终误差对比（仅最后一步）
    # -----------------------------------------------------------------
    print("\n[Final Stage] Computing final DCM vs CM error...")
    scalar = assemble_scalar_vem(mesh, d_m)
    M_mass = scalar.M

    # DCM: 从训练好的网络在网格节点上求值
    c_dcm_final = predict_numpy(net_c, dof_pts).reshape(-1)
    # CM: 传统方法的最终浓度数组
    c_cm_final = result_cm["C"]

    final_metrics = compute_dcm_cm_error(c_dcm_final, c_cm_final, M_mass, phi)
    final_metrics["time"] = T_end
    final_metrics["step"] = result_dcm["nsteps"]

    error_history = [final_metrics]

    # 保存最终对比图
    print("  Saving final comparison plot...")
    comparison_path = plot_concentration_comparison(
        mesh, c_dcm_final, c_cm_final,
        T_end, result_dcm["nsteps"], output_dir, pde_dcm,
        metrics=final_metrics,
    )

    # -----------------------------------------------------------------
    # 打印总结
    # -----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("Experiment finished.")
    print("=" * 70)
    print(f"  n                 = {n}")
    print(f"  T_end             = {T_end}")
    print(f"  dt                = {result_dcm['dt']:.6e}")
    print(f"  time steps        = {result_dcm['nsteps']}")
    print(f"  max |u_h| (DCM)   = {result_dcm['umax']:.6e}")
    print(f"  diffusion d_m     = {d_m:.6e}")
    print(f"  porosity phi      = {phi:.6e}")
    print(f"  mu_resident(c=0)  = {mu_resident:.6e}")
    print(f"  mu_injected(c=1)  = {mu_injected:.6e}")
    print(f"  viscosity update  = every {viscosity_update_every} step(s)")
    print(f"  PINN hidden_dim   = {pinn_hidden_dim}")
    print(f"  PINN activation   = {pinn_activation}")
    print(f"  PINN lr           = {pinn_lr}")
    print(f"  PINN epochs_init  = {pinn_epochs_init}")
    print(f"  PINN epochs_ncm   = {pinn_epochs_ncm}")
    print(f"  PINN epochs_sync  = {pinn_epochs_sync}")
    print(f"  DeltaC epochs     = {epochs_delta}")
    print(f"  DeltaC hidden_dim = {delta_hidden_dim}")
    print(f"  DeltaC lr         = {delta_lr}")
    print(f"  n_train_random    = {n_train_random}")
    print(f"  adaptive_fraction = {adaptive_fraction}")
    print(f"  uniform_fraction  = {uniform_fraction}")
    print(f"  sampling_seed     = {sampling_seed}")
    print(f"  run_cm_first      = {run_cm_first}")
    print(f"  perlin noise seed = {perm_noise_seed}")
    print(f"  perlin octaves    = {perm_noise_octaves}")
    print(f"  permeability+velocity = {pv_path}")
    print(f"  DCM summary CSV   = {csv_dcm}")
    print(f"  CM summary CSV    = {csv_cm}")
    m = final_metrics
    print(f"  Final L2 error    = {m['l2']:.6e}")
    print(f"  Final rel L2 error= {m['rel_l2']:.6e}")
    print(f"  Final Linf error  = {m['linf']:.6e}")
    print(f"  Final mass DCM    = {m['mass_dcm']:.6e}")
    print(f"  Final mass CM     = {m['mass_cm']:.6e}")
    print(f"  Mass abs error    = {m['mass_abs_err']:.6e}")
    print(f"  Comparison plot   = {comparison_path}")

    return mesh, result_dcm, result_cm, net_c, error_history


# =============================================================================
# 16. 入口
# =============================================================================

if __name__ == "__main__":
    run_dcm_experiment(
        n=100,
        T_end=2,
        every_vis=5,
        output_dir="sample_random_k_dcm_results",
        d_m=1e-4,
        phi=1.0,
        dt=0.01,
        mu_resident=0.6,
        mu_injected=1.2,
        viscosity_update_every=5,
        perm_noise_grid_res=150,
        perm_noise_octaves=60,
        perm_noise_base_sigma=50.0,
        perm_noise_seed=42,
        pinn_hidden_dim=64,
        pinn_activation="tanh",
        pinn_lr=1e-3,
        pinn_epochs_init=20000,
        pinn_epochs_ncm=10000,
        pinn_epochs_sync=300,
        # ★ DeltaC MLP 参数（替代原 sync 步骤）
        epochs_delta=10000,
        delta_hidden_dim=64,
        delta_lr=1e-3,
        # 随机采样参数（随时修改此处调试）
        n_train_random=20000,
        adaptive_fraction=0.5,
        uniform_fraction=0.5,
        sampling_seed=1,
        # ★ 运行顺序：True=先CM后DCM, False=先DCM后CM
        run_cm_first=False,
    )
