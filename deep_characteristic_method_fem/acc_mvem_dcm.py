"""
random_k_mvem_dcm_mu_c_quarter.py  (Numba-accelerated, GPU-optimized PINN)

Pure-Python mixed VEM Darcy + DCM/PINN characteristic + scalar VEM concentration
for the random-K quarter five-spot miscible displacement problem.

Accelerations:
- Numba JIT for cell-level scaled-monomial integration and D/I2 matrix assembly.
- Vectorised Dunavant quadrature inside JIT functions.
- Simplified I2 matrix update (no large matrix-matrix products).
- Scalar VEM local assembly also JIT-compiled.
- PINN training accelerated via:
  * torch.autocast (AMP)
  * torch.compile (PyTorch 2.0+)
  * cudnn.benchmark = True
  * float32_matmul_precision = 'high'

Dependencies: numpy, scipy, matplotlib, torch, numba, tqdm (optional: joblib)
"""

from __future__ import annotations

import os
import copy
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple, Optional

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat
from scipy.sparse.linalg import spsolve, factorized

try:
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator, RegularGridInterpolator
except Exception:
    LinearNDInterpolator = None
    NearestNDInterpolator = None
    RegularGridInterpolator = None

try:
    from scipy.ndimage import gaussian_filter
except Exception:
    gaussian_filter = None

import torch
import torch.nn as nn
import torch.optim as optim

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except Exception:
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

# Numba (optional but strongly recommended)
try:
    from numba import njit, prange
    NUMBA_OK = True
except ImportError:
    NUMBA_OK = False
    def njit(*args, **kwargs):
        if args and callable(args[0]):
            return args[0]
        return lambda f: f
    prange = range

# ---------------------------------------------------------------------------
# GPU / PyTorch optimizations
# ---------------------------------------------------------------------------
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
print(f"Numba available: {NUMBA_OK}")

# Enable cuDNN auto-tuner
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    # Use TensorFloat32 for matmul where applicable
    torch.set_float32_matmul_precision('high')
    print("cuDNN benchmark and TF32 matmul enabled.")

# Optional: use torch.compile if available (PyTorch 2.0+)
try:
    TORCH_COMPILE_AVAILABLE = hasattr(torch, 'compile')
except Exception:
    TORCH_COMPILE_AVAILABLE = False
print(f"torch.compile available: {TORCH_COMPILE_AVAILABLE}")

# ---------------------------------------------------------------------------
Array = np.ndarray

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Allow multiple OpenMP runtimes (if needed)
# =============================================================================
# 1. Quadrature constants (Dunavant 7-point)
# =============================================================================
_DUNA_BARY = np.array([
    [1/3, 1/3, 1/3],
    [(6.0 - math.sqrt(15.0))/21.0, (6.0 - math.sqrt(15.0))/21.0, (9.0 + 2.0*math.sqrt(15.0))/21.0],
    [(6.0 - math.sqrt(15.0))/21.0, (9.0 + 2.0*math.sqrt(15.0))/21.0, (6.0 - math.sqrt(15.0))/21.0],
    [(9.0 + 2.0*math.sqrt(15.0))/21.0, (6.0 - math.sqrt(15.0))/21.0, (6.0 - math.sqrt(15.0))/21.0],
    [(6.0 + math.sqrt(15.0))/21.0, (6.0 + math.sqrt(15.0))/21.0, (9.0 - 2.0*math.sqrt(15.0))/21.0],
    [(6.0 + math.sqrt(15.0))/21.0, (9.0 - 2.0*math.sqrt(15.0))/21.0, (6.0 + math.sqrt(15.0))/21.0],
    [(9.0 - 2.0*math.sqrt(15.0))/21.0, (6.0 + math.sqrt(15.0))/21.0, (6.0 + math.sqrt(15.0))/21.0],
], dtype=np.float64)

_DUNA_W = np.array([
    9.0/80.0,
    (155.0 + math.sqrt(15.0))/2400.0, (155.0 + math.sqrt(15.0))/2400.0, (155.0 + math.sqrt(15.0))/2400.0,
    (155.0 - math.sqrt(15.0))/2400.0, (155.0 - math.sqrt(15.0))/2400.0, (155.0 - math.sqrt(15.0))/2400.0,
], dtype=np.float64)

def tri_quad_rule_degree5():
    return _DUNA_BARY.copy(), _DUNA_W.copy()

# =============================================================================
# 2. JIT-compiled numerical kernels
# =============================================================================
@njit
def _poly_area_centroid(poly):
    """Signed area and centroid of a polygon (n,2)."""
    x = poly[:, 0]; y = poly[:, 1]
    n = len(x)
    xp = np.roll(x, -1); yp = np.roll(y, -1)
    cross = x * yp - xp * y
    A = 0.5 * np.sum(cross)
    if abs(A) < 1e-14:
        return 0.0, np.zeros(2)
    Cx = np.sum((x + xp) * cross) / (6.0 * A)
    Cy = np.sum((y + yp) * cross) / (6.0 * A)
    return A, np.array([Cx, Cy])

@njit
def _scaled_m_eval(pts, xK, yK, hK):
    """Evaluate the five scaled monomials at pts (M,2)."""
    m2 = (pts[:, 0] - xK) / hK
    m3 = (pts[:, 1] - yK) / hK
    out = np.zeros((pts.shape[0], 5))
    out[:, 0] = m2
    out[:, 1] = m3
    out[:, 2] = m2 * m2
    out[:, 3] = m2 * m3
    out[:, 4] = m3 * m3
    return out

@njit
def _integrate_scaled_m(poly, xK, yK, hK):
    """Integrate 5 scaled monomials over polygon using Dunavant rule (centroid triangulation)."""
    A, c = _poly_area_centroid(poly)
    if A < 0:
        poly = poly[::-1]
        A, c = _poly_area_centroid(poly)
    nv = len(poly)
    nq = len(_DUNA_W)
    total = nv * nq
    pts = np.zeros((total, 2))
    detJ = np.zeros(total)
    wgt = np.zeros(total)
    idx = 0
    for i in range(nv):
        a = c
        b = poly[i]
        d = poly[(i+1) % nv]
        jac = abs((b[0]-a[0])*(d[1]-a[1]) - (b[1]-a[1])*(d[0]-a[0]))
        for q in range(nq):
            pts[idx] = _DUNA_BARY[q,0]*a + _DUNA_BARY[q,1]*b + _DUNA_BARY[q,2]*d
            detJ[idx] = jac
            wgt[idx] = _DUNA_W[q]
            idx += 1
    svals = _scaled_m_eval(pts, xK, yK, hK)
    integral = np.zeros(5)
    for j in range(total):
        integral += detJ[j] * wgt[j] * svals[j]
    return integral

@njit
def _mh_single(pt, xK, yK, hK, K):
    """Evaluate the 5 vector basis functions (K*grad(m_{a+1})) at one point."""
    m2 = (pt[0] - xK) / hK
    m3 = (pt[1] - yK) / hK
    out = np.zeros((5, 2))
    e1 = np.array([1.0, 0.0])
    e2 = np.array([0.0, 1.0])
    Ke1 = K @ e1
    Ke2 = K @ e2
    out[0] = Ke1
    out[1] = Ke2
    out[2] = 2.0 * m2 * Ke1
    out[3, 0] = K[0,0]*m3 + K[0,1]*m2
    out[3, 1] = K[1,0]*m3 + K[1,1]*m2
    out[4] = 2.0 * m3 * Ke2
    return out

@njit
def _compute_D_and_I2(poly, xK, yK, hK, K):
    """
    Compute matrices D (NdofA,5) and I2 (5,NdofA) for one cell.
    Uses the simplified I2 formula (no large matrix multiplication).
    """
    n = len(poly)
    NdofA = 2 * n + 1
    x = poly[:, 0]; y = poly[:, 1]
    v1 = np.arange(n); v2 = np.roll(v1, -1)
    # outward normals (h_e * n_e)
    Ne = np.zeros((n, 2))
    for j in range(n):
        dx = x[v2[j]] - x[v1[j]]
        dy = y[v2[j]] - y[v1[j]]
        Ne[j, 0] = dy
        Ne[j, 1] = -dx

    D = np.zeros((NdofA, 5))
    for j in range(n):
        pa = poly[v1[j]]
        pb = poly[v2[j]]
        va = _mh_single(pa, xK, yK, hK, K)
        vb = _mh_single(pb, xK, yK, hK, K)
        sum_v = va + vb
        diff_v = vb - va
        D[j] = 0.5 * (sum_v @ Ne[j])
        D[n + j] = (1.0/12.0) * (diff_v @ Ne[j])
        Te = np.array([-Ne[j,1], Ne[j,0]])
        D[NdofA-1] += 0.5 * (sum_v @ Te)

    I2 = np.zeros((5, NdofA))
    for j in range(n):
        pa = poly[v1[j]]
        pb = poly[v2[j]]
        pe = (pa + pb) / 2.0
        ma = _scaled_m_eval(pa.reshape(1,2), xK, yK, hK)[0]
        mb = _scaled_m_eval(pb.reshape(1,2), xK, yK, hK)[0]
        me = _scaled_m_eval(pe.reshape(1,2), xK, yK, hK)[0]
        I2[:, j] += (ma + 4.0*me + mb) / 6.0
        I2[:, n+j] += -ma + mb
    return D, I2, Ne

# Fallback pure-Python versions
def _integrate_scaled_m_py(poly, xK, yK, hK):
    A, c = _poly_area_centroid.py_func(poly)
    if A < 0:
        poly = poly[::-1]
        A, c = _poly_area_centroid.py_func(poly)
    bary, w = _DUNA_BARY, _DUNA_W
    nv = len(poly)
    nq = len(w)
    total = nv * nq
    pts = np.zeros((total, 2))
    detJ = np.zeros(total)
    wgt = np.zeros(total)
    idx = 0
    for i in range(nv):
        a = c; b = poly[i]; d = poly[(i+1)%nv]
        jac = abs(np.cross(b-a, d-a))
        for q in range(nq):
            pts[idx] = bary[q,0]*a + bary[q,1]*b + bary[q,2]*d
            detJ[idx] = jac
            wgt[idx] = w[q]
            idx += 1
    m2 = (pts[:,0]-xK)/hK; m3 = (pts[:,1]-yK)/hK
    svals = np.column_stack([m2, m3, m2*m2, m2*m3, m3*m3])
    return np.sum(detJ[:,None] * wgt[:,None] * svals, axis=0)

def _compute_D_and_I2_py(poly, xK, yK, hK, K):
    return _compute_D_and_I2.py_func(poly, xK, yK, hK, K)

# =============================================================================
# 3. Polygon helpers (diameter, area, centroid for public use)
# =============================================================================
def polygon_area_centroid(poly):
    if NUMBA_OK:
        return _poly_area_centroid(poly)
    else:
        return _poly_area_centroid.py_func(poly)

def polygon_diameter(poly):
    d2 = 0.0
    for i in range(len(poly)):
        diff = poly[i+1:] - poly[i]
        if diff.size:
            d2 = max(d2, float(np.max(np.sum(diff*diff, axis=1))))
    return math.sqrt(d2)

def integral_polygon(fun, poly):
    """Integrate a vectorized function over polygon (backward compatible)."""
    A_signed, c = polygon_area_centroid(poly)
    if A_signed < 0:
        poly = poly[::-1].copy()
        A_signed, c = polygon_area_centroid(poly)
    bary, w = tri_quad_rule_degree5()
    out = None
    n = len(poly)
    for i in range(n):
        a = c; b = poly[i]; d = poly[(i+1)%n]
        detJ = abs(np.cross(b-a, d-a))
        pts = bary[:, [0]] * a + bary[:, [1]] * b + bary[:, [2]] * d
        vals = np.asarray(fun(pts), dtype=float)
        if vals.ndim == 0:
            vals = vals.reshape(1, 1)
        elif vals.ndim == 1:
            vals = vals.reshape(-1, 1) if vals.shape[0] == len(w) else vals.reshape(1, -1)
        contrib = detJ * np.tensordot(w, vals, axes=(0,0))
        out = contrib if out is None else out + contrib
    return np.asarray(out).squeeze()

# =============================================================================
# 4. Mesh construction
# =============================================================================
def make_quad_mesh(nx, ny, L=1.0):
    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append([L * i / nx, L * j / ny])
    node = np.asarray(nodes, dtype=float)
    def vid(i, j):
        return j * (nx + 1) + i
    elem = []
    for j in range(ny):
        for i in range(nx):
            elem.append([vid(i, j), vid(i+1, j), vid(i+1, j+1), vid(i, j+1)])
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

def build_mesh_data(node, elem):
    node = np.asarray(node, dtype=float)
    elem_ccw = []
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

    edge_dict = {}
    elem2edge = []
    edge2elem = []
    edges = []
    for k, ids in enumerate(elem_ccw):
        n = len(ids)
        loc = []
        for i in range(n):
            a = ids[i]; b = ids[(i+1)%n]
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
# 5. Point-in-polygon
# =============================================================================
def point_in_polygon(pt, poly):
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

def find_cell_containing_point(mesh, point):
    for iel, ids in enumerate(mesh.elem):
        poly = mesh.node[np.array(ids)]
        if point_in_polygon(point, poly):
            return iel
    dists = np.linalg.norm(mesh.centroid - point.reshape(1,2), axis=1)
    return int(np.argmin(dists))

# =============================================================================
# 6. Permeability field
# =============================================================================
def make_perlin_like_field_sampler(L=1.0, grid_res=128, value_range=(1.0, 1000.0),
                                   octaves=3, base_sigma_factor=6.0, seed=42):
    if gaussian_filter is None or RegularGridInterpolator is None:
        rng = np.random.RandomState(seed)
        def fallback(pts):
            pts = np.atleast_2d(pts)
            return rng.uniform(value_range[0], value_range[1], size=pts.shape[0])
        return fallback
    rng = np.random.RandomState(seed)
    field = np.zeros((grid_res, grid_res))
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
    interp = RegularGridInterpolator((x_grid, y_grid), field.T, method='cubic',
                                     bounds_error=False, fill_value=None)
    def sampler(pts):
        pts = np.atleast_2d(pts)
        pts_clipped = np.clip(pts, 0.0, L)
        values = interp(pts_clipped)
        return np.clip(np.asarray(values, dtype=float), value_range[0], value_range[1])
    return sampler

def channel_permeability_scalar(pts, perm_sampler=None):
    pts = np.atleast_2d(pts)
    if perm_sampler is not None:
        a = perm_sampler(pts)
    else:
        a = np.random.uniform(1.0, 1000, size=pts.shape[0])
    x, y = pts[:, 0], pts[:, 1]
    centerline = 0.5 + 0.1 * np.sin(10.0 * x)
    k = np.exp(-((y - centerline) / 0.1) ** 2)
    return a * np.maximum(k, 0.01) + 0.01

def viscosity_from_concentration(c, mu_resident=0.9, mu_injected=1.2):
    c_arr = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    inv_quarter_mix = ((1.0 - c_arr) * mu_resident ** (-0.25) + c_arr * mu_injected ** (-0.25))
    return inv_quarter_mix ** (-4.0)

# =============================================================================
# 7. Problem data
# =============================================================================
@dataclass
class ProblemData:
    K_fun: Callable
    K_inv_fun: Callable
    div_u: Callable
    g_f: Callable
    boundary_flux: Callable
    c_initial: Callable
    c_inlet: Callable
    c_source: Callable
    source_is_zero: bool = True
    phi: float = 1.0
    d_m: float = 2e-4
    L: float = 1.0
    mu_resident: float = 1.0
    mu_injected: float = 0.2
    concentration_sampler: Optional[Callable] = None
    point_source_strengths: Optional[Dict[Tuple[float, float], float]] = None
    perm_sampler: Optional[Callable] = None

def default_point_source_problem(L=1.0, phi=1.0, d_m=5e-5, mu_resident=1.0, mu_injected=0.2,
                                 perm_noise_grid_res=128, perm_noise_octaves=3,
                                 perm_noise_base_sigma=6.0, perm_noise_seed=42,
                                 perm_value_range=(1.0, 1000.0)):
    perm_sampler = make_perlin_like_field_sampler(L=L, grid_res=perm_noise_grid_res,
                                                  value_range=perm_value_range,
                                                  octaves=perm_noise_octaves,
                                                  base_sigma_factor=perm_noise_base_sigma,
                                                  seed=perm_noise_seed)
    def K_fun(pts):
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
        out = np.zeros((pts.shape[0], 2, 2))
        out[:, 0, 0] = k; out[:, 1, 1] = k
        return out
    def K_inv_fun(pts):
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
        out = np.zeros((pts.shape[0], 2, 2))
        out[:, 0, 0] = 1.0/k; out[:, 1, 1] = 1.0/k
        return out
    def div_u(pts):
        return np.zeros(np.atleast_2d(pts).shape[0])
    def g_f(pts):
        return np.zeros((np.atleast_2d(pts).shape[0], 2))
    def boundary_flux(pts):
        return np.zeros(np.atleast_2d(pts).shape[0])
    def c_initial(pts):
        return np.zeros(np.atleast_2d(pts).shape[0])
    def c_inlet(pts, t):
        return np.zeros(np.atleast_2d(pts).shape[0])
    def c_source(pts, t):
        return np.zeros(np.atleast_2d(pts).shape[0])

    return ProblemData(
        K_fun=K_fun, K_inv_fun=K_inv_fun, div_u=div_u, g_f=g_f,
        boundary_flux=boundary_flux, c_initial=c_initial, c_inlet=c_inlet,
        c_source=c_source, source_is_zero=True, phi=phi, d_m=d_m, L=L,
        mu_resident=mu_resident, mu_injected=mu_injected,
        point_source_strengths={(0.0, 0.5): 0.05, (1.0, 0.5): -0.05},
        perm_sampler=perm_sampler,
    )

# =============================================================================
# 8. Mixed VEM Darcy solver (accelerated)
# =============================================================================
@dataclass
class DarcyResult:
    uh: Array
    ph: Array
    info: Dict[str, object]

def local_K_at_cell(pde, xK):
    K_base = np.asarray(pde.K_fun(xK.reshape(1,2))[0])
    Ki_base = np.asarray(pde.K_inv_fun(xK.reshape(1,2))[0])
    mu = 1.0
    if pde.concentration_sampler is not None:
        cK = float(pde.concentration_sampler(xK.reshape(1,2)).reshape(-1)[0])
        mu = float(viscosity_from_concentration(cK, pde.mu_resident, pde.mu_injected))
    return K_base / mu, Ki_base * mu

def mh_eval_factory(K, xK, yK, hK):
    def mh(points):
        pts = np.atleast_2d(points)
        m2 = (pts[:,0] - xK) / hK
        m3 = (pts[:,1] - yK) / hK
        out = np.zeros((pts.shape[0], 5, 2))
        out[:,0,:] = K @ [1.0, 0.0]
        out[:,1,:] = K @ [0.0, 1.0]
        out[:,2,:] = np.outer(2*m2, K @ [1.0, 0.0])
        out[:,3,0] = K[0,0]*m3 + K[0,1]*m2
        out[:,3,1] = K[1,0]*m3 + K[1,1]*m2
        out[:,4,:] = np.outer(2*m3, K @ [0.0, 1.0])
        return out
    return mh

def solve_darcy_mixed_vem(mesh, pde):
    node, elem = mesh.node, mesh.elem
    NT, NE = len(elem), len(mesh.edge)
    NNdofA = 2 * NE + NT
    NNdofB = NT
    bd_set = set(mesh.bd_edge_idx.tolist())

    sgn_base = []
    for ids, eids in zip(elem, mesh.elem2edge):
        Nv = len(ids)
        sgnedge = np.array([1.0 if ids[i] < ids[(i+1)%Nv] else -1.0 for i in range(Nv)])
        for j, eid in enumerate(eids):
            if eid in bd_set:
                sgnedge[j] = 1.0
        sgnelem = np.ones(2*Nv+1)
        sgnelem[:Nv] = sgnedge
        sgn_base.append(sgnelem)

    iiA, jjA, ssA = [], [], []
    iiB, jjB, ssB = [], [], []
    rhs_u = np.zeros(NNdofA)
    rhs_p = np.zeros(NNdofB)
    Ph, elem2dof, local_meta = [], [], []

    integrate_scaled = _integrate_scaled_m if NUMBA_OK else _integrate_scaled_m_py
    compute_D_I2 = _compute_D_and_I2 if NUMBA_OK else _compute_D_and_I2_py

    for iel, ids in enumerate(tqdm(elem, total=NT, desc="Assembling Darcy mVEM")):
        ids = list(ids)
        Nv = len(ids)
        NdofA = 2 * Nv + 1
        poly = node[ids]
        xK, yK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        areaK = mesh.area[iel]
        K, K_inv = local_K_at_cell(pde, mesh.centroid[iel])

        Intm = integrate_scaled(poly, xK, yK, hK)
        D, I2, _ = compute_D_I2(poly, xK, yK, hK, K)

        ci = np.zeros(NdofA); ci[:Nv] = 1.0/areaK
        I1 = np.outer(Intm, ci)
        Bs = hK * (-I1 + I2)
        Gs = Bs @ D
        try:
            Pis = np.linalg.solve(Gs, Bs)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(Gs) @ Bs
        Pi = D @ Pis
        I = np.eye(NdofA)
        AK = Pis.T @ Gs @ Pis + np.linalg.norm(K_inv, ord='fro') * ((I - Pi).T @ (I - Pi))
        sgnelem = sgn_base[iel]
        AK *= np.outer(sgnelem, sgnelem)

        BK = np.zeros(NdofA); BK[:Nv] = 1.0; BK *= sgnelem
        gK = np.zeros(NdofA)   # g_f = 0
        fK = 0.0               # div_u = 0

        indexDofA = np.array(mesh.elem2edge[iel] + [eid+NE for eid in mesh.elem2edge[iel]] + [iel+2*NE], dtype=int)
        indexDofB = iel

        for a_loc, a_glob in enumerate(indexDofA):
            rhs_u[a_glob] += gK[a_loc]
            iiB.append(a_glob); jjB.append(indexDofB); ssB.append(BK[a_loc])
            for b_loc, b_glob in enumerate(indexDofA):
                iiA.append(a_glob); jjA.append(b_glob); ssA.append(AK[a_loc, b_loc])
        rhs_p[indexDofB] += fK

        sgnPis = Pis * sgnelem.reshape(1,-1)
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
    d = mesh.area.reshape(-1,1)
    zeroBB = csr_matrix((NNdofB, NNdofB))
    zeroA1 = csr_matrix((NNdofA, 1))
    system = bmat([[A, B, zeroA1],
                   [B.T, zeroBB, csr_matrix(d)],
                   [zeroA1.T, csr_matrix(d.T), csr_matrix((1,1))]], format="csr")
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

    is_bd = np.zeros(NNdofA+NNdofB+1, dtype=bool)
    is_bd[mesh.bd_edge_idx] = True
    is_bd[mesh.bd_edge_idx + NE] = True
    sol = np.zeros(NNdofA+NNdofB+1)
    ff2 = ff - system @ sol
    free = ~is_bd
    sol[free] = spsolve(system[free][:, free], ff2[free])

    uh = sol[:NNdofA]
    ph = -sol[NNdofA:NNdofA+NNdofB]
    ph -= float(np.sum(ph * mesh.area) / np.sum(mesh.area))
    info = {"mesh": mesh, "Ph": Ph, "elem2dof": elem2dof, "local_meta": local_meta,
            "A": A, "B": B, "system": system, "rhs": ff, "bd_dofs": np.where(is_bd)[0]}
    return DarcyResult(uh=uh, ph=ph, info=info)

def projected_velocity_at_cell_centers(result):
    mesh = result.info["mesh"]
    vel = np.zeros((len(mesh.elem), 2))
    for iel, meta in enumerate(result.info["local_meta"]):
        xK, yK = meta["centroid"]; hK = meta["diameter"]; K = meta["K"]
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[result.info["elem2dof"][iel]]
        mhv = mh_fun(np.array([[xK, yK]]))[0]
        vel[iel] = coeff @ mhv
    return vel

# =============================================================================
# 9. Velocity samplers and characteristic tracing
# =============================================================================
def cell_center_sampler(mesh, values):
    centers = mesh.centroid
    vals = np.asarray(values, dtype=float)
    if LinearNDInterpolator is not None and len(centers) >= 3:
        lin0 = LinearNDInterpolator(centers, vals[:,0], fill_value=np.nan)
        lin1 = LinearNDInterpolator(centers, vals[:,1], fill_value=np.nan)
        near0 = NearestNDInterpolator(centers, vals[:,0])
        near1 = NearestNDInterpolator(centers, vals[:,1])
        def sample(pts):
            pts2 = np.atleast_2d(pts)
            u = np.asarray(lin0(pts2)); v = np.asarray(lin1(pts2))
            bad = ~np.isfinite(u)
            if np.any(bad): u[bad] = near0(pts2[bad])
            bad = ~np.isfinite(v)
            if np.any(bad): v[bad] = near1(pts2[bad])
            return np.column_stack([u, v])
        return sample
    def sample(pts):
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:,None,:] - centers[None,:,:])**2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]
    return sample

def departure_points_simple(points, velocity, dt, phi, L=1.0):
    x0 = np.asarray(points, dtype=float)
    u_at_x0 = velocity(x0)
    dep = x0 - (u_at_x0 / phi) * dt
    dep[:,0] = np.clip(dep[:,0], 0.0, L)
    dep[:,1] = np.clip(dep[:,1], 0.0, L)
    return dep

def nodal_interpolator(node, values):
    vals = np.asarray(values, dtype=float)
    if LinearNDInterpolator is not None and len(node) >= 3:
        lin = LinearNDInterpolator(node, vals, fill_value=np.nan)
        near = NearestNDInterpolator(node, vals)
        def interp(pts):
            pts2 = np.atleast_2d(pts)
            out = np.asarray(lin(pts2))
            bad = ~np.isfinite(out)
            if np.any(bad): out[bad] = near(pts2[bad])
            return out
        return interp
    def interp(pts):
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:,None,:] - node[None,:,:])**2).sum(axis=2)
        idx = np.argmin(d2, axis=1)
        return vals[idx]
    return interp

# =============================================================================
# 10. Scalar VEM assembly (accelerated)
# =============================================================================
@njit
def _scalar_vem_cell(poly, xK, yK, hK, areaK, diff):
    n = len(poly)
    x = poly[:,0]; y = poly[:,1]
    v1 = np.arange(n); v2 = np.roll(v1, -1)
    Ne = np.zeros((n,2))
    for j in range(n):
        dx = x[v2[j]] - x[v1[j]]
        dy = y[v2[j]] - y[v1[j]]
        Ne[j,0] = dy; Ne[j,1] = -dx

    D = np.column_stack((np.ones(n), (x - xK)/hK, (y - yK)/hK))
    B = np.zeros((3, n))
    B[0,:] = 1.0 / n
    int_phi_n = np.zeros((n,2))
    for e in range(n):
        a = e; b = (e+1)%n
        int_phi_n[a] += 0.5 * Ne[e]
        int_phi_n[b] += 0.5 * Ne[e]
    B[1] = int_phi_n[:,0] / hK
    B[2] = int_phi_n[:,1] / hK
    G = B @ D
    try:
        Pis = np.linalg.solve(G, B)
    except:
        Pis = np.linalg.pinv(G) @ B
    Pi = D @ Pis
    Ggrad = G.copy()
    Ggrad[0,:] = 0.0; Ggrad[:,0] = 0.0
    Acons = Pis.T @ Ggrad @ Pis
    alpha = max(np.trace(Acons) / n, 1.0)
    Astab = alpha * ((np.eye(n) - Pi).T @ (np.eye(n) - Pi))
    AK = diff * (Acons + Astab)
    diag_contrib = np.full(n, areaK / n)
    return AK, diag_contrib

@dataclass
class ScalarVEM:
    mesh: MeshData
    M: csr_matrix
    K: csr_matrix

def assemble_scalar_vem(mesh, diffusion):
    NN = mesh.node.shape[0]
    Mdiag = np.zeros(NN)
    ii, jj, ss = [], [], []
    cell_fn = _scalar_vem_cell if NUMBA_OK else _scalar_vem_cell.py_func
    for iel, ids in enumerate(mesh.elem):
        ids_arr = np.array(ids, dtype=int)
        poly = mesh.node[ids_arr]
        xK, yK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        areaK = mesh.area[iel]
        AK, diag = cell_fn(poly, xK, yK, hK, areaK, diffusion)
        for a, ia in enumerate(ids_arr):
            Mdiag[ia] += diag[a]
            for b, ib in enumerate(ids_arr):
                ii.append(ia); jj.append(ib); ss.append(AK[a,b])
    M = csr_matrix((Mdiag, (np.arange(NN), np.arange(NN))), shape=(NN, NN))
    K = coo_matrix((ss, (ii, jj)), shape=(NN, NN)).tocsr()
    return ScalarVEM(mesh, M, K)

def assemble_scalar_load(mesh, source):
    F = np.zeros(mesh.node.shape[0])
    for ids in mesh.elem:
        poly = mesh.node[np.array(ids, dtype=int)]
        val = float(integral_polygon(lambda pts: source(pts), poly))
        for i in ids:
            F[i] += val / len(ids)
    return F

# =============================================================================
# 11. Grid utilities
# =============================================================================
def grid_values_from_points(points, values, N, L):
    points = np.asarray(points)
    values = np.asarray(values).reshape(-1)
    grid = np.zeros((N, N))
    xs = np.linspace(0.0, L, N); ys = np.linspace(0.0, L, N)
    for k, (px, py) in enumerate(points):
        i = int(np.argmin(np.abs(xs - px)))
        j = int(np.argmin(np.abs(ys - py)))
        grid[i, j] = values[k]
    return grid

def sample_grid_bilinear(field, points, L):
    field = np.asarray(field)
    points = np.asarray(points, dtype=float)
    original_shape = points.shape[:-1]
    pts = points.reshape(-1, 2)
    Ng = field.shape[0]
    hx = L / (Ng - 1)
    xp = np.clip(pts[:,0], 0.0, L) / hx
    yp = np.clip(pts[:,1], 0.0, L) / hx
    i0 = np.floor(xp).astype(int); j0 = np.floor(yp).astype(int)
    i0 = np.clip(i0, 0, Ng-2); j0 = np.clip(j0, 0, Ng-2)
    i1 = i0+1; j1 = j0+1
    tx = xp - i0; ty = yp - j0
    v00 = field[i0, j0]; v10 = field[i1, j0]
    v01 = field[i0, j1]; v11 = field[i1, j1]
    vals = (1-tx)*(1-ty)*v00 + tx*(1-ty)*v10 + (1-tx)*ty*v01 + tx*ty*v11
    return vals.reshape(original_shape)

# =============================================================================
# 12. Visualization functions
# =============================================================================
def plot_concentration_frame(mesh, C, t, step, output_dir, pde, overlay_channel=True, tag=""):
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tricontourf(mesh.node[:,0], mesh.node[:,1], C, levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    cb = fig.colorbar(tri, ax=ax); cb.set_label("Injected-fluid concentration")
    if overlay_channel:
        xs = np.linspace(0.0, pde.L, 400)
        ys = 0.5 + 0.1*np.sin(10.0*xs)
        ax.plot(xs, ys, "w--", lw=1.5, label="high-K channel center")
        ax.scatter([0.0, pde.L], [0.5, 0.5], s=64, c=["red","white"], edgecolors="black",
                   linewidths=0.8, zorder=5, marker="*", label="source / sink")
        ax.legend(loc="upper right", frameon=True)
    ax.set_title(f"Concentration [{tag}], step={step}, t={t:.4f}")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_xlim(0.0, pde.L); ax.set_ylim(0.0, pde.L); ax.set_aspect("equal")
    fig.tight_layout()
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(output_dir, f"C{suffix}_step_{step:05d}.png")
    fig.savefig(path, dpi=180); plt.close(fig)
    return path

def plot_concentration_comparison(mesh, c_dcm, c_cm, t, step, output_dir, pde, metrics=None):
    os.makedirs(output_dir, exist_ok=True)
    diff = c_dcm - c_cm
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))
    im0 = axes[0].tricontourf(mesh.node[:,0], mesh.node[:,1], c_dcm, levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[0].set_title("DCM (PINN+VEM) concentration"); fig.colorbar(im0, ax=axes[0])
    im1 = axes[1].tricontourf(mesh.node[:,0], mesh.node[:,1], c_cm, levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[1].set_title("CM (traditional) concentration"); fig.colorbar(im1, ax=axes[1])
    vmax = max(float(np.max(np.abs(diff))), 1e-14)
    im2 = axes[2].tricontourf(mesh.node[:,0], mesh.node[:,1], diff, levels=15, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    title2 = f"Difference (DCM - CM), t={t:.4f}"
    if metrics:
        title2 += f"\nL2={metrics['l2']:.3e}, relL2={metrics['rel_l2']:.3e}, Linf={metrics['linf']:.3e}"
    axes[2].set_title(title2); fig.colorbar(im2, ax=axes[2])
    for ax in axes:
        xs = np.linspace(0.0, pde.L, 400); ys = 0.5+0.1*np.sin(10.0*xs)
        ax.plot(xs, ys, "w--", lw=1.0, alpha=0.6)
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.set_xlim(0.0, pde.L); ax.set_ylim(0.0, pde.L); ax.set_aspect("equal")
    fig.suptitle(f"Step {step}, t = {t:.4f}"); fig.tight_layout()
    path = os.path.join(output_dir, f"comparison_step_{step:05d}.png")
    fig.savefig(path, dpi=180); plt.close(fig)
    return path

def plot_permeability_velocity(mesh, pde, darcy, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    perm_sampler = getattr(pde, "perm_sampler", None)
    k_node = channel_permeability_scalar(mesh.node, perm_sampler=perm_sampler)
    u_cell = projected_velocity_at_cell_centers(darcy)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tripcolor(mesh.node[:,0], mesh.node[:,1], k_node, shading="gouraud", cmap="magma")
    cb = fig.colorbar(tri, ax=ax); cb.set_label("permeability k(x,y) [Perlin-like]")
    skip = max(1, len(mesh.centroid)//900)
    ax.quiver(mesh.centroid[::skip,0], mesh.centroid[::skip,1],
              u_cell[::skip,0], u_cell[::skip,1], color="white", alpha=0.75)
    xs = np.linspace(0.0, pde.L, 400); ys = 0.5+0.1*np.sin(10.0*xs)
    ax.plot(xs, ys, "c--", lw=1.2, label="high-K channel center")
    ax.scatter([0.0, pde.L], [0.5, 0.5], s=80, c=["red","white"], edgecolors="black",
               linewidths=0.8, zorder=5, marker="*", label="source / sink")
    ax.legend(loc="upper right"); ax.set_title("Permeability field and Darcy velocity")
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_xlim(0.0, pde.L); ax.set_ylim(0.0, pde.L); ax.set_aspect("equal")
    fig.tight_layout()
    path = os.path.join(output_dir, "permeability_velocity.png")
    fig.savefig(path, dpi=200); plt.close(fig)
    return path

# =============================================================================
# 13. PINN Concentration Network (with GPU optimizations)
# =============================================================================
class PINNConcentrationNet(nn.Module):
    def __init__(self, hidden_dim=64, activation="tanh", seed=42):
        super().__init__()
        torch.manual_seed(seed)
        act = nn.Tanh if activation == "tanh" else nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, 1), nn.Sigmoid(),
        )

    def forward(self, x):
        return self.net(x)

def _train_pinn_network(net, optimizer, pts_t, target, epochs, scaler=None, verbose=False):
    """
    Train PINN with optional AMP (automatic mixed precision).
    If scaler is provided, uses GradScaler for mixed precision.
    """
    net.train()
    loss_fn = nn.MSELoss()
    final_loss = 0.0
    use_amp = scaler is not None
    for _ in range(epochs):
        optimizer.zero_grad()
        if use_amp:
            with torch.autocast(device_type=device.type, dtype=torch.float16):
                pred = net(pts_t)
                loss = loss_fn(pred, target)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            pred = net(pts_t)
            loss = loss_fn(pred, target)
            loss.backward()
            optimizer.step()
        final_loss = float(loss.item())
    return final_loss

def _to_torch(pts):
    return torch.from_numpy(np.asarray(pts, dtype=np.float32).reshape(-1,2)).to(device)

def predict_numpy(net, pts):
    net.eval()
    with torch.no_grad():
        x = _to_torch(pts)
        out = net(x)
        return out.cpu().numpy().astype(np.float64).reshape(-1)

# =============================================================================
# 14. Transport solvers: DCM and CM
# =============================================================================
def solve_transport_dcm_vem(mesh, pde, darcy, T_end, dt, every_vis, output_dir,
                            viscosity_update_every, net_c, optimizer_c,
                            epochs_ncm=10000, epochs_sync=100,
                            source_point=np.array([0.0, 0.5]),
                            use_amp=False):
    scalar = assemble_scalar_vem(mesh, pde.d_m)

    def refresh_darcy_velocity(net):
        def conc_sampler(pts):
            return predict_numpy(net, np.atleast_2d(pts))
        pde.concentration_sampler = conc_sampler
        darcy_new = solve_darcy_mixed_vem(mesh, pde)
        u_cell_new = projected_velocity_at_cell_centers(darcy_new)
        speed_new = np.linalg.norm(u_cell_new, axis=1)
        umax_new = max(float(np.max(speed_new)), 1e-14)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return darcy_new, u_cell_new, vel_new, umax_new

    darcy, u_cell, vel, umax = refresh_darcy_velocity(net_c)
    nsteps = max(1, int(math.ceil(T_end/dt)))
    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)
    n_loc = len(source_cell_nodes)

    A_diff = pde.phi * scalar.M + dt * scalar.K
    src_diag = coo_matrix((np.full(n_loc, dt/n_loc), (source_cell_nodes, source_cell_nodes)),
                          shape=(A_diff.shape[0], A_diff.shape[0]))
    A_diff = A_diff + src_diag
    solve_free = factorized(A_diff.tocsc())

    dof_pts = mesh.node.copy()
    dof_pts_t = _to_torch(dof_pts)

    # Create GradScaler for AMP if requested
    scaler = torch.cuda.amp.GradScaler() if (use_amp and device.type == 'cuda') else None

    frame_paths = []
    C_init = predict_numpy(net_c, dof_pts).reshape(-1)
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(mesh, C_init, 0.0, 0, output_dir, pde, tag="dcm"))
    mass_history = []

    for n in tqdm(range(1, nsteps+1), desc="DCM transport"):
        t_np1 = n * dt
        dep = departure_points_simple(dof_pts, vel, dt, pde.phi, L=pde.L)
        net_c_frozen = copy.deepcopy(net_c)
        for param in net_c_frozen.parameters():
            param.requires_grad = False
        C_target_np = predict_numpy(net_c_frozen, dep).reshape(-1,1)
        C_target_t = torch.from_numpy(C_target_np.astype(np.float32)).to(device)
        _train_pinn_network(net_c, optimizer_c, dof_pts_t, C_target_t, epochs_ncm, scaler)
        C_char_dof = predict_numpy(net_c, dof_pts).reshape(-1)
        rhs = pde.phi * (scalar.M @ C_char_dof)
        rhs[source_cell_nodes] += dt / n_loc
        C_new = solve_free(rhs)
        C_dof = torch.from_numpy(C_new.astype(np.float32).reshape(-1,1)).to(device)
        _train_pinn_network(net_c, optimizer_c, dof_pts_t, C_dof, epochs_sync, scaler)
        if viscosity_update_every and viscosity_update_every > 0 and n % viscosity_update_every == 0:
            darcy, u_cell, vel, umax = refresh_darcy_velocity(net_c)
        mass = float(np.sum(scalar.M.diagonal() * C_new))
        mass_history.append((t_np1, mass, float(np.max(C_new))))
        if every_vis and every_vis > 0 and (n % every_vis == 0 or n == nsteps):
            frame_paths.append(plot_concentration_frame(mesh, C_new, t_np1, n, output_dir, pde, tag="dcm"))

    return {"C_dof": C_new, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths, "darcy": darcy, "net_c": net_c}

def solve_transport_characteristic_vem(mesh, pde, darcy, T_end=0.8, dt=0.01,
                                       every_vis=10, output_dir="outputs_channel_mvem/frames",
                                       viscosity_update_every=20,
                                       source_point=np.array([0.0, 0.5])):
    scalar = assemble_scalar_vem(mesh, pde.d_m)
    C = pde.c_initial(mesh.node)

    def refresh_darcy_velocity(C_current):
        pde.concentration_sampler = nodal_interpolator(mesh.node, C_current)
        darcy_new = solve_darcy_mixed_vem(mesh, pde)
        u_cell_new = projected_velocity_at_cell_centers(darcy_new)
        speed_new = np.linalg.norm(u_cell_new, axis=1)
        umax_new = max(float(np.max(speed_new)), 1e-14)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return darcy_new, u_cell_new, vel_new, umax_new

    if viscosity_update_every and viscosity_update_every > 0 and pde.concentration_sampler is None:
        darcy, u_cell, vel, umax = refresh_darcy_velocity(C)
    else:
        u_cell = projected_velocity_at_cell_centers(darcy)
        speed = np.linalg.norm(u_cell, axis=1)
        umax = max(float(np.max(speed)), 1e-14)
        vel = cell_center_sampler(mesh, u_cell)

    nsteps = max(1, int(math.ceil(T_end/dt)))
    A = pde.phi * scalar.M + dt * scalar.K
    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)
    n_loc = len(source_cell_nodes)
    src_diag = coo_matrix((np.full(n_loc, dt/n_loc), (source_cell_nodes, source_cell_nodes)),
                          shape=(A.shape[0], A.shape[0]))
    A = A + src_diag
    solve_free = factorized(A.tocsc())

    frame_paths = []
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(mesh, C, 0.0, 0, output_dir, pde, tag="cm"))
    mass_history = []
    for n in tqdm(range(1, nsteps+1), desc="CM transport"):
        t_np1 = n * dt
        dep = departure_points_simple(mesh.node, vel, dt, pde.phi, L=pde.L)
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
            frame_paths.append(plot_concentration_frame(mesh, C, t_np1, n, output_dir, pde, tag="cm"))

    return {"C": C, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths, "darcy": darcy}

# =============================================================================
# 15. Error metrics and summaries
# =============================================================================
def compute_dcm_cm_error(c_dcm_dof, c_cm_dof, M_mass, phi):
    diff = c_dcm_dof - c_cm_dof
    l2 = math.sqrt(float(diff @ (M_mass @ diff)))
    norm_cm = math.sqrt(float(c_cm_dof @ (M_mass @ c_cm_dof)))
    rel_l2 = l2 / max(norm_cm, 1e-14)
    linf = float(np.max(np.abs(diff)))
    mass_dcm = float(np.sum(M_mass.diagonal() * c_dcm_dof))
    mass_cm = float(np.sum(M_mass.diagonal() * c_cm_dof))
    return {"l2": l2, "rel_l2": rel_l2, "linf": linf, "mass_dcm": mass_dcm,
            "mass_cm": mass_cm, "mass_abs_err": abs(mass_dcm - mass_cm),
            "mass_rel_err": abs(mass_dcm - mass_cm) / (abs(mass_cm) + 1e-14)}

def plot_error_history(error_history, output_dir):
    if not error_history: return ""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "error_history.csv")
    keys = ["time", "l2", "rel_l2", "linf", "mass_dcm", "mass_cm", "mass_abs_err", "mass_rel_err"]
    with open(csv_path, "w") as f:
        f.write(",".join(keys) + "\n")
        for row in error_history:
            f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")
    t = np.array([r["time"] for r in error_history])
    l2 = np.array([r["l2"] for r in error_history])
    rel_l2 = np.array([r["rel_l2"] for r in error_history])
    linf = np.array([r["linf"] for r in error_history])
    mass_dcm = np.array([r["mass_dcm"] for r in error_history])
    mass_cm = np.array([r["mass_cm"] for r in error_history])
    fig, axes = plt.subplots(1,2, figsize=(14,5))
    axes[0].semilogy(t, l2, "o-", markersize=2, label="L2")
    axes[0].semilogy(t, rel_l2, "s-", markersize=2, label="rel L2")
    axes[0].semilogy(t, linf, "^-", markersize=2, label="Linf")
    axes[0].set_xlabel("time"); axes[0].set_ylabel("error"); axes[0].set_title("Error history: DCM vs CM")
    axes[0].grid(True, which="both", alpha=0.3); axes[0].legend()
    axes[1].plot(t, mass_dcm, "o-", markersize=2, label="DCM mass")
    axes[1].plot(t, mass_cm, "s-", markersize=2, label="CM mass")
    axes[1].set_xlabel("time"); axes[1].set_ylabel("total mass")
    axes[1].set_title("Mass conservation"); axes[1].grid(True, alpha=0.3); axes[1].legend()
    fig.tight_layout()
    path = os.path.join(output_dir, "error_history.png")
    fig.savefig(path, dpi=200); plt.close(fig)
    return path

def save_summary_csv(output_dir, trans, tag=""):
    os.makedirs(output_dir, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(output_dir, f"transport_summary{suffix}.csv")
    mass_history = np.asarray(trans["mass_history"])
    with open(path, "w") as f:
        f.write("t,total_concentration_mass,max_concentration\n")
        for t, mass, cmax in mass_history:
            f.write(f"{t},{mass},{cmax}\n")
    return path

# =============================================================================
# 16. Main experiment runner (with optimization flags)
# =============================================================================
def run_dcm_experiment(n=128, T_end=5.0, every_vis=50, output_dir="dcm_quarter_five_spot_results",
                       d_m=1e-4, phi=1.0, dt=0.001, mu_resident=0.6, mu_injected=1.2,
                       viscosity_update_every=50, error_every=50,
                       perm_noise_grid_res=150, perm_noise_octaves=60, perm_noise_base_sigma=50.0,
                       perm_noise_seed=42,
                       pinn_hidden_dim=64, pinn_activation="tanh", pinn_lr=1e-3,
                       pinn_epochs_init=50000, pinn_epochs_ncm=10000, pinn_epochs_sync=100,
                       run_traditional_cm=True,
                       use_amp=True,           # Enable AMP
                       use_compile=True):      # Enable torch.compile if available
    os.makedirs(output_dir, exist_ok=True)
    dcm_frames_dir = os.path.join(output_dir, "frames_dcm")
    cm_frames_dir = os.path.join(output_dir, "frames_cm")
    comparisons_dir = os.path.join(output_dir, "comparisons")

    print("="*70)
    print("Creating problem data ...")
    pde_dcm = default_point_source_problem(d_m=d_m, phi=phi, mu_resident=mu_resident, mu_injected=mu_injected,
                                           perm_noise_grid_res=perm_noise_grid_res,
                                           perm_noise_octaves=perm_noise_octaves,
                                           perm_noise_base_sigma=perm_noise_base_sigma,
                                           perm_noise_seed=perm_noise_seed)
    pde_cm = default_point_source_problem(d_m=d_m, phi=phi, mu_resident=mu_resident, mu_injected=mu_injected,
                                          perm_noise_grid_res=perm_noise_grid_res,
                                          perm_noise_octaves=perm_noise_octaves,
                                          perm_noise_base_sigma=perm_noise_base_sigma,
                                          perm_noise_seed=perm_noise_seed)
    node, elem = make_quad_mesh(n, n, L=pde_dcm.L)
    mesh = build_mesh_data(node, elem)
    print(f"Mesh: {n}x{n} = {len(mesh.elem)} elements, {mesh.node.shape[0]} nodes")
    print(f"Time: T_end={T_end}, dt={dt}, steps={max(1, int(math.ceil(T_end/dt)))}")
    print(f"AMP enabled: {use_amp and device.type=='cuda'}")
    print(f"torch.compile enabled: {use_compile and TORCH_COMPILE_AVAILABLE}")

    print("\n[Stage 1] Initial Darcy flow (c=0)")
    C0 = pde_dcm.c_initial(mesh.node)
    pde_dcm.concentration_sampler = nodal_interpolator(mesh.node, C0)
    pde_cm.concentration_sampler = nodal_interpolator(mesh.node, C0)
    darcy_initial = solve_darcy_mixed_vem(mesh, pde_dcm)
    pv_path = plot_permeability_velocity(mesh, pde_dcm, darcy_initial, output_dir)
    print(f"  Permeability + velocity plot: {pv_path}")

    print("\n[Stage 2] Initializing PINN concentration network")
    dof_pts = mesh.node.copy()
    net_c = PINNConcentrationNet(hidden_dim=pinn_hidden_dim, activation=pinn_activation, seed=perm_noise_seed).to(device)

    # Apply torch.compile if requested
    if use_compile and TORCH_COMPILE_AVAILABLE:
        try:
            net_c = torch.compile(net_c)
            print("  torch.compile applied to PINN.")
        except Exception as e:
            print(f"  torch.compile failed ({e}), using eager mode.")

    optimizer_c = optim.Adam(net_c.parameters(), lr=pinn_lr)
    dof_pts_t = _to_torch(dof_pts)
    C0_t = torch.zeros((dof_pts.shape[0],1), dtype=torch.float32).to(device)

    # Use AMP scaler for initial training if enabled
    init_scaler = torch.cuda.amp.GradScaler() if (use_amp and device.type == 'cuda') else None
    _train_pinn_network(net_c, optimizer_c, dof_pts_t, C0_t, pinn_epochs_init, init_scaler)
    print("  Initial network trained.")

    print("\n[Stage 3] DCM transport solver")
    result_dcm = solve_transport_dcm_vem(mesh, pde_dcm, darcy_initial, T_end, dt, every_vis,
                                         dcm_frames_dir, viscosity_update_every, net_c, optimizer_c,
                                         epochs_ncm=pinn_epochs_ncm, epochs_sync=pinn_epochs_sync,
                                         use_amp=use_amp)
    csv_dcm = save_summary_csv(output_dir, result_dcm, tag="dcm")

    result_cm = None
    error_history = []
    if run_traditional_cm:
        print("\n[Stage 4] Traditional CM transport solver")
        result_cm = solve_transport_characteristic_vem(mesh, pde_cm, darcy_initial, T_end, dt, every_vis,
                                                       cm_frames_dir, viscosity_update_every)
        csv_cm = save_summary_csv(output_dir, result_cm, tag="cm")

        print("\n[Stage 5] Computing DCM vs CM errors")
        scalar = assemble_scalar_vem(mesh, d_m)
        M_mass = scalar.M
        c_dcm_final = predict_numpy(net_c, dof_pts).reshape(-1)
        c_cm_final = result_cm["C"]
        final_metrics = compute_dcm_cm_error(c_dcm_final, c_cm_final, M_mass, phi)
        final_metrics["time"] = T_end; final_metrics["step"] = result_dcm["nsteps"]
        error_history.append(final_metrics)
        plot_concentration_comparison(mesh, c_dcm_final, c_cm_final, T_end, result_dcm["nsteps"],
                                      output_dir, pde_dcm, metrics=final_metrics)
        plot_error_history(error_history, output_dir)

    print("\n" + "="*70)
    print("Experiment finished.")
    print(f"  n              = {n}")
    print(f"  T_end          = {T_end}")
    print(f"  max |u_h| (DCM)= {result_dcm['umax']:.6e}")
    if result_cm:
        m = error_history[-1]
        print(f"  Final L2 error = {m['l2']:.6e}")
        print(f"  Final rel L2   = {m['rel_l2']:.6e}")
        print(f"  Final Linf     = {m['linf']:.6e}")
    return mesh, result_dcm, result_cm, net_c, error_history


if __name__ == "__main__":
    run_dcm_experiment(
        n=128, T_end=2, every_vis=50,
        output_dir="random_k_mvem_dcm_mu_c_quarter_results",
        d_m=1e-4, phi=1.0, dt=0.001,
        mu_resident=0.6, mu_injected=1.2,
        viscosity_update_every=50, error_every=50,
        perm_noise_grid_res=150, perm_noise_octaves=60,
        perm_noise_base_sigma=50.0, perm_noise_seed=42,
        pinn_hidden_dim=96, pinn_activation="tanh", pinn_lr=2e-4,
        pinn_epochs_init=30000, pinn_epochs_ncm=20000, pinn_epochs_sync=300,
        run_traditional_cm=True,
        use_amp=True,          # 打开混合精度
        use_compile=False,      # 尝试使用 torch.compile
    )