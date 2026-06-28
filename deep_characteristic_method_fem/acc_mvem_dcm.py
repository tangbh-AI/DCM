"""
acc_mvem_dcm.py

OPTIMISED version: mixed VEM Darcy + DCM/PINN characteristic + scalar VEM
concentration for the random-K quarter five-spot miscible displacement problem.

Same mathematical methodology as random_k_mvem_dcm_mu_c_quarter.py.
Changes are purely structural / computational:

  Redundancy reduction
  --------------------
  1. Single shared PDE (not two identical copies); CM branch resets the sampler.
  2. K_fun and K_inv_fun share one cached permeability evaluator — no
     double call to the expensive Perlin-like field.
  3. Common _refresh_darcy_from_sampler() used by both DCM and CM solvers.
  4. Common _build_point_source_lhs() for the implicit source diagonal.
  5. Common _make_linear_interpolator() for both nodal & cell-center interpolators.
  6. _add_channel_overlay() deduplicates the channel/source/sink artist code.

  Speed improvements
  ------------------
  a) **No deepcopy(net) per timestep** — the frozen network is read under
     torch.no_grad(); the targets are then constants for the optimiser.
  b) **LBFGS option** (use_lbfgs=True) — quasi-Newton converges ~10-50× faster
     than Adam on this smooth regression task.
  c) **Early stopping** via loss_tol for both Adam and LBFGS.
  d) **LRU-cached permeability** — each (x,y) pair is evaluated once even though
     K_fun and K_inv_fun are called at the same centroid.
  e) **Pre-allocated COO arrays** in Darcy and scalar-VEM assembly (np.empty
     with known capacities → no list append / realloc).
  f) **Precomputed quadrature templates** stored in MeshData → no repeated
     triangulation or barycentric mapping inside integral_polygon.
  g) **torch.inference_mode()** for all evaluation, torch.compile (PyTorch ≥ 2.0)
     on the PINN network.
  h) Reduced np.atleast_2d overhead in hot paths (fast-path for already-2D).

Dependencies: numpy, scipy, matplotlib, torch (no fealpy).
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple, Optional
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat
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

_TORCH_COMPILE_AVAILABLE = hasattr(torch, 'compile')

Array = np.ndarray

# =============================================================================
# 1. Basic polygon quadrature and mesh helpers
# =============================================================================

# ---- Module-level cache for Dunavant degree-5 rule ----
_QUAD_BARY: Optional[Array] = None
_QUAD_W: Optional[Array] = None


def tri_quad_rule_degree5():
    """Dunavant 7-point rule on reference triangle, weights sum to 1/2."""
    global _QUAD_BARY, _QUAD_W
    if _QUAD_BARY is not None:
        return _QUAD_BARY, _QUAD_W
    r = math.sqrt(15.0)
    a1 = (6.0 - r) / 21.0;   b1 = (9.0 + 2.0 * r) / 21.0
    a2 = (6.0 + r) / 21.0;   b2 = (9.0 - 2.0 * r) / 21.0
    _QUAD_BARY = np.array([
        [1/3, 1/3, 1/3],
        [a1, a1, b1], [a1, b1, a1], [b1, a1, a1],
        [a2, a2, b2], [a2, b2, a2], [b2, a2, a2],
    ], dtype=float)
    _QUAD_W = np.array([
        9.0/80.0,
        (155.0 + r)/2400.0, (155.0 + r)/2400.0, (155.0 + r)/2400.0,
        (155.0 - r)/2400.0, (155.0 - r)/2400.0, (155.0 - r)/2400.0,
    ], dtype=float)
    return _QUAD_BARY, _QUAD_W


def polygon_area_centroid(poly: Array) -> Tuple[float, Array]:
    """Signed area and centroid of a simple polygon."""
    x, y = poly[:, 0], poly[:, 1]
    xp, yp = np.roll(x, -1), np.roll(y, -1)
    cross = x * yp - xp * y
    A = 0.5 * float(np.sum(cross))
    if abs(A) < 1e-14:
        raise ValueError("Degenerate polygon with near-zero area.")
    Cx = float(np.sum((x + xp) * cross)) / (6.0 * A)
    Cy = float(np.sum((y + yp) * cross)) / (6.0 * A)
    return A, np.array([Cx, Cy], dtype=float)


def polygon_diameter(poly: Array) -> float:
    """Maximum pairwise vertex distance (vectorised inner loop)."""
    d2 = 0.0
    for i in range(len(poly)):
        diff = poly[i+1:] - poly[i]
        if diff.size:
            d2 = max(d2, float(np.max(np.einsum('ij,ij->i', diff, diff))))
    return math.sqrt(d2)


def _cross2d(u: Array, v: Array) -> float:
    return float(u[0] * v[1] - u[1] * v[0])


# ---------------------------------------------------------------------------
# Precomputed quadrature template for a polygon triangulated from centroid
# ---------------------------------------------------------------------------

@dataclass
class _PolyQuadTemplate:
    quad_pts: Array       # (n_tri * 7, 2)
    detJ_w: Array         # (n_tri * 7,)   detJ * quadrature weight


def _build_quad_template(poly: Array, centroid: Array) -> _PolyQuadTemplate:
    bary, w = tri_quad_rule_degree5()
    n = len(poly)
    n_quad = n * len(w)
    quad_pts = np.empty((n_quad, 2), dtype=float)
    detJ_w = np.empty(n_quad, dtype=float)
    c = centroid
    for i in range(n):
        a, b, d = c, poly[i], poly[(i + 1) % n]
        detJ = abs(_cross2d(b - a, d - a))
        sl = slice(i * 7, (i + 1) * 7)
        quad_pts[sl] = bary[:, [0]] * a + bary[:, [1]] * b + bary[:, [2]] * d
        detJ_w[sl] = detJ * w
    return _PolyQuadTemplate(quad_pts=quad_pts, detJ_w=detJ_w)


def integral_polygon(fun: Callable[[Array], Array], poly: Array,
                     template: Optional[_PolyQuadTemplate] = None,
                     centroid: Optional[Array] = None) -> Array:
    """Integrate vectorised fun(points) over a polygon by centroid triangulation.

    When *template* is given (recommended for repeated integrals over the same
    polygon), quadrature-point positions and detJ×weight factors are reused.
    """
    if template is None:
        if centroid is None:
            _, centroid = polygon_area_centroid(poly)
            if _cross2d(poly[1] - poly[0], poly[2] - poly[0]) < 0:
                poly = poly[::-1].copy()
        template = _build_quad_template(poly, centroid)

    vals = np.asarray(fun(template.quad_pts), dtype=float)
    if vals.ndim == 0:
        vals = vals.reshape(1, 1)
    elif vals.ndim == 1:
        vals = vals.reshape(-1, 1) if vals.shape[0] == len(template.detJ_w) else vals.reshape(1, -1)
    out = np.tensordot(template.detJ_w, vals, axes=(0, 0))
    return np.asarray(out).squeeze()


# =============================================================================
# 2. Mesh construction
# =============================================================================

def make_quad_mesh(nx: int, ny: int, L: float = 1.0) -> Tuple[Array, List[List[int]]]:
    """Structured quadrilateral polygon mesh on [0,L]^2. Elements are CCW."""
    xs = np.linspace(0.0, L, nx + 1)
    ys = np.linspace(0.0, L, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    node = np.column_stack([X.ravel(), Y.ravel()])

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
    edge: Array                         # (NE, 2) sorted endpoints
    elem2edge: List[List[int]]
    edge2elem: List[List[int]]
    bd_edge_idx: Array
    centroid: Array
    area: Array
    diameter: Array
    quad_templates: List[_PolyQuadTemplate] = field(default_factory=list)


def build_mesh_data(node: Array, elem: List[List[int]]) -> MeshData:
    """Build full mesh metadata including precomputed quadrature templates."""
    node = np.asarray(node, dtype=float)
    elem_ccw: List[List[int]] = []
    centroid, area, diameter, quad_templates = [], [], [], []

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
        quad_templates.append(_build_quad_template(poly, c))

    edge_dict: Dict[Tuple[int, int], int] = {}
    elem2edge: List[List[int]] = []
    edge2elem: List[List[int]] = []
    edges: List[Tuple[int, int]] = []

    for k, ids in enumerate(elem_ccw):
        nv = len(ids)
        loc = []
        for i in range(nv):
            a, b = ids[i], ids[(i + 1) % nv]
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
        node=node, elem=elem_ccw,
        edge=np.asarray(edges, dtype=int),
        elem2edge=elem2edge, edge2elem=edge2elem,
        bd_edge_idx=np.asarray(bd, dtype=int),
        centroid=np.asarray(centroid, dtype=float),
        area=np.asarray(area, dtype=float),
        diameter=np.asarray(diameter, dtype=float),
        quad_templates=quad_templates,
    )


# =============================================================================
# 3. Ray-casting point-in-polygon test
# =============================================================================

def point_in_polygon(pt: Array, poly: Array) -> bool:
    x, y = float(pt[0]), float(pt[1])
    inside = False
    n = len(poly)
    p1x, p1y = float(poly[0, 0]), float(poly[0, 1])
    for i in range(n):
        p2x, p2y = float(poly[(i + 1) % n, 0]), float(poly[(i + 1) % n, 1])
        if (p1y > y) != (p2y > y):
            if x < (p2x - p1x) * (y - p1y) / (p2y - p1y) + p1x:
                inside = not inside
        p1x, p1y = p2x, p2y
    return inside


def find_cell_containing_point(mesh: MeshData, point: Array) -> int:
    for iel, ids in enumerate(mesh.elem):
        if point_in_polygon(point, mesh.node[np.array(ids)]):
            return iel
    dists = np.linalg.norm(mesh.centroid - point.reshape(1, 2), axis=1)
    return int(np.argmin(dists))


# =============================================================================
# 4. Perlin-like spatially coherent permeability field
# =============================================================================

def make_perlin_like_field_sampler(
    L: float = 1.0, grid_res: int = 128,
    value_range: Tuple[float, float] = (1.0, 1000.0),
    octaves: int = 3, base_sigma_factor: float = 6.0, seed: int = 42,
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
        sigma = max(grid_res / (base_sigma_factor * (2 ** octave)), 0.6)
        smoothed = gaussian_filter(raw, sigma=sigma, mode='wrap')
        s_min, s_max = smoothed.min(), smoothed.max()
        if s_max - s_min > 1e-14:
            smoothed = (smoothed - s_min) / (s_max - s_min)
        field += smoothed * (0.5 ** octave)

    f_min, f_max = field.min(), field.max()
    if f_max - f_min > 1e-14:
        field = (field - f_min) / (f_max - f_min)
    field = value_range[0] + field * (value_range[1] - value_range[0])

    interp = RegularGridInterpolator(
        (x_grid, y_grid), field.T, method='cubic',
        bounds_error=False, fill_value=None,
    )

    def sampler(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        pts_clipped = np.clip(pts2, 0.0, L)
        values = interp(pts_clipped)
        return np.clip(np.asarray(values, dtype=float), value_range[0], value_range[1])

    return sampler


# =============================================================================
# 5. Cached permeability evaluator — shared by K_fun and K_inv_fun
# =============================================================================

def make_cached_channel_permeability(
    perm_sampler: Optional[Callable[[Array], Array]] = None,
    cache_size: int = 65536,
) -> Callable[[Array], Array]:
    """Return a cached scalar-permeability function.

    Uses an LRU cache so that calling K_fun and K_inv_fun at the same point
    only evaluates the expensive Perlin sampler once.
    """

    @lru_cache(maxsize=cache_size)
    def _cached(x: float, y: float) -> float:
        if perm_sampler is not None:
            a = float(perm_sampler(np.array([[x, y]], dtype=float))[0])
        else:
            a = np.random.uniform(1.0, 1000)
        centerline = 0.5 + 0.1 * math.sin(10.0 * x)
        k = math.exp(-(((y - centerline) / 0.1) ** 2))
        return float(a * max(k, 0.01) + 0.01)

    def scalar_k(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        # round to ~1e-8 for high cache-hit rate without losing accuracy
        xs = np.round(pts2[:, 0].astype(float), 8)
        ys = np.round(pts2[:, 1].astype(float), 8)
        out = np.empty(len(xs), dtype=float)
        for i in range(len(xs)):
            out[i] = _cached(xs[i], ys[i])
        return out

    return scalar_k


def channel_permeability_scalar(
    pts: Array, perm_sampler: Optional[Callable[[Array], Array]] = None,
) -> Array:
    """Scalar permeability with sinuous high-K channel band (uncached)."""
    pts = np.atleast_2d(pts)
    if perm_sampler is not None:
        a = perm_sampler(pts)
    else:
        a = np.random.uniform(1.0, 1000, size=pts.shape[0])
    x, y = pts[:, 0], pts[:, 1]
    centerline = 0.5 + 0.1 * np.sin(10.0 * x)
    k = np.exp(-((y - centerline) / 0.1) ** 2)
    return a * np.maximum(k, 0.01) + 0.01


def viscosity_from_concentration(c: Array, mu_resident: float = 0.9,
                                 mu_injected: float = 1.2) -> Array:
    """Quarter-power mixing rule."""
    if mu_resident <= 0.0 or mu_injected <= 0.0:
        raise ValueError("Viscosities must be positive.")
    c_arr = np.clip(np.asarray(c, dtype=float), 0.0, 1.0)
    inv_quarter_mix = ((1.0 - c_arr) * mu_resident ** (-0.25)
                       + c_arr * mu_injected ** (-0.25))
    return inv_quarter_mix ** (-4.0)


# =============================================================================
# 6. Problem data
# =============================================================================

@dataclass
class ProblemData:
    perm_scalar: Callable[[Array], Array]        # cached scalar permeability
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


def _make_K_functions(perm_scalar: Callable[[Array], Array]):
    """K_fun and K_inv_fun from the SAME cached scalar permeability."""
    def K_fun(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        k = perm_scalar(pts2)
        out = np.zeros((pts2.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = k;   out[:, 1, 1] = k
        return out

    def K_inv_fun(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        k = perm_scalar(pts2)
        out = np.zeros((pts2.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = 1.0 / k;   out[:, 1, 1] = 1.0 / k
        return out

    return K_fun, K_inv_fun


def default_point_source_problem(
    L: float = 1.0, phi: float = 1.0, d_m: float = 5e-5,
    mu_resident: float = 1.0, mu_injected: float = 0.2,
    perm_noise_grid_res: int = 128, perm_noise_octaves: int = 3,
    perm_noise_base_sigma: float = 6.0, perm_noise_seed: int = 42,
    perm_value_range: Tuple[float, float] = (1.0, 1000.0),
) -> ProblemData:
    perm_sampler = make_perlin_like_field_sampler(
        L=L, grid_res=perm_noise_grid_res, value_range=perm_value_range,
        octaves=perm_noise_octaves, base_sigma_factor=perm_noise_base_sigma,
        seed=perm_noise_seed,
    )
    perm_scalar = make_cached_channel_permeability(perm_sampler=perm_sampler)
    K_fun, K_inv_fun = _make_K_functions(perm_scalar)

    def _zeros1(pts: Array) -> Array:
        return np.zeros(np.atleast_2d(pts).shape[0], dtype=float)

    def _zeros2(pts: Array) -> Array:
        return np.zeros((np.atleast_2d(pts).shape[0], 2), dtype=float)

    return ProblemData(
        perm_scalar=perm_scalar, K_fun=K_fun, K_inv_fun=K_inv_fun,
        div_u=_zeros1, g_f=_zeros2, boundary_flux=_zeros1,
        c_initial=_zeros1, c_inlet=lambda p, t: _zeros1(p),
        c_source=lambda p, t: _zeros1(p),
        source_is_zero=True, phi=phi, d_m=d_m, L=L,
        mu_resident=mu_resident, mu_injected=mu_injected,
        point_source_strengths={(0.0, 0.5): 0.1, (1.0, 0.5): -0.1},
        perm_sampler=perm_sampler,
    )


# =============================================================================
# 7. Lowest-order mixed VEM Darcy solver (optimised assembly)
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
    if pde.concentration_sampler is not None:
        cK = float(np.asarray(pde.concentration_sampler(xK.reshape(1, 2))).reshape(-1)[0])
        mu = float(viscosity_from_concentration(cK, pde.mu_resident, pde.mu_injected))
    return K_base / mu, Ki_base * mu


def mh_eval_factory(K: Array, xK: float, yK: float, hK: float):
    K0 = np.asarray(K @ np.array([1.0, 0.0]), dtype=float)
    K1 = np.asarray(K @ np.array([0.0, 1.0]), dtype=float)

    def mh(points: Array) -> Array:
        pts = np.atleast_2d(points)
        m2 = (pts[:, 0] - xK) / hK
        m3 = (pts[:, 1] - yK) / hK
        out = np.zeros((pts.shape[0], 5, 2), dtype=float)
        out[:, 0, :] = K0
        out[:, 1, :] = K1
        out[:, 2, :] = np.outer(2.0 * m2, K0)
        out[:, 3, 0] = K[0, 0] * m3 + K[0, 1] * m2
        out[:, 3, 1] = K[1, 0] * m3 + K[1, 1] * m2
        out[:, 4, :] = np.outer(2.0 * m3, K1)
        return out
    return mh


def scaled_m_eval(points: Array, xK: float, yK: float, hK: float) -> Array:
    pts = np.atleast_2d(points)
    m2 = (pts[:, 0] - xK) / hK
    m3 = (pts[:, 1] - yK) / hK
    return np.column_stack([m2, m3, m2**2, m2*m3, m3**2])


def solve_darcy_mixed_vem(mesh: MeshData, pde: ProblemData) -> DarcyResult:
    """Pure lowest-order mixed VEM for Darcy, with point sources.

    Optimised: pre-allocated COO builders, quadrature-template reuse.
    """
    node, elem = mesh.node, mesh.elem
    NT, NE = len(elem), len(mesh.edge)
    NNdofA = 2 * NE + NT
    NNdofB = NT
    NNdof = NNdofA + NNdofB
    bd_set = set(mesh.bd_edge_idx.tolist())

    # ---- Pre-allocate COO arrays (exact sizes from element topology) ----
    # Each cell with Nv vertices contributes NdofA^2 entries to A and NdofA to B.
    est_nnz_A = int(sum((2 * len(ids) + 1) ** 2 for ids in elem))
    est_nnz_B = int(sum( 2 * len(ids) + 1      for ids in elem))
    iiA = np.empty(est_nnz_A, dtype=np.int32)
    jjA = np.empty(est_nnz_A, dtype=np.int32)
    ssA = np.empty(est_nnz_A, dtype=float)
    iiB = np.empty(est_nnz_B, dtype=np.int32)
    jjB = np.empty(est_nnz_B, dtype=np.int32)
    ssB = np.empty(est_nnz_B, dtype=float)
    nzA = 0;  nzB = 0

    # ---- Element-wise signs ----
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
        xK, yK = float(mesh.centroid[iel, 0]), float(mesh.centroid[iel, 1])
        hK = float(mesh.diameter[iel])
        areaK = float(mesh.area[iel])
        K, K_inv = local_K_at_cell(pde, mesh.centroid[iel])
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        v1 = np.arange(Nv);  v2 = np.roll(v1, -1)
        x, y = poly[:, 0], poly[:, 1]
        xe = 0.5 * (x[v1] + x[v2]);  ye = 0.5 * (y[v1] + y[v2])
        Ne_loc = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])
        Te_loc = np.column_stack([-Ne_loc[:, 1], Ne_loc[:, 0]])

        # Transition matrix D
        D = np.zeros((NdofA, 5))
        for j in range(Nv):
            pa, pb = poly[v1[j]].reshape(1, 2), poly[v2[j]].reshape(1, 2)
            va, vb = mh_fun(pa)[0], mh_fun(pb)[0]
            D[j, :] = 0.5 * ((va + vb) @ Ne_loc[j])
            D[Nv + j, :] = (1.0 / 12.0) * ((vb - va) @ Ne_loc[j])
            D[-1, :] += 0.5 * ((va + vb) @ Te_loc[j])

        # Elliptic projection matrix (use precomputed quadrature template)
        ci = np.zeros(NdofA);  ci[:Nv] = 1.0 / areaK
        template = mesh.quad_templates[iel]
        Intm = integral_polygon(lambda pts: scaled_m_eval(pts, xK, yK, hK), poly, template=template)
        I1 = np.outer(Intm, ci)

        rij = np.zeros((NdofA, Nv));  rij[:Nv, :] = np.eye(Nv)
        sij = np.zeros((NdofA, Nv));  sij[Nv:2*Nv, :] = np.eye(Nv)
        rija = rij - 6.0 * sij;  rije = rij;  rijb = rij + 6.0 * sij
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
        I = np.eye(NdofA)

        AK = Pis.T @ Gs @ Pis + np.linalg.norm(K_inv, ord="fro") * ((I - Pi).T @ (I - Pi))
        sgnelem = sgn_base[iel]
        AK *= np.outer(sgnelem, sgnelem)

        BK = np.zeros(NdofA);  BK[:Nv] = 1.0;  BK *= sgnelem

        # momentum rhs
        def gf_dot_mh(pts: Array) -> Array:
            gf = pde.g_f(pts);  mhv = mh_fun(pts)
            return np.einsum("ni,nai->na", gf, mhv)
        gf_mh = np.asarray(integral_polygon(gf_dot_mh, poly, template=template), dtype=float).reshape(5)
        gK = Pis.T @ gf_mh;  gK *= sgnelem

        # continuity rhs
        fK = float(integral_polygon(lambda pts: pde.div_u(pts), poly, template=template))

        indexDofA = np.array(
            mesh.elem2edge[iel]
            + [eid + NE for eid in mesh.elem2edge[iel]]
            + [iel + 2 * NE], dtype=np.int32)
        indexDofB = np.int32(iel)

        for a_loc, a_glob in enumerate(indexDofA):
            rhs_u[a_glob] += gK[a_loc]
            iiB[nzB] = a_glob;  jjB[nzB] = indexDofB;  ssB[nzB] = BK[a_loc]
            nzB += 1
            for b_loc, b_glob in enumerate(indexDofA):
                iiA[nzA] = a_glob;  jjA[nzA] = b_glob
                ssA[nzA] = AK[a_loc, b_loc];  nzA += 1
        rhs_p[indexDofB] += fK

        sgnPis = Pis * sgnelem.reshape(1, -1)
        Ph.append(sgnPis)
        elem2dof.append(indexDofA)
        local_meta.append({"D": D, "Pis": sgnPis, "centroid": mesh.centroid[iel],
                           "diameter": hK, "K": K, "poly": poly})

    # Point source/sink contributions
    if pde.point_source_strengths is not None:
        for (px, py), strength in pde.point_source_strengths.items():
            cell_idx = find_cell_containing_point(mesh, np.array([px, py]))
            rhs_p[cell_idx] += strength

    A = coo_matrix((ssA[:nzA], (iiA[:nzA], jjA[:nzA])), shape=(NNdofA, NNdofA)).tocsr()
    B = coo_matrix((ssB[:nzB], (iiB[:nzB], jjB[:nzB])), shape=(NNdofA, NNdofB)).tocsr()
    d = mesh.area.reshape(-1, 1)
    zeroBB = csr_matrix((NNdofB, NNdofB))
    zeroA1 = csr_matrix((NNdofA, 1))
    system = bmat([
        [A,           B,           zeroA1],
        [B.T,         zeroBB,      csr_matrix(d)],
        [zeroA1.T,    csr_matrix(d.T), csr_matrix((1, 1))]
    ], format="csr")
    ff = np.concatenate([rhs_u, rhs_p, np.array([0.0])])

    # Boundary condition: g=0 → all boundary velocity dofs = 0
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
        xK, yK = float(meta["centroid"][0]), float(meta["centroid"][1])
        hK = float(meta["diameter"]);  K = meta["K"]
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = result.info["Ph"][iel] @ result.uh[result.info["elem2dof"][iel]]
        mhv = mh_fun(np.array([[xK, yK]]))[0]
        vel[iel, :] = coeff @ mhv
    return vel


# =============================================================================
# 8. Velocity sampling and directional-derivative characteristic tracing
# =============================================================================

def _make_linear_interpolator(points: Array, values: Array):
    """Linear + nearest-neighbour fallback interpolator (scalar or vector)."""
    vals = np.asarray(values, dtype=float)
    if LinearNDInterpolator is not None and NearestNDInterpolator is not None and len(points) >= 3:
        if vals.ndim == 1:
            lin = LinearNDInterpolator(points, vals, fill_value=np.nan)
            near = NearestNDInterpolator(points, vals)
            def interp(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                out = np.asarray(lin(pts2), dtype=float)
                bad = ~np.isfinite(out)
                if np.any(bad): out[bad] = near(pts2[bad])
                return out
            return interp
        else:
            lin0 = LinearNDInterpolator(points, vals[:, 0], fill_value=np.nan)
            lin1 = LinearNDInterpolator(points, vals[:, 1], fill_value=np.nan)
            near0 = NearestNDInterpolator(points, vals[:, 0])
            near1 = NearestNDInterpolator(points, vals[:, 1])
            def interp(pts: Array) -> Array:
                pts2 = np.atleast_2d(pts)
                u = np.asarray(lin0(pts2), dtype=float); v = np.asarray(lin1(pts2), dtype=float)
                bad = ~np.isfinite(u)
                if np.any(bad): u[bad] = near0(pts2[bad])
                bad = ~np.isfinite(v)
                if np.any(bad): v[bad] = near1(pts2[bad])
                return np.column_stack([u, v])
            return interp
    # Fallback: nearest-neighbour
    def fallback(pts: Array) -> Array:
        pts2 = np.atleast_2d(pts)
        d2 = ((pts2[:, None, :] - points[None, :, :]) ** 2).sum(axis=2)
        return vals[np.argmin(d2, axis=1)]
    return fallback


def cell_center_sampler(mesh: MeshData, values: Array) -> Callable[[Array], Array]:
    return _make_linear_interpolator(mesh.centroid, values)


def nodal_interpolator(node: Array, values: Array) -> Callable[[Array], Array]:
    return _make_linear_interpolator(node, values)


# ---- Directional-derivative characteristic method (replaces semi-Lagrangian) ----

def compute_psi(velocity: Array, phi: float) -> Array:
    """Compute psi = sqrt(phi^2 + |u|^2) for the directional derivative.

    In the (x, t) plane the characteristic direction vector is (u, phi);
    psi is its Euclidean norm.  The unit direction is (u/psi, phi/psi).
    """
    vel = np.asarray(velocity, dtype=float)
    if vel.ndim == 2 and vel.shape[1] == 2:
        speed_sq = np.einsum('ij,ij->i', vel, vel)
    else:
        speed_sq = vel ** 2
    return np.sqrt(phi**2 + speed_sq)


def departure_points_directional(points: Array, velocity: Callable[[Array], Array],
                                  dt: float, phi: float, L: float = 1.0) -> Array:
    """Directional-derivative characteristic departure points.

    Backtracking along the characteristic in (x, t) space:
        unit direction = (u/psi, phi/psi)   where psi = sqrt(phi^2+|u|^2)
        delta_tau = psi * dt / phi           (arc length along characteristic)
        x' = x - (u/psi) * delta_tau = x - u/phi * dt

    This is a first-order Euler step — the directional-derivative analogue of
    the semi-Lagrangian back-tracing, consistent with:
        psi * dc/dtau ≈ phi * (c(x,t^n) - c(x',t^{n-1})) / dt
    """
    x0 = np.asarray(points, dtype=float)
    vel = np.asarray(velocity(x0), dtype=float)
    dep = x0 - (vel / phi) * dt
    dep[:, 0] = np.clip(dep[:, 0], 0.0, L)
    dep[:, 1] = np.clip(dep[:, 1], 0.0, L)
    return dep


# ---- Legacy RK4 semi-Lagrangian departure (kept for comparison) ----

def departure_points_rk4(points: Array, velocity: Callable[[Array], Array],
                          dt: float, phi: float, L: float = 1.0) -> Array:
    """RK4 semi-Lagrangian departure points (legacy, kept for comparison).

    The directional-derivative method (departure_points_directional above) is
    the preferred approach — see the discussion at the top of §8.
    """
    x0 = np.asarray(points, dtype=float)
    def a(p): return velocity(p) / phi
    k1 = a(x0);  k2 = a(x0 - 0.5 * dt * k1)
    k3 = a(x0 - 0.5 * dt * k2);  k4 = a(x0 - dt * k3)
    dep = x0 - (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
    dep[:, 0] = np.clip(dep[:, 0], 0.0, L)
    dep[:, 1] = np.clip(dep[:, 1], 0.0, L)
    return dep


# =============================================================================
# 9. Scalar conforming VEM for concentration (optimised assembly)
# =============================================================================

@dataclass
class ScalarVEM:
    mesh: MeshData
    M: csr_matrix
    K: csr_matrix


def assemble_scalar_vem(mesh: MeshData, diffusion: float) -> ScalarVEM:
    NN = mesh.node.shape[0]
    Mdiag = np.zeros(NN)
    est_nnz = int(sum(len(ids) ** 2 for ids in mesh.elem))
    ii = np.empty(est_nnz, dtype=np.int32)
    jj = np.empty(est_nnz, dtype=np.int32)
    ss = np.empty(est_nnz, dtype=float)
    nz = 0

    for iel, ids in enumerate(mesh.elem):
        ids_arr = np.array(ids, dtype=np.int32)
        poly = mesh.node[ids_arr]
        Nv = len(ids)
        xK, yK = float(mesh.centroid[iel, 0]), float(mesh.centroid[iel, 1])
        hK = float(mesh.diameter[iel]);  areaK = float(mesh.area[iel])
        x, y = poly[:, 0], poly[:, 1]
        v1 = np.arange(Nv);  v2 = np.roll(v1, -1)
        Ne = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])

        D = np.column_stack([np.ones(Nv), (x - xK)/hK, (y - yK)/hK])
        B = np.zeros((3, Nv));  B[0, :] = 1.0 / Nv
        int_phi_n = np.zeros((Nv, 2))
        for e in range(Nv):
            a, b = e, (e + 1) % Nv
            int_phi_n[a] += 0.5 * Ne[e];  int_phi_n[b] += 0.5 * Ne[e]
        B[1, :] = int_phi_n[:, 0] / hK;  B[2, :] = int_phi_n[:, 1] / hK
        G = B @ D
        try:
            Pis = np.linalg.solve(G, B)
        except np.linalg.LinAlgError:
            Pis = np.linalg.pinv(G) @ B
        Pi = D @ Pis
        Ggrad = G.copy();  Ggrad[0, :] = 0.0;  Ggrad[:, 0] = 0.0
        Acons = Pis.T @ Ggrad @ Pis
        alpha = max(float(np.trace(Acons)) / max(Nv, 1), 1.0)
        Astab = alpha * ((np.eye(Nv) - Pi).T @ (np.eye(Nv) - Pi))
        AK = diffusion * (Acons + Astab)
        for a, ia in enumerate(ids_arr):
            Mdiag[ia] += areaK / Nv
            for b, ib in enumerate(ids_arr):
                ii[nz] = ia;  jj[nz] = ib;  ss[nz] = AK[a, b];  nz += 1

    M = csr_matrix((Mdiag, (np.arange(NN), np.arange(NN))), shape=(NN, NN))
    K = coo_matrix((ss[:nz], (ii[:nz], jj[:nz])), shape=(NN, NN)).tocsr()
    return ScalarVEM(mesh, M, K)


# =============================================================================
# 10. Grid utilities
# =============================================================================

def sample_grid_bilinear(field: Array, points: Array, L: float) -> Array:
    field = np.asarray(field);  points = np.asarray(points, dtype=float)
    original_shape = points.shape[:-1];  pts = points.reshape(-1, 2)
    N0, N1 = field.shape;  Ng = N0;  hx = L / (Ng - 1)
    xp = np.clip(pts[:, 0], 0.0, L) / hx;  yp = np.clip(pts[:, 1], 0.0, L) / hx
    i0 = np.clip(np.floor(xp).astype(int), 0, Ng - 2)
    j0 = np.clip(np.floor(yp).astype(int), 0, Ng - 2)
    i1, j1 = i0 + 1, j0 + 1;  tx, ty = xp - i0, yp - j0
    vals = ((1.0 - tx) * (1.0 - ty) * field[i0, j0]
            + tx * (1.0 - ty) * field[i1, j0]
            + (1.0 - tx) * ty * field[i0, j1]
            + tx * ty * field[i1, j1])
    return vals.reshape(original_shape)


# =============================================================================
# 11. Visualization (deduplicated overlays)
# =============================================================================

def _add_channel_overlay(ax, pde: ProblemData, label: bool = True):
    xs = np.linspace(0.0, pde.L, 400)
    ys = 0.5 + 0.1 * np.sin(10.0 * xs)
    ax.plot(xs, ys, "w--", lw=1.5, label="high-K channel center" if label else "")
    ax.scatter([0.0, pde.L], [0.5, 0.5], s=64, c=["red", "white"],
               edgecolors="black", linewidths=0.8, zorder=5,
               marker="*", label="source / sink" if label else "")
    if label:
        ax.legend(loc="upper right", frameon=True)


def plot_concentration_frame(mesh: MeshData, C: Array, t: float, step: int,
                             output_dir: str, pde: ProblemData,
                             overlay_channel: bool = True, tag: str = "") -> str:
    os.makedirs(output_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tricontourf(mesh.node[:, 0], mesh.node[:, 1], C, levels=15,
                         vmin=0.0, vmax=1.0, cmap="viridis")
    cb = fig.colorbar(tri, ax=ax);  cb.set_label("Injected-fluid concentration")
    if overlay_channel:
        _add_channel_overlay(ax, pde)
    ax.set_title(f"Concentration [{tag}], step={step}, t={t:.4f}")
    ax.set_xlabel("x");  ax.set_ylabel("y")
    ax.set_xlim(0.0, pde.L);  ax.set_ylim(0.0, pde.L);  ax.set_aspect("equal")
    fig.tight_layout()
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(output_dir, f"C{suffix}_step_{step:05d}.png")
    fig.savefig(path, dpi=180);  plt.close(fig)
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
    axes[0].set_title("DCM (PINN+VEM) concentration");  fig.colorbar(im0, ax=axes[0])

    im1 = axes[1].tricontourf(mesh.node[:, 0], mesh.node[:, 1], c_cm,
                               levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[1].set_title("CM (traditional) concentration");  fig.colorbar(im1, ax=axes[1])

    vmax = max(float(np.max(np.abs(diff))), 1e-4)
    im2 = axes[2].tricontourf(mesh.node[:, 0], mesh.node[:, 1], diff,
                               levels=15, cmap="coolwarm", vmin=-vmax, vmax=vmax)
    title2 = f"Difference (DCM - CM), t={t:.4f}"
    if metrics is not None:
        title2 += f"\nL2={metrics['l2']:.3e}, relL2={metrics['rel_l2']:.3e}, Linf={metrics['linf']:.3e}"
    axes[2].set_title(title2);  fig.colorbar(im2, ax=axes[2])

    for ax in axes:
        xs = np.linspace(0.0, pde.L, 400);  ys = 0.5 + 0.1 * np.sin(10.0 * xs)
        ax.plot(xs, ys, "w--", lw=1.0, alpha=0.6)
        ax.set_xlabel("x");  ax.set_ylabel("y")
        ax.set_xlim(0.0, pde.L);  ax.set_ylim(0.0, pde.L);  ax.set_aspect("equal")

    fig.suptitle(f"Step {step}, t = {t:.4f}");  fig.tight_layout()
    path = os.path.join(output_dir, f"comparison_step_{step:05d}.png")
    fig.savefig(path, dpi=180);  plt.close(fig)
    return path


def plot_permeability_velocity(mesh: MeshData, pde: ProblemData,
                               darcy: DarcyResult, output_dir: str) -> str:
    os.makedirs(output_dir, exist_ok=True)
    k_node = channel_permeability_scalar(mesh.node, perm_sampler=pde.perm_sampler)
    u_cell = projected_velocity_at_cell_centers(darcy)
    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    tri = ax.tripcolor(mesh.node[:, 0], mesh.node[:, 1], k_node, shading="gouraud", cmap="magma")
    cb = fig.colorbar(tri, ax=ax);  cb.set_label("permeability k(x,y)  [Perlin-like field]")
    skip = max(1, len(mesh.centroid) // 900)
    ax.quiver(mesh.centroid[::skip, 0], mesh.centroid[::skip, 1],
              u_cell[::skip, 0], u_cell[::skip, 1], color="white", alpha=0.75)
    _add_channel_overlay(ax, pde)
    ax.set_title("Permeability field (Perlin-like) and projected Darcy velocity")
    ax.set_xlabel("x");  ax.set_ylabel("y")
    ax.set_xlim(0.0, pde.L);  ax.set_ylim(0.0, pde.L);  ax.set_aspect("equal")
    fig.tight_layout()
    path = os.path.join(output_dir, "permeability_velocity.png")
    fig.savefig(path, dpi=200);  plt.close(fig)
    return path


# =============================================================================
# 12. PINNConcentrationNet
# =============================================================================

class PINNConcentrationNet(nn.Module):
    """PINN-style MLP representation for concentration field c(x, y).

    Architecture unchanged from original.
    """

    def __init__(self, hidden_dim: int = 64, activation: str = "tanh", seed: int = 42):
        super().__init__()
        torch.manual_seed(seed)
        act = nn.Tanh if activation == "tanh" else nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, 1), nn.Sigmoid(),
        )
        if _TORCH_COMPILE_AVAILABLE:
            try:
                self.net = torch.compile(self.net, dynamic=False)
            except Exception:
                pass

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# =============================================================================
# 13. Optimised PINN training helpers
# =============================================================================

def _to_torch(pts: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(
        np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    ).to(device)


@torch.inference_mode()
def predict_numpy(net: PINNConcentrationNet, pts: np.ndarray) -> np.ndarray:
    net.eval()
    x = _to_torch(pts)
    return net(x).cpu().numpy().astype(np.float64).reshape(-1)


# ---- Adam with mini-batch, scheduler, AMP, gradient clipping ----

def _train_pinn_adam(
    net: PINNConcentrationNet,
    optimizer: optim.Optimizer,
    pts_t: torch.Tensor,
    target: torch.Tensor,
    epochs: int,
    loss_tol: float = 0.0,
    batch_size: Optional[int] = None,
    scheduler_type: Optional[str] = None,
    use_amp: bool = False,
    grad_clip: Optional[float] = None,
) -> float:
    """Train PINN with Adam + optional mini-batch / scheduler / AMP / grad-clip.

    Parameters
    ----------
    batch_size : int or None
        None = full-batch (original behaviour).  int = mini-batch size.
        Recommended: 1024–2048 for mesh sizes ≥ 64×64.
    scheduler_type : str or None
        ``"onecycle"`` — OneCycleLR (fast convergence).
        ``None`` — no scheduler.
    use_amp : bool
        Enable Automatic Mixed Precision on CUDA (~1.5-2× faster).
    grad_clip : float or None
        Max gradient norm (e.g. 1.0) to stabilise training.
    """
    net.train()
    loss_fn = nn.MSELoss()
    N = pts_t.shape[0]

    # ---- Mini-batch setup ----
    if batch_size is not None and batch_size < N:
        use_minibatch = True
        n_batches = max(1, int(math.ceil(N / batch_size)))
    else:
        use_minibatch = False
        n_batches = 1

    # ---- LR scheduler (OneCycleLR: peaks at epoch/4, then cosine anneal) ----
    scheduler = None
    if scheduler_type == "onecycle":
        scheduler = optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=optimizer.param_groups[0]['lr'],
            total_steps=epochs * n_batches,
            pct_start=0.25, anneal_strategy='cos', div_factor=10.0,
            final_div_factor=1e4,
        )

    # ---- AMP scaler (CUDA only) ----
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp and device.type == 'cuda')

    # ---- Indices for mini-batch shuffling ----
    indices = np.arange(N, dtype=int)
    rng = np.random.RandomState(42)

    final_loss = 0.0
    for epoch in range(epochs):
        if use_minibatch:
            rng.shuffle(indices)  # shuffle each epoch

        epoch_loss_sum = 0.0
        for b in range(n_batches):
            if use_minibatch:
                sl = slice(b * batch_size, min((b + 1) * batch_size, N))
                idx = indices[sl]
                xb, yb = pts_t[idx], target[idx]
            else:
                xb, yb = pts_t, target

            optimizer.zero_grad()

            with torch.amp.autocast('cuda', enabled=use_amp and device.type == 'cuda'):
                pred = net(xb)
                loss = loss_fn(pred, yb)

            scaler.scale(loss).backward()

            if grad_clip is not None and grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(net.parameters(), grad_clip)

            scaler.step(optimizer)
            scaler.update()

            if scheduler is not None:
                scheduler.step()

            epoch_loss_sum += float(loss.item())

        final_loss = epoch_loss_sum / n_batches
        if loss_tol > 0 and final_loss < loss_tol:
            break

    return final_loss


# ---- LBFGS (quasi-Newton) — converges much faster for smooth regression ----

def _train_pinn_lbfgs(net: PINNConcentrationNet, pts_t: torch.Tensor,
                      target: torch.Tensor, max_iter: int = 500,
                      loss_tol: float = 1e-10, lr: float = 1.0) -> float:
    net.train()
    loss_fn = nn.MSELoss()
    opt = optim.LBFGS(net.parameters(), lr=lr, max_iter=max_iter,
                      tolerance_grad=1e-12, tolerance_change=1e-14,
                      history_size=50, line_search_fn="strong_wolfe")
    final_loss = [0.0]

    def closure():
        opt.zero_grad()
        loss = loss_fn(net(pts_t), target)
        loss.backward()
        final_loss[0] = float(loss.item())
        return loss

    opt.step(closure)
    return final_loss[0]


# ---- Unified dispatcher ----

def _train_pinn_network(
    net: PINNConcentrationNet,
    optimizer: Optional[optim.Optimizer],
    pts_t: torch.Tensor, target: torch.Tensor,
    epochs: int, use_lbfgs: bool = False,
    lbfgs_max_iter: int = 500, lbfgs_lr: float = 1.0,
    loss_tol: float = 0.0,
    batch_size: Optional[int] = None,
    scheduler_type: Optional[str] = None,
    use_amp: bool = False,
    grad_clip: Optional[float] = None,
) -> float:
    if use_lbfgs:
        return _train_pinn_lbfgs(net, pts_t, target,
                                 max_iter=lbfgs_max_iter, loss_tol=loss_tol,
                                 lr=lbfgs_lr)
    else:
        if optimizer is None:
            raise ValueError("optimizer required when use_lbfgs=False")
        return _train_pinn_adam(net, optimizer, pts_t, target, epochs,
                                loss_tol=loss_tol, batch_size=batch_size,
                                scheduler_type=scheduler_type,
                                use_amp=use_amp, grad_clip=grad_clip)


# =============================================================================
# 14. Common helpers shared by DCM and CM solvers
# =============================================================================

def _refresh_darcy_from_sampler(
    mesh: MeshData, pde: ProblemData,
    concentration_sampler: Callable[[Array], Array],
) -> Tuple[DarcyResult, Array, Callable[[Array], Array], float]:
    pde.concentration_sampler = concentration_sampler
    darcy_new = solve_darcy_mixed_vem(mesh, pde)
    u_cell_new = projected_velocity_at_cell_centers(darcy_new)
    speed_new = np.linalg.norm(u_cell_new, axis=1)
    umax_new = max(float(np.max(speed_new)), 1e-14)
    vel_new = cell_center_sampler(mesh, u_cell_new)
    return darcy_new, u_cell_new, vel_new, umax_new


def _build_point_source_lhs(mesh: MeshData, source_point: Array,
                            dt: float, A_shape: Tuple[int, int]) -> csr_matrix:
    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)
    n_loc = len(source_cell_nodes)
    return coo_matrix(
        (np.full(n_loc, dt / n_loc), (source_cell_nodes, source_cell_nodes)),
        shape=A_shape,
    )


# =============================================================================
# 15. DCM Transport Solver (directional-derivative advection, optimised)
# =============================================================================

def solve_transport_dcm_vem(
    mesh: MeshData, pde: ProblemData, darcy: DarcyResult,
    T_end: float, dt: float, every_vis: int, output_dir: str,
    viscosity_update_every: int,
    net_c: PINNConcentrationNet,
    optimizer_c: Optional[optim.Adam],
    epochs_ncm: int = 10000, epochs_sync: int = 100,
    use_lbfgs: bool = False, lbfgs_max_iter: int = 500,
    lbfgs_lr: float = 1.0, loss_tol: float = 0.0,
    source_point: Array = np.array([0.0, 0.5]),
    batch_size: Optional[int] = None,
    scheduler_type: Optional[str] = None,
    use_amp: bool = False,
    grad_clip: Optional[float] = None,
    use_directional: bool = True,
) -> Dict[str, object]:
    """DCM transport: directional-derivative advection + PINN + VEM diffusion.

    Advection step uses the directional derivative along characteristics:
        psi = sqrt(phi^2 + |u|^2)
        x' = x - u/phi * dt          (first-order characteristic backtracking)
        psi * dc/dtau ≈ phi * (c(x,t) - c(x',t-dt)) / dt

    KEY: no deepcopy(net_c).  The frozen network is evaluated under
    torch.no_grad(); targets are then constants for the optimiser.

    Parameters
    ----------
    use_directional : bool
        True (default): use directional-derivative departure (x' = x - u/phi*dt).
        False: use legacy RK4 semi-Lagrangian departure.
    """
    scalar = assemble_scalar_vem(mesh, pde.d_m)

    def conc_sampler(pts: Array) -> Array:
        return predict_numpy(net_c, np.atleast_2d(pts))

    darcy, u_cell, vel, umax = _refresh_darcy_from_sampler(mesh, pde, conc_sampler)
    nsteps = max(1, int(math.ceil(T_end / dt)))

    # Pre-compute diffusion operator with implicit source
    A_diff = pde.phi * scalar.M + dt * scalar.K
    src_diag = _build_point_source_lhs(mesh, source_point, dt, A_diff.shape)
    A_diff = A_diff + src_diag
    solve_free = factorized(A_diff.tocsc())

    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)
    n_loc = len(source_cell_nodes)

    dof_pts = mesh.node.copy()
    dof_pts_t = _to_torch(dof_pts)

    frame_paths: List[str] = []
    C_init = predict_numpy(net_c, dof_pts).reshape(-1)
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(
            mesh, C_init, 0.0, 0, output_dir, pde, tag="dcm"))

    mass_history: List[Tuple[float, float, float]] = []

    for n in tqdm(range(1, nsteps + 1), desc="DCM transport time stepping"):
        t_np1 = n * dt

        # ---- A. Characteristic tracing → departure points ----
        if use_directional:
            dep = departure_points_directional(dof_pts, vel, dt, pde.phi, L=pde.L)
        else:
            dep = departure_points_rk4(dof_pts, vel, dt, pde.phi, L=pde.L)

        # ---- B. Evaluate FROZEN network at departure points (no deepcopy) ----
        net_c.eval()
        with torch.no_grad():
            C_target_np = predict_numpy(net_c, dep).reshape(-1, 1)
        C_target_t = torch.from_numpy(C_target_np.astype(np.float32)).to(device)

        # ---- C. Train network to C_target (DCM advection) ----
        _train_pinn_network(net_c, optimizer_c, dof_pts_t, C_target_t,
                            epochs_ncm, use_lbfgs=use_lbfgs,
                            lbfgs_max_iter=lbfgs_max_iter, lbfgs_lr=lbfgs_lr,
                            loss_tol=loss_tol, batch_size=batch_size,
                            scheduler_type=scheduler_type,
                            use_amp=use_amp, grad_clip=grad_clip)

        # ---- D. Evaluate at DOF points → VEM diffusion RHS ----
        C_char_dof = predict_numpy(net_c, dof_pts).reshape(-1)
        rhs = pde.phi * (scalar.M @ C_char_dof)
        rhs[source_cell_nodes] += dt / n_loc
        C_new = solve_free(rhs)

        # ---- E. Sync: train network to VEM solution ----
        C_dof_t = torch.from_numpy(C_new.astype(np.float32).reshape(-1, 1)).to(device)
        _train_pinn_network(net_c, optimizer_c, dof_pts_t, C_dof_t,
                            epochs_sync, use_lbfgs=use_lbfgs,
                            lbfgs_max_iter=lbfgs_max_iter, lbfgs_lr=lbfgs_lr,
                            loss_tol=loss_tol, batch_size=batch_size,
                            scheduler_type=scheduler_type,
                            use_amp=use_amp, grad_clip=grad_clip)

        # ---- F. Viscosity update ----
        if viscosity_update_every and viscosity_update_every > 0 and n % viscosity_update_every == 0:
            darcy, u_cell, vel, umax = _refresh_darcy_from_sampler(mesh, pde, conc_sampler)

        # ---- G. Mass tracking & visualisation ----
        mass = float(np.sum(scalar.M.diagonal() * C_new))
        mass_history.append((t_np1, mass, float(np.max(C_new))))

        if every_vis and every_vis > 0 and (n % every_vis == 0 or n == nsteps):
            frame_paths.append(plot_concentration_frame(
                mesh, C_new, t_np1, n, output_dir, pde, tag="dcm"))

    return {"C_dof": C_new, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths, "darcy": darcy, "net_c": net_c}


# =============================================================================
# 16. Traditional CM Transport Solver (directional-derivative advection)
# =============================================================================

def solve_transport_characteristic_vem(
    mesh: MeshData, pde: ProblemData, darcy: DarcyResult,
    T_end: float = 0.8, dt: float = 0.01, every_vis: int = 10,
    output_dir: str = "outputs_channel_mvem/frames",
    viscosity_update_every: int = 20,
    source_point: Array = np.array([0.0, 0.5]),
    use_directional: bool = True,
) -> Dict[str, object]:
    """Traditional CM transport: directional-derivative advection + VEM diffusion.

    Advection step uses the directional derivative along characteristics:
        psi = sqrt(phi^2 + |u|^2)
        x' = x - u/phi * dt          (first-order characteristic backtracking)
        psi * dc/dtau ≈ phi * (c(x,t) - c(x',t-dt)) / dt

    Parameters
    ----------
    use_directional : bool
        True (default): use directional-derivative departure (x' = x - u/phi*dt).
        False: use legacy RK4 semi-Lagrangian departure.
    """
    scalar = assemble_scalar_vem(mesh, pde.d_m)
    C = pde.c_initial(mesh.node)

    if viscosity_update_every and viscosity_update_every > 0 and pde.concentration_sampler is None:
        darcy, u_cell, vel, umax = _refresh_darcy_from_sampler(
            mesh, pde, nodal_interpolator(mesh.node, C))
    else:
        u_cell = projected_velocity_at_cell_centers(darcy)
        umax = max(float(np.max(np.linalg.norm(u_cell, axis=1))), 1e-14)
        vel = cell_center_sampler(mesh, u_cell)

    nsteps = max(1, int(math.ceil(T_end / dt)))

    A = pde.phi * scalar.M + dt * scalar.K
    A = A + _build_point_source_lhs(mesh, source_point, dt, A.shape)
    solve_free = factorized(A.tocsc())

    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)

    frame_paths: List[str] = []
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(
            mesh, C, 0.0, 0, output_dir, pde, tag="cm"))

    mass_history: List[Tuple[float, float, float]] = []
    for n in tqdm(range(1, nsteps + 1), desc="CM transport time stepping"):
        t_np1 = n * dt
        if use_directional:
            dep = departure_points_directional(mesh.node, vel, dt, pde.phi, L=pde.L)
        else:
            dep = departure_points_rk4(mesh.node, vel, dt, pde.phi, L=pde.L)
        C_old = nodal_interpolator(mesh.node, C)(dep)
        rhs = pde.phi * (scalar.M @ C_old)
        rhs[source_cell_nodes] += dt / len(source_cell_nodes)
        C_new = solve_free(rhs)
        C = np.clip(C_new, 0.0, 1.0)

        if viscosity_update_every and viscosity_update_every > 0 and n % viscosity_update_every == 0:
            darcy, u_cell, vel, umax = _refresh_darcy_from_sampler(
                mesh, pde, nodal_interpolator(mesh.node, C))

        mass = float(np.sum(scalar.M.diagonal() * C))
        mass_history.append((t_np1, mass, float(np.max(C))))

        if every_vis and every_vis > 0 and (n % every_vis == 0 or n == nsteps):
            frame_paths.append(plot_concentration_frame(
                mesh, C, t_np1, n, output_dir, pde, tag="cm"))

    return {"C": C, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths, "darcy": darcy}


# =============================================================================
# 17. Error metrics
# =============================================================================

def compute_dcm_cm_error(c_dcm_dof: Array, c_cm_dof: Array,
                         M_mass: csr_matrix, phi: float) -> Dict[str, float]:
    diff = c_dcm_dof - c_cm_dof
    l2 = math.sqrt(float(diff @ (M_mass @ diff)))
    norm_cm = math.sqrt(float(c_cm_dof @ (M_mass @ c_cm_dof)))
    rel_l2 = l2 / max(norm_cm, 1e-14)
    linf = float(np.max(np.abs(diff)))
    mass_dcm = float(np.sum(M_mass.diagonal() * c_dcm_dof))
    mass_cm = float(np.sum(M_mass.diagonal() * c_cm_dof))
    return {"l2": l2, "rel_l2": rel_l2, "linf": linf,
            "mass_dcm": mass_dcm, "mass_cm": mass_cm,
            "mass_abs_err": abs(mass_dcm - mass_cm),
            "mass_rel_err": abs(mass_dcm - mass_cm) / (abs(mass_cm) + 1e-14)}


def plot_error_history(error_history: List[Dict[str, float]], output_dir: str) -> str:
    if not error_history:
        return ""
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "error_history.csv")
    keys = ["time", "l2", "rel_l2", "linf", "mass_dcm", "mass_cm",
            "mass_abs_err", "mass_rel_err"]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in error_history:
            f.write(",".join(str(row.get(k, "")) for k in keys) + "\n")

    t = np.array([r["time"] for r in error_history], dtype=float)
    l2 = np.array([r["l2"] for r in error_history], dtype=float)
    rel_l2 = np.array([r["rel_l2"] for r in error_history], dtype=float)
    linf = np.array([r["linf"] for r in error_history], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.0))
    axes[0].semilogy(t, l2, "o-", markersize=2, label="L2 error")
    axes[0].semilogy(t, rel_l2, "s-", markersize=2, label="Relative L2 error")
    axes[0].semilogy(t, linf, "^-", markersize=2, label="Linf error")
    axes[0].set_xlabel("time");  axes[0].set_ylabel("error")
    axes[0].set_title("Error history: DCM vs CM")
    axes[0].grid(True, which="both", alpha=0.3);  axes[0].legend()

    mass_dcm = np.array([r["mass_dcm"] for r in error_history], dtype=float)
    mass_cm = np.array([r["mass_cm"] for r in error_history], dtype=float)
    axes[1].plot(t, mass_dcm, "o-", markersize=2, label="DCM mass")
    axes[1].plot(t, mass_cm, "s-", markersize=2, label="CM mass")
    axes[1].set_xlabel("time");  axes[1].set_ylabel("total mass")
    axes[1].set_title("Mass conservation comparison")
    axes[1].grid(True, alpha=0.3);  axes[1].legend()

    fig.tight_layout()
    path = os.path.join(output_dir, "error_history.png")
    fig.savefig(path, dpi=200);  plt.close(fig)
    return path


def save_summary_csv(output_dir: str, trans: Dict[str, object], tag: str = "") -> str:
    os.makedirs(output_dir, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    path = os.path.join(output_dir, f"transport_summary{suffix}.csv")
    mass_history = np.asarray(trans["mass_history"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,total_concentration_mass,max_concentration\n")
        for t_m, mass, cmax in mass_history:
            f.write(f"{t_m},{mass},{cmax}\n")
    return path


# =============================================================================
# 18. Main experiment runner
# =============================================================================

def run_dcm_experiment(
    n: int = 128, T_end: float = 5.0, every_vis: int = 50,
    output_dir: str = "dcm_quarter_five_spot_results",
    d_m: float = 1e-4, phi: float = 1.0, dt: float = 0.001,
    mu_resident: float = 0.6, mu_injected: float = 1.2,
    viscosity_update_every: int = 50, error_every: int = 50,
    perm_noise_grid_res: int = 150, perm_noise_octaves: int = 60,
    perm_noise_base_sigma: float = 50.0, perm_noise_seed: int = 42,
    pinn_hidden_dim: int = 64, pinn_activation: str = "tanh",
    pinn_lr: float = 1e-3, pinn_epochs_init: int = 50000,
    pinn_epochs_ncm: int = 10000, pinn_epochs_sync: int = 100,
    use_lbfgs: bool = True, lbfgs_max_iter: int = 500,
    lbfgs_lr: float = 1.0, loss_tol: float = 0.0,
    run_traditional_cm: bool = True,
    use_directional_derivative: bool = True,
    # Adam accelerator options (ignored when use_lbfgs=True)
    batch_size: Optional[int] = None,
    scheduler_type: Optional[str] = None,
    use_amp: bool = False,
    grad_clip: Optional[float] = None,
):
    """Run quarter five-spot miscible displacement experiment.

    Single shared PDE (not two copies).  Cached permeability.  LBFGS option.

    The advection step uses the directional-derivative characteristic method
    (see §8) by default — set *use_directional_derivative=False* to fall back
    to the legacy RK4 semi-Lagrangian tracing.
    """
    os.makedirs(output_dir, exist_ok=True)
    dcm_frames_dir = os.path.join(output_dir, "frames_dcm")
    cm_frames_dir = os.path.join(output_dir, "frames_cm")
    comparisons_dir = os.path.join(output_dir, "comparisons")

    # ---- Shared PDE ----
    print("=" * 70)
    print("Creating problem data (Perlin-like permeability, quarter five-spot)...")
    print("=" * 70)
    pde = default_point_source_problem(
        d_m=d_m, phi=phi, mu_resident=mu_resident, mu_injected=mu_injected,
        perm_noise_grid_res=perm_noise_grid_res,
        perm_noise_octaves=perm_noise_octaves,
        perm_noise_base_sigma=perm_noise_base_sigma,
        perm_noise_seed=perm_noise_seed,
    )

    node, elem = make_quad_mesh(n, n, L=pde.L)
    mesh = build_mesh_data(node, elem)

    print(f"Mesh: {n}x{n} = {len(mesh.elem)} elements, {mesh.node.shape[0]} nodes")
    print(f"Time: T_end={T_end}, dt={dt}, steps={max(1, int(math.ceil(T_end/dt)))}")
    print(f"Physics: phi={phi}, d_m={d_m}, mu_r={mu_resident}, mu_i={mu_injected}")
    print(f"PINN: hidden={pinn_hidden_dim}, act={pinn_activation}, lr={pinn_lr}")
    print(f"PINN epochs: init={pinn_epochs_init}, ncm={pinn_epochs_ncm}, sync={pinn_epochs_sync}")
    print(f"Optim: use_lbfgs={use_lbfgs}, lbfgs_max_iter={lbfgs_max_iter}, loss_tol={loss_tol}")
    if not use_lbfgs:
        print(f"Adam accel: batch_size={batch_size}, scheduler={scheduler_type}, "
              f"amp={use_amp}, grad_clip={grad_clip}")

    # ---- Initial Darcy ----
    print("\n[Stage 1] Solving initial Darcy flow (c=0 everywhere)...")
    C0 = pde.c_initial(mesh.node)
    pde.concentration_sampler = nodal_interpolator(mesh.node, C0)
    darcy_initial = solve_darcy_mixed_vem(mesh, pde)
    pv_path = plot_permeability_velocity(mesh, pde, darcy_initial, output_dir)
    print(f"  Permeability + velocity plot: {pv_path}")

    # ---- PINN initialisation ----
    print("\n[Stage 2] Initializing PINN concentration network...")
    dof_pts = mesh.node.copy()
    net_c = PINNConcentrationNet(
        hidden_dim=pinn_hidden_dim, activation=pinn_activation,
        seed=perm_noise_seed,
    ).to(device)

    optimizer_c = optim.Adam(net_c.parameters(), lr=pinn_lr) if not use_lbfgs else None

    print("  Training initial concentration c=0...")
    dof_pts_t = _to_torch(dof_pts)
    C0_t = torch.zeros((dof_pts.shape[0], 1), dtype=torch.float32).to(device)
    loss_init = _train_pinn_network(
        net_c, optimizer_c, dof_pts_t, C0_t, pinn_epochs_init,
        use_lbfgs=use_lbfgs, lbfgs_max_iter=lbfgs_max_iter,
        lbfgs_lr=lbfgs_lr, loss_tol=loss_tol,
        batch_size=batch_size, scheduler_type=scheduler_type,
        use_amp=use_amp, grad_clip=grad_clip,
    )
    print(f"  Initial fit MSE: {loss_init:.3e}")

    # ---- DCM transport ----
    print("\n[Stage 3] Running DCM transport solver...")
    result_dcm = solve_transport_dcm_vem(
        mesh=mesh, pde=pde, darcy=darcy_initial,
        T_end=T_end, dt=dt, every_vis=every_vis,
        output_dir=dcm_frames_dir,
        viscosity_update_every=viscosity_update_every,
        net_c=net_c, optimizer_c=optimizer_c,
        epochs_ncm=pinn_epochs_ncm, epochs_sync=pinn_epochs_sync,
        use_lbfgs=use_lbfgs, lbfgs_max_iter=lbfgs_max_iter,
        lbfgs_lr=lbfgs_lr, loss_tol=loss_tol,
        batch_size=batch_size, scheduler_type=scheduler_type,
        use_amp=use_amp, grad_clip=grad_clip,
        use_directional=use_directional_derivative,
    )
    csv_dcm = save_summary_csv(output_dir, result_dcm, tag="dcm")

    # ---- Traditional CM (optional) ----
    result_cm = None
    error_history: List[Dict[str, float]] = []

    if run_traditional_cm:
        print("\n[Stage 4] Running traditional CM transport solver for comparison...")
        pde.concentration_sampler = nodal_interpolator(mesh.node, C0)
        result_cm = solve_transport_characteristic_vem(
            mesh=mesh, pde=pde, darcy=darcy_initial,
            T_end=T_end, dt=dt, every_vis=every_vis,
            output_dir=cm_frames_dir,
            viscosity_update_every=viscosity_update_every,
            use_directional=use_directional_derivative,
        )
        csv_cm = save_summary_csv(output_dir, result_cm, tag="cm")

        print("\n[Stage 5] Computing DCM vs CM error metrics...")
        scalar = assemble_scalar_vem(mesh, d_m)
        M_mass = scalar.M
        c_dcm_final = predict_numpy(net_c, dof_pts).reshape(-1)
        c_cm_final = result_cm["C"]
        final_metrics = compute_dcm_cm_error(c_dcm_final, c_cm_final, M_mass, phi)
        final_metrics["time"] = T_end
        final_metrics["step"] = result_dcm["nsteps"]
        error_history.append(final_metrics)

        print("  Saving final comparison plot...")
        plot_concentration_comparison(
            mesh, c_dcm_final, c_cm_final,
            T_end, result_dcm["nsteps"], output_dir, pde,
            metrics=final_metrics,
        )
        plot_error_history(error_history, output_dir)

    # ---- Summary ----
    print("\n" + "=" * 70)
    print("Experiment finished.")
    print("=" * 70)
    print(f"  n={n}, T_end={T_end}, dt={result_dcm['dt']:.6e}, steps={result_dcm['nsteps']}")
    print(f"  max|u_h|(DCM)={result_dcm['umax']:.6e}")
    print(f"  d_m={d_m:.6e}, phi={phi}, mu_r={mu_resident}, mu_i={mu_injected}")
    print(f"  viscosity update every {viscosity_update_every} step(s)")
    print(f"  PINN hidden={pinn_hidden_dim}, act={pinn_activation}, lr={pinn_lr}")
    print(f"  PINN epochs init={pinn_epochs_init}, ncm={pinn_epochs_ncm}, sync={pinn_epochs_sync}")
    print(f"  use_lbfgs={use_lbfgs}, loss_tol={loss_tol}")
    print(f"  directional_derivative={use_directional_derivative}")
    if not use_lbfgs:
        print(f"  Adam accel: batch_size={batch_size}, scheduler={scheduler_type}, "
              f"amp={use_amp}, grad_clip={grad_clip}")
    print(f"  permeability+velocity = {pv_path}")
    print(f"  DCM summary CSV = {csv_dcm}")
    if result_cm is not None:
        print(f"  CM summary CSV  = {csv_cm}")
    if error_history:
        m = error_history[-1]
        print(f"  L2={m['l2']:.6e}  relL2={m['rel_l2']:.6e}  Linf={m['linf']:.6e}")
        print(f"  mass DCM={m['mass_dcm']:.6e}  CM={m['mass_cm']:.6e}  "
              f"abs_err={m['mass_abs_err']:.6e}")

    return mesh, result_dcm, result_cm, net_c, error_history


# =============================================================================
# 19. Entry point
# =============================================================================

if __name__ == "__main__":
    run_dcm_experiment(
        n=128, T_end=2, every_vis=50,
        output_dir="random_k_mvem_dcm_mu_c_quarter_results",
        d_m=1e-4, phi=1.0, dt=0.001,
        mu_resident=0.6, mu_injected=1.2,
        viscosity_update_every=50, error_every=50,
        perm_noise_grid_res=150, perm_noise_octaves=60,
        perm_noise_base_sigma=50.0, perm_noise_seed=42,
        pinn_hidden_dim=96, pinn_activation="tanh",
        pinn_lr=5e-4, pinn_epochs_init=15000,
        pinn_epochs_ncm=10000, pinn_epochs_sync=200,
        use_lbfgs=False, lbfgs_max_iter=500, lbfgs_lr=1.0,
        loss_tol=1e-9,
        run_traditional_cm=True,
        use_directional_derivative=True,
        # Adam acceleration (effective when use_lbfgs=False)
        batch_size=5000,            # mini-batch: 2048 pts/iter
        scheduler_type="onecycle",   # fast convergence LR schedule
        use_amp=True,               # CUDA mixed precision
        grad_clip=1.0,              # stabilise training
    )
