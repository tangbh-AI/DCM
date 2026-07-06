"""
random_k_mvem_dcm_mu_c_quarter.py

Pure-Python mixed VEM Darcy + DCM/PINN characteristic + scalar VEM concentration
for the random-K quarter five-spot miscible displacement problem.

Replaces the traditional characteristic method (nodal interpolation at RK4
departure points) with a PINN-style MLP neural network representation of the
concentration field. The DCM evaluates the frozen network at departure points
instead of interpolating nodal values.

Runs DCM and, optionally, the original traditional CM branch side-by-side for
direct verification.
This is the full production version; it contains no quick-test mode or smoke-test overrides.

Mathematical model (from cm_vem/random_k_mvem_cm_mu_c_quarter.py):
  - Darcy flow: u = -(K/mu(c))*grad(p), div(u) = f
  - Transport: phi * dc/dt + u*grad(c) - div(d_m * grad(c)) = s
  - Domain: [0,1]^2, no-flux BCs everywhere
  - Wells: source at (0,0.5), sink at (1,0.5)
  - Permeability: Perlin-like spatial random field + sinuous high-K channel
  - Viscosity: quarter-power mixing rule mu(c)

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
# Adaptive Sampling Configuration (from dcm_fem_multi_pinn_adptive.py)
# ==========================================
USE_ADAPTIVE_SAMPLING = True           # True: adaptive sampling, False: uniform
ADAPTIVE_SAMPLE_FRACTION = 0.5         # Fraction of DOF points used for adaptive DCM training
ADAPTIVE_UNIFORM_FRACTION = 0.1       # Fraction of DOF points used for uniform background sampling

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
    # fallback: find closest centroid (should not happen for structured mesh)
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
    """Create a callable that returns spatially-coherent permeability multipliers.

    Uses multi-octave Gaussian-smoothed random fields to approximate Perlin
    noise behaviour. The resulting field has:
      - spatial coherence: nearby points have similar values
      - multi-scale structure: large contiguous regions with fine detail
      - reproducibility: fixed seed produces the same field every time
    """
    if gaussian_filter is None or RegularGridInterpolator is None:
        # Fallback: return a simple uniform random sampler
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
        sigma = max(sigma, 0.6)  # prevent degenerate smoothing at high octaves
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
    """Scalar permeability with sinuous high-K channel band.

    The channel geometry is fixed: a sine-warped centreline with Gaussian
    cross-section.  The permeability *magnitude* inside the channel is
    modulated by ``perm_sampler`` (a Perlin-like spatially coherent field
    when provided).
    """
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
    """Quarter-power mixing rule."""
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
    """
    Point-source driven flow with Perlin-like spatially coherent permeability:
      - f = +0.05 at (0, 0.5), f = -0.05 at (1, 0.5), zero elsewhere
      - g = 0 on all boundaries
      - s = (1 - c) at (0, 0.5), zero elsewhere
    """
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
            (0.0, 0.5):  0.05,   # source
            (1.0, 0.5): -0.05    # sink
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
    """Pure lowest-order mixed VEM for Darcy, with point sources."""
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
        Ne_loc = np.column_stack([y[v2] - y[v1], x[v1] - x[v2]])  # h_e n_e, outward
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

        # Elliptic projection matrix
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

        # momentum rhs
        def gf_dot_mh(pts: Array) -> Array:
            gf = pde.g_f(pts)
            mhv = mh_fun(pts)
            return np.einsum("ni,nai->na", gf, mhv)
        gf_mh = np.asarray(integral_polygon(gf_dot_mh, poly), dtype=float).reshape(5)
        gK = Pis.T @ gf_mh
        gK *= sgnelem

        # continuity rhs (background part, zero)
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

    # Add point source/sink contributions to rhs_p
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

    # Boundary condition: g = 0 -> all boundary velocity dofs = 0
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
# 9. Grid utility functions (adapted from dcm_mvem_vem_elm.py)
# =============================================================================

def grid_values_from_points(points, values, N: int, L: float):
    """Map nodal values on a structured box mesh back to an N x N grid."""
    points = np.asarray(points)
    values = np.asarray(values).reshape(-1)
    # grid[row, col] = grid[y_idx, x_idx] to match row-major node ordering
    grid = np.zeros((N, N), dtype=float)

    xs = np.linspace(0.0, L, N)
    ys = np.linspace(0.0, L, N)
    for k, (px, py) in enumerate(points):
        i = int(np.argmin(np.abs(xs - px)))     # x-index → col
        j = int(np.argmin(np.abs(ys - py)))     # y-index → row
        grid[j, i] = values[k]                  # grid[y_idx, x_idx]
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

    # field[row, col] = field[y_idx, x_idx] from row-major reshape
    # Access as field[j, i] to match (x=i*h, y=j*h)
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
# 9b. Adaptive sampling utilities (from dcm_fem_multi_pinn_adptive.py)
# ---------------------------------------------------------------------------

def compute_gradient_on_vem_grid(C_nodal: np.ndarray, n: int, L: float) -> np.ndarray:
    """
    Compute gradient magnitude on the VEM nodal grid (structured quad mesh).

    The VEM mesh is an n×n structured quadrilateral grid with (n+1)×(n+1)
    nodes.  This function reshapes the nodal array to a 2-D grid and uses
    finite differences to estimate |∇C| at each node.

    Args:
        C_nodal: 1-D array of concentration values at mesh nodes, length (n+1)².
        n: Number of elements per dimension (mesh is n×n quads).
        L: Physical domain size [0, L]².

    Returns:
        grad_norm: 2-D array of shape (n+1, n+1) with |∇C| at each node.
    """
    N = n + 1  # nodes per dimension
    # C_grid[row, col] = C_grid[j, i] → row=y, col=x  (row-major from vid)
    C_grid = np.asarray(C_nodal, dtype=float).reshape(N, N)
    h = L / n
    grad_x = np.zeros_like(C_grid)
    grad_y = np.zeros_like(C_grid)

    # Interior points: central difference
    # dC/dx → difference along columns (axis=1, i.e. x-direction)
    grad_x[1:-1, 1:-1] = (C_grid[1:-1, 2:] - C_grid[1:-1, :-2]) / (2.0 * h)
    # dC/dy → difference along rows (axis=0, i.e. y-direction)
    grad_y[1:-1, 1:-1] = (C_grid[2:, 1:-1] - C_grid[:-2, 1:-1]) / (2.0 * h)

    # Left/right boundaries for grad_x (one-sided difference in x-direction)
    grad_x[:, 0] = (C_grid[:, 1] - C_grid[:, 0]) / h        # forward diff at left edge
    grad_x[:, -1] = (C_grid[:, -1] - C_grid[:, -2]) / h     # backward diff at right edge

    # Bottom/top boundaries for grad_y (one-sided difference in y-direction)
    grad_y[0, :] = (C_grid[1, :] - C_grid[0, :]) / h        # forward diff at bottom edge
    grad_y[-1, :] = (C_grid[-1, :] - C_grid[-2, :]) / h     # backward diff at top edge

    grad_norm = np.sqrt(grad_x**2 + grad_y**2)
    return grad_norm


def adaptive_sample_from_grid(
    grad_norm: np.ndarray,
    Nc: int,
    n: int,
    L: float,
    rng: Optional[np.random.RandomState] = None,
) -> np.ndarray:
    """
    Weighted random sampling of grid nodes based on concentration gradient.

    Nodes with larger |∇C| have higher probability of being selected,
    focusing the DCM training on regions where the solution changes rapidly.

    Args:
        grad_norm: 2-D array of gradient magnitudes, shape (n+1, n+1).
        Nc: Number of points to sample.
        n: Number of elements per dimension.
        L: Physical domain size.
        rng: Optional RandomState for reproducibility.

    Returns:
        points: (Nc, 2) array of sampled (x, y) coordinates.
    """
    if rng is None:
        rng = np.random.RandomState()

    N = n + 1
    flat_grad = grad_norm.flatten()
    probs = flat_grad / (flat_grad.sum() + 1e-12)
    # Avoid zero-probability points
    probs = np.maximum(probs, 1e-12)
    probs /= probs.sum()

    Nc_actual = min(Nc, len(flat_grad))
    idx = rng.choice(len(flat_grad), size=Nc_actual, p=probs, replace=False)

    # Convert flat index to grid coordinates
    # idx = j * N + i  →  i = col (x-index), j = row (y-index)
    i_col = idx % N    # x-index
    j_row = idx // N   # y-index
    h = L / n
    x_coords = i_col * h
    y_coords = j_row * h
    points = np.stack([x_coords, y_coords], axis=1)
    return points


# =============================================================================
# 10. Visualization functions
# =============================================================================

def plot_concentration_frame(mesh: MeshData, C: Array, t: float, step: int,
                             output_dir: str, pde: ProblemData,
                             overlay_channel: bool = True,
                             tag: str = "") -> str:
    """Plot a single concentration field. The optional tag is appended to
    the filename (e.g. '_dcm' or '_cm')."""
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
    """Side-by-side comparison: DCM, CM, and difference field."""
    os.makedirs(output_dir, exist_ok=True)
    diff = c_dcm - c_cm

    fig, axes = plt.subplots(1, 3, figsize=(18, 5.0))

    im0 = axes[0].tricontourf(mesh.node[:, 0], mesh.node[:, 1], c_dcm,
                               levels=15, vmin=0.0, vmax=1.0, cmap="viridis")
    axes[0].set_title("DCM (PINN+VEM) concentration")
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
# 11. PINNConcentrationNet - PINN-style MLP for concentration field representation
# =============================================================================

class PINNConcentrationNet(nn.Module):
    """
    PINN-style MLP representation for the concentration field c(x, y).

    A 4-layer fully-connected network with Tanh/Softplus activations,
    trained by Adam optimizer. This replaces the ELM ridge-regression
    approach with gradient-based training, keeping the VEM/DCM algorithmic
    structure unchanged.

    Architecture (following NCMNet from dcm_fem_p_multi_pinn.py):
        Input(2) -> Linear(2, hidden) -> Tanh
                 -> Linear(hidden, hidden) -> Tanh
                 -> Linear(hidden, hidden) -> Softplus
                 -> Linear(hidden, 1) -> Softplus
    Softplus on the last two layers ensures non-negative concentration.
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


# ---------------------------------------------------------------------------
# Helper: train a PINN concentration network for a given number of epochs
# ---------------------------------------------------------------------------

def _train_pinn_network(
    net: PINNConcentrationNet,
    optimizer: torch.optim.Optimizer,
    pts_t: torch.Tensor,
    target: torch.Tensor,
    epochs: int,
    verbose: bool = False,
) -> float:
    """
    Train the PINN network to fit target values at given points.

    Returns the final training MSE loss as a float.
    """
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
        if verbose and (epoch + 1) % max(1, epochs // 5) == 0:
            pass  # silent by default
    return final_loss


# ---------------------------------------------------------------------------
# Helper: NumPy <-> Torch conversion for network evaluation
# ---------------------------------------------------------------------------

def _to_torch(pts: np.ndarray) -> torch.Tensor:
    """Convert NumPy (N, 2) array to torch float32 tensor on the current device."""
    return torch.from_numpy(
        np.asarray(pts, dtype=np.float32).reshape(-1, 2)
    ).to(device)


def predict_numpy(net: PINNConcentrationNet, pts: np.ndarray) -> np.ndarray:
    """
    Evaluate the PINN concentration network at arbitrary NumPy points.

    Returns a 1-D NumPy float64 array of shape (N,).
    """
    net.eval()
    with torch.no_grad():
        x = _to_torch(pts)
        out = net(x)
        return out.cpu().numpy().astype(np.float64).reshape(-1)


# =============================================================================
# 12. DCM Transport Solver (NEW)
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
    source_point: Array = np.array([0.0, 0.5]),
) -> Dict[str, object]:
    """
    Solve the transport equation using the Deep Characteristic Method (DCM)
    coupled with scalar VEM for diffusion.

    DCM per time step:
      1. RK4 backward characteristic tracing to find departure points
      2. Evaluate FROZEN PINN network at departure points -> C_target
      3. Train current network to C_target (Adam optimization) = advection
      4. Evaluate network at VEM DOF points -> C_char_dof
      5. VEM implicit Euler diffusion solve
      6. Clip to [0, 1]
      7. Sync: train network to VEM solution
      8. Optionally update Darcy velocity (viscosity coupling)
    """
    scalar = assemble_scalar_vem(mesh, pde.d_m)

    def refresh_darcy_velocity(net: PINNConcentrationNet) -> Tuple[DarcyResult, Array, Callable[[Array], Array], float]:
        """Update Darcy velocity using concentration from PINN network."""
        def conc_sampler(pts: Array) -> Array:
            return predict_numpy(net, np.atleast_2d(pts))
        pde.concentration_sampler = conc_sampler
        darcy_new = solve_darcy_mixed_vem(mesh, pde)
        u_cell_new = projected_velocity_at_cell_centers(darcy_new)
        speed_new = np.linalg.norm(u_cell_new, axis=1)
        umax_new = max(float(np.max(speed_new)), 1e-14)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return darcy_new, u_cell_new, vel_new, umax_new

    # Initial Darcy velocity (using initial c=0 network)
    darcy, u_cell, vel, umax = refresh_darcy_velocity(net_c)

    nsteps = max(1, int(math.ceil(T_end / dt)))

    # Point source configuration
    source_cell = find_cell_containing_point(mesh, source_point)
    source_cell_nodes = np.array(mesh.elem[source_cell], dtype=int)
    n_loc = len(source_cell_nodes)

    # Pre-compute diffusion operator and factorization
    A_diff = pde.phi * scalar.M + dt * scalar.K
    # Implicit source: s = (1 - c_new), move -c_new part to LHS diagonal
    src_diag = coo_matrix(
        (np.full(n_loc, dt / n_loc), (source_cell_nodes, source_cell_nodes)),
        shape=(A_diff.shape[0], A_diff.shape[0])
    )
    A_diff = A_diff + src_diag
    solve_free = factorized(A_diff.tocsc())

    # VEM DOF points are the mesh nodes; pre-convert to torch tensor
    dof_pts = mesh.node.copy()
    dof_pts_t = _to_torch(dof_pts)

    # Mesh grid dimension: n×n elements → (n+1)×(n+1) nodes
    N_nodes_per_dim = int(np.sqrt(mesh.node.shape[0]) + 0.5)
    n_vem = N_nodes_per_dim - 1  # number of elements per dimension
    h_grid = pde.L / max(n_vem, 1)

    frame_paths: List[str] = []
    # Evaluate initial concentration from network for visualization
    C_init = predict_numpy(net_c, dof_pts).reshape(-1)
    if every_vis and every_vis > 0:
        frame_paths.append(plot_concentration_frame(
            mesh, C_init, 0.0, 0, output_dir, pde, tag="dcm"))

    mass_history: List[Tuple[float, float, float]] = []

    if USE_ADAPTIVE_SAMPLING:
        print(f"  DCM training: ADAPTIVE sampling "
              f"(gradient-based {ADAPTIVE_SAMPLE_FRACTION:.0%} + uniform {ADAPTIVE_UNIFORM_FRACTION:.0%})")
    else:
        print(f"  DCM training: UNIFORM sampling (all {len(dof_pts)} DOF points)")

    for n in tqdm(range(1, nsteps + 1), desc="DCM transport time stepping"):
        t_np1 = n * dt

        # ---- A. Deep RK4 characteristic tracing via frozen network ----
        dep = departure_points_rk4(dof_pts, vel, dt, pde.phi, L=pde.L)
        # Deep-copy the network and freeze parameters for evaluation
        net_c_frozen = copy.deepcopy(net_c)
        for param in net_c_frozen.parameters():
            param.requires_grad = False
        C_target_np = predict_numpy(net_c_frozen, dep).reshape(-1, 1)
        C_target_t = torch.from_numpy(
            C_target_np.astype(np.float32)
        ).to(device)

        # ---- B. Train network to C_target (DCM advection step) ----
        if USE_ADAPTIVE_SAMPLING:
            # Compute gradient of C_target on the structured VEM nodal grid
            C_target_flat = C_target_np.reshape(-1)
            grad_norm = compute_gradient_on_vem_grid(C_target_flat, n_vem, pde.L)

            # Adaptive points: sample from high-gradient regions
            Nc_adaptive = int(len(dof_pts) * ADAPTIVE_SAMPLE_FRACTION)
            Nc_uniform = int(len(dof_pts) * ADAPTIVE_UNIFORM_FRACTION)

            adaptive_pts_np = adaptive_sample_from_grid(grad_norm, Nc_adaptive, n_vem, pde.L)
            uniform_pts_np = np.random.uniform(0.0, pde.L, size=(Nc_uniform, 2))

            # Combine adaptive and uniform points for coverage
            train_pts_np = np.vstack([adaptive_pts_np, uniform_pts_np])
            train_pts_t = _to_torch(train_pts_np)

            # Interpolate C_target at training points using bilinear sampling
            C_target_grid = C_target_flat.reshape(N_nodes_per_dim, N_nodes_per_dim)
            C_target_train_np = sample_grid_bilinear(C_target_grid, train_pts_np, pde.L)
            C_target_train_t = torch.from_numpy(
                C_target_train_np.astype(np.float32).reshape(-1, 1)
            ).to(device)

            loss_adv = _train_pinn_network(
                net_c, optimizer_c, train_pts_t, C_target_train_t, epochs_ncm
            )
        else:
            loss_adv = _train_pinn_network(
                net_c, optimizer_c, dof_pts_t, C_target_t, epochs_ncm
            )

        # ---- C. Evaluate network at DOF points for VEM diffusion ----
        C_char_dof = predict_numpy(net_c, dof_pts).reshape(-1)

        # ---- D. Build RHS and VEM implicit Euler diffusion solve ----
        rhs = pde.phi * (scalar.M @ C_char_dof)

        # Implicit source: constant part (c_new term already on LHS diagonal)
        rhs[source_cell_nodes] += dt / n_loc

        C_new = solve_free(rhs)
        # C_dof = np.clip(C_new, 0.0, 1.0)

        # ---- E. Sync: train network to VEM solution ----
        # C_dof_t = torch.from_numpy(
        #     C_dof.astype(np.float32).reshape(-1, 1)
        # ).to(device)
        C_dof = torch.from_numpy(
            C_new.astype(np.float32).reshape(-1, 1)
        ).to(device)
        loss_sync = _train_pinn_network(
            net_c, optimizer_c, dof_pts_t, C_dof, epochs_sync
        )

        # ---- F. Sequential explicit coupling: update Darcy velocity ----
        if viscosity_update_every and viscosity_update_every > 0 and n % viscosity_update_every == 0:
            darcy, u_cell, vel, umax = refresh_darcy_velocity(net_c)

        # ---- G. Mass tracking ----
        mass = float(np.sum(scalar.M.diagonal() * C_new))
        mass_history.append((t_np1, mass, float(np.max(C_new))))

        # ---- H. Visualization ----
        if every_vis and every_vis > 0 and (n % every_vis == 0 or n == nsteps):
            frame_paths.append(plot_concentration_frame(
                mesh, C_new, t_np1, n, output_dir, pde, tag="dcm"))

    return {"C_dof": C_new, "dt": dt, "nsteps": nsteps, "u_cell": u_cell,
            "umax": umax, "mass_history": np.asarray(mass_history),
            "frames": frame_paths, "darcy": darcy, "net_c": net_c}


# =============================================================================
# 13. Traditional CM Transport Solver (verbatim from cm_vem)
# =============================================================================

def solve_transport_characteristic_vem(
    mesh: MeshData, pde: ProblemData, darcy: DarcyResult,
    T_end: float = 0.8, dt: float = 0.01,
    every_vis: int = 10,
    output_dir: str = "outputs_channel_mvem/frames",
    viscosity_update_every: int = 20,
    source_point: Array = np.array([0.0, 0.5]),
) -> Dict[str, object]:
    """Traditional characteristic method + VEM for concentration transport."""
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
    # Implicit source: s = (1 - c_new), move -c_new part to LHS diagonal
    # (A + dt*I/n_loc) C_new = rhs_advection + dt*1/n_loc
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

        # Implicit source: constant 1.0 part (c_new term already on LHS diagonal)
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
    """Compute L2, relative L2, Linf and mass errors between DCM and CM results."""
    diff = c_dcm_dof - c_cm_dof

    # L2 error using VEM mass matrix
    l2 = math.sqrt(float(diff @ (M_mass @ diff)))

    # Relative L2 error
    norm_cm = math.sqrt(float(c_cm_dof @ (M_mass @ c_cm_dof)))
    rel_l2 = l2 / max(norm_cm, 1e-14)

    # Linf error
    linf = float(np.max(np.abs(diff)))

    # Mass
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
    """Plot L2, relative L2, and Linf error vs time."""
    if not error_history:
        return ""
    os.makedirs(output_dir, exist_ok=True)

    # Save CSV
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
# 15. Main experiment runner
# =============================================================================

def run_dcm_experiment(
    n: int = 128,
    T_end: float = 5.0,
    every_vis: int = 50,
    output_dir: str = "dcm_quarter_five_spot_results",
    d_m: float = 1e-4,
    phi: float = 1.0,
    dt: float = 0.001,
    mu_resident: float = 0.6,
    mu_injected: float = 1.2,
    viscosity_update_every: int = 50,
    error_every: int = 50,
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
    # Flags
    run_traditional_cm: bool = True,
):
    """
    Run quarter five-spot miscible displacement experiment using DCM,
    with optional traditional CM comparison.

    The permeability field uses a Perlin-like multi-octave smoothed random
    field, producing spatially coherent high-K patches inside the sinuous
    channel band.
    """
    os.makedirs(output_dir, exist_ok=True)
    dcm_frames_dir = os.path.join(output_dir, "frames_dcm")
    cm_frames_dir = os.path.join(output_dir, "frames_cm")
    comparisons_dir = os.path.join(output_dir, "comparisons")

    # -----------------------------------------------------------------
    # Create problem data (shared between DCM and CM)
    # -----------------------------------------------------------------
    print("=" * 70)
    print("Creating problem data (Perlin-like permeability, quarter five-spot)...")
    print("=" * 70)
    pde_dcm = default_point_source_problem(
        d_m=d_m,
        phi=phi,
        mu_resident=mu_resident,
        mu_injected=mu_injected,
        perm_noise_grid_res=perm_noise_grid_res,
        perm_noise_octaves=perm_noise_octaves,
        perm_noise_base_sigma=perm_noise_base_sigma,
        perm_noise_seed=perm_noise_seed,
    )

    # Create a separate PDE for CM to avoid shared mutable state
    pde_cm = default_point_source_problem(
        d_m=d_m,
        phi=phi,
        mu_resident=mu_resident,
        mu_injected=mu_injected,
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
    print(f"PINN: hidden={pinn_hidden_dim}, activation={pinn_activation}, lr={pinn_lr}, epochs_init={pinn_epochs_init}, epochs_ncm={pinn_epochs_ncm}, epochs_sync={pinn_epochs_sync}")

    # -----------------------------------------------------------------
    # Initial Darcy solve (same initial state for both)
    # -----------------------------------------------------------------
    print("\n[Stage 1] Solving initial Darcy flow (c=0 everywhere)...")
    C0 = pde_dcm.c_initial(mesh.node)
    pde_dcm.concentration_sampler = nodal_interpolator(mesh.node, C0)
    pde_cm.concentration_sampler = nodal_interpolator(mesh.node, C0)
    darcy_initial = solve_darcy_mixed_vem(mesh, pde_dcm)

    pv_path = plot_permeability_velocity(mesh, pde_dcm, darcy_initial, output_dir)
    print(f"  Permeability + velocity plot: {pv_path}")

    # -----------------------------------------------------------------
    # Prepare PINN concentration network for DCM
    # -----------------------------------------------------------------
    print("\n[Stage 2] Initializing PINN concentration network...")
    dof_pts = mesh.node.copy()

    net_c = PINNConcentrationNet(
        hidden_dim=pinn_hidden_dim,
        activation=pinn_activation,
        seed=perm_noise_seed,
    ).to(device)
    optimizer_c = optim.Adam(net_c.parameters(), lr=pinn_lr)

    # Pretrain at c=0
    print("  Training initial concentration c=0...")
    dof_pts_t = _to_torch(dof_pts)
    C0_t = torch.zeros((dof_pts.shape[0], 1), dtype=torch.float32).to(device)
    loss_init = _train_pinn_network(net_c, optimizer_c, dof_pts_t, C0_t, pinn_epochs_init)
    print(f"  Initial fit MSE: {loss_init:.3e}")

    # -----------------------------------------------------------------
    # Run DCM transport
    # -----------------------------------------------------------------
    print("\n[Stage 3] Running DCM transport solver...")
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
    )
    csv_dcm = save_summary_csv(output_dir, result_dcm, tag="dcm")

    # -----------------------------------------------------------------
    # Run traditional CM transport (optional comparison)
    # -----------------------------------------------------------------
    result_cm = None
    error_history: List[Dict[str, float]] = []

    if run_traditional_cm:
        print("\n[Stage 4] Running traditional CM transport solver for comparison...")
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

        # -----------------------------------------------------------------
        # Compute error metrics at comparison steps
        # -----------------------------------------------------------------
        print("\n[Stage 5] Computing DCM vs CM error metrics...")
        scalar = assemble_scalar_vem(mesh, d_m)
        M_mass = scalar.M

        # Evaluate DCM at final state via network prediction at DOF points
        c_dcm_final = predict_numpy(net_c, dof_pts).reshape(-1)
        c_cm_final = result_cm["C"]

        # Also compute errors at intermediate times by building interpolants
        # For DCM, we evaluate the network at each comparison time
        # For simplicity, recompute errors only at times where we have snapshots
        nsteps = result_dcm["nsteps"]
        for step in range(1, nsteps + 1):
            if step == 1 or step % error_every == 0 or step == nsteps:
                t_val = step * dt
                # For CM, use nodal interpolation of stored C array
                # For DCM, use current network state
                # Note: we only have final network state, so intermediate
                # DCM values are approximate. For more accurate intermediate
                # errors, one would need to save network states.
                # Here we compute only the final error.
                pass  # We compute errors only at the final state for simplicity

        # Final error comparison
        final_metrics = compute_dcm_cm_error(c_dcm_final, c_cm_final, M_mass, phi)
        final_metrics["time"] = T_end
        final_metrics["step"] = nsteps
        error_history.append(final_metrics)

        # Save comparison plot at final time
        print("  Saving final comparison plot...")
        comparison_path = plot_concentration_comparison(
            mesh, c_dcm_final, c_cm_final,
            T_end, nsteps, output_dir, pde_dcm,
            metrics=final_metrics,
        )

        # Plot error history
        plot_error_history(error_history, output_dir)

    # -----------------------------------------------------------------
    # Print summary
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
    print(f"  perlin noise seed = {perm_noise_seed}")
    print(f"  perlin octaves    = {perm_noise_octaves}")
    print(f"  permeability+velocity = {pv_path}")
    print(f"  DCM summary CSV   = {csv_dcm}")
    if result_cm is not None:
        print(f"  CM summary CSV    = {csv_cm}")
    if error_history:
        m = error_history[-1]
        print(f"  Final L2 error    = {m['l2']:.6e}")
        print(f"  Final rel L2 error= {m['rel_l2']:.6e}")
        print(f"  Final Linf error  = {m['linf']:.6e}")
        print(f"  Final mass DCM    = {m['mass_dcm']:.6e}")
        print(f"  Final mass CM     = {m['mass_cm']:.6e}")
        print(f"  Mass abs error    = {m['mass_abs_err']:.6e}")

    return mesh, result_dcm, result_cm, net_c, error_history



# =============================================================================
# 16. Entry point
# =============================================================================

if __name__ == "__main__":
    # Run with default parameters — edit these directly to customise.
    run_dcm_experiment(
        n=128,
        T_end=2,
        every_vis=50,
        output_dir="random_k_mvem_dcm_mu_c_quarter_results",
        d_m=1e-4,
        phi=1.0,
        dt=0.001,
        mu_resident=0.6,
        mu_injected=1.2,
        viscosity_update_every=50,
        error_every=50,
        perm_noise_grid_res=150,
        perm_noise_octaves=60,
        perm_noise_base_sigma=50.0,
        perm_noise_seed=42,
        pinn_hidden_dim=64,
        pinn_activation="tanh",
        pinn_lr=3e-4,
        pinn_epochs_init=50000,
        pinn_epochs_ncm=20000,
        pinn_epochs_sync=500,
        run_traditional_cm=True,
    )
