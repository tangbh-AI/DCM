"""
Core VEM (Virtual Element Method) utilities for polygon mesh geometry.

Provides pure NumPy/SciPy implementations of polygon quadrature, mesh
construction, and geometric calculations. No FEALPy dependency.

References
----------
.. [1] L. Beirão da Veiga et al., "Basic principles of Virtual Element Methods,"
       Math. Models Methods Appl. Sci., 2013.
.. [2] O. J. Sutton, "The virtual element method in 50 lines of MATLAB,"
       Numer. Algorithms, 2017.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

Array = np.ndarray


# ---------------------------------------------------------------------------
# Triangle quadrature
# ---------------------------------------------------------------------------

def tri_quad_rule_degree5() -> Tuple[Array, Array]:
    """
    Dunavant 7-point quadrature rule on the reference triangle.

    Barycentric coordinates and weights such that the integral of a
    polynomial of degree ≤ 5 over the reference triangle T={(u,v): u≥0,
    v≥0, u+v≤1} is reproduced exactly.  Weights sum to 1/2 (area of
    the reference triangle).

    Returns
    -------
    bary : ndarray of shape (7, 3)
        Barycentric coordinates (λ₁, λ₂, λ₃).
    w : ndarray of shape (7,)
        Quadrature weights.
    """
    r = math.sqrt(15.0)
    a1 = (6.0 - r) / 21.0
    b1 = (9.0 + 2.0 * r) / 21.0
    a2 = (6.0 + r) / 21.0
    b2 = (9.0 - 2.0 * r) / 21.0
    bary = np.array([
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        [a1, a1, b1], [a1, b1, a1], [b1, a1, a1],
        [a2, a2, b2], [a2, b2, a2], [b2, a2, a2],
    ], dtype=float)
    w = np.array([
        9.0 / 80.0,
        (155.0 + r) / 2400.0, (155.0 + r) / 2400.0, (155.0 + r) / 2400.0,
        (155.0 - r) / 2400.0, (155.0 - r) / 2400.0, (155.0 - r) / 2400.0,
    ], dtype=float)
    return bary, w


# ---------------------------------------------------------------------------
# Polygon geometry
# ---------------------------------------------------------------------------

def polygon_area_centroid(poly: Array) -> Tuple[float, Array]:
    """
    Signed area and centroid of a simple polygon (vertices in CCW order).

    Uses the shoelace formula.

    Parameters
    ----------
    poly : ndarray of shape (nv, 2)
        Polygon vertex coordinates in order.

    Returns
    -------
    area : float
        Signed area (positive for CCW).
    centroid : ndarray of shape (2,)
        Centroid coordinates.

    Raises
    ------
    ValueError
        If the polygon is degenerate (area near zero).
    """
    x = poly[:, 0]
    y = poly[:, 1]
    xp = np.roll(x, -1)
    yp = np.roll(y, -1)
    cross = x * yp - xp * y
    A = 0.5 * float(np.sum(cross))
    if abs(A) < 1e-14:
        raise ValueError("Degenerate polygon with near-zero area.")
    Cx = float(np.sum((x + xp) * cross)) / (6.0 * A)
    Cy = float(np.sum((y + yp) * cross)) / (6.0 * A)
    return A, np.array([Cx, Cy], dtype=float)


def polygon_diameter(poly: Array) -> float:
    """
    Maximum pairwise Euclidean distance among polygon vertices.

    Parameters
    ----------
    poly : ndarray of shape (nv, 2)
        Polygon vertex coordinates.

    Returns
    -------
    diameter : float
        Maximum distance.
    """
    d2 = 0.0
    nv = len(poly)
    for i in range(nv):
        diff = poly[i + 1:] - poly[i]
        if diff.size:
            d2 = max(d2, float(np.max(np.sum(diff * diff, axis=1))))
    return math.sqrt(d2)


def cross2d(u: Array, v: Array) -> float:
    """
    2D cross product (scalar) u_x * v_y - u_y * v_x.

    Parameters
    ----------
    u, v : ndarray of shape (2,)
        Input vectors.

    Returns
    -------
    cross : float
    """
    return float(u[0] * v[1] - u[1] * v[0])


# ---------------------------------------------------------------------------
# Polygon integration
# ---------------------------------------------------------------------------

def integral_polygon(fun: Callable[[Array], Array], poly: Array) -> Array:
    """
    Integrate a vectorised function over a simple polygon.

    The polygon is triangulated from its centroid.  Each sub-triangle is
    integrated with the degree-5 Dunavant rule.

    Parameters
    ----------
    fun : callable
        Function f(points) -> values where points has shape (n, 2).
    poly : ndarray of shape (nv, 2)
        Polygon vertex coordinates.

    Returns
    -------
    integral : ndarray
        Scalar or array result depending on the output of `fun`.
    """
    A_signed, c = polygon_area_centroid(poly)
    if A_signed < 0:
        poly = poly[::-1].copy()
        A_signed, c = polygon_area_centroid(poly)

    bary, w = tri_quad_rule_degree5()
    nv = len(poly)
    out = None
    for i in range(nv):
        a = c
        b = poly[i]
        d = poly[(i + 1) % nv]
        detJ = abs(cross2d(b - a, d - a))
        pts = bary[:, [0]] * a + bary[:, [1]] * b + bary[:, [2]] * d
        vals = np.asarray(fun(pts), dtype=float)
        if vals.ndim == 0:
            vals = vals.reshape(1, 1)
        elif vals.ndim == 1:
            if vals.shape[0] == len(w):
                vals = vals.reshape(-1, 1)
            else:
                vals = vals.reshape(1, -1)
        contrib = detJ * np.tensordot(w, vals, axes=(0, 0))
        out = contrib if out is None else out + contrib
    return np.asarray(out).squeeze()


# ---------------------------------------------------------------------------
# Mesh generation and data structures
# ---------------------------------------------------------------------------

def make_quad_mesh(nx: int, ny: int, L: float = 1.0) -> Tuple[Array, List[List[int]]]:
    """
    Structured quadrilateral polygon mesh on [0, L]².

    Nodes are numbered row-wise: node(i,j) = j*(nx+1) + i.
    Elements are CCW-ordered quadrilaterals.

    Parameters
    ----------
    nx : int
        Number of elements in x-direction.
    ny : int
        Number of elements in y-direction.
    L : float
        Domain size (square side length).

    Returns
    -------
    node : ndarray of shape ((nx+1)*(ny+1), 2)
        Node coordinates.
    elem : list of list of int
        Element connectivity (each element is a list of 4 vertex indices, CCW).
    """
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
    """
    Polygon mesh data for VEM computations.

    Attributes
    ----------
    node : ndarray of shape (NN, 2)
        Node coordinates.
    elem : list of list of int
        Element connectivity (CCW vertex indices for each element).
    edge : ndarray of shape (NE, 2)
        Global edge endpoint pairs (sorted).
    elem2edge : list of list of int
        For each element, list of its edge indices.
    edge2elem : list of list of int
        For each edge, list of adjacent element indices.
    bd_edge_idx : ndarray of int
        Indices of boundary edges (adjacent to exactly one element).
    centroid : ndarray of shape (NT, 2)
        Element centroids.
    area : ndarray of shape (NT,)
        Element areas.
    diameter : ndarray of shape (NT,)
        Element diameters.
    """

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
    """
    Build complete MeshData from raw node and element arrays.

    Ensures CCW orientation, constructs edge topology, and computes
    geometric quantities (centroid, area, diameter) for each element.

    Parameters
    ----------
    node : ndarray of shape (NN, 2)
        Node coordinates.
    elem : list of list of int
        Element connectivity.

    Returns
    -------
    MeshData
    """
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

    # Edge topology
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


# ============================================================================
# 3D extensions: tetrahedron quadrature, 3D geometry, polyhedron mesh
# ============================================================================


# ---------------------------------------------------------------------------
# Tetrahedron quadrature
# ---------------------------------------------------------------------------

def tet_quad_rule_degree3() -> Tuple[Array, Array]:
    """
    5-point degree-3 quadrature rule on the reference tetrahedron.

    The reference tetrahedron has vertices
        (0,0,0), (1,0,0), (0,1,0), (0,0,1).

    Barycentric coordinates (λ₁, λ₂, λ₃, λ₄) with λ₁+λ₂+λ₃+λ₄=1.
    Weights sum to 1/6 (volume of the reference tetrahedron).

    Exact for polynomials of degree ≤ 3.

    Returns
    -------
    bary : ndarray of shape (5, 4)
        Barycentric coordinates.
    w : ndarray of shape (5,)
        Quadrature weights.
    """
    # Centroid point
    c0 = np.array([0.25, 0.25, 0.25, 0.25])
    w0 = -4.0 / 5.0 * (1.0 / 6.0)

    # Four symmetric points of the form (a, b, b, b)
    a = 0.5
    b = (1.0 - a) / 3.0  # = 1/6
    c1 = np.array([a, b, b, b])
    c2 = np.array([b, a, b, b])
    c3 = np.array([b, b, a, b])
    c4 = np.array([b, b, b, a])
    w1 = 9.0 / 20.0 * (1.0 / 6.0)

    bary = np.array([c0, c1, c2, c3, c4], dtype=float)
    w = np.array([w0, w1, w1, w1, w1], dtype=float)
    return bary, w


# ---------------------------------------------------------------------------
# 3D vector helpers
# ---------------------------------------------------------------------------

def cross3d(u: Array, v: Array) -> Array:
    """
    3D cross product u × v.

    Parameters
    ----------
    u, v : ndarray of shape (3,)

    Returns
    -------
    w : ndarray of shape (3,)
    """
    return np.array([
        u[1] * v[2] - u[2] * v[1],
        u[2] * v[0] - u[0] * v[2],
        u[0] * v[1] - u[1] * v[0],
    ], dtype=float)


def triple_product(u: Array, v: Array, w: Array) -> float:
    """
    Scalar triple product det([u, v, w]) = u · (v × w).

    Parameters
    ----------
    u, v, w : ndarray of shape (3,)

    Returns
    -------
    det : float
    """
    return float(u[0] * (v[1] * w[2] - v[2] * w[1])
                 + u[1] * (v[2] * w[0] - v[0] * w[2])
                 + u[2] * (v[0] * w[1] - v[1] * w[0]))


# ---------------------------------------------------------------------------
# 3D face geometry (polygon in 3D)
# ---------------------------------------------------------------------------

def polygon_face_normal_area(verts: Array) -> Tuple[Array, float, Array]:
    """
    Compute outward normal, area, and centroid of a planar-ish polygon in 3D.

    Uses Newell's method for robustness with slightly non-planar faces.

    Parameters
    ----------
    verts : ndarray of shape (nv, 3)
        Face vertex coordinates (CCW order looking from outside).

    Returns
    -------
    normal : ndarray of shape (3,)
        Unit normal vector.
    area : float
        Face area.
    centroid : ndarray of shape (3,)
        Face centroid (average of vertices).
    """
    nv = len(verts)
    n = np.zeros(3, dtype=float)
    for i in range(nv):
        j = (i + 1) % nv
        n[0] += (verts[i, 1] - verts[j, 1]) * (verts[i, 2] + verts[j, 2])
        n[1] += (verts[i, 2] - verts[j, 2]) * (verts[i, 0] + verts[j, 0])
        n[2] += (verts[i, 0] - verts[j, 0]) * (verts[i, 1] + verts[j, 1])
    area = 0.5 * float(np.linalg.norm(n))
    if area < 1e-16:
        return np.array([0.0, 0.0, 1.0]), 0.0, np.mean(verts, axis=0)
    normal = n / (2.0 * area)
    centroid = np.mean(verts, axis=0)
    return normal, area, centroid


def integral_face(
    fun: Callable[[Array], Array],
    verts: Array,
    normal: Array,
    centroid: Array,
) -> Array:
    """
    Integrate a vectorised function over a polygonal face in 3D.

    The face is triangulated from its centroid.  Each sub-triangle is
    mapped to 3D and integrated with the 2D degree-5 Dunavant rule.

    Parameters
    ----------
    fun : callable
        Function f(points) → values where points has shape (nq, 3).
    verts : ndarray of shape (nv, 3)
        Face vertex coordinates (CCW).
    normal : ndarray of shape (3,)
        Unit face normal (unused in integration, kept for interface).
    centroid : ndarray of shape (3,)
        Face centroid.

    Returns
    -------
    integral : ndarray
    """
    bary, w = tri_quad_rule_degree5()
    nv = len(verts)
    out = None
    for i in range(nv):
        a = centroid
        b = verts[i]
        d = verts[(i + 1) % nv]
        # Compute area of 3D triangle via cross product
        v1 = b - a
        v2 = d - a
        cp = cross3d(v1, v2)
        detJ = float(np.linalg.norm(cp))
        if detJ < 1e-16:
            continue
        # Map quadrature points from barycentric to 3D
        pts = (bary[:, [0]] * a.reshape(1, 3)
               + bary[:, [1]] * b.reshape(1, 3)
               + bary[:, [2]] * d.reshape(1, 3))
        vals = np.asarray(fun(pts), dtype=float)
        if vals.ndim == 0:
            vals = vals.reshape(1, 1)
        elif vals.ndim == 1:
            if vals.shape[0] == len(w):
                vals = vals.reshape(-1, 1)
            else:
                vals = vals.reshape(1, -1)
        contrib = detJ * np.tensordot(w, vals, axes=(0, 0))
        out = contrib if out is None else out + contrib
    if out is None:
        # Degenerate face
        return np.asarray(0.0)
    return np.asarray(out).squeeze()


def face_local_coords(
    pts: Array,
    face_centroid: Array,
    face_t1: Array,
    face_t2: Array,
    h_face: float,
) -> Tuple[Array, Array]:
    """
    Compute scaled local coordinates (ξ, η) on a face.

    ξ = (p - c) · t̂₁ / h,  η = (p - c) · t̂₂ / h

    Parameters
    ----------
    pts : ndarray of shape (n, 3)
        Points on the face.
    face_centroid : ndarray of shape (3,)
    face_t1, face_t2 : ndarray of shape (3,)
        Tangent direction vectors.
    h_face : float
        Face diameter for scaling.

    Returns
    -------
    xi : ndarray of shape (n,)
    eta : ndarray of shape (n,)
    """
    pts = np.atleast_2d(pts)
    diff = pts - face_centroid.reshape(1, 3)
    t1_norm = float(np.linalg.norm(face_t1))
    t2_norm = float(np.linalg.norm(face_t2))
    if t1_norm < 1e-16 and t2_norm < 1e-16:
        return np.zeros(pts.shape[0]), np.zeros(pts.shape[0])
    xi = np.zeros(pts.shape[0])
    eta = np.zeros(pts.shape[0])
    if t1_norm > 1e-16:
        xi = diff @ (face_t1 / t1_norm) / max(h_face, 1e-16)
    if t2_norm > 1e-16:
        eta = diff @ (face_t2 / t2_norm) / max(h_face, 1e-16)
    return xi, eta


# ---------------------------------------------------------------------------
# Polyhedron geometry
# ---------------------------------------------------------------------------

def polyhedron_volume_centroid(
    verts: Array,
    faces: List[Array],
) -> Tuple[float, Array]:
    """
    Volume and centroid of a polyhedron.

    Uses centroid-based tetrahedralization: centroid → each face →
    triangulated face → sub-tetrahedron.  Sums signed volumes.

    Parameters
    ----------
    verts : ndarray of shape (NV, 3)
        All vertex coordinates of the polyhedron.
    faces : list of ndarray
        Each entry is a face: (nf_i, 3) vertex coordinates, CCW from outside.

    Returns
    -------
    volume : float
        Signed volume (positive for CCW/outward-normals convention).
    centroid : ndarray of shape (3,)
        Volume-weighted centroid.
    """
    c0 = np.mean(verts, axis=0)  # interior point
    total_vol = 0.0
    total_c = np.zeros(3, dtype=float)
    for face_verts in faces:
        fv = np.asarray(face_verts, dtype=float)
        if fv.shape[0] < 3:
            continue
        fc = np.mean(fv, axis=0)
        nfv = len(fv)
        for i in range(nfv):
            a = fc
            b = fv[i]
            d = fv[(i + 1) % nfv]
            # Tetrahedron: c0, a, b, d
            v1 = a - c0
            v2 = b - c0
            v3 = d - c0
            vol_tet = triple_product(v1, v2, v3) / 6.0
            c_tet = 0.25 * (c0 + a + b + d)
            total_vol += vol_tet
            total_c += vol_tet * c_tet
    if abs(total_vol) < 1e-16:
        return 0.0, c0
    return total_vol, total_c / total_vol


def polyhedron_diameter(verts: Array) -> float:
    """Maximum pairwise distance among polyhedron vertices (3D)."""
    # Vectorized: compute all pairwise squared distances using broadcasting
    diff = verts[:, None, :] - verts[None, :, :]
    d2 = np.max(np.sum(diff * diff, axis=2))
    return math.sqrt(d2)


def _polygon_diameter_fast(verts: Array) -> float:
    """Maximum pairwise distance among polygon vertices (2D/3D) — fast version."""
    diff = verts[:, None, :] - verts[None, :, :]
    d2 = np.max(np.sum(diff * diff, axis=2))
    return math.sqrt(d2)


# ---------------------------------------------------------------------------
# Polyhedron integration
# ---------------------------------------------------------------------------

def integral_polyhedron(
    fun: Callable[[Array], Array],
    verts: Array,
    faces: List[Array],
) -> Array:
    """
    Integrate a vectorised function over a polyhedron.

    Uses centroid-based tetrahedralization: centroid → face centroid →
    face-triangle → tetrahedron.  Each sub-tet uses degree-3 quadrature.

    Parameters
    ----------
    fun : callable
        Function f(points) → values where points has shape (n, 3).
    verts : ndarray of shape (NV, 3)
    faces : list of ndarray of shape (nf_i, 3)
        Face vertex coordinates, CCW from outside.

    Returns
    -------
    integral : ndarray
    """
    c0 = np.mean(verts, axis=0)  # interior point
    bary, w = tet_quad_rule_degree3()
    out = None
    for face_verts in faces:
        fv = np.asarray(face_verts, dtype=float)
        if fv.shape[0] < 3:
            continue
        fc = np.mean(fv, axis=0)
        nfv = len(fv)
        for i in range(nfv):
            a = fc
            b = fv[i]
            d = fv[(i + 1) % nfv]
            v1 = a - c0
            v2 = b - c0
            v3 = d - c0
            detJ = abs(triple_product(v1, v2, v3))
            if detJ < 1e-16:
                continue
            # Map quadrature points from barycentric to 3D
            pts = (bary[:, [0]] * c0.reshape(1, 3)
                   + bary[:, [1]] * a.reshape(1, 3)
                   + bary[:, [2]] * b.reshape(1, 3)
                   + bary[:, [3]] * d.reshape(1, 3))
            vals = np.asarray(fun(pts), dtype=float)
            if vals.ndim == 0:
                vals = vals.reshape(1, 1)
            elif vals.ndim == 1:
                if vals.shape[0] == len(w):
                    vals = vals.reshape(-1, 1)
                else:
                    vals = vals.reshape(1, -1)
            contrib = detJ * np.tensordot(w, vals, axes=(0, 0))
            out = contrib if out is None else out + contrib
    if out is None:
        return np.asarray(0.0)
    return np.asarray(out).squeeze()


# ---------------------------------------------------------------------------
# 3D structured hex mesh generation
# ---------------------------------------------------------------------------

def make_hex_mesh(
    nx: int, ny: int, nz: int, L: float = 1.0
) -> Tuple[Array, List[List[int]], List[List[Array]]]:
    """
    Structured hexahedral mesh on [0, L]³.

    Nodes are numbered with x fastest, then y, then z:
        node(i, j, k) = k * (nx+1) * (ny+1) + j * (nx+1) + i

    Each hex element has 8 vertices in standard order:
        v0=(i,j,k),   v1=(i+1,j,k),   v2=(i+1,j+1,k),   v3=(i,j+1,k),
        v4=(i,j,k+1), v5=(i+1,j,k+1), v6=(i+1,j+1,k+1), v7=(i,j+1,k+1)

    The 6 faces per element (each is a quadrilateral, CCW from outside):
        face -x: [v0, v3, v7, v4]
        face +x: [v1, v5, v6, v2]
        face -y: [v0, v4, v5, v1]
        face +y: [v3, v2, v6, v7]
        face -z: [v0, v1, v2, v3]
        face +z: [v4, v7, v6, v5]

    Parameters
    ----------
    nx : int
        Number of elements in x-direction.
    ny : int
        Number of elements in y-direction.
    nz : int
        Number of elements in z-direction.
    L : float
        Domain size (cube side length).

    Returns
    -------
    node : ndarray of shape ((nx+1)*(ny+1)*(nz+1), 3)
        Node coordinates.
    elem : list of list of int
        Element connectivity (8 vertex indices per hex, CCW-type order).
    faces_of_elem : list of list of ndarray
        For each element, a list of 6 face vertex-coordinate arrays.
        Each face is (4, 3) ndarray, CCW from outside.
    """
    npx, npy, npz = nx + 1, ny + 1, nz + 1

    # Vectorized node generation — much faster than triple loop
    i_idx = np.arange(npx, dtype=float)
    j_idx = np.arange(npy, dtype=float)
    k_idx = np.arange(npz, dtype=float)
    I, J, K = np.meshgrid(i_idx, j_idx, k_idx, indexing='ij')
    node = np.column_stack([
        (L * I / nx).ravel(),
        (L * J / ny).ravel(),
        (L * K / nz).ravel(),
    ])

    def vid(i: int, j: int, k: int) -> int:
        return k * npx * npy + j * npx + i

    elem: List[List[int]] = []
    faces_of_elem: List[List[Array]] = []

    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v0 = vid(i, j, k)
                v1 = vid(i + 1, j, k)
                v2 = vid(i + 1, j + 1, k)
                v3 = vid(i, j + 1, k)
                v4 = vid(i, j, k + 1)
                v5 = vid(i + 1, j, k + 1)
                v6 = vid(i + 1, j + 1, k + 1)
                v7 = vid(i, j + 1, k + 1)

                elem.append([v0, v1, v2, v3, v4, v5, v6, v7])

                # 6 faces, each CCW when viewed from outside the element
                faces = [
                    node[[v0, v3, v7, v4]],  # -x
                    node[[v1, v5, v6, v2]],  # +x
                    node[[v0, v4, v5, v1]],  # -y
                    node[[v3, v2, v6, v7]],  # +y
                    node[[v0, v1, v2, v3]],  # -z
                    node[[v4, v7, v6, v5]],  # +z
                ]
                faces_of_elem.append(faces)

    return node, elem, faces_of_elem


def make_hex_mesh_with_face_idx(
    nx: int, ny: int, nz: int, L: float = 1.0
) -> Tuple[Array, List[List[int]], List[List[Array]], List[List[List[int]]]]:
    """
    Same as make_hex_mesh but also returns face vertex indices for fast
    topology construction (avoids O(NN) coordinate lookups).

    Returns
    -------
    node, elem, faces_of_elem, faces_of_elem_idx
        faces_of_elem_idx[i][j] = list of vertex indices for face j of element i.
    """
    npx, npy, npz = nx + 1, ny + 1, nz + 1

    i_idx = np.arange(npx, dtype=float)
    j_idx = np.arange(npy, dtype=float)
    k_idx = np.arange(npz, dtype=float)
    I, J, K = np.meshgrid(i_idx, j_idx, k_idx, indexing='ij')
    node = np.column_stack([
        (L * I / nx).ravel(),
        (L * J / ny).ravel(),
        (L * K / nz).ravel(),
    ])

    def vid(i: int, j: int, k: int) -> int:
        return k * npx * npy + j * npx + i

    elem: List[List[int]] = []
    faces_of_elem: List[List[Array]] = []
    faces_of_elem_idx: List[List[List[int]]] = []

    for k in range(nz):
        for j in range(ny):
            for i in range(nx):
                v0 = vid(i, j, k)
                v1 = vid(i + 1, j, k)
                v2 = vid(i + 1, j + 1, k)
                v3 = vid(i, j + 1, k)
                v4 = vid(i, j, k + 1)
                v5 = vid(i + 1, j, k + 1)
                v6 = vid(i + 1, j + 1, k + 1)
                v7 = vid(i, j + 1, k + 1)

                elem.append([v0, v1, v2, v3, v4, v5, v6, v7])

                face_vi = [
                    [v0, v3, v7, v4],  # -x
                    [v1, v5, v6, v2],  # +x
                    [v0, v4, v5, v1],  # -y
                    [v3, v2, v6, v7],  # +y
                    [v0, v1, v2, v3],  # -z
                    [v4, v7, v6, v5],  # +z
                ]
                faces_of_elem_idx.append(face_vi)
                faces_of_elem.append([node[vi] for vi in face_vi])

    return node, elem, faces_of_elem, faces_of_elem_idx


# ---------------------------------------------------------------------------
# 3D mesh data
# ---------------------------------------------------------------------------

@dataclass
class MeshData3D:
    """
    Polyhedron mesh data for 3D VEM computations.

    Attributes
    ----------
    node : ndarray of shape (NN, 3)
        Node coordinates.
    elem : list of list of int
        Element connectivity (vertex indices for each polyhedron).
    face : ndarray of shape (NFglobal, 4)
        Global face vertex indices (sorted for fast lookup), padded with -1
        for non-quad faces. Actual number of vertices per face varies.
    face_nv : ndarray of shape (NFglobal,)
        Number of vertices per face.
    elem2face : list of list of int
        For each element, list of its global face indices.
    face2elem : list of list of int
        For each face, list of adjacent element indices (1 or 2).
    bd_face_idx : ndarray of int
        Indices of boundary faces (adjacent to exactly one element).
    centroid : ndarray of shape (NT, 3)
        Element centroids.
    volume : ndarray of shape (NT,)
        Element volumes.
    diameter : ndarray of shape (NT,)
        Element diameters.
    face_centroid : ndarray of shape (NFglobal, 3)
        Face centroids.
    face_normal : ndarray of shape (NFglobal, 3)
        Unit face normals (pointing from elem[0] to elem[1] or outward on bdry).
    face_area : ndarray of shape (NFglobal,)
        Face areas.
    face_diameter : ndarray of shape (NFglobal,)
        Face diameters.
    faces_of_elem : list of list of ndarray
        For each element, list of face vertex coordinates (nf_i, 3).
    face_tangents : ndarray of shape (NFglobal, 2, 3)
        Two tangent direction vectors per face (for face local coords).
    """

    node: Array
    elem: List[List[int]]
    face: Array             # for quads: (NF, 4) sorted; padded -1 for non-quad
    face_nv: Array           # (NF,) actual number of vertices
    elem2face: List[List[int]]
    face2elem: List[List[int]]
    bd_face_idx: Array
    centroid: Array
    volume: Array
    diameter: Array
    face_centroid: Array
    face_normal: Array
    face_area: Array
    face_diameter: Array
    faces_of_elem: List[List[Array]]
    face_tangents: Array


def build_mesh_data_3d(
    node: Array,
    elem: List[List[int]],
    faces_of_elem: List[List[Array]],
    faces_of_elem_idx: Optional[List[List[List[int]]]] = None,
) -> MeshData3D:
    """
    Build complete MeshData3D from raw node, element, and face arrays.

    Constructs global face topology, computes geometric quantities
    (centroid, volume, diameter) for elements, and face properties.

    Parameters
    ----------
    node : ndarray of shape (NN, 3)
        Node coordinates.
    elem : list of list of int
        Element connectivity.
    faces_of_elem : list of list of ndarray
        For each element, a list of face vertex coordinates (each (nf_i, 3)).
    faces_of_elem_idx : list of list of list of int, optional
        For each element, face vertex indices. If provided, avoids O(NN)
        coordinate lookups (critical for n >= 16).

    Returns
    -------
    MeshData3D
    """
    node = np.asarray(node, dtype=float)
    NT = len(elem)

    # Compute element geometry
    centroids = np.zeros((NT, 3), dtype=float)
    volumes = np.zeros(NT, dtype=float)
    diameters = np.zeros(NT, dtype=float)
    for iel in range(NT):
        ids = elem[iel]
        verts = node[ids]
        vol, cent = polyhedron_volume_centroid(verts, faces_of_elem[iel])
        volumes[iel] = abs(vol)
        centroids[iel] = cent
        diameters[iel] = polyhedron_diameter(verts)

    # Build global face topology
    face_dict: Dict[Tuple[int, ...], int] = {}
    elem2face: List[List[int]] = []
    face2elem: List[List[int]] = []
    face_vertices: List[Tuple[int, ...]] = []
    face_normal_list: List[Array] = []
    face_centroid_list: List[Array] = []
    face_area_list: List[float] = []
    face_diameter_list: List[float] = []
    face_tangent_list: List[Array] = []
    face_nv_list: List[int] = []

    _have_idx = faces_of_elem_idx is not None

    for iel, ids in enumerate(elem):
        loc_faces = []
        fvs = faces_of_elem[iel]
        for j_face, face_verts in enumerate(fvs):
            fv = np.asarray(face_verts, dtype=float)

            if _have_idx:
                # Fast path: use pre-computed vertex indices
                fv_idx = faces_of_elem_idx[iel][j_face]
            else:
                # Slow fallback: coordinate lookup (kept for backward compat)
                fv_idx = []
                for pt in fv:
                    dist = np.sum((node - pt.reshape(1, 3)) ** 2, axis=1)
                    idx_match = int(np.argmin(dist))
                    fv_idx.append(idx_match)

            key = tuple(sorted(fv_idx))
            if key not in face_dict:
                face_dict[key] = len(face_vertices)
                face_vertices.append(key)
                face_nv_list.append(len(key))
                face2elem.append([])
                nrm, area, fcent = polygon_face_normal_area(fv)
                face_normal_list.append(nrm)
                face_centroid_list.append(fcent)
                face_area_list.append(area)
                face_diameter_list.append(_polygon_diameter_fast(fv))
                # Compute face tangents
                fv_centered = fv - fcent.reshape(1, 3)
                try:
                    _, _, vt = np.linalg.svd(fv_centered, full_matrices=False)
                    t1 = vt[0] if vt.shape[0] >= 1 else np.array([1.0, 0.0, 0.0])
                    t2 = vt[1] if vt.shape[0] >= 2 else cross3d(nrm, t1)
                    t2 = t2 - np.dot(t2, nrm) * nrm
                    t2_norm = float(np.linalg.norm(t2))
                    if t2_norm > 1e-14:
                        t2 = t2 / t2_norm
                    else:
                        t2 = cross3d(nrm, t1)
                        t2 = t2 / max(float(np.linalg.norm(t2)), 1e-14)
                except np.linalg.LinAlgError:
                    t1 = np.array([1.0, 0.0, 0.0])
                    t2 = np.array([0.0, 1.0, 0.0])
                face_tangent_list.append(np.array([t1, t2]))
            fid = face_dict[key]
            loc_faces.append(fid)
            face2elem[fid].append(iel)
        elem2face.append(loc_faces)

    NF = len(face_vertices)
    max_nv = max(face_nv_list) if face_nv_list else 4
    face_arr = np.full((NF, max_nv), -1, dtype=int)
    for i, fv in enumerate(face_vertices):
        face_arr[i, :len(fv)] = list(fv)

    bd = np.array([i for i, cells in enumerate(face2elem) if len(cells) == 1], dtype=int)

    # Adjust face normals to point outward for boundary faces
    for fid in bd:
        owner = face2elem[fid][0]
        ecent = centroids[owner]
        fcent = face_centroid_list[fid]
        outward = fcent - ecent
        if np.dot(face_normal_list[fid], outward) < 0:
            face_normal_list[fid] = -face_normal_list[fid]

    return MeshData3D(
        node=node,
        elem=elem,
        face=face_arr,
        face_nv=np.array(face_nv_list, dtype=int),
        elem2face=elem2face,
        face2elem=face2elem,
        bd_face_idx=bd,
        centroid=centroids,
        volume=volumes,
        diameter=diameters,
        face_centroid=np.array(face_centroid_list, dtype=float),
        face_normal=np.array(face_normal_list, dtype=float),
        face_area=np.array(face_area_list, dtype=float),
        face_diameter=np.array(face_diameter_list, dtype=float),
        faces_of_elem=faces_of_elem,
        face_tangents=np.array(face_tangent_list, dtype=float),
    )
