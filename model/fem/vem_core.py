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
