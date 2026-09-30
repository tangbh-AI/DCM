"""Geometry only; no PDE assumptions and no replacement of polygons by FEM cells."""
import numpy as np
from scipy.optimize import linprog


def cross(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def moments(p):
    q = np.roll(p, -1, axis=0)
    z = cross(p, q)
    area = z.sum() / 2
    if area == 0:
        return 0., p.mean(axis=0)
    return area, ((p + q) * z[:, None]).sum(axis=0) / (6 * area)


def kernel_point(p, centroid):
    edges = np.roll(p, -1, axis=0) - p
    normals = np.column_stack((edges[:, 1], -edges[:, 0]))
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    rhs = (normals * p).sum(axis=1)
    if np.min(rhs - normals @ centroid) > 1e-10 * np.ptp(p, axis=0).max():
        return centroid
    fit = linprog([0., 0., -1.], A_ub=np.column_stack((normals, np.ones(len(p)))),
                  b_ub=rhs, bounds=[(None, None), (None, None), (0, None)], method="highs")
    if not fit.success or fit.x[2] <= 1e-12 * np.ptp(p, axis=0).max():
        raise ValueError("Polygon must have a strictly interior star-shaped kernel")
    return fit.x[:2]


def assert_simple(p):
    """Reject nonadjacent crossing/touching edges, keeping shared collinear vertices."""
    n = len(p)
    scale = np.ptp(p, axis=0).max()
    tol = 1e-13 * scale**2
    for i in range(n):
        a, b = p[i], p[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            c, d = p[j], p[(j + 1) % n]
            s = np.array([cross(b-a, c-a), cross(b-a, d-a), cross(d-c, a-c), cross(d-c, b-c)])
            if (s[0]*s[1] <= tol**2 and s[2]*s[3] <= tol**2
                    and np.all(np.maximum(np.minimum(a,b), np.minimum(c,d)) <=
                               np.minimum(np.maximum(a,b), np.maximum(c,d)) + 1e-13*scale)):
                raise ValueError("Self-intersecting or touching polygon")


def clip_halfplane(p, normal, bound):
    out = []
    for a, b in zip(p, np.roll(p, -1, axis=0)):
        da, db = a @ normal - bound, b @ normal - bound
        ina, inb = da <= 1e-12, db <= 1e-12
        if ina:
            out.append(a)
        if ina != inb:
            out.append(a + da / (da - db) * (b-a))
    return np.asarray(out)
