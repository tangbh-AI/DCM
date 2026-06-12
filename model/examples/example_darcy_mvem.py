"""
Darcy flow demonstration using pure-Python mixed VEM (mVEM).

Solves a manufactured Darcy problem on the unit square with constant
full permeability tensor K = [[4,2],[2,4]] and exact solution.

Usage:
    python -m model.examples.example_darcy_mvem
"""

from __future__ import annotations

import os
import sys
import numpy as np

# Ensure the parent DCM directory is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from model.fem.vem_core import make_quad_mesh, build_mesh_data
from model.fem.mvem_solver import (
    ProblemData,
    solve_darcy_mixed_vem,
)
from model.fem.vem_concentration import darcy_errors


def _default_problem():
    """Constant anisotropic permeability manufactured solution."""
    K = np.array([[4.0, 2.0], [2.0, 4.0]])
    K_inv = np.linalg.inv(K)

    def K_fun(pts):
        pts = np.atleast_2d(pts)
        return np.broadcast_to(K, (pts.shape[0], 2, 2)).copy()

    def K_inv_fun(pts):
        pts = np.atleast_2d(pts)
        return np.broadcast_to(K_inv, (pts.shape[0], 2, 2)).copy()

    def u_exact(pts):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return np.column_stack([np.sin(x) * np.cos(y),
                                np.cos(x) * np.sin(y)])

    def p_exact(pts):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return x ** 2 - y ** 2

    def div_u(pts):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return 2.0 * np.cos(x) * np.cos(y)

    def g_f(pts):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        u_vals = u_exact(pts)
        gradp = np.column_stack([2.0 * x, -2.0 * y])
        return u_vals @ K_inv.T + gradp

    def boundary_flux(pts):
        pts = np.atleast_2d(pts)
        u_vals = u_exact(pts)
        x = pts[:, 0]
        out = np.zeros(pts.shape[0])
        tol = 1e-12
        on_left = np.abs(x) <= tol
        on_right = np.abs(x - 1.0) <= tol
        on_bot = np.abs(pts[:, 1]) <= tol
        on_top = np.abs(pts[:, 1] - 1.0) <= tol
        out[on_left] = -u_vals[on_left, 0]
        out[on_right] = u_vals[on_right, 0]
        out[on_bot] = -u_vals[on_bot, 1]
        out[on_top] = u_vals[on_top, 1]
        return out

    pde = ProblemData(
        K_fun=K_fun,
        K_inv_fun=K_inv_fun,
        div_u=div_u,
        g_f=g_f,
        boundary_flux=boundary_flux,
        c_initial=lambda pts: np.zeros(pts.shape[0]),
        c_inlet=lambda pts, t: np.zeros(pts.shape[0]),
        c_source=lambda pts, t: np.zeros(pts.shape[0]),
    )
    # Attach exact solutions for error checking
    pde.u_exact = u_exact
    pde.p_exact = p_exact
    return pde


def main():
    print("=" * 60)
    print("  Darcy mVEM Solver Demo")
    print("=" * 60)

    pde = _default_problem()

    for n in [16, 32]:
        node, elem = make_quad_mesh(n, n, L=1.0)
        mesh = build_mesh_data(node, elem)

        print(f"\nMesh: {n}×{n} → {len(mesh.elem)} quad elements, "
              f"{len(mesh.edge)} edges")

        result = solve_darcy_mixed_vem(mesh, pde, verbose=False)
        errs = darcy_errors(mesh, pde, result)

        h = 1.0 / n
        u_l2 = errs.get("u_L2_cell", float("nan"))
        p_l2 = errs.get("p_L2_cell", float("nan"))
        print(f"  h = {h:.4f}  |  u_L^2 = {u_l2:.4e}  |  p_L^2 = {p_l2:.4e}")

    print("\nDarcy mVEM solver demo complete.")


if __name__ == "__main__":
    main()
