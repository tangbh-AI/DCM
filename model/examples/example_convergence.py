"""
Convergence test for mVEM Darcy + VEM transport.

Runs the exact-solution manufactured problem on a sequence of meshes
(8×8, 16×16, 32×32, 64×64) and reports L^2 error decay rates.

Usage:
    python -m model.examples.example_convergence
"""

from __future__ import annotations

import os
import sys
import math
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from model.fem.vem_core import make_quad_mesh, build_mesh_data
from model.fem.mvem_solver import (
    ProblemData,
    solve_darcy_mixed_vem,
)
from model.fem.vem_concentration import (
    assemble_scalar_vem,
    darcy_errors,
    concentration_error,
)


def _exact_problem():
    """Manufactured Darcy + transport problem with exact solution."""
    K = np.array([[4.0, 2.0], [2.0, 4.0]])
    K_inv = np.linalg.inv(K)
    amp = 0.25
    d_m = 1e-2
    phi = 1.0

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
        x = pts[:, 0]; y = pts[:, 1]
        out = np.zeros(pts.shape[0])
        tol = 1e-12
        out[np.abs(x) <= tol] = -u_vals[np.abs(x) <= tol, 0]
        out[np.abs(x - 1.0) <= tol] = u_vals[np.abs(x - 1.0) <= tol, 0]
        out[np.abs(y) <= tol] = -u_vals[np.abs(y) <= tol, 1]
        out[np.abs(y - 1.0) <= tol] = u_vals[np.abs(y - 1.0) <= tol, 1]
        return out

    def c_exact(pts, t):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 + amp * np.exp(-t) * np.cos(np.pi * x) * np.cos(np.pi * y)

    def grad_c(pts, t):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        a = amp * np.exp(-t)
        return np.column_stack([
            -a * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y),
            -a * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y),
        ])

    def c_source(pts, t):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        a = amp * np.exp(-t)
        coscos = np.cos(np.pi * x) * np.cos(np.pi * y)
        c_t = -a * coscos
        lap = -2.0 * np.pi ** 2 * a * coscos
        adv = np.sum(u_exact(pts) * grad_c(pts, t), axis=1)
        return phi * c_t + adv - d_m * lap

    def c_initial(pts):
        return c_exact(pts, 0.0)

    pde = ProblemData(
        K_fun=K_fun,
        K_inv_fun=K_inv_fun,
        div_u=div_u,
        g_f=g_f,
        boundary_flux=boundary_flux,
        c_initial=c_initial,
        c_inlet=lambda pts, t: c_exact(pts, t),
        c_source=c_source,
        source_is_zero=False,
        phi=phi,
        d_m=d_m,
        L=1.0,
    )
    pde.u_exact = u_exact
    pde.p_exact = p_exact
    pde.c_exact = c_exact
    return pde


def _transport_exact_solve(mesh, pde, darcy, T_end=0.05):
    """Solve transport with exact-solution test using VEM."""
    from model.fem.vem_concentration import (
        assemble_scalar_vem,
        nodal_interpolator,
        assemble_scalar_load,
    )
    from model.fem.mvem_solver import (
        projected_velocity_at_cell_centers,
        cell_center_sampler,
        departure_points_rk4,
    )
    from scipy.sparse.linalg import spsolve

    scalar = assemble_scalar_vem(mesh, pde.d_m)
    h = math.sqrt(np.mean(mesh.area))
    dt_factor = 0.2
    dt0 = dt_factor * h * h
    nsteps = max(1, int(math.ceil(T_end / dt0)))
    dt = T_end / nsteps

    u_cell = projected_velocity_at_cell_centers(darcy)
    vel = cell_center_sampler(mesh, u_cell)
    C = pde.c_exact(mesh.node, 0.0)
    A_mat = pde.phi * scalar.M + dt * scalar.K

    for n in range(1, nsteps + 1):
        t_np1 = n * dt
        dep = departure_points_rk4(mesh.node, vel, dt, pde.phi)
        C_old = nodal_interpolator(mesh.node, C)(dep)
        F = assemble_scalar_load(
            mesh, lambda pts, tt=t_np1: pde.c_source(pts, tt)
        )
        rhs = pde.phi * (scalar.M @ C_old) + dt * F
        C = spsolve(A_mat, rhs)

    Cex = pde.c_exact(mesh.node, T_end)
    return C, Cex, scalar, dt, nsteps


def main():
    print("=" * 60)
    print("  Convergence Test (mVEM Darcy + VEM Transport)")
    print("=" * 60)

    pde = _exact_problem()
    n_list = (8, 16, 32, 64)
    rows = []

    for n in n_list:
        node, elem = make_quad_mesh(n, n, L=1.0)
        mesh = build_mesh_data(node, elem)

        print(f"\nMesh: {n}×{n}")
        darcy = solve_darcy_mixed_vem(mesh, pde, verbose=False)
        derr = darcy_errors(mesh, pde, darcy)

        C, Cex, scalar, dt, nsteps = _transport_exact_solve(
            mesh, pde, darcy, T_end=0.05
        )
        cerr = concentration_error(mesh, scalar, C, Cex)

        h = 1.0 / n
        row = {
            "n": n, "h": h,
            "u_L2": derr["u_L2_cell"],
            "p_L2": derr["p_L2_cell"],
            "C_L2": cerr["C_L2"],
            "C_Linf": cerr["C_Linf"],
        }
        rows.append(row)

        print(f"  h={h:.4f}  u_L^2={derr['u_L2_cell']:.3e}"
              f"  p_L^2={derr['p_L2_cell']:.3e}"
              f"  C_L^2={cerr['C_L2']:.3e}  dt={dt:.5f}")

    # Rate analysis
    print("\n" + "-" * 40)
    print("Convergence rates (estimated):")
    for key in ["u_L2", "p_L2", "C_L2"]:
        vals = [r[key] for r in rows]
        rates = []
        for i in range(len(vals) - 1):
            rate = math.log(vals[i] / vals[i + 1]) / math.log(2)
            rates.append(rate)
        avg = sum(rates) / len(rates)
        print(f"  {key}: rates = {[f'{r:.2f}' for r in rates]}, avg = {avg:.2f}")

    print("\nConvergence test complete.")


if __name__ == "__main__":
    main()
