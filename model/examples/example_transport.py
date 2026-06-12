"""
Transport demonstration: characteristic tracing + VEM diffusion.

Solves advection-diffusion transport on [0,1]^2 using mVEM Darcy velocity
and scalar VEM concentration solver.  Demonstrates the full DCM pipeline.

Usage:
    python -m model.examples.example_transport
"""

from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from model.fem.vem_core import make_quad_mesh, build_mesh_data
from model.fem.mvem_solver import (
    ProblemData,
    solve_darcy_mixed_vem,
)
from model.fem.vem_concentration import (
    assemble_scalar_vem,
    solve_transport_characteristic_vem,
    concentration_error,
)


def _constant_flow_problem():
    """Simple constant diagonal permeability, zero source."""
    K = np.array([[1.0, 0.0], [0.0, 1.0]])
    K_inv = np.eye(2)

    def K_fun(pts):
        pts = np.atleast_2d(pts)
        return np.broadcast_to(K, (pts.shape[0], 2, 2)).copy()

    def K_inv_fun(pts):
        pts = np.atleast_2d(pts)
        return np.broadcast_to(K_inv, (pts.shape[0], 2, 2)).copy()

    def div_u(pts):
        return np.zeros(np.atleast_2d(pts).shape[0])

    def g_f(pts):
        return np.zeros((np.atleast_2d(pts).shape[0], 2))

    def boundary_flux(pts):
        pts = np.atleast_2d(pts)
        out = np.zeros(pts.shape[0])
        tol = 1e-12
        out[np.abs(pts[:, 0]) <= tol] = -1.0
        out[np.abs(pts[:, 0] - 1.0) <= tol] = 1.0
        return out

    def c_initial(pts):
        pts = np.atleast_2d(pts)
        x = pts[:, 0]
        return 0.02 * np.exp(-((x - 0.08) / 0.06) ** 2)

    def c_inlet(pts, t):
        pts = np.atleast_2d(pts)
        y = pts[:, 1]
        return np.exp(-((y - 0.5) / 0.075) ** 2)

    def c_source(pts, t):
        return np.zeros(np.atleast_2d(pts).shape[0])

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
        phi=1.0,
        d_m=2e-4,
        L=1.0,
    )


def main():
    print("=" * 60)
    print("  Transport Demo (characteristic + VEM)")
    print("=" * 60)

    pde = _constant_flow_problem()

    # Darcy solve
    n = 32
    node, elem = make_quad_mesh(n, n, L=1.0)
    mesh = build_mesh_data(node, elem)
    print(f"Mesh: {n}×{n} → {len(mesh.elem)} elements, {len(mesh.node)} nodes")

    print("Solving Darcy flow ...")
    darcy = solve_darcy_mixed_vem(mesh, pde, verbose=False)

    # Transport solve
    T_end = 0.4
    print(f"Solving transport (T = {T_end}) ...")
    trans = solve_transport_characteristic_vem(
        mesh, pde, darcy, T_end=T_end, dt_cfl=0.4,
    )

    print(f"  dt = {trans['dt']:.6f}, steps = {trans['nsteps']}")
    print(f"  max |u| = {trans['umax']:.6e}")
    print(f"  C range: [{trans['C'].min():.4f}, {trans['C'].max():.4f}]")

    # Integrate total mass
    scalar = assemble_scalar_vem(mesh, pde.d_m)
    total_mass = float(np.sum(scalar.M.diagonal() * trans["C"]))
    print(f"  Total mass = {total_mass:.6f}")

    print("\nTransport demo complete.")


if __name__ == "__main__":
    main()
