"""
Darcy flow solvers using Finite Difference Method (FDM).

Solves the anisotropic Darcy equation:
    u = -(K/mu) * grad(p) + f
    div(u) = g

on a structured 2D grid using a 5-point finite difference stencil.
"""

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from typing import Tuple, Optional


def solve_darcy_fdm(
    X: np.ndarray,
    Y: np.ndarray,
    h: float,
    kappa_x: float = 1.0,
    kappa_y: float = 1.0,
    mu: float = 1.0,
    p_exact_fn: callable = None,
    rhs_fn: callable = None,
    f_u_fn: callable = None,
    f_v_fn: callable = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Solve Darcy flow using Finite Difference Method.

    Solves:
        -div((K/mu) grad p) = -div(f) + g
        u = -(kappa_x/mu) * dp/dx + f_u
        v = -(kappa_y/mu) * dp/dy + f_v

    Args:
        X, Y: 2D meshgrid arrays (indexing='ij')
        h: Grid spacing
        kappa_x, kappa_y: Permeability tensor diagonal components
        mu: Fluid viscosity
        p_exact_fn: Exact pressure function p(x, y) for Dirichlet BC
        rhs_fn: Right-hand side function for pressure equation
        f_u_fn: Source term for u-velocity
        f_v_fn: Source term for v-velocity

    Returns:
        Tuple of (p_grid, u_grid, v_grid) as 2D numpy arrays
    """
    N = X.shape[0]
    size = N * N

    A_p = lil_matrix((size, size), dtype=np.float64)
    b_p = np.zeros(size, dtype=np.float64)

    ax = kappa_x / mu
    ay = kappa_y / mu

    for i in range(N):
        for j in range(N):
            row = i * N + j
            if i == 0 or i == N - 1 or j == 0 or j == N - 1:
                # Dirichlet boundary
                A_p[row, row] = 1.0
                if p_exact_fn is not None:
                    b_p[row] = p_exact_fn(X[i, j], Y[i, j])
            else:
                A_p[row, row] = -2.0 * ax / h**2 - 2.0 * ay / h**2
                A_p[row, row - N] = ax / h**2
                A_p[row, row + N] = ax / h**2
                A_p[row, row - 1] = ay / h**2
                A_p[row, row + 1] = ay / h**2
                if rhs_fn is not None:
                    b_p[row] = rhs_fn(X[i, j], Y[i, j])

    A_p = A_p.tocsr()
    p_flat = spsolve(A_p, b_p)
    p_grid = p_flat.reshape((N, N))

    # Compute pressure gradients
    dp_dx = np.zeros((N, N))
    dp_dy = np.zeros((N, N))
    dp_dx[1:-1, :] = (p_grid[2:, :] - p_grid[:-2, :]) / (2 * h)
    dp_dy[:, 1:-1] = (p_grid[:, 2:] - p_grid[:, :-2]) / (2 * h)
    dp_dx[0, :] = (p_grid[1, :] - p_grid[0, :]) / h
    dp_dx[-1, :] = (p_grid[-1, :] - p_grid[-2, :]) / h
    dp_dy[:, 0] = (p_grid[:, 1] - p_grid[:, 0]) / h
    dp_dy[:, -1] = (p_grid[:, -1] - p_grid[:, -2]) / h

    # Compute velocity from Darcy's law
    u_grid = -ax * dp_dx
    v_grid = -ay * dp_dy

    if f_u_fn is not None:
        u_grid += f_u_fn(X, Y)
    if f_v_fn is not None:
        v_grid += f_v_fn(X, Y)

    return p_grid, u_grid, v_grid


class DarcyFDMFlowSolver:
    """
    FDM-based Darcy flow solver for 2D structured grids.

    Encapsulates grid setup, matrix assembly, and velocity field computation.
    """

    def __init__(
        self,
        L: float = 2.0,
        N: int = 128,
        kappa_x: float = 1.0,
        kappa_y: float = 1.0,
        mu: float = 1.0,
    ):
        """
        Initialize Darcy solver.

        Args:
            L: Domain size [0, L] x [0, L]
            N: Number of grid points per direction
            kappa_x, kappa_y: Permeability tensor components
            mu: Fluid viscosity
        """
        self.L = L
        self.N = N
        self.h = L / (N - 1)
        self.kappa_x = kappa_x
        self.kappa_y = kappa_y
        self.mu = mu

        x = np.linspace(0, L, N)
        y = np.linspace(0, L, N)
        self.X, self.Y = np.meshgrid(x, y, indexing='ij')

    def solve(
        self,
        p_exact_fn: callable = None,
        rhs_fn: callable = None,
        f_u_fn: callable = None,
        f_v_fn: callable = None,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Solve Darcy flow.

        Returns:
            Tuple of (p_grid, u_grid, v_grid)
        """
        return solve_darcy_fdm(
            self.X, self.Y, self.h,
            kappa_x=self.kappa_x, kappa_y=self.kappa_y, mu=self.mu,
            p_exact_fn=p_exact_fn, rhs_fn=rhs_fn,
            f_u_fn=f_u_fn, f_v_fn=f_v_fn,
        )

    def compute_error(
        self,
        p_grid: np.ndarray,
        u_grid: np.ndarray,
        v_grid: np.ndarray,
        p_exact_fn: callable,
        u_exact_fn: callable,
        v_exact_fn: callable,
    ) -> dict:
        """
        Compute error metrics for pressure and velocity.

        Returns:
            Dictionary with pressure_rel_l2 and velocity_rel_l2
        """
        p_exact = p_exact_fn(self.X, self.Y)
        u_exact = u_exact_fn(self.X, self.Y)
        v_exact = v_exact_fn(self.X, self.Y)

        p_rel_l2 = (
            np.linalg.norm(p_grid - p_exact) / np.linalg.norm(p_exact)
        )
        vel_rel_l2 = (
            np.sqrt(
                np.linalg.norm(u_grid - u_exact) ** 2
                + np.linalg.norm(v_grid - v_exact) ** 2
            )
            / np.sqrt(
                np.linalg.norm(u_exact) ** 2 + np.linalg.norm(v_exact) ** 2
            )
        )
        return {
            'pressure_rel_l2': float(p_rel_l2),
            'velocity_rel_l2': float(vel_rel_l2),
        }
