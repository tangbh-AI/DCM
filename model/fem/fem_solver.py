"""
Finite Element Method (FEM) solver for diffusion problems.

This module provides FEM solvers for elliptic and parabolic PDEs,
particularly for diffusion terms in advection-diffusion problems.
"""

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from typing import Tuple, Optional, Union
import torch


class FEMSolver:
    """
    Finite Element Method solver for 2D diffusion problems.

    Solves problems of the form: M * c + dt * K * c = rhs
    where M is the mass matrix and K is the stiffness matrix.
    """

    def __init__(self, grid_generator, diffusion_coeff: float = 1.0):
        """
        Initialize FEM solver.

        Args:
            grid_generator: GridGenerator instance
            diffusion_coeff: Diffusion coefficient D
        """
        self.grid = grid_generator
        self.D = diffusion_coeff
        self.nx = grid_generator.nx
        self.ny = grid_generator.ny
        self.dx = grid_generator.dx
        self.dy = grid_generator.dy
        self.N = self.nx * self.ny

        # Assemble matrices
        self.M_fem, self.K_fem = self._build_matrices()
        self._update_system_matrix()

    def _build_matrices(self) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
        """
        Build mass and stiffness matrices using bilinear Lagrange elements.

        Returns:
            Tuple of (mass_matrix, stiffness_matrix)
        """
        N = self.N
        M = sp.lil_matrix((N, N))
        K = sp.lil_matrix((N, N))

        # Local element matrices for bilinear quadrilateral elements
        M_loc = (self.dx * self.dy / 36.0) * np.array([
            [4.0, 2.0, 2.0, 1.0],
            [2.0, 4.0, 1.0, 2.0],
            [2.0, 1.0, 4.0, 2.0],
            [1.0, 2.0, 2.0, 4.0]
        ])

        # Stiffness matrix derivatives
        Kx = (self.dy / (6.0 * self.dx)) * np.array([
            [2.0, -2.0, 1.0, -1.0],
            [-2.0, 2.0, -1.0, 1.0],
            [1.0, -1.0, 2.0, -2.0],
            [-1.0, 1.0, -2.0, 2.0]
        ])

        Ky = (self.dx / (6.0 * self.dy)) * np.array([
            [2.0, 1.0, -2.0, -1.0],
            [1.0, 2.0, -1.0, -2.0],
            [-2.0, -1.0, 2.0, 1.0],
            [-1.0, -2.0, 1.0, 2.0]
        ])

        K_loc_base = Kx + Ky

        # Assemble global matrices
        for i in range(self.nx - 1):
            for j in range(self.ny - 1):
                # Element node indices
                idx = [
                    i * self.ny + j,           # Bottom-left
                    (i + 1) * self.ny + j,     # Bottom-right
                    i * self.ny + (j + 1),     # Top-left
                    (i + 1) * self.ny + (j + 1)  # Top-right
                ]

                # Add local contributions to global matrices
                for a in range(4):
                    for b in range(4):
                        M[idx[a], idx[b]] += M_loc[a, b]
                        K[idx[a], idx[b]] += self.D * K_loc_base[a, b]

        return M.tocsr(), K.tocsr()

    def _update_system_matrix(self, dt: Optional[float] = None):
        """
        Update system matrix for time stepping.

        Args:
            dt: Time step (if None, use current dt)
        """
        if dt is None:
            dt = self.dt if hasattr(self, 'dt') else 1.0

        self.A_fem = self.M_fem + dt * self.K_fem

    def solve_step(self, rhs: np.ndarray, dt: Optional[float] = None) -> np.ndarray:
        """
        Solve one time step of the diffusion equation.

        Args:
            rhs: Right-hand side vector
            dt: Time step (if None, use current dt)

        Returns:
            Solution vector
        """
        if dt is not None:
            self._update_system_matrix(dt)

        # Solve linear system
        solution = spla.spsolve(self.A_fem, rhs)
        return solution

    def solve_steady_state(self, rhs: np.ndarray, apply_dirichlet: bool = True) -> np.ndarray:
        """
        Solve steady-state problem: K * u = f.

        Args:
            rhs: Right-hand side vector
            apply_dirichlet: Whether to apply Dirichlet boundary conditions

        Returns:
            Solution vector
        """
        if apply_dirichlet:
            K_mod, rhs_mod = self._apply_dirichlet_bc(self.K_fem, rhs)
        else:
            K_mod, rhs_mod = self.K_fem, rhs

        solution = spla.spsolve(K_mod, rhs_mod)
        return solution

    def _apply_dirichlet_bc(self, K: sp.csr_matrix, rhs: np.ndarray) -> Tuple[sp.csr_matrix, np.ndarray]:
        """
        Apply homogeneous Dirichlet boundary conditions.

        Args:
            K: System matrix
            rhs: Right-hand side vector

        Returns:
            Modified (K, rhs) with boundary conditions applied
        """
        K_mod = K.copy()
        rhs_mod = rhs.copy()

        # Set diagonal entries to 1 and off-diagonal to 0 for boundary nodes
        for i in range(self.nx):
            # Left and right boundaries
            idx_left = i * self.ny
            idx_right = i * self.ny + (self.ny - 1)

            K_mod[idx_left, :] = 0
            K_mod[idx_left, idx_left] = 1
            rhs_mod[idx_left] = 0

            K_mod[idx_right, :] = 0
            K_mod[idx_right, idx_right] = 1
            rhs_mod[idx_right] = 0

        for j in range(1, self.ny - 1):
            # Top and bottom boundaries
            idx_bottom = j
            idx_top = (self.nx - 1) * self.ny + j

            K_mod[idx_bottom, :] = 0
            K_mod[idx_bottom, idx_bottom] = 1
            rhs_mod[idx_bottom] = 0

            K_mod[idx_top, :] = 0
            K_mod[idx_top, idx_top] = 1
            rhs_mod[idx_top] = 0

        return K_mod, rhs_mod

    def set_diffusion_coefficient(self, D: float):
        """
        Update diffusion coefficient and rebuild matrices.

        Args:
            D: New diffusion coefficient
        """
        self.D = D
        self.M_fem, self.K_fem = self._build_matrices()
        self._update_system_matrix()

    def get_matrices(self) -> Tuple[sp.csr_matrix, sp.csr_matrix]:
        """
        Get mass and stiffness matrices.

        Returns:
            Tuple of (mass_matrix, stiffness_matrix)
        """
        return self.M_fem, self.K_fem

    def get_system_matrix(self, dt: Optional[float] = None) -> sp.csr_matrix:
        """
        Get system matrix for given time step.

        Args:
            dt: Time step

        Returns:
            System matrix A = M + dt * K
        """
        if dt is not None:
            return self.M_fem + dt * self.K_fem
        return self.A_fem