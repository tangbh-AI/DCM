"""
FEM matrix assembly utilities.

This module provides utilities for assembling finite element matrices
for various differential operators.
"""

import numpy as np
import scipy.sparse as sp
from typing import Tuple, Dict, Any, Optional
from ..grid.grid_generator import GridGenerator


class FEMMatrixAssembler:
    """
    Assembler for finite element matrices.
    """

    def __init__(self, grid_generator: GridGenerator):
        """
        Initialize matrix assembler.

        Args:
            grid_generator: GridGenerator instance
        """
        self.grid = grid_generator
        self.nx = grid_generator.nx
        self.ny = grid_generator.ny
        self.dx = grid_generator.dx
        self.dy = grid_generator.dy
        self.N = self.nx * self.ny

    def build_mass_matrix(self, element_type: str = 'bilinear') -> sp.csr_matrix:
        """
        Build mass matrix.

        Args:
            element_type: Type of element ('bilinear', 'linear')

        Returns:
            Mass matrix
        """
        if element_type == 'bilinear':
            return self._build_bilinear_mass_matrix()
        elif element_type == 'linear':
            return self._build_linear_mass_matrix()
        else:
            raise ValueError(f"Unknown element type: {element_type}")

    def build_stiffness_matrix(self, diffusion_coeff: float = 1.0,
                              variable_diffusion: bool = False,
                              velocity_field: Optional[np.ndarray] = None) -> sp.csr_matrix:
        """
        Build stiffness matrix.

        Args:
            diffusion_coeff: Diffusion coefficient
            variable_diffusion: Whether to use variable diffusion
            velocity_field: Velocity field for variable diffusion

        Returns:
            Stiffness matrix
        """
        if variable_diffusion and velocity_field is not None:
            return self._build_variable_stiffness_matrix(velocity_field)
        else:
            return self._build_constant_stiffness_matrix(diffusion_coeff)

    def build_diffusion_matrix(self, diffusion_coeff: float = 1.0) -> sp.csr_matrix:
        """
        Build diffusion matrix.

        Args:
            diffusion_coeff: Diffusion coefficient

        Returns:
            Diffusion matrix
        """
        return self.build_stiffness_matrix(diffusion_coeff)

    def _build_bilinear_mass_matrix(self) -> sp.csr_matrix:
        """Build mass matrix for bilinear elements."""
        M = sp.lil_matrix((self.N, self.N))

        # Local mass matrix for bilinear quadrilateral
        M_loc = (self.dx * self.dy / 36.0) * np.array([
            [4.0, 2.0, 2.0, 1.0],
            [2.0, 4.0, 1.0, 2.0],
            [2.0, 1.0, 4.0, 2.0],
            [1.0, 2.0, 2.0, 4.0]
        ])

        # Assemble
        for i in range(self.nx - 1):
            for j in range(self.ny - 1):
                idx = [
                    i * self.ny + j,
                    (i + 1) * self.ny + j,
                    i * self.ny + (j + 1),
                    (i + 1) * self.ny + (j + 1)
                ]

                for a in range(4):
                    for b in range(4):
                        M[idx[a], idx[b]] += M_loc[a, b]

        return M.tocsr()

    def _build_linear_mass_matrix(self) -> sp.csr_matrix:
        """Build mass matrix for linear triangular elements."""
        # Simplified implementation for rectangular grid
        M = sp.lil_matrix((self.N, self.N))
        coeff = self.dx * self.dy / 6.0  # For linear triangles

        # Assemble using a simplified approach
        for i in range(self.nx):
            for j in range(self.ny):
                idx = i * self.ny + j
                M[idx, idx] = coeff

        return M.tocsr()

    def _build_constant_stiffness_matrix(self, D: float) -> sp.csr_matrix:
        """Build stiffness matrix with constant diffusion."""
        K = sp.lil_matrix((self.N, self.N))

        # Local stiffness matrix components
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

        K_loc = D * (Kx + Ky)

        # Assemble
        for i in range(self.nx - 1):
            for j in range(self.ny - 1):
                idx = [
                    i * self.ny + j,
                    (i + 1) * self.ny + j,
                    i * self.ny + (j + 1),
                    (i + 1) * self.ny + (j + 1)
                ]

                for a in range(4):
                    for b in range(4):
                        K[idx[a], idx[b]] += K_loc[a, b]

        return K.tocsr()

    def _build_variable_stiffness_matrix(self, velocity_field: np.ndarray) -> sp.csr_matrix:
        """Build stiffness matrix with variable diffusion based on velocity."""
        K = sp.lil_matrix((self.N, self.N))

        # Local stiffness matrix components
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

        # Assume velocity_field has shape (nx, ny) for velocity magnitude
        for i in range(self.nx - 1):
            for j in range(self.ny - 1):
                idx = [
                    i * self.ny + j,
                    (i + 1) * self.ny + j,
                    i * self.ny + (j + 1),
                    (i + 1) * self.ny + (j + 1)
                ]

                # Average velocity in element
                u_avg = 0.25 * np.sum(velocity_field[i:i+2, j:j+2])
                D_local = 1e-3 * u_avg  # Variable diffusion

                K_loc = D_local * (Kx + Ky)

                for a in range(4):
                    for b in range(4):
                        K[idx[a], idx[b]] += K_loc[a, b]

        return K.tocsr()

    def build_advection_matrix(self, velocity_field: Tuple[np.ndarray, np.ndarray]) -> sp.csr_matrix:
        """
        Build advection matrix.

        Args:
            velocity_field: Tuple of (u, v) velocity components

        Returns:
            Advection matrix
        """
        u, v = velocity_field
        A = sp.lil_matrix((self.N, self.N))

        # Upwind finite difference for advection
        for i in range(1, self.nx - 1):
            for j in range(1, self.ny - 1):
                idx = i * self.ny + j

                # Upwind differences
                if u[i, j] > 0:
                    dudx = (u[i, j] - u[i-1, j]) / self.dx
                else:
                    dudx = (u[i+1, j] - u[i, j]) / self.dx

                if v[i, j] > 0:
                    dvdy = (v[i, j] - v[i, j-1]) / self.dy
                else:
                    dvdy = (v[i, j+1] - v[i, j]) / self.dy

                # Simplified advection matrix (diagonal)
                A[idx, idx] = -(dudx + dvdy)

        return A.tocsr()

    def build_system_matrix(self, mass_matrix: sp.csr_matrix,
                           stiffness_matrix: sp.csr_matrix,
                           dt: float) -> sp.csr_matrix:
        """
        Build system matrix for time-dependent problems.

        Args:
            mass_matrix: Mass matrix M
            stiffness_matrix: Stiffness matrix K
            dt: Time step

        Returns:
            System matrix A = M + dt * K
        """
        return mass_matrix + dt * stiffness_matrix

    def get_matrix_info(self, matrix: sp.csr_matrix) -> Dict[str, Any]:
        """
        Get matrix information.

        Args:
            matrix: Sparse matrix

        Returns:
            Dictionary with matrix properties
        """
        return {
            'shape': matrix.shape,
            'nnz': matrix.nnz,
            'density': matrix.nnz / (matrix.shape[0] * matrix.shape[1]),
            'dtype': matrix.dtype
        }