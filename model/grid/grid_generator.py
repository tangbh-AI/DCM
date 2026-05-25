"""
Grid generation utilities for 2D domains.

This module provides functionality to generate structured and unstructured grids
for numerical simulations in DCM method.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional
import torch


class GridGenerator:
    """
    Grid generator for 2D rectangular domains.

    Supports:
    - Structured uniform grids
    - Non-uniform grids
    - GPU tensor conversion
    """

    def __init__(self, L: float = 1.0, nx: int = 100, ny: int = 100):
        """
        Initialize grid generator.

        Args:
            L: Domain size [0, L] x [0, L]
            nx: Number of grid points in x direction
            ny: Number of grid points in y direction
        """
        self.L = L
        self.nx = nx
        self.ny = ny
        self.dx = L / (nx - 1)
        self.dy = L / (ny - 1)

        # Generate default grid
        self._generate_grid()

    def _generate_grid(self):
        """Generate the computational grid."""
        x = np.linspace(0, self.L, self.nx)
        y = np.linspace(0, self.L, self.ny)
        self.X, self.Y = np.meshgrid(x, y, indexing='ij')
        self.grid_points = (x, y)
        self.all_grid_coords = np.stack([self.X.flatten(), self.Y.flatten()], axis=1)

    def get_grid_coords(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get grid coordinates.

        Returns:
            Tuple of x and y coordinate arrays
        """
        return self.grid_points

    def get_meshgrid(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get 2D meshgrid.

        Returns:
            Tuple of X and Y meshgrid arrays
        """
        return self.X, self.Y

    def get_all_coords(self) -> np.ndarray:
        """
        Get all grid coordinates as flattened array.

        Returns:
            Numpy array of shape (nx*ny, 2)
        """
        return self.all_grid_coords

    def to_torch(self, device: Optional[torch.device] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Convert grid to PyTorch tensors.

        Args:
            device: Target device (default: current device)

        Returns:
            Tuple of X and Y tensors
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        X_tensor = torch.tensor(self.X, dtype=torch.float32, device=device)
        Y_tensor = torch.tensor(self.Y, dtype=torch.float32, device=device)
        return X_tensor, Y_tensor

    def to_torch_coords(self, device: Optional[torch.device] = None) -> torch.Tensor:
        """
        Convert grid coordinates to PyTorch tensor.

        Args:
            device: Target device (default: current device)

        Returns:
            Tensor of shape (nx*ny, 2)
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        return torch.tensor(self.all_grid_coords, dtype=torch.float32, device=device)

    def get_grid_info(self) -> Dict[str, Any]:
        """
        Get grid information.

        Returns:
            Dictionary containing grid properties
        """
        return {
            'nx': self.nx,
            'ny': self.ny,
            'L': self.L,
            'dx': self.dx,
            'dy': self.dy,
            'total_points': self.nx * self.ny
        }

    def refine_grid(self, refinement_factor: int = 2) -> 'GridGenerator':
        """
        Create a refined grid.

        Args:
            refinement_factor: Factor to refine grid by

        Returns:
            New GridGenerator instance with refined grid
        """
        return GridGenerator(
            L=self.L,
            nx=self.nx * refinement_factor,
            ny=self.ny * refinement_factor
        )

    def get_boundary_points(self) -> Dict[str, np.ndarray]:
        """
        Get boundary points.

        Returns:
            Dictionary with boundary points
        """
        x = self.grid_points[0]
        y = self.grid_points[1]

        boundary = {
            'left': np.column_stack([np.zeros_like(y), y]),
            'right': np.column_stack([np.full_like(y, self.L), y]),
            'bottom': np.column_stack([x, np.zeros_like(x)]),
            'top': np.column_stack([x, np.full_like(x, self.L)])
        }

        return boundary