"""
Grid generation utilities for 2D domains.

This module provides functionality to generate structured and unstructured grids
for numerical simulations in DCM method.
"""

import numpy as np
from typing import Tuple, Dict, Any, Optional

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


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

    def to_torch(self, device=None):
        """
        Convert grid to PyTorch tensors.

        Args:
            device: Target device (default: current device)

        Returns:
            Tuple of X and Y tensors
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for tensor conversion.")
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        X_tensor = torch.tensor(self.X, dtype=torch.float32, device=device)
        Y_tensor = torch.tensor(self.Y, dtype=torch.float32, device=device)
        return X_tensor, Y_tensor

    def to_torch_coords(self, device=None):
        """
        Convert grid coordinates to PyTorch tensor.

        Args:
            device: Target device (default: current device)

        Returns:
            Tensor of shape (nx*ny, 2)
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for tensor conversion.")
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

    # ------------------------------------------------------------------
    # Triangular mesh (quad-to-tri split)
    # ------------------------------------------------------------------

    def generate_triangle_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate a triangular mesh by splitting each quadrilateral cell.

        Each quad cell (i, j) is split into two triangles.  The numbering
        follows the rule:
            "从左到右，从上到下，先右后上"
            (left to right, top to bottom, right triangle first, then upper)

        In a quad cell with nodes:
            v0=(i,j)   v1=(i+1,j)
            v2=(i,j+1)  v3=(i+1,j+1)

        Triangle 1 ("right"): v0 → v1 → v3   (lower-right)
        Triangle 2 ("upper"): v0 → v3 → v2   (upper-left)

        Returns
        -------
        tri_nodes : ndarray of shape (nx*ny, 2)
            Node coordinates (same as structured grid nodes).
        tri_elements : ndarray of shape (2*(nx-1)*(ny-1), 3)
            Triangle connectivity (each row = 3 node indices).
        """
        nx, ny = self.nx, self.ny
        n_nodes = nx * ny
        n_tri = 2 * (nx - 1) * (ny - 1)

        # Node coordinates
        tri_nodes = np.column_stack([
            self.X.ravel(),
            self.Y.ravel(),
        ])

        def node_idx(i: int, j: int) -> int:
            """Linear index for node (i, j) in row-major (ij) ordering."""
            return i * ny + j

        tri_elements = np.zeros((n_tri, 3), dtype=np.int64)
        e_idx = 0

        # Iterate left-to-right (i), top-to-bottom (j decreasing)
        for i in range(nx - 1):
            for j in range(ny - 2, -1, -1):
                v0 = node_idx(i, j)           # bottom-left
                v1 = node_idx(i + 1, j)       # bottom-right
                v2 = node_idx(i, j + 1)       # top-left
                v3 = node_idx(i + 1, j + 1)   # top-right

                # Triangle 1: right (lower-right) — 先右
                tri_elements[e_idx, :] = [v0, v1, v3]
                e_idx += 1

                # Triangle 2: upper (upper-left) — 后上
                tri_elements[e_idx, :] = [v0, v3, v2]
                e_idx += 1

        self._tri_nodes = tri_nodes
        self._tri_elements = tri_elements
        return tri_nodes, tri_elements

    def get_triangle_mesh(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get the triangular mesh, generating it if needed.

        Returns
        -------
        tri_nodes : ndarray of shape (nx*ny, 2)
        tri_elements : ndarray of shape (2*(nx-1)*(ny-1), 3)
        """
        if not hasattr(self, '_tri_nodes'):
            self.generate_triangle_mesh()
        return self._tri_nodes, self._tri_elements

    def to_torch_triangles(self, device=None):
        """
        Convert triangle mesh to PyTorch tensors.

        Parameters
        ----------
        device : torch.device, optional

        Returns
        -------
        tri_nodes : Tensor of shape (nx*ny, 2)
        tri_elements : Tensor of shape (2*(nx-1)*(ny-1), 3)
        """
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for tensor conversion.")
        if device is None:
            device = torch.device(
                'cuda' if torch.cuda.is_available() else 'cpu'
            )

        tri_nodes, tri_elements = self.get_triangle_mesh()
        nodes_tensor = torch.tensor(
            tri_nodes, dtype=torch.float32, device=device
        )
        elems_tensor = torch.tensor(
            tri_elements, dtype=torch.int64, device=device
        )
        return nodes_tensor, elems_tensor