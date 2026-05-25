"""
Hybrid NCM-FEM solver for advection-diffusion problems.

Combines neural characteristic method (NCM) for advection steps with
Finite Element Method (FEM) for diffusion steps using operator splitting.
"""

import copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from scipy.sparse import lil_matrix
from typing import Tuple, Optional, Callable
import time

from ..grid.grid_generator import GridGenerator
from ..neural_network.ncm_net import NCMNet
from ..utils.utils import get_device


class HybridSolver:
    """
    Hybrid NCM-FEM solver for transient advection-diffusion problems.

    Implements operator splitting:
      1. Advection step via Neural Characteristic Method (NCM)
      2. Diffusion step via implicit FEM
      3. Source term integration
    """

    def __init__(
        self,
        config,
        grid_generator: GridGenerator = None,
        neural_network: nn.Module = None,
        velocity_field: torch.Tensor = None,
    ):
        """
        Initialize hybrid solver.

        Args:
            config: Config object with simulation parameters
            grid_generator: GridGenerator instance (created from config if None)
            neural_network: Pre-built neural network (created if None)
            velocity_field: Pre-computed velocity field (N*N, 2) tensor
        """
        self.cfg = config
        self.device = get_device(config.device if hasattr(config, 'device') else None)

        # Grid
        if grid_generator is None:
            L = config.L if hasattr(config, 'L') else 2.0
            nx = config.nx if hasattr(config, 'nx') else 128
            ny = config.ny if hasattr(config, 'ny') else 128
            self.grid = GridGenerator(L=L, nx=nx, ny=ny)
        else:
            self.grid = grid_generator

        self._setup_grid()

        # Neural network
        if neural_network is None:
            hidden = getattr(config, 'nsl_hidden', 128)
            layers = getattr(config, 'nsl_layers', 4)
            self.net = NCMNet(hidden_size=hidden, depth=layers).to(self.device)
        else:
            self.net = neural_network.to(self.device)

        # Optimizer
        lr = getattr(config, 'nsl_lr', 1e-3)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

        # Velocity field
        if velocity_field is not None:
            self.velocity_field = velocity_field.to(self.device)
        else:
            self.velocity_field = torch.zeros(self.grid.nx * self.grid.ny, 2, device=self.device)

        # FEM matrices
        self.D = getattr(config, 'D', 0.005)
        self.dt = getattr(config, 'dt', 0.01)
        self._build_diffusion_matrix()
        self._build_boundary_mask()

    def _setup_grid(self):
        """Set up grid tensors."""
        self.pts_grid = self.grid.to_torch_coords(device=self.device)
        x_np = self.grid.grid_points[0]
        y_np = self.grid.grid_points[1]
        self.X_np, self.Y_np = np.meshgrid(x_np, y_np, indexing='ij')
        self.h = self.grid.dx

    def _build_diffusion_matrix(self):
        """Build sparse diffusion matrix (5-point stencil, implicit Euler)."""
        nx, ny = self.grid.nx, self.grid.ny
        h = self.h
        size = nx * ny
        coef = self.dt * self.D / (h ** 2)

        A = lil_matrix((size, size), dtype=np.float64)
        for i in range(nx):
            for j in range(ny):
                row = i * ny + j
                if i == 0 or i == nx - 1 or j == 0 or j == ny - 1:
                    A[row, row] = 1.0
                else:
                    A[row, row] = 1.0 + 4.0 * coef
                    A[row, row - 1] = -coef
                    A[row, row + 1] = -coef
                    A[row, row - ny] = -coef
                    A[row, row + ny] = -coef
        self.A_diff = A.tocsr()

    def _build_boundary_mask(self):
        """Build boolean mask for Dirichlet boundary nodes."""
        nx, ny = self.grid.nx, self.grid.ny
        boundary = np.zeros((nx, ny), dtype=bool)
        boundary[0, :] = True
        boundary[-1, :] = True
        boundary[:, 0] = True
        boundary[:, -1] = True
        self.boundary_mask_flat = boundary.ravel()

    def set_velocity_field(self, velocity: torch.Tensor):
        """
        Set velocity field for advection.

        Args:
            velocity: Velocity tensor of shape (N*N, 2)
        """
        self.velocity_field = velocity.to(self.device)

    def _characteristic_departure(self, pts: torch.Tensor, dt: float) -> torch.Tensor:
        """
        Compute departure points by backward characteristic tracing.

        Args:
            pts: Current grid points
            dt: Time step

        Returns:
            Departure point coordinates
        """
        dep = pts - dt * self.velocity_field
        L = self.grid.L
        dep[:, 0] = torch.clamp(dep[:, 0], 0.0, L)
        dep[:, 1] = torch.clamp(dep[:, 1], 0.0, L)
        return dep

    def step_advection_ncm(
        self,
        c_grid: np.ndarray,
        epochs_adv: int = 2000,
        source_fn: Callable = None,
        current_time: float = 0.0,
    ) -> float:
        """
        Perform advection step using NCM.

        Args:
            c_grid: Current concentration grid (nx, ny)
            epochs_adv: Number of training epochs for advection
            source_fn: Source term function S(t, x, y)
            current_time: Current simulation time

        Returns:
            Final advection loss value
        """
        # Freeze previous network for target computation
        net_prev = copy.deepcopy(self.net).to(self.device)
        net_prev.eval()
        for p in net_prev.parameters():
            p.requires_grad = False

        # Characteristic backtracking
        dep_pts = self._characteristic_departure(self.pts_grid, self.dt)

        with torch.no_grad():
            c_target = net_prev(dep_pts)

        # Add source term contribution
        if source_fn is not None:
            x_flat = self.pts_grid[:, 0].cpu()
            y_flat = self.pts_grid[:, 1].cpu()
            if callable(source_fn):
                try:
                    S_vals = source_fn(current_time, x_flat, y_flat)
                except TypeError:
                    S_vals = source_fn(x_flat, y_flat)
                S_tensor = torch.tensor(
                    S_vals.reshape(-1, 1) if hasattr(S_vals, 'reshape') else S_vals,
                    dtype=torch.float32, device=self.device
                )
                c_target = c_target + self.dt * S_tensor

        # Train network to match target
        loss_adv = None
        for _ in range(epochs_adv):
            self.optimizer.zero_grad()
            pred = self.net(self.pts_grid)
            loss = torch.mean((pred - c_target) ** 2)
            loss.backward()
            self.optimizer.step()
            loss_adv = loss.item()

        return loss_adv

    def step_diffusion_fem(
        self,
        source_fn: Callable = None,
        current_time: float = 0.0,
        bc_fn: Callable = None,
    ) -> np.ndarray:
        """
        Perform diffusion step using implicit FEM.

        Args:
            source_fn: Source term function S(t, x, y)
            current_time: Current simulation time
            bc_fn: Dirichlet boundary condition function

        Returns:
            Updated concentration grid (nx, ny)
        """
        with torch.no_grad():
            c_star = self.net(self.pts_grid).detach().cpu().numpy().flatten()

        # Build RHS
        rhs = c_star.copy()

        # Add source term
        if source_fn is not None:
            x_flat = self.pts_grid[:, 0].cpu().numpy()
            y_flat = self.pts_grid[:, 1].cpu().numpy()
            try:
                S_vals = source_fn(current_time, x_flat, y_flat)
            except TypeError:
                S_vals = source_fn(x_flat, y_flat)
            rhs += self.dt * np.asarray(S_vals).flatten()

        # Apply Dirichlet BC
        if bc_fn is not None:
            nx, ny = self.grid.nx, self.grid.ny
            X, Y = self.X_np, self.Y_np
            try:
                bc_vals = bc_fn(current_time, X, Y)
            except TypeError:
                bc_vals = bc_fn(X, Y)
            bc_flat = np.asarray(bc_vals).flatten()
            rhs[self.boundary_mask_flat] = bc_flat[self.boundary_mask_flat]

        # Solve linear system
        c_new_flat = spsolve(self.A_diff, rhs)
        return c_new_flat.reshape(self.grid.nx, self.grid.ny)

    def step_sync(self, c_grid: np.ndarray, epochs_sync: int = 100) -> float:
        """
        Synchronize neural network with FEM solution.

        Args:
            c_grid: FEM solution grid (nx, ny)
            epochs_sync: Number of synchronization epochs

        Returns:
            Final sync loss value
        """
        c_target = torch.tensor(
            c_grid.reshape(-1, 1), dtype=torch.float32, device=self.device
        )
        loss_sync = None
        for _ in range(epochs_sync):
            self.optimizer.zero_grad()
            pred = self.net(self.pts_grid)
            loss = torch.mean((pred - c_target) ** 2)
            loss.backward()
            self.optimizer.step()
            loss_sync = loss.item()
        return loss_sync

    def pretrain_initial_condition(
        self,
        c0_fn: Callable,
        epochs_init: int = 10000,
        verbose: bool = True,
    ):
        """
        Pretrain neural network to match initial concentration field.

        Args:
            c0_fn: Function returning initial concentration c0(x, y)
            epochs_init: Number of pretraining epochs
            verbose: Whether to print progress
        """
        x_flat = self.pts_grid[:, 0].cpu().numpy()
        y_flat = self.pts_grid[:, 1].cpu().numpy()
        c0_vals = c0_fn(x_flat, y_flat)
        c0_target = torch.tensor(
            c0_vals.reshape(-1, 1), dtype=torch.float32, device=self.device
        )

        for epoch in range(epochs_init):
            self.optimizer.zero_grad()
            pred = self.net(self.pts_grid)
            loss = torch.mean((pred - c0_target) ** 2)
            loss.backward()
            self.optimizer.step()

            if verbose and (epoch + 1) % max(1, epochs_init // 10) == 0:
                print(f"  NCM init epoch {epoch + 1}/{epochs_init}, loss: {loss.item():.3e}")

    def predict_grid(self) -> np.ndarray:
        """Predict concentration on the full grid."""
        self.net.eval()
        with torch.no_grad():
            c_pred = self.net(self.pts_grid).detach().cpu().numpy()
        return c_pred.reshape(self.grid.nx, self.grid.ny)

    def get_error_metrics(
        self, c_pred: np.ndarray, c_exact: np.ndarray
    ) -> dict:
        """
        Compute error metrics.

        Args:
            c_pred: Predicted solution
            c_exact: Exact solution

        Returns:
            Dictionary of error metrics
        """
        from ..utils.utils import compute_error_metrics
        return compute_error_metrics(c_pred, c_exact)
