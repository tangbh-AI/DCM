"""
Pressure PINN for Darcy flow problems.

This module implements Physics-Informed Neural Networks (PINNs) specifically
designed for solving pressure fields in Darcy flow problems.
"""

import torch
import torch.nn as nn
from typing import Optional


class PressurePINN(nn.Module):
    """
    Physics-Informed Neural Network for pressure field approximation.

    Network architecture optimized for solving Darcy flow problems with
    high anisotropy and gradient stabilization.
    """

    def __init__(self, hidden_size: int = 64, layers: int = 4):
        """
        Initialize pressure PINN.

        Args:
            hidden_size: Number of neurons in hidden layers
            layers: Number of hidden layers
        """
        super().__init__()

        # Validate parameters
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if layers < 1:
            raise ValueError("layers must be at least 1")

        # Build network layers
        net_layers = []

        # Input layer
        net_layers.append(nn.Linear(2, hidden_size))
        net_layers.append(nn.Tanh())

        # Hidden layers
        for _ in range(layers - 1):
            net_layers.append(nn.Linear(hidden_size, hidden_size))
            net_layers.append(nn.Tanh())

        # Output layer (no activation for pressure)
        net_layers.append(nn.Linear(hidden_size, 1))

        self.net = nn.Sequential(*net_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 2)

        Returns:
            Output tensor of shape (batch_size, 1) representing pressure
        """
        return self.net(x)

    def compute_derivatives(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute spatial derivatives using automatic differentiation.

        Args:
            x: Input tensor of shape (batch_size, 2) with requires_grad=True

        Returns:
            Tuple of (dp_dx, dp_dy, d2p_dx2, d2p_dy2)
        """
        # Ensure gradients are tracked
        x.requires_grad_(True)

        # First derivatives
        p = self.forward(x)
        dp_dxy = torch.autograd.grad(p, x, grad_outputs=torch.ones_like(p),
                                   create_graph=True, retain_graph=True)[0]
        dp_dx, dp_dy = dp_dxy[:, 0:1], dp_dxy[:, 1:2]

        # Second derivatives
        d2p_dx2 = torch.autograd.grad(dp_dx, x, grad_outputs=torch.ones_like(dp_dx),
                                    create_graph=True)[0][:, 0:1]
        d2p_dy2 = torch.autograd.grad(dp_dy, x, grad_outputs=torch.ones_like(dp_dy),
                                    create_graph=True)[0][:, 1:2]

        return dp_dx, dp_dy, d2p_dx2, d2p_dy2

    def get_pde_residual(self, x: torch.Tensor, kappa_x: float, kappa_y: float,
                        mu: float, source: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Compute PDE residual for Darcy flow.

        Args:
            x: Input tensor of shape (batch_size, 2)
            kappa_x: Permeability in x direction
            kappa_y: Permeability in y direction
            mu: Viscosity
            source: Source term (optional)

        Returns:
            PDE residual tensor
        """
        dp_dx, dp_dy, d2p_dx2, d2p_dy2 = self.compute_derivatives(x)

        # Darcy flow PDE: -∇·(K/μ ∇p) = f
        pde_residual = -(kappa_x / mu * d2p_dx2 + kappa_y / mu * d2p_dy2)

        if source is not None:
            pde_residual -= source

        return pde_residual

    def get_boundary_loss(self, x_boundary: torch.Tensor, p_boundary: torch.Tensor) -> torch.Tensor:
        """
        Compute boundary condition loss.

        Args:
            x_boundary: Boundary points tensor
            p_boundary: Target pressure values on boundary

        Returns:
            Boundary loss tensor
        """
        p_pred = self.forward(x_boundary)
        return torch.mean((p_pred - p_boundary) ** 2)

    def get_num_parameters(self) -> int:
        """
        Get number of trainable parameters.

        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_device(self, device: torch.device) -> 'PressurePINN':
        """
        Move network to specified device.

        Args:
            device: Target device

        Returns:
            Self for method chaining
        """
        self.to(device)
        return self


class ScaledPressurePINN(nn.Module):
    """
    Scaled PINN for handling highly anisotropic problems.

    This network learns a scaled pressure field to avoid numerical instabilities
    in cases with high anisotropy (e.g., κ_y >> κ_x).
    """

    def __init__(self, hidden_size: int = 64, layers: int = 4, scale_factor: float = 1.0):
        """
        Initialize scaled pressure PINN.

        Args:
            hidden_size: Number of neurons in hidden layers
            layers: Number of hidden layers
            scale_factor: Scaling factor for pressure
        """
        super().__init__()
        self.scale_factor = scale_factor

        # Same architecture as PressurePINN
        self.net = PressurePINN(hidden_size, layers).net

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with scaled output.

        Args:
            x: Input tensor of shape (batch_size, 2)

        Returns:
            Scaled pressure tensor
        """
        return self.scale_factor * self.net(x)

    def get_physical_pressure(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get physical pressure (unscaled).

        Args:
            x: Input tensor of shape (batch_size, 2)

        Returns:
            Physical pressure tensor
        """
        return self.net(x)