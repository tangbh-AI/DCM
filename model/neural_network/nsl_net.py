"""
Neural Symbolic Learning (NSL) network for characteristic methods.

This module implements neural networks specifically designed for
neural symbolic learning in characteristic methods.
"""

import torch
import torch.nn as nn
from typing import Optional


class NSLNet(nn.Module):
    """
    Neural network for Neural Symbolic Learning (NSL).

    Architecture optimized for learning characteristic curves and
    advection-diffusion problems.
    """

    def __init__(self, hidden_size: int = 64, layers: int = 3):
        """
        Initialize NSL network.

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

        # Output layer with Softplus for positive values
        net_layers.append(nn.Linear(hidden_size, 1))
        net_layers.append(nn.Softplus())

        self.net = nn.Sequential(*net_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor of shape (batch_size, 2)

        Returns:
            Output tensor of shape (batch_size, 1)
        """
        return self.net(x)

    def get_num_parameters(self) -> int:
        """
        Get number of trainable parameters.

        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_device(self, device: torch.device) -> 'NSLNet':
        """
        Move network to specified device.

        Args:
            device: Target device

        Returns:
            Self for method chaining
        """
        self.to(device)
        return self


class MultiScaleNSLNet(nn.Module):
    """
    Multi-scale NSL network for handling different length scales.

    This network architecture includes skip connections and multiple
    output branches to capture multi-scale features.
    """

    def __init__(self, hidden_size: int = 64, layers: int = 3):
        """
        Initialize multi-scale NSL network.

        Args:
            hidden_size: Number of neurons in hidden layers
            layers: Number of hidden layers
        """
        super().__init__()

        # Shared layers
        self.shared_layers = nn.ModuleList()
        self.shared_layers.append(nn.Linear(2, hidden_size))
        self.shared_layers.append(nn.Tanh())

        for _ in range(layers - 1):
            self.shared_layers.append(nn.Linear(hidden_size, hidden_size))
            self.shared_layers.append(nn.Tanh())

        # Output branches for different scales
        self.coarse_output = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.Tanh(),
            nn.Linear(hidden_size // 2, 1),
            nn.Softplus()
        )

        self.fine_output = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
            nn.Softplus()
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass with multi-scale outputs.

        Args:
            x: Input tensor of shape (batch_size, 2)

        Returns:
            Tuple of (coarse_scale_output, fine_scale_output)
        """
        # Shared layers
        out = x
        for layer in self.shared_layers:
            out = layer(out)

        # Multi-scale outputs
        coarse = self.coarse_output(out)
        fine = self.fine_output(out)

        return coarse, fine

    def get_num_parameters(self) -> int:
        """
        Get number of trainable parameters.

        Returns:
            Number of parameters
        """
        return sum(p.numel() for p in self.parameters() if p.requires_grad)