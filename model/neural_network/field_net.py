"""
Field network for approximating field variables.

This module implements neural networks for approximating scalar fields
in the context of deep characteristic methods.
"""

import torch
import torch.nn as nn
from typing import Optional


class FieldNet(nn.Module):
    """
    Neural network for field approximation.

    A multi-layer perceptron with Tanh activations and Softplus output
    for approximating positive scalar fields.
    """

    def __init__(self, hidden_size: int = 64, layers: int = 3):
        """
        Initialize field network.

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

        # Output layer
        net_layers.append(nn.Linear(hidden_size, 1))
        net_layers.append(nn.Softplus())  # Ensure positive output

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

    def to_device(self, device: torch.device) -> 'FieldNet':
        """
        Move network to specified device.

        Args:
            device: Target device

        Returns:
            Self for method chaining
        """
        self.to(device)
        return self