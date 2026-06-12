"""
Neural Characteristic Method (NCM) network for concentration fields.

Implements fully-connected networks used to approximate concentration
fields in the characteristic method for advection-diffusion problems.
"""

import torch
import torch.nn as nn
from typing import Optional


class NCMNet(nn.Module):
    """
    Neural network for approximating concentration fields in NCM.

    Uses Tanh activations in hidden layers with Softplus output
    to ensure physically meaningful positive concentration values.
    """

    def __init__(
        self,
        hidden_size: int = 128,
        depth: int = 4,
        use_softplus_output: bool = True,
    ):
        """
        Initialize NCM network.

        Args:
            hidden_size: Number of neurons per hidden layer
            depth: Total number of linear layers (including input and output)
            use_softplus_output: Whether to apply Softplus on output
        """
        super().__init__()
        if depth < 2:
            raise ValueError("depth must be at least 2")

        layers = [nn.Linear(2, hidden_size), nn.Tanh()]
        for _ in range(depth - 2):
            layers += [nn.Linear(hidden_size, hidden_size), nn.Tanh()]
        layers += [nn.Linear(hidden_size, 1)]

        if use_softplus_output:
            layers += [nn.Softplus()]

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input coordinates (batch_size, 2)

        Returns:
            Concentration values (batch_size, 1)
        """
        return self.net(x)

    def get_num_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def to_device(self, device: torch.device) -> 'NCMNet':
        """Move network to specified device. Returns self."""
        self.to(device)
        return self


class FourierFeatureEncoder(nn.Module):
    """
    Fourier feature / NeRF-style positional encoding for spatial coordinates.

    Maps 2D coordinates to a higher-dimensional Fourier feature space,
    which helps networks capture high-frequency content in PDE solutions.
    """

    def __init__(
        self,
        input_dim: int = 2,
        num_frequencies: int = 10,
        include_input: bool = True,
        use_pi: bool = True,
    ):
        """
        Initialize Fourier feature encoder.

        Args:
            input_dim: Input spatial dimension (default 2)
            num_frequencies: Number of frequency octaves
            include_input: Whether to include raw input coordinates
            use_pi: Whether to multiply frequencies by pi
        """
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_input = include_input
        self.use_pi = use_pi
        base_dim = input_dim if include_input else 0
        self.output_dim = base_dim + input_dim * 2 * num_frequencies

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode coordinates with Fourier features.

        Args:
            x: Input coordinates (batch_size, input_dim)

        Returns:
            Encoded features (batch_size, output_dim)
        """
        features = [x] if self.include_input else []
        pi = torch.pi if self.use_pi else 1.0
        for i in range(self.num_frequencies):
            freq = (2.0 ** i) * pi
            features.append(torch.sin(freq * x))
            features.append(torch.cos(freq * x))
        return torch.cat(features, dim=-1)
