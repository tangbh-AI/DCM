"""
Multi-scale PINN for solving Darcy flow problems.

Implements SubNet and MultiScalePINN architectures with optional
Scale-PINN sequential correction for improved convergence.
"""

import torch
import torch.nn as nn
from typing import Tuple, List, Optional


class SubNet(nn.Module):
    """
    Single-scale sub-network for multi-scale PINN.

    Each subnet operates at a specific frequency scale k, transforming
    input coordinates as x -> k*x before passing through the MLP.
    """

    def __init__(self, k: float, hidden_size: int = 32, output_size: int = 30):
        """
        Initialize subnet.

        Args:
            k: Frequency scale factor
            hidden_size: Number of neurons per hidden layer
            output_size: Output feature dimension
        """
        super().__init__()
        self.k = k
        self.net = nn.Sequential(
            nn.Linear(2, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, hidden_size), nn.Tanh(),
            nn.Linear(hidden_size, output_size), nn.Tanh(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with frequency scaling."""
        return self.net(self.k * x)


class MultiScalePINN(nn.Module):
    """
    Multi-scale Physics-Informed Neural Network for Darcy flow.

    Combines multiple SubNet modules operating at different frequency scales
    to capture both low and high frequency components of the solution.

    Outputs three fields: velocity u, velocity v, and pressure p.
    """

    def __init__(
        self,
        scales: Tuple[float, ...] = (1.0, 2.0, 5.0, 10.0),
        sub_hidden: int = 32,
        sub_output: int = 30,
        combiner_hidden: int = 128,
        n_outputs: int = 3,
    ):
        """
        Initialize multi-scale PINN.

        Args:
            scales: Tuple of frequency scale factors
            sub_hidden: Hidden size for each SubNet
            sub_output: Output feature size for each SubNet
            combiner_hidden: Hidden size for the combiner network
            n_outputs: Number of output fields (default 3: u, v, p)
        """
        super().__init__()
        self.scales = scales
        self.subnets = nn.ModuleList([
            SubNet(k, hidden_size=sub_hidden, output_size=sub_output)
            for k in scales
        ])
        total_features = sub_output * len(scales)
        self.combiner = nn.Sequential(
            nn.Linear(total_features, combiner_hidden), nn.Tanh(),
            nn.Linear(combiner_hidden, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input coordinates (batch_size, 2)

        Returns:
            Output tensor (batch_size, n_outputs) with [u, v, p]
        """
        features = [subnet(x) for subnet in self.subnets]
        concat = torch.cat(features, dim=-1)
        return self.combiner(concat)

    def compute_derivatives(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute first-order spatial derivatives of all output fields.

        Args:
            x: Input coordinates (batch_size, 2) with requires_grad=True

        Returns:
            Tuple of (du_dx, du_dy, dv_dx, dv_dy, dp_dx, dp_dy)
        """
        pred = self.forward(x)
        u, v, p = pred[:, 0:1], pred[:, 1:2], pred[:, 2:3]

        du_dxy = torch.autograd.grad(
            u, x, grad_outputs=torch.ones_like(u), create_graph=True
        )[0]
        dv_dxy = torch.autograd.grad(
            v, x, grad_outputs=torch.ones_like(v), create_graph=True
        )[0]
        dp_dxy = torch.autograd.grad(
            p, x, grad_outputs=torch.ones_like(p), create_graph=True
        )[0]

        return (
            du_dxy[:, 0:1], du_dxy[:, 1:2],
            dv_dxy[:, 0:1], dv_dxy[:, 1:2],
            dp_dxy[:, 0:1], dp_dxy[:, 1:2],
        )

    def get_num_parameters(self) -> int:
        """Get number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class ScalePINNWrapper:
    """
    Wrapper that adds Scale-PINN sequential correction to training.

    Implements the sequential correction scheme:
        S_u = (u_f - u_prev) / tau
        loss = loss_pde + loss_correction

    This stabilizes training for stiff multi-scale problems.
    """

    def __init__(self, net: MultiScalePINN, tau: float = 1.0):
        """
        Initialize Scale-PINN wrapper.

        Args:
            net: MultiScalePINN instance
            tau: Relaxation time for sequential correction
        """
        self.net = net
        self.tau = tau
        self._u_prev = None
        self._v_prev = None
        self._p_prev = None

    def compute_correction(
        self, u: torch.Tensor, v: torch.Tensor, p: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Compute sequential correction terms.

        Args:
            u, v, p: Current field predictions

        Returns:
            Tuple of correction terms (S_u, S_v, S_p)
        """
        if self._u_prev is not None:
            S_u = (u - self._u_prev) / self.tau
            S_v = (v - self._v_prev) / self.tau
            S_p = (p - self._p_prev) / self.tau
        else:
            S_u = torch.zeros_like(u)
            S_v = torch.zeros_like(v)
            S_p = torch.zeros_like(p)
        return S_u, S_v, S_p

    def update_previous(self, u: torch.Tensor, v: torch.Tensor, p: torch.Tensor):
        """Store current predictions for next correction step."""
        self._u_prev = u.detach()
        self._v_prev = v.detach()
        self._p_prev = p.detach()

    def reset(self):
        """Reset correction state."""
        self._u_prev = None
        self._v_prev = None
        self._p_prev = None
