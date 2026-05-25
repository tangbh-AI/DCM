"""
Transformer-based networks for flow and concentration fields.

Uses Fourier feature encoding followed by a Transformer encoder
as an alternative to MLP-based architectures for PDE solutions.
"""

import torch
import torch.nn as nn
from typing import Optional
from .ncm_net import FourierFeatureEncoder


class TransformerFlowNet(nn.Module):
    """
    Transformer-based network for Darcy flow field prediction.

    Uses Fourier feature encoding + Transformer encoder to predict
    (u, v, p) fields from 2D spatial coordinates.
    """

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        num_frequencies: int = 10,
        dim_feedforward: int = 512,
        dropout: float = 0.0,
    ):
        """
        Initialize Transformer flow network.

        Args:
            d_model: Transformer model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer encoder layers
            num_frequencies: Number of Fourier frequency octaves
            dim_feedforward: Feedforward network dimension
            dropout: Dropout rate
        """
        super().__init__()
        self.fourier = FourierFeatureEncoder(
            input_dim=2, num_frequencies=num_frequencies, include_input=True
        )
        self.input_proj = nn.Linear(self.fourier.output_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Sequential(
            nn.Linear(d_model, 64), nn.Tanh(),
            nn.Linear(64, 3),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input coordinates (batch_size, 2)

        Returns:
            Output tensor (batch_size, 3) with [u, v, p]
        """
        feat = self.fourier(x)
        feat = self.input_proj(feat)
        feat = feat.unsqueeze(1)          # (batch, 1, d_model)
        out = self.transformer(feat)       # (batch, 1, d_model)
        out = out.squeeze(1)              # (batch, d_model)
        return self.output_proj(out)


class TransformerConcentrationNet(nn.Module):
    """
    Transformer-based network for concentration field prediction.

    Uses Fourier feature encoding + Transformer encoder architecture.
    """

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        num_layers: int = 3,
        num_frequencies: int = 8,
        dim_feedforward: int = 256,
        dropout: float = 0.0,
    ):
        """
        Initialize Transformer concentration network.

        Args:
            d_model: Transformer model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer encoder layers
            num_frequencies: Number of Fourier frequency octaves
            dim_feedforward: Feedforward network dimension
            dropout: Dropout rate
        """
        super().__init__()
        self.fourier = FourierFeatureEncoder(
            input_dim=2, num_frequencies=num_frequencies, include_input=True
        )
        self.input_proj = nn.Linear(self.fourier.output_dim, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self.output_proj = nn.Sequential(
            nn.Linear(d_model, 64), nn.Tanh(),
            nn.Linear(64, 1), nn.Softplus(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input coordinates (batch_size, 2)

        Returns:
            Concentration values (batch_size, 1)
        """
        feat = self.fourier(x)
        feat = self.input_proj(feat)
        feat = feat.unsqueeze(1)
        out = self.transformer(feat)
        out = out.squeeze(1)
        return self.output_proj(out)


def create_flow_net(
    use_transformer: bool = False,
    mlp_scales: tuple = (1.0, 2.0, 10.0, 20.0),
    **kwargs,
) -> nn.Module:
    """
    Factory function to create a flow network (MLP or Transformer).

    Args:
        use_transformer: If True, create TransformerFlowNet
        mlp_scales: Scales for MultiScalePINN (if MLP)
        **kwargs: Additional arguments passed to the network constructor

    Returns:
        Flow network module
    """
    if use_transformer:
        return TransformerFlowNet(**kwargs)
    from .multi_scale_pinn import MultiScalePINN
    return MultiScalePINN(scales=mlp_scales, **kwargs)


def create_concentration_net(
    use_transformer: bool = False,
    **kwargs,
) -> nn.Module:
    """
    Factory function to create a concentration network (MLP or Transformer).

    Args:
        use_transformer: If True, create TransformerConcentrationNet
        **kwargs: Additional arguments passed to the network constructor

    Returns:
        Concentration network module
    """
    if use_transformer:
        return TransformerConcentrationNet(**kwargs)
    from .ncm_net import NCMNet
    return NCMNet(**kwargs)
