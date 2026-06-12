"""
Neural network modules for DCM

Provides various neural network architectures used in the deep characteristic method,
including multi-scale PINNs, NCM networks, and Transformer-based architectures.
"""

from .field_net import FieldNet
from .nsl_net import NSLNet, MultiScaleNSLNet
from .pressure_pinn import PressurePINN, ScaledPressurePINN
from .multi_scale_pinn import MultiScalePINN, SubNet, ScalePINNWrapper
from .ncm_net import NCMNet, FourierFeatureEncoder
from .transformer_net import (
    TransformerFlowNet,
    TransformerConcentrationNet,
    create_flow_net,
    create_concentration_net,
)

__all__ = [
    # Basic networks
    "FieldNet",
    "NSLNet",
    "MultiScaleNSLNet",
    "PressurePINN",
    "ScaledPressurePINN",
    # Multi-scale PINN
    "MultiScalePINN",
    "SubNet",
    "ScalePINNWrapper",
    # NCM networks
    "NCMNet",
    "FourierFeatureEncoder",
    # Transformer networks
    "TransformerFlowNet",
    "TransformerConcentrationNet",
    # Factory functions
    "create_flow_net",
    "create_concentration_net",
]
