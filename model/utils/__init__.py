"""
Utility modules for DCM

Provides configuration management, adaptive sampling, error metrics,
and general-purpose utility functions.
"""

from .config import Config, SimulationConfig, GridConfig, NeuralNetworkConfig, FEMConfig
from .adaptive_sampler import AdaptiveSampler, MultiScaleSampler, ErrorGuidedSampler
from .utils import compute_error_metrics, save_results, print_error_report, get_device

__all__ = [
    # Config
    "Config",
    "SimulationConfig",
    "GridConfig",
    "NeuralNetworkConfig",
    "FEMConfig",
    # Samplers
    "AdaptiveSampler",
    "MultiScaleSampler",
    "ErrorGuidedSampler",
    # Utilities
    "compute_error_metrics",
    "save_results",
    "print_error_report",
    "get_device",
]
