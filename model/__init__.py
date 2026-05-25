"""
DCM (Deep Characteristic Method) Library

A modular Python library for deep characteristic method simulations,
combining neural networks with finite element methods for solving
advection-diffusion and Darcy flow problems.

Modules
-------
grid            - Grid generation utilities for 2D domains
neural_network  - Neural network architectures (PINN, NCM, Transformer)
fem             - FEM/VEM solvers, matrix assembly, Darcy flow, hybrid methods
visualization   - Plotting and animation utilities
utils           - Configuration, adaptive sampling, error metrics
"""

from .grid import GridGenerator
from .neural_network import (
    FieldNet,
    NSLNet,
    MultiScaleNSLNet,
    PressurePINN,
    ScaledPressurePINN,
    MultiScalePINN,
    SubNet,
    ScalePINNWrapper,
    NCMNet,
    FourierFeatureEncoder,
    TransformerFlowNet,
    TransformerConcentrationNet,
    create_flow_net,
    create_concentration_net,
)
from .fem import (
    FEMSolver,
    FEMMatrixAssembler,
    HybridSolver,
    DarcyFDMFlowSolver,
    solve_darcy_fdm,
    VEMDarcySolver,
    VEMDiffusionSolver,
    vem_grid_to_dof_values,
    vem_dof_to_grid_values,
)
from .visualization import (
    plot_results,
    plot_error_analysis,
    create_animation,
    plot_velocity_field,
    plot_convergence_history,
)
from .utils import (
    Config,
    AdaptiveSampler,
    compute_error_metrics,
    save_results,
    get_device,
)

__version__ = "0.2.0"
__author__ = "DCM Development Team"

__all__ = [
    # Grid
    "GridGenerator",
    # Neural Networks
    "FieldNet",
    "NSLNet",
    "MultiScaleNSLNet",
    "PressurePINN",
    "ScaledPressurePINN",
    "MultiScalePINN",
    "SubNet",
    "ScalePINNWrapper",
    "NCMNet",
    "FourierFeatureEncoder",
    "TransformerFlowNet",
    "TransformerConcentrationNet",
    "create_flow_net",
    "create_concentration_net",
    # FEM
    "FEMSolver",
    "FEMMatrixAssembler",
    "HybridSolver",
    "DarcyFDMFlowSolver",
    "solve_darcy_fdm",
    "VEMDarcySolver",
    "VEMDiffusionSolver",
    "vem_grid_to_dof_values",
    "vem_dof_to_grid_values",
    # Visualization
    "plot_results",
    "plot_error_analysis",
    "create_animation",
    "plot_velocity_field",
    "plot_convergence_history",
    # Utilities
    "Config",
    "AdaptiveSampler",
    "compute_error_metrics",
    "save_results",
    "get_device",
]
