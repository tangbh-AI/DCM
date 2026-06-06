"""
DCM (Deep Characteristic Method) Library

A modular Python library for deep characteristic method simulations,
combining neural networks with finite element methods for solving
advection-diffusion and Darcy flow problems.

Modules
-------
grid            - Grid generation utilities for 2D domains (quad + tri)
neural_network  - Neural network architectures (PINN, NCM, Transformer)
fem             - FEM/VEM solvers, matrix assembly, Darcy flow, hybrid methods
visualization   - Plotting and animation utilities
utils           - Configuration, adaptive sampling, error metrics
examples        - Runnable example scripts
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
    # Pure-Python VEM (no FEALPy)
    MeshData,
    build_mesh_data,
    make_quad_mesh,
    tri_quad_rule_degree5,
    polygon_area_centroid,
    polygon_diameter,
    integral_polygon,
    ProblemData,
    DarcyResult,
    solve_darcy_mixed_vem,
    projected_velocity_at_cell_centers,
    cell_center_sampler,
    departure_points_rk4,
    channel_permeability_scalar,
    ScalarVEM,
    assemble_scalar_vem,
    nodal_interpolator,
    assemble_scalar_load,
    solve_transport_characteristic_vem,
    darcy_errors,
    concentration_error,
    # FEALPy VEM (optional)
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

__version__ = "0.3.0"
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
    # Pure VEM core
    "MeshData",
    "build_mesh_data",
    "make_quad_mesh",
    "tri_quad_rule_degree5",
    "polygon_area_centroid",
    "polygon_diameter",
    "integral_polygon",
    # mVEM Darcy
    "ProblemData",
    "DarcyResult",
    "solve_darcy_mixed_vem",
    "projected_velocity_at_cell_centers",
    "cell_center_sampler",
    "departure_points_rk4",
    "channel_permeability_scalar",
    # Scalar VEM concentration
    "ScalarVEM",
    "assemble_scalar_vem",
    "nodal_interpolator",
    "assemble_scalar_load",
    "solve_transport_characteristic_vem",
    "darcy_errors",
    "concentration_error",
    # FEALPy VEM (optional)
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
