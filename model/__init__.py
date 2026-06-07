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
    # Pure-Python VEM (no FEALPy) — 2D
    MeshData,
    build_mesh_data,
    make_quad_mesh,
    tri_quad_rule_degree5,
    polygon_area_centroid,
    polygon_diameter,
    integral_polygon,
    cross2d,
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
    left_boundary_nodes,
    # Pure-Python VEM — 3D
    MeshData3D,
    build_mesh_data_3d,
    make_hex_mesh,
    tet_quad_rule_degree3,
    polygon_face_normal_area,
    integral_polyhedron,
    integral_face,
    face_local_coords,
    cross3d,
    triple_product,
    polyhedron_volume_centroid,
    polyhedron_diameter,
    DarcyResult3D,
    solve_darcy_mixed_vem_3d,
    projected_velocity_at_cell_centers_3d,
    cell_center_sampler_3d,
    departure_points_rk4_3d,
    mh_eval_factory_3d,
    scaled_m_eval_3d,
    ScalarVEM3D,
    assemble_scalar_vem_3d,
    nodal_interpolator_3d,
    assemble_scalar_load_3d,
    solve_transport_characteristic_vem_3d,
    left_boundary_nodes_3d,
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
    # FEM — 2D
    "FEMSolver",
    "FEMMatrixAssembler",
    "HybridSolver",
    "DarcyFDMFlowSolver",
    "solve_darcy_fdm",
    "MeshData",
    "build_mesh_data",
    "make_quad_mesh",
    "tri_quad_rule_degree5",
    "polygon_area_centroid",
    "polygon_diameter",
    "integral_polygon",
    "cross2d",
    "ProblemData",
    "DarcyResult",
    "solve_darcy_mixed_vem",
    "projected_velocity_at_cell_centers",
    "cell_center_sampler",
    "departure_points_rk4",
    "channel_permeability_scalar",
    "ScalarVEM",
    "assemble_scalar_vem",
    "nodal_interpolator",
    "assemble_scalar_load",
    "solve_transport_characteristic_vem",
    "darcy_errors",
    "concentration_error",
    "left_boundary_nodes",
    # FEM — 3D
    "MeshData3D",
    "build_mesh_data_3d",
    "make_hex_mesh",
    "tet_quad_rule_degree3",
    "polygon_face_normal_area",
    "integral_polyhedron",
    "integral_face",
    "face_local_coords",
    "cross3d",
    "triple_product",
    "polyhedron_volume_centroid",
    "polyhedron_diameter",
    "DarcyResult3D",
    "solve_darcy_mixed_vem_3d",
    "projected_velocity_at_cell_centers_3d",
    "cell_center_sampler_3d",
    "departure_points_rk4_3d",
    "mh_eval_factory_3d",
    "scaled_m_eval_3d",
    "ScalarVEM3D",
    "assemble_scalar_vem_3d",
    "nodal_interpolator_3d",
    "assemble_scalar_load_3d",
    "solve_transport_characteristic_vem_3d",
    "left_boundary_nodes_3d",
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
