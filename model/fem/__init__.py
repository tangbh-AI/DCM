"""
Finite Element Method (FEM) modules for DCM

Provides FEM solvers, matrix assembly utilities, Darcy flow solvers,
VEM solvers (pure NumPy/SciPy and optional FEALPy), and hybrid
NCM-FEM solvers for advection-diffusion problems.
"""

from .fem_solver import FEMSolver
from .fem_matrices import FEMMatrixAssembler
from .hybrid_solver import HybridSolver
from .darcy_solver import DarcyFDMFlowSolver, solve_darcy_fdm

# Pure-Python VEM (no FEALPy required)
from .vem_core import (
    MeshData,
    build_mesh_data,
    make_quad_mesh,
    tri_quad_rule_degree5,
    tet_quad_rule_degree3,
    polygon_area_centroid,
    polygon_diameter,
    polygon_face_normal_area,
    integral_polygon,
    integral_polyhedron,
    integral_face,
    face_local_coords,
    cross2d,
    cross3d,
    triple_product,
    polyhedron_volume_centroid,
    polyhedron_diameter,
    make_hex_mesh,
    MeshData3D,
    build_mesh_data_3d,
)
from .mvem_solver import (
    ProblemData,
    DarcyResult,
    DarcyResult3D,
    solve_darcy_mixed_vem,
    solve_darcy_mixed_vem_3d,
    projected_velocity_at_cell_centers,
    projected_velocity_at_cell_centers_3d,
    cell_center_sampler,
    cell_center_sampler_3d,
    departure_points_rk4,
    departure_points_rk4_3d,
    channel_permeability_scalar,
    mh_eval_factory,
    mh_eval_factory_3d,
    scaled_m_eval,
    scaled_m_eval_3d,
    viscosity_from_concentration,
    find_cell_containing_point,
    make_perlin_like_field_sampler,
)
from .vem_concentration import (
    ScalarVEM,
    ScalarVEM3D,
    assemble_scalar_vem,
    assemble_scalar_vem_3d,
    nodal_interpolator,
    nodal_interpolator_3d,
    assemble_scalar_load,
    assemble_scalar_load_3d,
    solve_transport_characteristic_vem,
    solve_transport_characteristic_vem_3d,
    darcy_errors,
    concentration_error,
    left_boundary_nodes,
    left_boundary_nodes_3d,
)

# FEALPy-based VEM (optional — requires fealpy)
from .vem_solver import (
    VEMDarcySolver,
    VEMDiffusionSolver,
    vem_grid_to_dof_values,
    vem_dof_to_grid_values,
)

__all__ = [
    # FEM solvers
    "FEMSolver",
    "FEMMatrixAssembler",
    "HybridSolver",
    # Darcy FDM
    "DarcyFDMFlowSolver",
    "solve_darcy_fdm",
    # Pure VEM core (2D)
    "MeshData",
    "build_mesh_data",
    "make_quad_mesh",
    "tri_quad_rule_degree5",
    "polygon_area_centroid",
    "polygon_diameter",
    "integral_polygon",
    "cross2d",
    # Pure VEM core (3D)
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
    # mVEM Darcy (2D)
    "ProblemData",
    "DarcyResult",
    "solve_darcy_mixed_vem",
    "projected_velocity_at_cell_centers",
    "cell_center_sampler",
    "departure_points_rk4",
    "channel_permeability_scalar",
    "mh_eval_factory",
    "scaled_m_eval",
    # mVEM Darcy (3D)
    "DarcyResult3D",
    "solve_darcy_mixed_vem_3d",
    "projected_velocity_at_cell_centers_3d",
    "cell_center_sampler_3d",
    "departure_points_rk4_3d",
    "mh_eval_factory_3d",
    "scaled_m_eval_3d",
    # Viscosity and point-location utilities
    "viscosity_from_concentration",
    "find_cell_containing_point",
    "make_perlin_like_field_sampler",
    # Scalar VEM concentration (2D)
    "ScalarVEM",
    "assemble_scalar_vem",
    "nodal_interpolator",
    "assemble_scalar_load",
    "solve_transport_characteristic_vem",
    "darcy_errors",
    "concentration_error",
    "left_boundary_nodes",
    # Scalar VEM concentration (3D)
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
]
