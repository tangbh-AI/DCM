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
    polygon_area_centroid,
    polygon_diameter,
    integral_polygon,
)
from .mvem_solver import (
    ProblemData,
    DarcyResult,
    solve_darcy_mixed_vem,
    projected_velocity_at_cell_centers,
    cell_center_sampler,
    departure_points_rk4,
    channel_permeability_scalar,
)
from .vem_concentration import (
    ScalarVEM,
    assemble_scalar_vem,
    nodal_interpolator,
    assemble_scalar_load,
    solve_transport_characteristic_vem,
    darcy_errors,
    concentration_error,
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
]
