"""
Finite Element Method (FEM) modules for DCM

Provides FEM solvers, matrix assembly utilities, Darcy flow solvers,
VEM solvers (via FEALPy), and hybrid NCM-FEM solvers for advection-diffusion problems.
"""

from .fem_solver import FEMSolver
from .fem_matrices import FEMMatrixAssembler
from .hybrid_solver import HybridSolver
from .darcy_solver import DarcyFDMFlowSolver, solve_darcy_fdm
from .vem_solver import (
    VEMDarcySolver,
    VEMDiffusionSolver,
    vem_grid_to_dof_values,
    vem_dof_to_grid_values,
)

__all__ = [
    "FEMSolver",
    "FEMMatrixAssembler",
    "HybridSolver",
    "DarcyFDMFlowSolver",
    "solve_darcy_fdm",
    "VEMDarcySolver",
    "VEMDiffusionSolver",
    "vem_grid_to_dof_values",
    "vem_dof_to_grid_values",
]
