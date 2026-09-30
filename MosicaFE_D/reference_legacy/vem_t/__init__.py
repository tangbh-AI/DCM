"""Compact public API for the polygonal mVEM--CM--VEM solver."""
from .problem import Example32
from .solver import Config, solve
from .convergence import convergence_study
from .mesh import make_mesh
from .visualization import plot_mesh, plot_solution

__all__ = ["Example32", "Config", "solve", "convergence_study", "make_mesh",
           "plot_mesh", "plot_solution"]
