"""
Visualization module for DCM

Provides visualization utilities for numerical results, error analysis,
velocity fields, convergence history, and animations.
"""

from .plot_utils import (
    plot_results,
    plot_error_analysis,
    plot_convergence_history,
    plot_velocity_field,
    plot_multiple_solutions,
    plot_permeability_velocity,
    plot_concentration_frame,
)
from .animation import (
    create_animation,
    create_characteristic_animation,
    create_error_animation,
)

__all__ = [
    # Plot utilities
    "plot_results",
    "plot_error_analysis",
    "plot_convergence_history",
    "plot_velocity_field",
    "plot_multiple_solutions",
    "plot_permeability_velocity",
    "plot_concentration_frame",
    # Animation
    "create_animation",
    "create_characteristic_animation",
    "create_error_animation",
]
