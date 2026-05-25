"""
Visualization utilities for DCM results.

This module provides functions for plotting numerical solutions,
error analysis, and comparison plots.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from typing import Tuple, Optional, Dict, Any
import torch


def plot_results(X: np.ndarray, Y: np.ndarray,
                 c_exact: np.ndarray, c_pred: np.ndarray,
                 error: np.ndarray,
                 titles: Optional[list] = None,
                 figsize: Tuple[int, int] = (15, 5),
                 cmap_exact: str = 'jet',
                 cmap_pred: str = 'jet',
                 cmap_error: str = 'viridis',
                 save_path: Optional[str] = None):
    """
    Plot exact solution, prediction, and error.

    Args:
        X: X-coordinate meshgrid
        Y: Y-coordinate meshgrid
        c_exact: Exact solution
        c_pred: Predicted solution
        error: Absolute error
        titles: List of titles for subplots
        figsize: Figure size
        cmap_exact: Colormap for exact solution
        cmap_pred: Colormap for prediction
        cmap_error: Colormap for error
        save_path: Path to save figure (optional)
    """
    if titles is None:
        titles = ['Exact Solution', 'Predicted Solution', 'Absolute Error']

    fig, axes = plt.subplots(1, 3, figsize=figsize)

    # Exact solution
    im1 = axes[0].contourf(X, Y, c_exact, levels=50, cmap=cmap_exact)
    axes[0].set_title(titles[0])
    fig.colorbar(im1, ax=axes[0])
    axes[0].axis('equal')

    # Predicted solution
    im2 = axes[1].contourf(X, Y, c_pred, levels=50, cmap=cmap_pred)
    axes[1].set_title(titles[1])
    fig.colorbar(im2, ax=axes[1])
    axes[1].axis('equal')

    # Error
    im3 = axes[2].contourf(X, Y, error, levels=50, cmap=cmap_error)
    axes[2].set_title(titles[2])
    fig.colorbar(im3, ax=axes[2])
    axes[2].axis('equal')

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')

    plt.show()


def plot_error_analysis(X: np.ndarray, Y: np.ndarray,
                       c_exact: np.ndarray, c_pred: np.ndarray,
                       error_metrics: Dict[str, float],
                       plot_type: str = 'contour'):
    """
    Plot detailed error analysis.

    Args:
        X: X-coordinate meshgrid
        Y: Y-coordinate meshgrid
        c_exact: Exact solution
        c_pred: Predicted solution
        error_metrics: Dictionary of error metrics
        plot_type: Type of plot ('contour', 'surface', 'both')
    """
    error = np.abs(c_pred - c_exact)

    if plot_type in ['contour', 'both']:
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Error contour
        im1 = axes[0, 0].contourf(X, Y, error, levels=30, cmap='hot')
        axes[0, 0].set_title('Error Distribution')
        fig.colorbar(im1, ax=axes[0, 0])

        # Error along x-axis (middle)
        mid_y = c_exact.shape[1] // 2
        axes[0, 1].plot(X[:, mid_y], error[:, mid_y], 'r-', linewidth=2)
        axes[0, 1].set_title('Error along y = 0.5')
        axes[0, 1].set_xlabel('x')
        axes[0, 1].set_ylabel('Error')
        axes[0, 1].grid(True)

        # Error histogram
        axes[1, 0].hist(error.flatten(), bins=50, alpha=0.7, color='red')
        axes[1, 0].set_title('Error Histogram')
        axes[1, 0].set_xlabel('Error')
        axes[1, 0].set_ylabel('Frequency')

        # Metrics text
        metrics_text = f"L2 Error: {error_metrics['L2_Error']:.4e}\n"
        metrics_text += f"L∞ Error: {error_metrics['L_Inf_Error']:.4e}\n"
        metrics_text += f"Relative L2: {error_metrics['Relative_L2_Error']:.4e}"

        axes[1, 1].text(0.1, 0.5, metrics_text, transform=axes[1, 1].transAxes,
                       fontsize=12, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].axis('off')

        plt.tight_layout()
        plt.show()

    if plot_type == 'surface':
        fig = plt.figure(figsize=(12, 5))

        # 3D surface plot
        ax1 = fig.add_subplot(121, projection='3d')
        surf1 = ax1.plot_surface(X, Y, c_exact, cmap='jet', alpha=0.8)
        ax1.set_title('Exact Solution')
        plt.colorbar(surf1, ax=ax1, shrink=0.5)

        ax2 = fig.add_subplot(122, projection='3d')
        surf2 = ax2.plot_surface(X, Y, c_pred, cmap='jet', alpha=0.8)
        ax2.set_title('Predicted Solution')
        plt.colorbar(surf2, ax=ax2, shrink=0.5)

        plt.tight_layout()
        plt.show()


def plot_convergence_history(loss_history: list,
                           metric_history: Optional[list] = None,
                           figsize: Tuple[int, int] = (10, 4)):
    """
    Plot training convergence history.

    Args:
        loss_history: List of loss values
        metric_history: List of metric values (optional)
        figsize: Figure size
    """
    fig, axes = plt.subplots(1, 2 if metric_history else 1, figsize=figsize)

    if metric_history:
        axes[0].semilogy(loss_history)
        axes[0].set_title('Training Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].grid(True)

        axes[1].semilogy(metric_history)
        axes[1].set_title('Metric History')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Metric')
        axes[1].grid(True)
    else:
        axes.semilogy(loss_history)
        axes.set_title('Training Loss')
        axes.set_xlabel('Epoch')
        axes.set_ylabel('Loss')
        axes.grid(True)

    plt.tight_layout()
    plt.show()


def plot_velocity_field(X: np.ndarray, Y: np.ndarray,
                        u: np.ndarray, v: np.ndarray,
                        step_size: int = 5,
                        figsize: Tuple[int, int] = (8, 8)):
    """
    Plot velocity field with streamlines.

    Args:
        X: X-coordinate meshgrid
        Y: Y-coordinate meshgrid
        u: X-component of velocity
        v: Y-component of velocity
        step_size: Step size for quiver plot
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Subsample for quiver plot
    X_sub = X[::step_size, ::step_size]
    Y_sub = Y[::step_size, ::step_size]
    u_sub = u[::step_size, ::step_size]
    v_sub = v[::step_size, ::step_size]

    # Quiver plot
    quiver = ax.quiver(X_sub, Y_sub, u_sub, v_sub,
                      np.sqrt(u_sub**2 + v_sub**2),
                      cmap='viridis', scale=20)

    # Streamlines
    ax.streamplot(X, Y, u, v, density=1.5, color='gray', alpha=0.5)

    ax.set_title('Velocity Field')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.axis('equal')
    plt.colorbar(quiver, ax=ax, label='Velocity Magnitude')
    plt.show()


def plot_multiple_solutions(X: np.ndarray, Y: np.ndarray,
                          solutions: dict,
                          figsize: Tuple[int, int] = (15, 5)):
    """
    Plot multiple solutions for comparison.

    Args:
        X: X-coordinate meshgrid
        Y: Y-coordinate meshgrid
        solutions: Dictionary of solution_name -> solution_array
        figsize: Figure size
    """
    n_solutions = len(solutions)
    fig, axes = plt.subplots(1, n_solutions, figsize=figsize)

    if n_solutions == 1:
        axes = [axes]

    for ax, (name, sol) in zip(axes, solutions.items()):
        im = ax.contourf(X, Y, sol, levels=50, cmap='jet')
        ax.set_title(name)
        fig.colorbar(im, ax=ax)
        ax.axis('equal')

    plt.tight_layout()
    plt.show()