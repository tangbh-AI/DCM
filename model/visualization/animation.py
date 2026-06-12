"""
Animation utilities for DCM time-dependent problems.

This module provides functions for creating animations of time-dependent
solutions and characteristic curves.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from typing import List, Tuple, Optional, Callable
import torch


def create_animation(X: np.ndarray, Y: np.ndarray,
                    time_series: List[np.ndarray],
                    dt: float,
                    titles: Optional[List[str]] = None,
                    figsize: Tuple[int, int] = (10, 8),
                    interval: int = 50,
                    save_path: Optional[str] = None):
    """
    Create animation of time-dependent solution.

    Args:
        X: X-coordinate meshgrid
        Y: Y-coordinate meshgrid
        time_series: List of solution arrays at different times
        dt: Time step
        titles: List of titles for each frame
        figsize: Figure size
        interval: Interval between frames in milliseconds
        save_path: Path to save animation (optional)
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Initial plot
    vmin = min(np.min(sol) for sol in time_series)
    vmax = max(np.max(sol) for sol in time_series)

    im = ax.contourf(X, Y, time_series[0], levels=50, vmin=vmin, vmax=vmax, cmap='jet')
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=12)
    ax.set_title('Time Evolution')
    ax.axis('equal')

    # Colorbar
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Concentration')

    def animate(frame):
        ax.clear()
        im = ax.contourf(X, Y, time_series[frame], levels=50, vmin=vmin, vmax=vmax, cmap='jet')
        time_text = ax.text(0.02, 0.95, f'Time = {frame * dt:.3f}', transform=ax.transAxes, fontsize=12)
        ax.set_title('Time Evolution')
        ax.axis('equal')
        return [im, time_text]

    anim = animation.FuncAnimation(fig, animate, frames=len(time_series),
                                 interval=interval, blit=False)

    if save_path:
        anim.save(save_path, writer='pillow', fps=20)

    plt.show()
    return anim


def create_characteristic_animation(X: np.ndarray, Y: np.ndarray,
                                  initial_points: np.ndarray,
                                  velocity_function: Callable,
                                  t_final: float,
                                  dt: float,
                                  n_steps: int,
                                  figsize: Tuple[int, int] = (10, 8)):
    """
    Create animation showing characteristic curves.

    Args:
        X: X-coordinate meshgrid
        Y: Y-coordinate meshgrid
        initial_points: Initial points for characteristics
        velocity_function: Function that returns velocity at given points
        t_final: Final time
        dt: Time step
        n_steps: Number of steps
        figsize: Figure size
    """
    fig, ax = plt.subplots(figsize=figsize)

    # Initialize plot
    ax.contourf(X, Y, np.zeros_like(X), levels=50, cmap='jet', alpha=0.3)
    lines = []
    points = []

    # Create line and point objects for each characteristic
    for i in range(len(initial_points)):
        line, = ax.plot([], [], 'k-', alpha=0.5)
        point, = ax.plot([], [], 'ro', markersize=6)
        lines.append(line)
        points.append(point)

    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, fontsize=12)
    ax.set_xlim(0, X.max())
    ax.set_ylim(0, Y.max())
    ax.set_title('Characteristic Curves')
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.axis('equal')

    def animate(frame):
        t = frame * dt
        time_text.set_text(f'Time = {t:.3f}')

        # Update characteristic curves
        current_points = initial_points.copy()
        for step in range(frame + 1):
            vel = velocity_function(current_points)
            current_points += vel * dt

        # Plot lines
        for i, (line, point, init_pt) in enumerate(zip(lines, points, initial_points)):
            # Interpolate points along the characteristic
            n_interp = min(frame + 1, 20)  # Show last 20 points
            if n_interp > 1:
                pts = np.array([init_pt + j * dt * velocity_function(init_pt + j * dt * velocity_function(init_pt)[:2])
                              for j in range(n_interp)])
                line.set_data(pts[:, 0], pts[:, 1])

            # Update current position
            current_pos = init_pt + t * velocity_function(init_pt)[:2]
            point.set_data([current_pos[0]], [current_pos[1]])

        return lines + points + [time_text]

    anim = animation.FuncAnimation(fig, animate, frames=n_steps,
                                 interval=50, blit=True)

    plt.show()
    return anim


def create_error_animation(X: np.ndarray, Y: np.ndarray,
                          exact_series: List[np.ndarray],
                          pred_series: List[np.ndarray],
                          dt: float,
                          figsize: Tuple[int, int] = (12, 5)):
    """
    Create animation comparing exact and predicted solutions.

    Args:
        X: X-coordinate meshgrid
        Y: Y-coordinate meshgrid
        exact_series: List of exact solution arrays
        pred_series: List of predicted solution arrays
        dt: Time step
        figsize: Figure size
    """
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=figsize)

    # Find global min/max for consistent color scale
    vmin_exact = min(np.min(sol) for sol in exact_series)
    vmax_exact = max(np.max(sol) for sol in exact_series)
    vmin_error = 0
    vmax_error = max(np.max(np.abs(pred - exact))
                   for pred, exact in zip(pred_series, exact_series))

    # Initial plots
    im1 = ax1.contourf(X, Y, exact_series[0], levels=50,
                      vmin=vmin_exact, vmax=vmax_exact, cmap='jet')
    im2 = ax2.contourf(X, Y, pred_series[0], levels=50,
                      vmin=vmin_exact, vmax=vmax_exact, cmap='jet')
    im3 = ax3.contourf(X, Y, np.abs(pred_series[0] - exact_series[0]),
                      levels=50, vmin=0, vmax=vmax_error, cmap='hot')

    # Titles and labels
    ax1.set_title('Exact')
    ax2.set_title('Predicted')
    ax3.set_title('Absolute Error')
    for ax in [ax1, ax2, ax3]:
        ax.axis('equal')

    # Time text
    time_text = fig.text(0.5, 0.95, '', ha='center', fontsize=12)

    # Colorbars
    plt.colorbar(im1, ax=ax1, label='Concentration')
    plt.colorbar(im2, ax=ax2, label='Concentration')
    plt.colorbar(im3, ax=ax3, label='Error')

    def animate(frame):
        # Clear and redraw
        for ax in [ax1, ax2, ax3]:
            ax.clear()

        # Update plots
        im1 = ax1.contourf(X, Y, exact_series[frame], levels=50,
                          vmin=vmin_exact, vmax=vmax_exact, cmap='jet')
        im2 = ax2.contourf(X, Y, pred_series[frame], levels=50,
                          vmin=vmin_exact, vmax=vmax_exact, cmap='jet')
        im3 = ax3.contourf(X, Y, np.abs(pred_series[frame] - exact_series[frame]),
                          levels=50, vmin=0, vmax=vmax_error, cmap='hot')

        # Reset titles and labels
        ax1.set_title('Exact')
        ax2.set_title('Predicted')
        ax3.set_title('Absolute Error')
        for ax in [ax1, ax2, ax3]:
            ax.axis('equal')

        # Update time text
        time_text.set_text(f'Time = {frame * dt:.3f}')

        return [im1, im2, im3, time_text]

    anim = animation.FuncAnimation(fig, animate, frames=len(exact_series),
                                 interval=50, blit=False)

    plt.tight_layout()
    plt.show()
    return anim