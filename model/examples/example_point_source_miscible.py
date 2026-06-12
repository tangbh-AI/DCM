"""
Point‑source driven miscible displacement with Perlin-like random permeability.

This example demonstrates the viscosity-coupled Darcy–transport pipeline using
the model library's pure-Python mVEM and VEM solvers:

  - Perlin-like spatially-coherent random permeability field
  - Lowest-order mixed VEM for Darcy flow with point source/sink
  - Characteristic method (RK4) + linear conforming VEM for concentration transport
  - Quarter-power viscosity mixing rule
  - Sequential explicit viscosity–velocity coupling

All numerical components are imported from ``model.fem.*`` — no code
duplication from the standalone ``cm_vem/`` scripts.

Usage
-----
    conda run -n fealpy python -m model.examples.example_point_source_miscible

References
----------
.. [1] L. Beirão da Veiga et al., "Mixed Virtual Element Methods for
       general second order elliptic problems on polygonal meshes,"
       ESAIM: M2AN, 2016.
.. [2] A. Cangiani et al., "The conforming virtual element method for
       elliptic and parabolic problems," Math. Models Methods Appl. Sci., 2017.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Dict, Optional, Tuple

import numpy as np

os.environ["KMP_DUPLICATE_LIB_OK"] = "True"  # for macOS + matplotlib

# Make the model package importable when running this file as a script
sys.path.insert(
    0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
)

# ---------------------------------------------------------------------------
# Import everything from the model library
# ---------------------------------------------------------------------------
from model.fem.vem_core import (
    Array,
    MeshData,
    build_mesh_data,
    make_quad_mesh,
    integral_polygon,
)
from model.fem.mvem_solver import (
    ProblemData,
    DarcyResult,
    solve_darcy_mixed_vem,
    projected_velocity_at_cell_centers,
    cell_center_sampler,
    departure_points_rk4,
    channel_permeability_scalar,
    viscosity_from_concentration,
    find_cell_containing_point,
    make_perlin_like_field_sampler,
)
from model.fem.vem_concentration import (
    ScalarVEM,
    assemble_scalar_vem,
    nodal_interpolator,
    solve_transport_characteristic_vem,
)
from model.visualization.plot_utils import (
    plot_permeability_velocity,
    plot_concentration_frame,
)


# ===================================================================
# Problem factory
# ===================================================================

def default_point_source_problem(
    L: float = 1.0,
    phi: float = 1.0,
    d_m: float = 5e-5,
    mu_resident: float = 1.0,
    mu_injected: float = 0.2,
    perm_noise_grid_res: int = 128,
    perm_noise_octaves: int = 3,
    perm_noise_base_sigma: float = 6.0,
    perm_noise_seed: int = 42,
    perm_value_range: Tuple[float, float] = (1.0, 1000.0),
) -> ProblemData:
    """
    Point‑source driven flow with Perlin-like spatially coherent permeability.

    - Source at (0, 0.5), sink at (1, 0.5)
    - No-flow boundary conditions (g = 0 everywhere)
    - Concentration point source: s = (1-c) at the source cell
    - Sinuous high-K channel band modulated by multi-octave smoothed random field
    """
    # Build the spatially-coherent permeability sampler
    perm_sampler = make_perlin_like_field_sampler(
        L=L,
        grid_res=perm_noise_grid_res,
        value_range=perm_value_range,
        octaves=perm_noise_octaves,
        base_sigma_factor=perm_noise_base_sigma,
        seed=perm_noise_seed,
    )

    def K_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
        out = np.zeros((pts.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = k
        out[:, 1, 1] = k
        return out

    def K_inv_fun(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
        out = np.zeros((pts.shape[0], 2, 2), dtype=float)
        out[:, 0, 0] = 1.0 / k
        out[:, 1, 1] = 1.0 / k
        return out

    def div_u(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def g_f(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros((pts.shape[0], 2), dtype=float)

    def boundary_flux(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def c_initial(pts: Array) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def c_inlet(pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    def c_source(pts: Array, t: float) -> Array:
        pts = np.atleast_2d(pts)
        return np.zeros(pts.shape[0], dtype=float)

    return ProblemData(
        K_fun=K_fun,
        K_inv_fun=K_inv_fun,
        div_u=div_u,
        g_f=g_f,
        boundary_flux=boundary_flux,
        c_initial=c_initial,
        c_inlet=c_inlet,
        c_source=c_source,
        source_is_zero=True,
        phi=phi,
        d_m=d_m,
        L=L,
        mu_resident=mu_resident,
        mu_injected=mu_injected,
        point_source_strengths={
            (0.0, 0.5): 0.05,   # source
            (1.0, 0.5): -0.05,  # sink
        },
    )


# ===================================================================
# Save summary CSV
# ===================================================================

def save_summary_csv(
    output_dir: str, trans: Dict[str, object]
) -> str:
    """Save time-history of total mass and max concentration to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    path = os.path.join(output_dir, "transport_summary.csv")
    mass_history = np.asarray(trans["mass_history"])
    with open(path, "w", encoding="utf-8") as f:
        f.write("t,total_concentration_mass,max_concentration\n")
        for t, mass, cmax in mass_history:
            f.write(f"{t},{mass},{cmax}\n")
    return path


# ===================================================================
# Darcy refresh callback for viscosity coupling
# ===================================================================

def make_darcy_refresh_callback(
    mesh: MeshData, pde: ProblemData
) -> Callable:
    """
    Return a callback ``refresh(C) -> (darcy, u_cell, vel, umax)`` that
    re-solves the Darcy problem with updated concentration-dependent
    viscosity.
    """

    def refresh(C: Array):
        pde.concentration_sampler = nodal_interpolator(mesh.node, C)
        darcy_new = solve_darcy_mixed_vem(mesh, pde)
        u_cell_new = projected_velocity_at_cell_centers(darcy_new)
        speed_new = np.linalg.norm(u_cell_new, axis=1)
        umax_new = max(float(np.max(speed_new)), 1e-14)
        vel_new = cell_center_sampler(mesh, u_cell_new)
        return darcy_new, u_cell_new, vel_new, umax_new

    return refresh


# ===================================================================
# Experiment driver
# ===================================================================

def run_experiment(
    n: int = 64,
    T_end: float = 1.2,
    every_vis: int = 10,
    output_dir: str = "outputs_point_source_lib",
    d_m: float = 1e-4,
    phi: float = 0.1,
    mu_resident: float = 1.0,
    mu_injected: float = 0.2,
    viscosity_update_every: int = 10,
    # Perlin-like permeability field parameters
    perm_noise_grid_res: int = 128,
    perm_noise_octaves: int = 3,
    perm_noise_base_sigma: float = 6.0,
    perm_noise_seed: int = 42,
    perm_value_range: Tuple[float, float] = (1.0, 1000.0),
    fixed_dt: Optional[float] = 0.01,
):
    """
    Point‑source driven miscible displacement with Perlin-like random
    permeability, using the modular model library.

    Parameters
    ----------
    n : int
        Grid resolution (n × n quads).
    T_end : float
        Final simulation time.
    every_vis : int
        Save concentration frame every N steps (0 = no frames).
    output_dir : str
        Output directory for frames, CSV, and permeability plot.
    d_m : float
        Molecular diffusion coefficient.
    phi : float
        Porosity.
    mu_resident : float
        Resident fluid viscosity (c = 0).
    mu_injected : float
        Injected fluid viscosity (c = 1).
    viscosity_update_every : int
        Re-solve Darcy every N transport steps.
    perm_noise_grid_res : int
        Grid resolution for the Perlin-like random field.
    perm_noise_octaves : int
        Number of frequency octaves.
    perm_noise_base_sigma : float
        Gaussian sigma for the finest octave.
    perm_noise_seed : int
        Random seed for reproducibility.
    perm_value_range : tuple
        (min, max) permeability multiplier.
    fixed_dt : float or None
        Fixed time step.  If None, use CFL-based dt.
    """
    os.makedirs(output_dir, exist_ok=True)
    frames_dir = os.path.join(output_dir, "frames")

    # ---- 1. Build problem --------------------------------------------------
    pde = default_point_source_problem(
        L=1.0,
        phi=phi,
        d_m=d_m,
        mu_resident=mu_resident,
        mu_injected=mu_injected,
        perm_noise_grid_res=perm_noise_grid_res,
        perm_noise_octaves=perm_noise_octaves,
        perm_noise_base_sigma=perm_noise_base_sigma,
        perm_noise_seed=perm_noise_seed,
        perm_value_range=perm_value_range,
    )

    # ---- 2. Build mesh -----------------------------------------------------
    node, elem = make_quad_mesh(n, n, L=pde.L)
    mesh = build_mesh_data(node, elem)
    print(f"Mesh: {mesh.node.shape[0]} nodes, {len(mesh.elem)} elements, "
          f"{len(mesh.edge)} edges")

    # ---- 3. Initial concentration sampler for Darcy ------------------------
    C0 = pde.c_initial(mesh.node)
    pde.concentration_sampler = nodal_interpolator(mesh.node, C0)

    # ---- 4. Solve Darcy ----------------------------------------------------
    print("Solving Darcy flow with Perlin-like permeability and point "
          "source/sink ...")
    darcy = solve_darcy_mixed_vem(mesh, pde, verbose=True)

    # ---- 5. Permeability + velocity plot -----------------------------------
    pv_path = plot_permeability_velocity(mesh, pde, darcy, output_dir)

    # ---- 6. Darcy refresh callback for viscosity coupling ------------------
    refresh_cb = make_darcy_refresh_callback(mesh, pde)

    # ---- 7. Point source config for transport ------------------------------
    def point_source_strength(c_at_src: float, t: float) -> float:
        return 1.0 - c_at_src  # s = (1 - c)

    point_sources = {
        (0.0, 0.5): point_source_strength,
    }

    # ---- 8. Solve transport ------------------------------------------------
    print("Solving tracer transport ...")
    trans = solve_transport_characteristic_vem(
        mesh, pde, darcy,
        T_end=T_end,
        fixed_dt=fixed_dt,
        viscosity_update_every=viscosity_update_every,
        darcy_update_callback=refresh_cb,
        point_sources=point_sources,
        output_dir=frames_dir,
        every_vis=every_vis,
    )
    csv_path = save_summary_csv(output_dir, trans)

    # ---- 9. Report ---------------------------------------------------------
    print("\nExperiment finished.")
    print(f"  n                 = {n}")
    print(f"  T_end             = {T_end}")
    print(f"  dt                = {trans['dt']:.6e}")
    print(f"  time steps        = {trans['nsteps']}")
    print(f"  max |u_h|         = {trans['umax']:.6e}")
    print(f"  diffusion d_m     = {d_m:.6e}")
    print(f"  porosity phi      = {phi:.6e}")
    print(f"  mu_resident(c=0)  = {mu_resident:.6e}")
    print(f"  mu_injected(c=1)  = {mu_injected:.6e}")
    print(f"  viscosity update  = every {viscosity_update_every} step(s)")
    print(f"  Perlin seed       = {perm_noise_seed}")
    print(f"  Perlin octaves    = {perm_noise_octaves}")
    print(f"  K & u plot        = {pv_path}")
    print(f"  frames directory  = {frames_dir}")
    print(f"  summary CSV       = {csv_path}")

    return mesh, darcy, trans


# ===================================================================
# Main
# ===================================================================

if __name__ == "__main__":
    run_experiment(
        n=32,                     # small grid for quick test
        T_end=2.0,
        every_vis=20,
        output_dir="outputs_point_source_lib",
        d_m=1e-3,
        phi=1.0,
        mu_resident=0.6,
        mu_injected=1.2,
        viscosity_update_every=10,
        perm_noise_grid_res=64,
        perm_noise_octaves=4,
        perm_noise_base_sigma=6.0,
        perm_noise_seed=42,
        fixed_dt=0.01,
    )
