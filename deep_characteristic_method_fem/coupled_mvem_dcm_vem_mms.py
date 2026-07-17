#!/usr/bin/env python3
"""
Coupled mVEM + DCM neural characteristics + scalar VEM solver
================================================================

This standalone program combines

1. k=1 H(div)-conforming mixed virtual element method (mVEM) for Darcy flow;
2. Deep Characteristic Method (DCM): a neural network represents concentration,
   while RK4 computes backward characteristic foot points;
3. k=1 conforming scalar virtual element method (VEM) for the implicit
   reaction-diffusion-source correction.

Manufactured problem on Omega=(0,1)^2
--------------------------------------

    K^{-1} u + grad(p) = g,
    div(u)              = f,

    phi*c_t + div(u*c - d_c*grad(c)) = q_c.

Darcy boundary and pressure normalization:

    u.n = u_exact.n on boundary(Omega),
    integral_Omega p = 0.

Concentration data:

    c = c_exact on boundary(Omega)  (zero for this manufactured solution),
    c(x,y,0) = c_exact(x,y,0).

The conservative transport equation is expanded as

    phi*c_t + u.grad(c) + c*div(u) - d_c*Delta(c) = q_c.

The characteristic substep solves only

    phi*c_t + u.grad(c) = 0,

so concentration is constant along X'(t)=u(X)/phi.  The remaining term
c*div(u), diffusion, and q_c are treated by the scalar VEM correction:

    [phi*M + dt*(d_c*K + R_div)] C^{n+1}
      = phi*M*C_char + dt*F_q.

Important implementation corrections relative to the earlier prototype:

* the mVEM Darcy solver includes the required zero-mean pressure constraint;
* concentration uses the Dirichlet boundary condition of this MMS example;
* characteristic trajectories that leave the domain use boundary data instead
  of silently clipping the concentration query;
* the c*div(u) reaction term required by the conservative equation is included;
* the scalar VEM is implemented here directly, avoiding dependence on FEALPy
  internal attributes/version-specific matrix layouts.

Dependencies: numpy, scipy, matplotlib, torch.  tqdm and pypardiso are optional.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from scipy.sparse import bmat, coo_matrix, csr_matrix, lil_matrix
from scipy.sparse.linalg import splu, spsolve as scipy_spsolve

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

try:
    import pypardiso

    def sparse_solve(matrix, rhs):
        return pypardiso.spsolve(matrix, rhs)

    SPARSE_SOLVER_NAME = "pardiso"
except ImportError:
    def sparse_solve(matrix, rhs):
        return scipy_spsolve(matrix, rhs)

    SPARSE_SOLVER_NAME = "superlu"


# ============================================================================
# 1. Configuration
# ============================================================================
@dataclass
class Config:
    """Master configuration, following the parameter style of the DCM program."""

    # Domain and mesh: N nodes per direction, h=L/(N-1)
    L: float = 1.0
    N: int = 129

    # Time
    T_end: float = 1
    dt: float = 1.0e-2

    # Darcy permeability K and manufactured potential
    K11: float = 1.0
    K12: float = 0.0
    K22: float = 1000.0
    potential_scale_x: float = 1.0
    potential_scale_y: float = 1.0e-3

    # Transport parameters
    phi: float = 0.25
    concentration_diffusion: float = 1.0e-2
    concentration_decay: float = 1.0

    # Mixed VEM parameters
    mvem_stabilization_scale: float = 1.0
    mvem_geometry_quad_order: int = 5
    mvem_rhs_quad_order: int = 8
    mvem_boundary_quad_order: int = 10
    mvem_error_quad_order: int = 10

    # Scalar VEM parameters
    scalar_mass_stab_scale: float = 1.0
    scalar_stiffness_stab_scale: float = 1.0
    scalar_quad_order: int = 6

    # DCM characteristic tracing
    use_rk4: bool = True
    characteristic_substeps: int = 1

    # Neural concentration representation
    mlp_hidden_width: int = 100
    mlp_depth: int = 4
    mlp_activation: str = "tanh"
    mlp_lr: float = 1e-3
    mlp_epochs_init: int = 50000
    mlp_epochs_adv: int = 25000
    mlp_epochs_sync: int = 600
    mlp_predict_batch: int = 32768
    mlp_early_stop: float = 1.0e-10
    boundary_loss_weight: float = 10.0
    sync_enabled: bool = True

    # The MMS is one-way coupled because K, g and f do not depend on c.
    # This switch exists only for framework experiments.
    resolve_darcy_each_step: bool = False

    # Diagnostics/output
    error_every: int = 5
    vis_every: int = 20
    save_figures: bool = True
    output_dir: str = "outputs/coupled_mvem_dcm_vem"
    figure_dpi: int = 130
    seed: int = 42
    verbose_training: bool = False
    torch_num_threads: int = 1

    @property
    def permeability(self) -> np.ndarray:
        K = np.array([[self.K11, self.K12], [self.K12, self.K22]], dtype=float)
        eigenvalues = np.linalg.eigvalsh(K)
        if np.min(eigenvalues) <= 0.0:
            raise ValueError("Permeability tensor K must be symmetric positive definite.")
        return K

    @property
    def inverse_permeability(self) -> np.ndarray:
        return np.linalg.inv(self.permeability)

    def validate(self) -> None:
        if self.L <= 0.0:
            raise ValueError("L must be positive.")
        if self.N < 3:
            raise ValueError("N must be at least 3.")
        if self.T_end <= 0.0 or self.dt <= 0.0:
            raise ValueError("T_end and dt must be positive.")
        if self.phi <= 0.0:
            raise ValueError("phi must be positive.")
        if self.concentration_diffusion < 0.0:
            raise ValueError("concentration_diffusion must be nonnegative.")
        if self.concentration_decay < 0.0:
            raise ValueError("concentration_decay must be nonnegative.")
        if self.characteristic_substeps < 1:
            raise ValueError("characteristic_substeps must be at least 1.")
        _ = self.permeability


# ============================================================================
# 2. Manufactured exact data
# ============================================================================
def exact_pressure(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    return x * x - y * y


def exact_pressure_gradient(x, y) -> np.ndarray:
    x = np.asarray(x)
    y = np.asarray(y)
    return np.stack((2.0 * x, -2.0 * y), axis=-1)


def exact_potential(x, y, cfg: Config):
    x = np.asarray(x)
    y = np.asarray(y)
    return (
        cfg.potential_scale_x * np.sin(np.pi * x)
        + cfg.potential_scale_y * np.sin(np.pi * y)
    )


def potential_gradient(x, y, cfg: Config) -> np.ndarray:
    x = np.asarray(x)
    y = np.asarray(y)
    shape = np.broadcast(x, y).shape
    dpsi_dx = cfg.potential_scale_x * np.pi * np.cos(np.pi * x)
    dpsi_dy = cfg.potential_scale_y * np.pi * np.cos(np.pi * y)
    return np.stack(
        (
            np.broadcast_to(dpsi_dx, shape),
            np.broadcast_to(dpsi_dy, shape),
        ),
        axis=-1,
    )


def exact_velocity(x, y, cfg: Config) -> np.ndarray:
    grad_psi = potential_gradient(x, y, cfg)
    return grad_psi @ cfg.permeability.T


def divergence_source(x, y, cfg: Config):
    x = np.asarray(x)
    y = np.asarray(y)
    # psi_xy=0, so K12 does not contribute to div(K grad(psi)).
    return -np.pi**2 * (
        cfg.K11 * cfg.potential_scale_x * np.sin(np.pi * x)
        + cfg.K22 * cfg.potential_scale_y * np.sin(np.pi * y)
    )


def momentum_source(x, y, cfg: Config) -> np.ndarray:
    return potential_gradient(x, y, cfg) + exact_pressure_gradient(x, y)


def exact_concentration(x, y, time, cfg: Config):
    x, y, time = np.broadcast_arrays(np.asarray(x), np.asarray(y), np.asarray(time))
    return (
        np.exp(-cfg.concentration_decay * time)
        * np.sin(np.pi * x)
        * np.sin(np.pi * y)
    )


def exact_concentration_time_derivative(x, y, time, cfg: Config):
    return -cfg.concentration_decay * exact_concentration(x, y, time, cfg)


def exact_concentration_gradient(x, y, time, cfg: Config) -> np.ndarray:
    x, y, time = np.broadcast_arrays(np.asarray(x), np.asarray(y), np.asarray(time))
    factor = np.exp(-cfg.concentration_decay * time)
    dc_dx = factor * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    dc_dy = factor * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    return np.stack((dc_dx, dc_dy), axis=-1)


def exact_concentration_laplacian(x, y, time, cfg: Config):
    return -2.0 * np.pi**2 * exact_concentration(x, y, time, cfg)


def concentration_source(x, y, time, cfg: Config):
    """q_c for phi*c_t + div(u*c-d_c*grad(c)) = q_c."""
    c = exact_concentration(x, y, time, cfg)
    c_t = exact_concentration_time_derivative(x, y, time, cfg)
    grad_c = exact_concentration_gradient(x, y, time, cfg)
    laplace_c = exact_concentration_laplacian(x, y, time, cfg)
    velocity = exact_velocity(x, y, cfg)
    div_velocity = divergence_source(x, y, cfg)
    convection = np.sum(velocity * grad_c, axis=-1)
    return (
        cfg.phi * c_t
        + convection
        + c * div_velocity
        - cfg.concentration_diffusion * laplace_c
    )


def concentration_dirichlet_boundary(x, y, time, cfg: Config):
    return exact_concentration(x, y, time, cfg)


def gauss_legendre(order: int) -> Tuple[np.ndarray, np.ndarray]:
    if order < 1:
        raise ValueError("Gauss quadrature order must be at least one.")
    return np.polynomial.legendre.leggauss(order)


# ============================================================================
# 3. k=1 mixed VEM Darcy solver from the verified first program
# ============================================================================
class MixedDarcyVEMK1:
    """k=1 H(div)-conforming mixed VEM on a uniform square mesh."""

    NUM_LOCAL_EDGES = 4
    NUM_LOCAL_VELOCITY_DOFS = 9
    NUM_PROJECTED_POLYNOMIALS = 5

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.K = cfg.permeability
        self.K_inv = cfg.inverse_permeability
        self.num_nodes = int(cfg.N)
        self.nx = self.num_nodes - 1
        self.ny = self.num_nodes - 1
        self.L = float(cfg.L)
        self.h = self.L / self.nx
        self.cell_area = self.h**2
        self.cell_diameter = np.sqrt(2.0) * self.h
        self.num_cells = self.nx * self.ny

        self._build_mesh_topology()
        self.num_velocity_dofs = 2 * self.num_edges + self.num_cells

        (
            self.local_D,
            self.local_projector,
            self.local_A,
            self.local_divergence,
            self.local_projection_condition,
        ) = self._build_local_mvem_matrices()

        self._assembled = None

    def cell_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def vertical_edge_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def horizontal_edge_id(self, i: int, j: int) -> int:
        return self.num_vertical_edges + i * (self.ny + 1) + j

    def _build_mesh_topology(self) -> None:
        self.num_vertical_edges = (self.nx + 1) * self.ny
        self.num_horizontal_edges = self.nx * (self.ny + 1)
        self.num_edges = self.num_vertical_edges + self.num_horizontal_edges

        self.cell_edges = np.empty((self.num_cells, 4), dtype=np.int64)
        self.cell_edge_signs = np.empty((self.num_cells, 4), dtype=float)
        self.cell_centers = np.empty((self.num_cells, 2), dtype=float)
        self.cell_vertices = np.empty((self.num_cells, 4, 2), dtype=float)

        # Local vertices/edges are counter-clockwise: bottom, right, top, left.
        # Only the zero-order normal moment changes sign under orientation reversal.
        local_zero_moment_signs = np.array([1.0, 1.0, -1.0, -1.0])

        for i in range(self.nx):
            for j in range(self.ny):
                cell = self.cell_id(i, j)
                x0, x1 = i * self.h, (i + 1) * self.h
                y0, y1 = j * self.h, (j + 1) * self.h
                self.cell_vertices[cell] = np.array(
                    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float
                )
                self.cell_centers[cell] = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
                self.cell_edges[cell] = np.array(
                    [
                        self.horizontal_edge_id(i, j),
                        self.vertical_edge_id(i + 1, j),
                        self.horizontal_edge_id(i, j + 1),
                        self.vertical_edge_id(i, j),
                    ],
                    dtype=np.int64,
                )
                self.cell_edge_signs[cell] = local_zero_moment_signs

        self.edge_start = np.empty((self.num_edges, 2), dtype=float)
        self.edge_end = np.empty((self.num_edges, 2), dtype=float)
        self.edge_is_boundary = np.zeros(self.num_edges, dtype=bool)

        for i in range(self.nx + 1):
            x = i * self.h
            for j in range(self.ny):
                edge = self.vertical_edge_id(i, j)
                self.edge_start[edge] = (x, j * self.h)
                self.edge_end[edge] = (x, (j + 1) * self.h)
                self.edge_is_boundary[edge] = i == 0 or i == self.nx

        for i in range(self.nx):
            for j in range(self.ny + 1):
                edge = self.horizontal_edge_id(i, j)
                self.edge_start[edge] = (i * self.h, j * self.h)
                self.edge_end[edge] = ((i + 1) * self.h, j * self.h)
                self.edge_is_boundary[edge] = j == 0 or j == self.ny

        self.boundary_edges = np.flatnonzero(self.edge_is_boundary)

    @staticmethod
    def _scaled_monomials(x: float, y: float, xk: float, yk: float, hk: float):
        xi = (x - xk) / hk
        eta = (y - yk) / hk
        return np.array([xi, eta, xi * xi, xi * eta, eta * eta], dtype=float)

    @staticmethod
    def _scaled_gradient_basis(
        x: float, y: float, xk: float, yk: float, hk: float
    ) -> np.ndarray:
        xi = (x - xk) / hk
        eta = (y - yk) / hk
        return np.array(
            [
                [1.0, 0.0, 2.0 * xi, eta, 0.0],
                [0.0, 1.0, 0.0, xi, 2.0 * eta],
            ],
            dtype=float,
        )

    def _projected_vector_basis(
        self, x: float, y: float, xk: float, yk: float, hk: float
    ) -> np.ndarray:
        return self.K @ self._scaled_gradient_basis(x, y, xk, yk, hk)

    def _build_local_mvem_matrices(self):
        vertices = self.cell_vertices[0]
        xk, yk = self.cell_centers[0]
        hk = self.cell_diameter
        area = self.cell_area
        ndof = self.NUM_LOCAL_VELOCITY_DOFS
        npoly = self.NUM_PROJECTED_POLYNOMIALS

        next_vertex = np.roll(np.arange(4), -1)
        x = vertices[:, 0]
        y = vertices[:, 1]
        edge_midpoints = 0.5 * (vertices + vertices[next_vertex])

        normals_scaled = np.column_stack((y[next_vertex] - y, x - x[next_vertex]))
        tangents_scaled = np.column_stack((-normals_scaled[:, 1], normals_scaled[:, 0]))

        D = np.zeros((ndof, npoly), dtype=float)
        for edge in range(4):
            a = edge
            b = next_vertex[edge]
            qa = self._projected_vector_basis(x[a], y[a], xk, yk, hk)
            qb = self._projected_vector_basis(x[b], y[b], xk, yk, hk)
            D[edge] = 0.5 * normals_scaled[edge] @ (qa + qb)
            D[4 + edge] = normals_scaled[edge] @ (qb - qa) / 12.0
            D[8] += 0.5 * tangents_scaled[edge] @ (qa + qb)

        points, weights = gauss_legendre(self.cfg.mvem_geometry_quad_order)
        jacobian = 0.25 * self.h**2
        integrated_monomials = np.zeros(npoly, dtype=float)
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                integrated_monomials += (
                    wx * wy * jacobian
                    * self._scaled_monomials(xq, yq, xk, yk, hk)
                )

        divergence_coefficients = np.zeros(ndof, dtype=float)
        divergence_coefficients[:4] = 1.0 / area
        interior_term = np.outer(integrated_monomials, divergence_coefficients)

        rij = np.zeros((ndof, 4), dtype=float)
        sij = np.zeros((ndof, 4), dtype=float)
        rij[:4] = np.eye(4)
        sij[4:8] = np.eye(4)
        value_at_start = rij - 6.0 * sij
        value_at_mid = rij
        value_at_end = rij + 6.0 * sij

        boundary_term = np.zeros((npoly, ndof), dtype=float)
        for edge in range(4):
            a = edge
            b = next_vertex[edge]
            ma = self._scaled_monomials(x[a], y[a], xk, yk, hk)
            mm = self._scaled_monomials(
                edge_midpoints[edge, 0], edge_midpoints[edge, 1], xk, yk, hk
            )
            mb = self._scaled_monomials(x[b], y[b], xk, yk, hk)
            boundary_term += (
                np.outer(ma, value_at_start[:, edge])
                + 4.0 * np.outer(mm, value_at_mid[:, edge])
                + np.outer(mb, value_at_end[:, edge])
            ) / 6.0

        Bs = hk * (-interior_term + boundary_term)
        Gs = Bs @ D
        Gs = 0.5 * (Gs + Gs.T)
        condition = np.linalg.cond(Gs)
        if not np.isfinite(condition) or condition > 1.0e12:
            raise RuntimeError(f"Local projection matrix is ill-conditioned: {condition:.3e}")

        Pis = np.linalg.solve(Gs, Bs)
        Pi_dof = D @ Pis
        consistency = Pis.T @ Gs @ Pis
        kernel = np.eye(ndof) - Pi_dof
        stabilization_weight = (
            self.cfg.mvem_stabilization_scale * np.linalg.norm(self.K_inv, ord="fro")
        )
        local_A = consistency + stabilization_weight * (kernel.T @ kernel)
        local_A = 0.5 * (local_A + local_A.T)

        local_divergence = np.zeros(ndof, dtype=float)
        local_divergence[:4] = 1.0

        reproduction_error = np.linalg.norm(Pis @ D - np.eye(npoly), ord=np.inf)
        if reproduction_error > 1.0e-10:
            raise RuntimeError(
                f"K grad(P2) polynomial reproduction failed: {reproduction_error:.3e}"
            )

        return D, Pis, local_A, local_divergence, condition

    def _local_momentum_rhs(self, cell: int) -> np.ndarray:
        xk, yk = self.cell_centers[cell]
        hk = self.cell_diameter
        points, weights = gauss_legendre(self.cfg.mvem_rhs_quad_order)
        jacobian = 0.25 * self.h**2
        source_moments = np.zeros(self.NUM_PROJECTED_POLYNOMIALS, dtype=float)
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                weight = wx * wy * jacobian
                q = self._projected_vector_basis(xq, yq, xk, yk, hk)
                source_moments += weight * (q.T @ momentum_source(xq, yq, self.cfg))
        return self.local_projector.T @ source_moments

    def _local_divergence_rhs(self, cell: int) -> float:
        xk, yk = self.cell_centers[cell]
        points, weights = gauss_legendre(self.cfg.mvem_rhs_quad_order)
        jacobian = 0.25 * self.h**2
        value = 0.0
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                value += wx * wy * jacobian * float(
                    divergence_source(xq, yq, self.cfg)
                )
        return value

    def _cell_velocity_map(self, cell: int) -> Tuple[np.ndarray, np.ndarray]:
        edges = self.cell_edges[cell]
        local_to_global = np.concatenate(
            (
                edges,
                self.num_edges + edges,
                np.array([2 * self.num_edges + cell], dtype=np.int64),
            )
        )
        signs = np.concatenate((self.cell_edge_signs[cell], np.ones(5)))
        return local_to_global, signs

    def assemble(self):
        if self._assembled is not None:
            return self._assembled

        ndof = self.NUM_LOCAL_VELOCITY_DOFS
        entries_per_cell = ndof * ndof
        rows_A = np.empty(self.num_cells * entries_per_cell, dtype=np.int64)
        cols_A = np.empty_like(rows_A)
        vals_A = np.empty(self.num_cells * entries_per_cell, dtype=float)
        rows_C = np.empty(self.num_cells * ndof, dtype=np.int64)
        cols_C = np.empty_like(rows_C)
        vals_C = np.empty(self.num_cells * ndof, dtype=float)

        momentum_rhs = np.zeros(self.num_velocity_dofs, dtype=float)
        divergence_rhs = np.zeros(self.num_cells, dtype=float)

        for cell in range(self.num_cells):
            local_to_global, signs = self._cell_velocity_map(cell)
            signed_A = signs[:, None] * self.local_A * signs[None, :]
            signed_divergence = signs * self.local_divergence
            signed_momentum_rhs = signs * self._local_momentum_rhs(cell)

            a_slice = slice(cell * entries_per_cell, (cell + 1) * entries_per_cell)
            rows_A[a_slice] = np.repeat(local_to_global, ndof)
            cols_A[a_slice] = np.tile(local_to_global, ndof)
            vals_A[a_slice] = signed_A.ravel()

            c_slice = slice(cell * ndof, (cell + 1) * ndof)
            rows_C[c_slice] = cell
            cols_C[c_slice] = local_to_global
            vals_C[c_slice] = signed_divergence

            np.add.at(momentum_rhs, local_to_global, signed_momentum_rhs)
            divergence_rhs[cell] = self._local_divergence_rhs(cell)

        A = coo_matrix(
            (vals_A, (rows_A, cols_A)),
            shape=(self.num_velocity_dofs, self.num_velocity_dofs),
        ).tocsr()
        C = coo_matrix(
            (vals_C, (rows_C, cols_C)),
            shape=(self.num_cells, self.num_velocity_dofs),
        ).tocsr()
        self._assembled = (A, C, momentum_rhs, divergence_rhs)
        return self._assembled

    def _boundary_velocity_values(self) -> np.ndarray:
        values = np.zeros(self.num_velocity_dofs, dtype=float)
        points, weights = gauss_legendre(self.cfg.mvem_boundary_quad_order)
        for edge in self.boundary_edges:
            z0 = self.edge_start[edge]
            z1 = self.edge_end[edge]
            tangent = z1 - z0
            edge_length = np.linalg.norm(tangent)
            if edge_length <= 0.0:
                raise RuntimeError("Zero-length edge detected.")
            normal_scaled = np.array([tangent[1], -tangent[0]])
            dof0 = 0.0
            dof1 = 0.0
            for t, weight in zip(points, weights):
                point = 0.5 * ((1.0 - t) * z0 + (1.0 + t) * z1)
                un_scaled = float(
                    exact_velocity(point[0], point[1], self.cfg) @ normal_scaled
                )
                dof0 += 0.5 * weight * un_scaled
                dof1 += 0.25 * weight * t * un_scaled
            values[edge] = dof0
            values[self.num_edges + edge] = dof1
        values[np.abs(values) < 1.0e-14] = 0.0
        return values

    def solve(self) -> Dict[str, np.ndarray | float]:
        A, C, momentum_rhs, divergence_rhs = self.assemble()
        boundary_values = self._boundary_velocity_values()

        boundary_velocity_dofs = np.concatenate(
            (self.boundary_edges, self.num_edges + self.boundary_edges)
        )
        is_boundary = np.zeros(self.num_velocity_dofs, dtype=bool)
        is_boundary[boundary_velocity_dofs] = True
        free_velocity_dofs = np.flatnonzero(~is_boundary)

        prescribed = boundary_values[boundary_velocity_dofs]
        A_ff = A[free_velocity_dofs][:, free_velocity_dofs].tocsr()
        A_fb = A[free_velocity_dofs][:, boundary_velocity_dofs]
        C_f = C[:, free_velocity_dofs].tocsr()
        C_b = C[:, boundary_velocity_dofs]

        rhs_u = momentum_rhs[free_velocity_dofs] - A_fb @ prescribed
        rhs_div = divergence_rhs - C_b @ prescribed

        zero_pressure = csr_matrix((self.num_cells, self.num_cells), dtype=float)
        pressure_mean_column = csr_matrix(
            np.full((self.num_cells, 1), self.cell_area, dtype=float)
        )
        zero_scalar = csr_matrix((1, 1), dtype=float)

        system = bmat(
            [
                [A_ff, C_f.T, None],
                [C_f, zero_pressure, pressure_mean_column],
                [None, pressure_mean_column.T, zero_scalar],
            ],
            format="csr",
        )
        rhs = np.concatenate((rhs_u, rhs_div, np.zeros(1)))
        saddle_solution = sparse_solve(system, rhs)
        if not np.all(np.isfinite(saddle_solution)):
            raise RuntimeError("Sparse Darcy solve failed: NaN or Inf encountered.")

        num_free = free_velocity_dofs.size
        velocity_dofs = boundary_values.copy()
        velocity_dofs[free_velocity_dofs] = saddle_solution[:num_free]
        pressure = -saddle_solution[num_free : num_free + self.num_cells]
        pressure -= np.average(pressure, weights=np.full(self.num_cells, self.cell_area))

        mass_residual = C @ velocity_dofs - divergence_rhs
        return {
            "velocity_dofs": velocity_dofs,
            "pressure": pressure,
            "free_velocity_dofs": free_velocity_dofs,
            "h": self.h,
            "mass_residual_l2": float(np.linalg.norm(mass_residual)),
        }

    def local_velocity_coefficients(
        self, velocity_dofs: np.ndarray, cell: int
    ) -> np.ndarray:
        local_to_global, signs = self._cell_velocity_map(cell)
        local_dofs = signs * velocity_dofs[local_to_global]
        return self.local_projector @ local_dofs

    def velocity_at_points(self, velocity_dofs: np.ndarray, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        original_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 2)
        clipped = np.clip(flat, 0.0, self.L)
        ii = np.minimum((clipped[:, 0] / self.h).astype(int), self.nx - 1)
        jj = np.minimum((clipped[:, 1] / self.h).astype(int), self.ny - 1)
        cells = ii * self.ny + jj
        out = np.empty((flat.shape[0], 2), dtype=float)
        for cell in np.unique(cells):
            mask = cells == cell
            xk, yk = self.cell_centers[cell]
            coeff = self.local_velocity_coefficients(velocity_dofs, int(cell))
            for idx in np.flatnonzero(mask):
                xq, yq = clipped[idx]
                q = self._projected_vector_basis(
                    xq, yq, xk, yk, self.cell_diameter
                )
                out[idx] = q @ coeff
        return out.reshape(original_shape + (2,))

    def cell_divergence(self, velocity_dofs: np.ndarray) -> np.ndarray:
        div = np.empty(self.num_cells, dtype=float)
        for cell in range(self.num_cells):
            local_to_global, signs = self._cell_velocity_map(cell)
            local_dofs = signs * velocity_dofs[local_to_global]
            div[cell] = float(self.local_divergence @ local_dofs) / self.cell_area
        return div

    def pressure_grid(self, pressure: np.ndarray) -> np.ndarray:
        grid = np.zeros((self.num_nodes, self.num_nodes), dtype=float)
        count = np.zeros_like(grid)
        pcell = np.asarray(pressure).reshape(self.nx, self.ny)
        for i in range(self.nx):
            for j in range(self.ny):
                val = pcell[i, j]
                grid[i : i + 2, j : j + 2] += val
                count[i : i + 2, j : j + 2] += 1.0
        return grid / np.maximum(count, 1.0)

    def velocity_grid(self, velocity_dofs: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.linspace(0.0, self.L, self.num_nodes)
        y = np.linspace(0.0, self.L, self.num_nodes)
        X, Y = np.meshgrid(x, y, indexing="ij")
        pts = np.stack((X.ravel(), Y.ravel()), axis=1)
        vel = self.velocity_at_points(velocity_dofs, pts).reshape(
            self.num_nodes, self.num_nodes, 2
        )
        return vel[..., 0], vel[..., 1]

    def compute_errors(self, solution: Dict[str, np.ndarray | float]):
        velocity_dofs = np.asarray(solution["velocity_dofs"])
        pressure = np.asarray(solution["pressure"])
        points, weights = gauss_legendre(self.cfg.mvem_error_quad_order)
        jacobian = 0.25 * self.h**2

        velocity_error_sq = 0.0
        pressure_error_sq = 0.0
        velocity_exact_sq = 0.0
        pressure_exact_sq = 0.0

        for cell in range(self.num_cells):
            xk, yk = self.cell_centers[cell]
            coefficients = self.local_velocity_coefficients(velocity_dofs, cell)
            for xi_q, wx in zip(points, weights):
                xq = xk + 0.5 * self.h * xi_q
                for eta_q, wy in zip(points, weights):
                    yq = yk + 0.5 * self.h * eta_q
                    weight = wx * wy * jacobian
                    q = self._projected_vector_basis(
                        xq, yq, xk, yk, self.cell_diameter
                    )
                    velocity_h = q @ coefficients
                    velocity_ex = exact_velocity(xq, yq, self.cfg)
                    pressure_ex = float(exact_pressure(xq, yq))
                    velocity_error_sq += weight * float(
                        np.dot(velocity_h - velocity_ex, velocity_h - velocity_ex)
                    )
                    pressure_error_sq += weight * (pressure[cell] - pressure_ex) ** 2
                    velocity_exact_sq += weight * float(np.dot(velocity_ex, velocity_ex))
                    pressure_exact_sq += weight * pressure_ex**2

        velocity_error = np.sqrt(velocity_error_sq)
        pressure_error = np.sqrt(pressure_error_sq)
        return {
            "velocity_l2": velocity_error,
            "pressure_l2": pressure_error,
            "velocity_relative": velocity_error / np.sqrt(velocity_exact_sq),
            "pressure_relative": pressure_error / np.sqrt(pressure_exact_sq),
        }


# ============================================================================
# 4. Standalone k=1 conforming scalar VEM on the same square mesh
# ============================================================================
class ScalarConformingVEMK1:
    """
    Projection-based k=1 conforming scalar VEM.

    Vertex values are the local DOFs.  The H1 projector onto P1 is computed
    from boundary DOFs.  Mass and stiffness matrices use polynomial consistency
    plus stabilization on the projector kernel.  This is self-contained and
    avoids relying on FEALPy's internal PI0/PI1/SM/SS data structures.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.N = int(cfg.N)
        self.nx = self.N - 1
        self.ny = self.N - 1
        self.L = float(cfg.L)
        self.h = self.L / self.nx
        self.area = self.h**2
        self.cell_diameter = np.sqrt(2.0) * self.h
        self.num_cells = self.nx * self.ny
        self.num_dofs = self.N * self.N

        x = np.linspace(0.0, self.L, self.N)
        y = np.linspace(0.0, self.L, self.N)
        self.X, self.Y = np.meshgrid(x, y, indexing="ij")
        self.points = np.stack((self.X.ravel(), self.Y.ravel()), axis=1)

        self.cell_nodes = np.empty((self.num_cells, 4), dtype=np.int64)
        self.cell_centers = np.empty((self.num_cells, 2), dtype=float)
        self.cell_vertices = np.empty((self.num_cells, 4, 2), dtype=float)
        for i in range(self.nx):
            for j in range(self.ny):
                cell = i * self.ny + j
                n00 = i * self.N + j
                n10 = (i + 1) * self.N + j
                n11 = (i + 1) * self.N + (j + 1)
                n01 = i * self.N + (j + 1)
                self.cell_nodes[cell] = [n00, n10, n11, n01]
                vertices = self.points[self.cell_nodes[cell]]
                self.cell_vertices[cell] = vertices
                self.cell_centers[cell] = vertices.mean(axis=0)

        boundary = (
            np.isclose(self.points[:, 0], 0.0)
            | np.isclose(self.points[:, 0], self.L)
            | np.isclose(self.points[:, 1], 0.0)
            | np.isclose(self.points[:, 1], self.L)
        )
        self.boundary_dofs = np.flatnonzero(boundary)
        self.free_dofs = np.flatnonzero(~boundary)
        self.boundary_mask = boundary

        (
            self.local_D,
            self.local_projector,
            self.local_mass,
            self.local_stiffness,
            self.local_H,
        ) = self._build_local_matrices()
        self.M, self.K = self._assemble_global_matrices()

    def _scaled_basis(self, x, y, center):
        xi = (x - center[0]) / self.cell_diameter
        eta = (y - center[1]) / self.cell_diameter
        return np.array([1.0, xi, eta], dtype=float)

    def _build_local_matrices(self):
        vertices = self.cell_vertices[0]
        center = self.cell_centers[0]
        nv = 4
        D = np.vstack([self._scaled_basis(x, y, center) for x, y in vertices])

        B = np.zeros((3, nv), dtype=float)
        B[0, :] = 1.0 / nv
        grad_basis = np.array(
            [[0.0, 0.0], [1.0 / self.cell_diameter, 0.0], [0.0, 1.0 / self.cell_diameter]],
            dtype=float,
        )

        for e in range(nv):
            a = e
            b = (e + 1) % nv
            tangent = vertices[b] - vertices[a]
            length = np.linalg.norm(tangent)
            normal = np.array([tangent[1], -tangent[0]]) / length
            for alpha in (1, 2):
                contribution = 0.5 * length * float(normal @ grad_basis[alpha])
                B[alpha, a] += contribution
                B[alpha, b] += contribution

        G = B @ D
        G = 0.5 * (G + G.T)
        projector = np.linalg.solve(G, B)
        dof_projector = D @ projector
        reproduction_error = np.linalg.norm(projector @ D - np.eye(3), ord=np.inf)
        if reproduction_error > 1.0e-11:
            raise RuntimeError(
                f"Scalar VEM P1 reproduction failed: {reproduction_error:.3e}"
            )

        points, weights = gauss_legendre(self.cfg.scalar_quad_order)
        jacobian = 0.25 * self.h**2
        H = np.zeros((3, 3), dtype=float)
        Ggrad = np.zeros((3, 3), dtype=float)
        for xi_q, wx in zip(points, weights):
            xq = center[0] + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = center[1] + 0.5 * self.h * eta_q
                w = wx * wy * jacobian
                m = self._scaled_basis(xq, yq, center)
                H += w * np.outer(m, m)
                Ggrad += w * (grad_basis @ grad_basis.T)

        kernel = np.eye(nv) - dof_projector
        K_cons = projector.T @ Ggrad @ projector
        positive_trace = max(float(np.trace(K_cons)), 1.0e-14)
        alpha_k = self.cfg.scalar_stiffness_stab_scale * positive_trace / 2.0
        K_local = K_cons + alpha_k * (kernel.T @ kernel)

        M_cons = projector.T @ H @ projector
        alpha_m = self.cfg.scalar_mass_stab_scale * self.area / nv
        M_local = M_cons + alpha_m * (kernel.T @ kernel)

        return (
            D,
            projector,
            0.5 * (M_local + M_local.T),
            0.5 * (K_local + K_local.T),
            H,
        )

    def _assemble_global_matrices(self) -> Tuple[csr_matrix, csr_matrix]:
        M = lil_matrix((self.num_dofs, self.num_dofs), dtype=float)
        K = lil_matrix((self.num_dofs, self.num_dofs), dtype=float)
        for nodes in self.cell_nodes:
            for a, ga in enumerate(nodes):
                for b, gb in enumerate(nodes):
                    M[ga, gb] += self.local_mass[a, b]
                    K[ga, gb] += self.local_stiffness[a, b]
        return M.tocsr(), K.tocsr()

    def assemble_weighted_mass(self, cell_coefficients: np.ndarray) -> csr_matrix:
        coeff = np.asarray(cell_coefficients, dtype=float).reshape(self.num_cells)
        R = lil_matrix((self.num_dofs, self.num_dofs), dtype=float)
        for cell, nodes in enumerate(self.cell_nodes):
            local = coeff[cell] * self.local_mass
            for a, ga in enumerate(nodes):
                for b, gb in enumerate(nodes):
                    R[ga, gb] += local[a, b]
        return R.tocsr()

    def assemble_source(self, source_fun: Callable[[np.ndarray, np.ndarray], np.ndarray]) -> np.ndarray:
        rhs = np.zeros(self.num_dofs, dtype=float)
        points, weights = gauss_legendre(self.cfg.scalar_quad_order)
        jacobian = 0.25 * self.h**2
        for cell, nodes in enumerate(self.cell_nodes):
            center = self.cell_centers[cell]
            moments = np.zeros(3, dtype=float)
            for xi_q, wx in zip(points, weights):
                xq = center[0] + 0.5 * self.h * xi_q
                for eta_q, wy in zip(points, weights):
                    yq = center[1] + 0.5 * self.h * eta_q
                    val = float(source_fun(np.array(xq), np.array(yq)))
                    moments += (
                        wx * wy * jacobian * val
                        * self._scaled_basis(xq, yq, center)
                    )
            local_rhs = self.local_projector.T @ moments
            np.add.at(rhs, nodes, local_rhs)
        return rhs

    def projected_value(self, dofs: np.ndarray, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=float)
        original_shape = pts.shape[:-1]
        flat = pts.reshape(-1, 2)
        clipped = np.clip(flat, 0.0, self.L)
        ii = np.minimum((clipped[:, 0] / self.h).astype(int), self.nx - 1)
        jj = np.minimum((clipped[:, 1] / self.h).astype(int), self.ny - 1)
        cells = ii * self.ny + jj
        out = np.empty(flat.shape[0], dtype=float)
        for cell in np.unique(cells):
            mask = cells == cell
            coeff = self.local_projector @ np.asarray(dofs)[self.cell_nodes[cell]]
            center = self.cell_centers[cell]
            for idx in np.flatnonzero(mask):
                out[idx] = self._scaled_basis(
                    clipped[idx, 0], clipped[idx, 1], center
                ) @ coeff
        return out.reshape(original_shape)


class ScalarVEMReactionDiffusionStepper:
    """Implicit scalar VEM correction for reaction, diffusion, and source."""

    def __init__(
        self,
        space: ScalarConformingVEMK1,
        cfg: Config,
        div_velocity_cell: np.ndarray,
    ):
        self.space = space
        self.cfg = cfg
        self.div_velocity_cell = np.asarray(div_velocity_cell, dtype=float)
        self.Rdiv = space.assemble_weighted_mass(self.div_velocity_cell)
        self.A = (
            cfg.phi * space.M
            + cfg.dt * (
                cfg.concentration_diffusion * space.K + self.Rdiv
            )
        ).tocsr()
        self.free = space.free_dofs
        self.boundary = space.boundary_dofs
        self.A_ff = self.A[self.free][:, self.free].tocsc()
        self.A_fb = self.A[self.free][:, self.boundary].tocsr()
        self.factor = splu(self.A_ff)

    def step(self, c_char: np.ndarray, time_new: float) -> np.ndarray:
        F = self.space.assemble_source(
            lambda x, y: concentration_source(x, y, time_new, self.cfg)
        )
        rhs = self.cfg.phi * (self.space.M @ np.asarray(c_char).reshape(-1))
        rhs += self.cfg.dt * F

        bc = concentration_dirichlet_boundary(
            self.space.points[self.boundary, 0],
            self.space.points[self.boundary, 1],
            time_new,
            self.cfg,
        ).reshape(-1)
        rhs_f = rhs[self.free] - self.A_fb @ bc
        result = np.zeros(self.space.num_dofs, dtype=float)
        result[self.boundary] = bc
        result[self.free] = self.factor.solve(rhs_f)
        return result


# ============================================================================
# 5. DCM neural concentration representation
# ============================================================================
class MLPNet:
    """MLP c_theta(x,y), trained with initial/advection/synchronization losses."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        act_map = {"tanh": nn.Tanh, "relu": nn.ReLU, "sigmoid": nn.Sigmoid}
        act_name = cfg.mlp_activation.lower()
        if act_name not in act_map:
            raise ValueError("mlp_activation must be tanh, relu, or sigmoid.")

        layers: List[nn.Module] = [
            nn.Linear(2, cfg.mlp_hidden_width),
            act_map[act_name](),
        ]
        for _ in range(cfg.mlp_depth - 1):
            layers.extend(
                [nn.Linear(cfg.mlp_hidden_width, cfg.mlp_hidden_width), act_map[act_name]()]
            )
        layers.append(nn.Linear(cfg.mlp_hidden_width, 1))
        self.net = nn.Sequential(*layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=cfg.mlp_lr)

    def _normalize_points(self, points: np.ndarray) -> np.ndarray:
        pts = np.asarray(points, dtype=np.float32)
        return 2.0 * pts / float(self.cfg.L) - 1.0

    def _to_tensor(self, array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(array, dtype=torch.float32, device=self.device)

    def predict(
        self,
        points: np.ndarray,
        batch_size: Optional[int] = None,
        net: Optional[nn.Module] = None,
    ) -> np.ndarray:
        model = self.net if net is None else net
        model.eval()
        pts_in = np.asarray(points, dtype=np.float32)
        original_shape = pts_in.shape[:-1]
        pts = self._normalize_points(pts_in.reshape(-1, 2))
        if batch_size is None:
            batch_size = self.cfg.mlp_predict_batch
        out = np.empty((pts.shape[0], 1), dtype=np.float32)
        with torch.no_grad():
            for start in range(0, pts.shape[0], batch_size):
                stop = min(start + batch_size, pts.shape[0])
                out[start:stop] = (
                    model(self._to_tensor(pts[start:stop])).detach().cpu().numpy()
                )
        return out.reshape(original_shape)

    def frozen_copy(self) -> nn.Module:
        frozen = copy.deepcopy(self.net).to(self.device)
        frozen.eval()
        for parameter in frozen.parameters():
            parameter.requires_grad_(False)
        return frozen

    def _train_epochs(
        self,
        points: np.ndarray,
        values: np.ndarray,
        epochs: int,
        desc: str,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        if epochs <= 0:
            pred = self.predict(points)
            return float(np.mean((pred.reshape(-1) - np.asarray(values).reshape(-1)) ** 2))

        self.net.train()
        pts_t = self._to_tensor(self._normalize_points(points))
        val_t = self._to_tensor(np.asarray(values, dtype=np.float32).reshape(-1, 1))
        if weights is None:
            weight_t = torch.ones_like(val_t)
        else:
            weight_t = self._to_tensor(np.asarray(weights, dtype=np.float32).reshape(-1, 1))

        iterator: Iterable[int]
        if self.cfg.verbose_training:
            iterator = tqdm(range(epochs), desc=desc, leave=False)
        else:
            iterator = range(epochs)

        final_loss = math.inf
        for epoch in iterator:
            self.optimizer.zero_grad(set_to_none=True)
            pred = self.net(pts_t)
            error_sq = (pred - val_t) ** 2
            loss = torch.sum(weight_t * error_sq) / torch.sum(weight_t)
            loss.backward()
            self.optimizer.step()
            final_loss = float(loss.detach().cpu().item())
            if self.cfg.verbose_training and hasattr(iterator, "set_postfix"):
                if epoch == 0 or (epoch + 1) % max(1, epochs // 20) == 0:
                    iterator.set_postfix(loss=f"{final_loss:.3e}")
            if final_loss <= self.cfg.mlp_early_stop:
                break
        return final_loss

    def fit_init(self, points, values, weights=None):
        return self._train_epochs(
            points, values, self.cfg.mlp_epochs_init, "MLP init", weights
        )

    def fit_advection(self, points, values, weights=None):
        return self._train_epochs(
            points, values, self.cfg.mlp_epochs_adv, "MLP adv", weights
        )

    def fit_sync(self, points, values, weights=None):
        return self._train_epochs(
            points, values, self.cfg.mlp_epochs_sync, "MLP sync", weights
        )


class NeuralCharacteristicTracer:
    """Backward characteristic tracing using the projected mVEM velocity."""

    def __init__(
        self,
        darcy_solver: MixedDarcyVEMK1,
        velocity_dofs: np.ndarray,
        cfg: Config,
    ):
        self.darcy_solver = darcy_solver
        self.velocity_dofs = np.asarray(velocity_dofs)
        self.cfg = cfg

    def update_velocity(self, velocity_dofs: np.ndarray) -> None:
        self.velocity_dofs = np.asarray(velocity_dofs)

    def transport_velocity(self, points: np.ndarray) -> np.ndarray:
        clipped = np.clip(np.asarray(points, dtype=float), 0.0, self.cfg.L)
        return self.darcy_solver.velocity_at_points(
            self.velocity_dofs, clipped
        ) / self.cfg.phi

    def _outside(self, points: np.ndarray) -> np.ndarray:
        return np.any((points < 0.0) | (points > self.cfg.L), axis=1)

    def departure_points(self, arrival_points: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x = np.asarray(arrival_points, dtype=float).copy()
        exited = np.zeros(x.shape[0], dtype=bool)
        sub_dt = self.cfg.dt / self.cfg.characteristic_substeps

        for _ in range(self.cfg.characteristic_substeps):
            if self.cfg.use_rk4:
                k1 = self.transport_velocity(x)
                x2 = x - 0.5 * sub_dt * k1
                exited |= self._outside(x2)
                k2 = self.transport_velocity(x2)
                x3 = x - 0.5 * sub_dt * k2
                exited |= self._outside(x3)
                k3 = self.transport_velocity(x3)
                x4 = x - sub_dt * k3
                exited |= self._outside(x4)
                k4 = self.transport_velocity(x4)
                x_new = x - (sub_dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                x_new = x - sub_dt * self.transport_velocity(x)
            exited |= self._outside(x_new)
            x = x_new

        # Clipping is used only to make the neural query safe.  Values for exited
        # trajectories are replaced by exact Dirichlet boundary data below.
        return np.clip(x, 0.0, self.cfg.L), exited


# ============================================================================
# 6. Diagnostics and visualization
# ============================================================================
def concentration_errors(
    c_dof: np.ndarray,
    time_value: float,
    space: ScalarConformingVEMK1,
    cfg: Config,
) -> Dict[str, float]:
    exact = exact_concentration(
        space.points[:, 0], space.points[:, 1], time_value, cfg
    ).reshape(-1)
    diff = np.asarray(c_dof).reshape(-1) - exact
    l2_sq = max(float(diff @ (space.M @ diff)), 0.0)
    ref_sq = max(float(exact @ (space.M @ exact)), 0.0)
    return {
        "l2": math.sqrt(l2_sq),
        "rel_l2": math.sqrt(l2_sq) / (math.sqrt(ref_sq) + 1.0e-14),
        "linf": float(np.max(np.abs(diff))),
        "rms": float(np.sqrt(np.mean(diff**2))),
        "cmin": float(np.min(c_dof)),
        "cmax": float(np.max(c_dof)),
    }


def save_snapshot(
    step: int,
    current_time: float,
    cfg: Config,
    darcy_solver: MixedDarcyVEMK1,
    darcy_solution: Dict[str, np.ndarray | float],
    scalar_space: ScalarConformingVEMK1,
    c_dof: np.ndarray,
    neural_values: np.ndarray,
    output_dir: Path,
) -> None:
    if not cfg.save_figures:
        return

    X, Y = scalar_space.X, scalar_space.Y
    p_grid = darcy_solver.pressure_grid(np.asarray(darcy_solution["pressure"]))
    u_grid, v_grid = darcy_solver.velocity_grid(
        np.asarray(darcy_solution["velocity_dofs"])
    )
    p_exact = exact_pressure(X, Y)
    c_exact = exact_concentration(X, Y, current_time, cfg)
    c_grid = np.asarray(c_dof).reshape(cfg.N, cfg.N)
    neural_grid = np.asarray(neural_values).reshape(cfg.N, cfg.N)
    c_error = c_grid - c_exact
    p_error = p_grid - p_exact
    neural_sync_error = neural_grid - c_grid

    fig, axes = plt.subplots(3, 4, figsize=(22, 15))

    im = axes[0, 0].pcolormesh(X, Y, p_exact, shading="auto")
    axes[0, 0].set_title("Exact pressure")
    fig.colorbar(im, ax=axes[0, 0])

    im = axes[0, 1].pcolormesh(X, Y, p_grid, shading="auto")
    axes[0, 1].set_title("mVEM pressure")
    fig.colorbar(im, ax=axes[0, 1])

    pmax = max(float(np.max(np.abs(p_error))), 1.0e-15)
    im = axes[0, 2].pcolormesh(
        X, Y, p_error, shading="auto", vmin=-pmax, vmax=pmax
    )
    axes[0, 2].set_title("Pressure error")
    fig.colorbar(im, ax=axes[0, 2])

    skip = max(1, cfg.N // 24)
    axes[0, 3].quiver(
        X[::skip, ::skip], Y[::skip, ::skip],
        u_grid[::skip, ::skip], v_grid[::skip, ::skip]
    )
    axes[0, 3].set_title("Projected mVEM velocity")

    speed = np.sqrt(u_grid**2 + v_grid**2)
    im = axes[1, 0].pcolormesh(X, Y, speed, shading="auto")
    axes[1, 0].set_title("Velocity magnitude")
    fig.colorbar(im, ax=axes[1, 0])

    im = axes[1, 1].pcolormesh(X, Y, c_exact, shading="auto")
    axes[1, 1].set_title(f"Exact concentration, t={current_time:.3f}")
    fig.colorbar(im, ax=axes[1, 1])

    im = axes[1, 2].pcolormesh(X, Y, c_grid, shading="auto")
    axes[1, 2].set_title("DCM + scalar VEM concentration")
    fig.colorbar(im, ax=axes[1, 2])

    cmaxerr = max(float(np.max(np.abs(c_error))), 1.0e-15)
    im = axes[1, 3].pcolormesh(
        X, Y, c_error, shading="auto", vmin=-cmaxerr, vmax=cmaxerr
    )
    axes[1, 3].set_title("Concentration error")
    fig.colorbar(im, ax=axes[1, 3])

    mid = cfg.N // 2
    coord = np.linspace(0.0, cfg.L, cfg.N)
    axes[2, 0].plot(coord, c_exact[:, mid], "--", label="Exact")
    axes[2, 0].plot(coord, c_grid[:, mid], label="VEM")
    axes[2, 0].plot(coord, neural_grid[:, mid], ":", label="Neural")
    axes[2, 0].set_title("Centerline y=L/2")
    axes[2, 0].grid(True, alpha=0.3)
    axes[2, 0].legend()

    axes[2, 1].contour(X, Y, c_grid, levels=20)
    axes[2, 1].set_title("Numerical concentration contours")

    nsmax = max(float(np.max(np.abs(neural_sync_error))), 1.0e-15)
    im = axes[2, 2].pcolormesh(
        X, Y, neural_sync_error, shading="auto", vmin=-nsmax, vmax=nsmax
    )
    axes[2, 2].set_title("Neural - VEM synchronization error")
    fig.colorbar(im, ax=axes[2, 2])

    axes[2, 3].hist(c_error.ravel(), bins=45)
    axes[2, 3].axvline(0.0, linestyle="--", linewidth=1.2)
    axes[2, 3].set_title("Concentration error histogram")
    axes[2, 3].grid(True, alpha=0.3)

    for ax in axes.ravel():
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        if ax not in (axes[2, 0], axes[2, 3]):
            ax.set_aspect("equal")

    fig.tight_layout()
    fig.savefig(
        output_dir / f"snapshot_step_{step:06d}.png",
        dpi=cfg.figure_dpi,
        bbox_inches="tight",
    )
    plt.close(fig)


def save_history_csv(rows: List[Dict[str, float]], path: Path) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def save_error_history_plot(rows: List[Dict[str, float]], output_dir: Path, dpi: int = 130) -> None:
    if not rows:
        return
    t = np.array([row["time"] for row in rows])
    l2 = np.array([row["l2"] for row in rows])
    rel = np.array([row["rel_l2"] for row in rows])
    linf = np.array([row["linf"] for row in rows])
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.semilogy(t, l2, label="L2")
    ax.semilogy(t, rel, label="Relative L2")
    ax.semilogy(t, linf, label="Linf")
    ax.set_xlabel("time")
    ax.set_ylabel("error")
    ax.set_title("Concentration error history")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "error_history.png", dpi=dpi)
    plt.close(fig)


# ============================================================================
# 7. Coupled simulation
# ============================================================================
def run_simulation(cfg: Config) -> Dict[str, object]:
    cfg.validate()
    np.random.seed(cfg.seed)
    if cfg.torch_num_threads > 0:
        torch.set_num_threads(cfg.torch_num_threads)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "config.json").open("w", encoding="utf-8") as f:
        json.dump(asdict(cfg), f, indent=2)

    num_steps = int(round(cfg.T_end / cfg.dt))
    if not np.isclose(num_steps * cfg.dt, cfg.T_end):
        raise ValueError("T_end must be an integer multiple of dt.")

    wall_start = time.perf_counter()
    print("=" * 88)
    print("Coupled mVEM + DCM + scalar VEM manufactured test")
    print(f"Sparse solver: {SPARSE_SOLVER_NAME}")
    print(f"N={cfg.N}, h={cfg.L/(cfg.N-1):.4e}, dt={cfg.dt:.4e}, steps={num_steps}")
    print(f"K=\n{cfg.permeability}")
    print(f"cond(K)={np.linalg.cond(cfg.permeability):.3e}")
    print("Coupling: one-way for this MMS (Darcy coefficients are concentration-independent).")
    print("=" * 88)

    print("[1/5] Building and solving the verified k=1 mixed VEM Darcy problem...")
    darcy_solver = MixedDarcyVEMK1(cfg)
    darcy_solution = darcy_solver.solve()
    darcy_errors = darcy_solver.compute_errors(darcy_solution)
    velocity_dofs = np.asarray(darcy_solution["velocity_dofs"])
    div_velocity_cell = darcy_solver.cell_divergence(velocity_dofs)
    u_diag, v_diag = darcy_solver.velocity_grid(velocity_dofs)
    max_transport_speed = float(np.max(np.sqrt(u_diag**2 + v_diag**2)) / cfg.phi)
    characteristic_courant = cfg.dt * max_transport_speed / darcy_solver.h
    print(
        f"  velocity L2={darcy_errors['velocity_l2']:.6e}, "
        f"pressure L2={darcy_errors['pressure_l2']:.6e}, "
        f"mass residual={darcy_solution['mass_residual_l2']:.3e}"
    )
    print(
        f"  characteristic displacement/h={characteristic_courant:.3f} "
        "(accuracy diagnostic, not a stability restriction)"
    )
    if characteristic_courant > 0.9:
        print(
            "  WARNING: one time step can cross an interior mesh layer. "
            "For this inflow-boundary MMS, reduce dt for accurate boundary treatment."
        )

    print("[2/5] Building standalone k=1 scalar VEM matrices...")
    scalar_space = ScalarConformingVEMK1(cfg)
    scalar_stepper = ScalarVEMReactionDiffusionStepper(
        scalar_space, cfg, div_velocity_cell
    )

    print("[3/5] Building characteristic tracer and neural concentration model...")
    tracer = NeuralCharacteristicTracer(darcy_solver, velocity_dofs, cfg)
    neural = MLPNet(cfg)
    print(f"  neural device={neural.device}, width={cfg.mlp_hidden_width}, depth={cfg.mlp_depth}")

    boundary_weights = np.ones(scalar_space.num_dofs, dtype=float)
    boundary_weights[scalar_space.boundary_dofs] = cfg.boundary_loss_weight

    print("[4/5] Fitting the initial concentration...")
    c_dof = exact_concentration(
        scalar_space.points[:, 0], scalar_space.points[:, 1], 0.0, cfg
    ).reshape(-1)
    t0 = time.perf_counter()
    loss_init = neural.fit_init(
        scalar_space.points, c_dof.reshape(-1, 1), boundary_weights
    )
    init_train_time = time.perf_counter() - t0
    print(f"  init loss={loss_init:.3e}, training time={init_train_time:.3f}s")

    neural_values = neural.predict(scalar_space.points).reshape(-1)
    save_snapshot(
        0, 0.0, cfg, darcy_solver, darcy_solution,
        scalar_space, c_dof, neural_values, output_dir
    )

    error_history: List[Dict[str, float]] = []
    training_history: List[Dict[str, float]] = [
        {
            "step": 0.0,
            "time": 0.0,
            "loss_adv": float("nan"),
            "loss_sync": loss_init,
            "train_adv_seconds": 0.0,
            "train_sync_seconds": init_train_time,
            "exit_fraction": 0.0,
        }
    ]

    print("[5/5] Time stepping...")
    iterator = tqdm(range(1, num_steps + 1), desc="time stepping", ncols=130)
    latest_metrics: Optional[Dict[str, float]] = None

    for step in iterator:
        current_time = step * cfg.dt

        if cfg.resolve_darcy_each_step:
            darcy_solution = darcy_solver.solve()
            velocity_dofs = np.asarray(darcy_solution["velocity_dofs"])
            tracer.update_velocity(velocity_dofs)
            div_velocity_cell = darcy_solver.cell_divergence(velocity_dofs)
            scalar_stepper = ScalarVEMReactionDiffusionStepper(
                scalar_space, cfg, div_velocity_cell
            )

        frozen_net = neural.frozen_copy()
        departure, exited = tracer.departure_points(scalar_space.points)
        char_target = neural.predict(departure, net=frozen_net).reshape(-1)

        # For backward paths that leave Omega, use Dirichlet data at the boundary.
        # In this MMS the concentration boundary value is exactly zero at all times.
        char_target[exited] = 0.0
        char_target[scalar_space.boundary_dofs] = concentration_dirichlet_boundary(
            scalar_space.points[scalar_space.boundary_dofs, 0],
            scalar_space.points[scalar_space.boundary_dofs, 1],
            current_time,
            cfg,
        )

        ta = time.perf_counter()
        loss_adv = neural.fit_advection(
            scalar_space.points, char_target.reshape(-1, 1), boundary_weights
        )
        adv_seconds = time.perf_counter() - ta
        c_char = neural.predict(scalar_space.points).reshape(-1)
        c_char[scalar_space.boundary_dofs] = concentration_dirichlet_boundary(
            scalar_space.points[scalar_space.boundary_dofs, 0],
            scalar_space.points[scalar_space.boundary_dofs, 1],
            current_time,
            cfg,
        )

        c_dof = scalar_stepper.step(c_char, current_time)

        if cfg.sync_enabled:
            ts = time.perf_counter()
            loss_sync = neural.fit_sync(
                scalar_space.points, c_dof.reshape(-1, 1), boundary_weights
            )
            sync_seconds = time.perf_counter() - ts
        else:
            loss_sync = 0.0
            sync_seconds = 0.0

        interior_exit_fraction = float(
            np.mean(exited[scalar_space.free_dofs])
        ) if scalar_space.free_dofs.size else 0.0
        training_history.append(
            {
                "step": float(step),
                "time": current_time,
                "loss_adv": loss_adv,
                "loss_sync": loss_sync,
                "train_adv_seconds": adv_seconds,
                "train_sync_seconds": sync_seconds,
                "exit_fraction": interior_exit_fraction,
            }
        )

        if step == 1 or step % max(1, cfg.error_every) == 0 or step == num_steps:
            latest_metrics = concentration_errors(
                c_dof, current_time, scalar_space, cfg
            )
            latest_metrics = {
                "step": float(step),
                "time": current_time,
                **latest_metrics,
                "loss_adv": loss_adv,
                "loss_sync": loss_sync,
                "exit_fraction": interior_exit_fraction,
            }
            error_history.append(latest_metrics)

        if hasattr(iterator, "set_postfix"):
            postfix = {
                "t": f"{current_time:.3f}",
                "adv": f"{loss_adv:.1e}",
                "sync": f"{loss_sync:.1e}",
                "exit": f"{interior_exit_fraction:.2f}",
            }
            if latest_metrics is not None:
                postfix["relL2"] = f"{latest_metrics['rel_l2']:.2e}"
            iterator.set_postfix(**postfix)

        if cfg.save_figures and (
            step % max(1, cfg.vis_every) == 0 or step == num_steps
        ):
            neural_values = neural.predict(scalar_space.points).reshape(-1)
            save_snapshot(
                step, current_time, cfg, darcy_solver, darcy_solution,
                scalar_space, c_dof, neural_values, output_dir
            )

    wall_time = time.perf_counter() - wall_start
    final_metrics = concentration_errors(c_dof, cfg.T_end, scalar_space, cfg)
    neural_values = neural.predict(scalar_space.points).reshape(-1)
    neural_sync_rms = float(np.sqrt(np.mean((neural_values - c_dof) ** 2)))

    save_history_csv(error_history, output_dir / "error_history.csv")
    save_history_csv(training_history, output_dir / "training_history.csv")
    if cfg.save_figures:
        save_error_history_plot(error_history, output_dir, cfg.figure_dpi)
    save_snapshot(
        num_steps, cfg.T_end, cfg, darcy_solver, darcy_solution,
        scalar_space, c_dof, neural_values, output_dir
    )

    summary = {
        "wall_time_seconds": wall_time,
        "darcy_errors": darcy_errors,
        "darcy_mass_residual_l2": float(darcy_solution["mass_residual_l2"]),
        "concentration_final": final_metrics,
        "neural_sync_rms": neural_sync_rms,
        "projection_condition": darcy_solver.local_projection_condition,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=" * 88)
    print("Final diagnostics")
    print(f"  Darcy velocity L2       : {darcy_errors['velocity_l2']:.6e}")
    print(f"  Darcy pressure L2       : {darcy_errors['pressure_l2']:.6e}")
    print(f"  Darcy mass residual     : {darcy_solution['mass_residual_l2']:.6e}")
    print(f"  Concentration L2        : {final_metrics['l2']:.6e}")
    print(f"  Concentration relative  : {final_metrics['rel_l2']:.6e}")
    print(f"  Concentration Linf      : {final_metrics['linf']:.6e}")
    print(f"  Neural synchronization  : {neural_sync_rms:.6e}")
    print(f"  Wall time               : {wall_time:.2f} s")
    print(f"  Output directory        : {output_dir.resolve()}")
    print("=" * 88)

    return {
        "config": cfg,
        "darcy_solver": darcy_solver,
        "darcy_solution": darcy_solution,
        "scalar_space": scalar_space,
        "c_final": c_dof,
        "neural_values": neural_values,
        "final_metrics": final_metrics,
        "darcy_errors": darcy_errors,
        "error_history": error_history,
        "training_history": training_history,
        "wall_time": wall_time,
    }


# ============================================================================
# 8. CLI and quick verification preset
# ============================================================================
def make_quick_config() -> Config:
    cfg = Config()
    cfg.N = 129
    cfg.T_end = 1
    cfg.dt = 0.01
    cfg.mlp_hidden_width = 64
    cfg.mlp_depth = 2
    cfg.mlp_epochs_init = 20000
    cfg.mlp_epochs_adv = 10000
    cfg.mlp_epochs_sync = 300
    cfg.mlp_lr = 1e-3
    cfg.error_every = 1
    cfg.vis_every = 2
    cfg.output_dir = "outputs/coupled_quick"
    return cfg


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Coupled mVEM + DCM + scalar VEM manufactured test"
    )
    parser.add_argument("--quick", action="store_true", help="run a small verification case")
    parser.add_argument("--N", type=int, default=None, help="nodes per coordinate direction")
    parser.add_argument("--T", type=float, default=None, help="final time")
    parser.add_argument("--dt", type=float, default=None, help="time step")
    parser.add_argument("--epochs-init", type=int, default=None)
    parser.add_argument("--epochs-adv", type=int, default=None)
    parser.add_argument("--epochs-sync", type=int, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--no-figures", action="store_true")
    parser.add_argument("--no-sync", action="store_true")
    parser.add_argument("--euler", action="store_true", help="use Euler instead of RK4")
    parser.add_argument("--verbose-training", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = make_quick_config() if args.quick else Config()
    if args.N is not None:
        cfg.N = args.N
    if args.T is not None:
        cfg.T_end = args.T
    if args.dt is not None:
        cfg.dt = args.dt
    if args.epochs_init is not None:
        cfg.mlp_epochs_init = args.epochs_init
    if args.epochs_adv is not None:
        cfg.mlp_epochs_adv = args.epochs_adv
    if args.epochs_sync is not None:
        cfg.mlp_epochs_sync = args.epochs_sync
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.no_figures:
        cfg.save_figures = False
    if args.no_sync:
        cfg.sync_enabled = False
    if args.euler:
        cfg.use_rk4 = False
    if args.verbose_training:
        cfg.verbose_training = True
    run_simulation(cfg)


if __name__ == "__main__":
    main()
