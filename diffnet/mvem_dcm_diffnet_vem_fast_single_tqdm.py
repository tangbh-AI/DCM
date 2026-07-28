"""
Complete k=1 mVEM--DCM--DiffNet--VEM solver for a manufactured
Darcy--miscible-transport problem on Omega=(0,1)^2.

This optimized version preserves the original neural algorithm exactly at the
method level: DCM represents pure characteristic transport, DiffNet represents
the VEM diffusion/source increment, and no post-correction DCM synchronization
is performed.  Runtime is reduced through float32 defaults, vertex-based data
supervision, capped physics collocation, persistent Adam states, vectorized
velocity/VEM evaluation, batched neural inference, and precomputation of the
frozen DCM Laplacian in the DiffNet residual.

The Darcy subsystem is discretized by an H(div)-conforming mixed virtual
element method.  Its computable projected velocity drives backward
characteristics.  At every time layer, a frozen DCM network represents the
purely transported concentration c*, while a separate frozen DiffNet represents
the diffusion/source increment Delta c.  Thus the concentration used at the
next characteristic departure point is

    c_neural^n(x) = c_DCM^n(x) + Delta c_Diff^n(x).

No post-correction synchronization of the DCM network is performed.  DiffNet is
trained with both VEM correction data and the strong residual

    phi/dt * Delta c
    - div(D grad(c_DCM + Delta c))
    - s = 0.

The VEM diffusion-source solve and the original concentration, pressure and
velocity visualizations are retained.
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import sys
import time as wall_time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import splu, spsolve as scipy_spsolve

try:
    import pypardiso

    def sparse_solve(matrix, rhs):
        return pypardiso.spsolve(matrix, rhs)

    SOLVER_NAME = "pardiso"
except ImportError:

    def sparse_solve(matrix, rhs):
        return scipy_spsolve(matrix, rhs)

    SOLVER_NAME = "superlu"


@dataclass(frozen=True)
class Config:
    """Problem and quadrature parameters."""

    L: float = 1.0
    K11: float = 1.0
    K12: float = 0.0
    K22: float = 1000.0

    # psi = potential_scale_x*sin(pi*x) + potential_scale_y*sin(pi*y).
    # The default y scale compensates K22=1000, giving O(1) velocity in y.
    potential_scale_x: float = 1.0
    potential_scale_y: float = 1.0e-3

    # Parameters of the future nonconservative concentration equation
    # phi*c_t + u.grad(c) - div(D grad(c)) = s, with D=d_c*I here.
    porosity: float = 1
    concentration_diffusion: float = 1.0e-4
    concentration_decay: float = 1.0

    stabilization_scale: float = 1.0
    geometry_quad_order: int = 5
    rhs_quad_order: int = 8
    boundary_quad_order: int = 10
    error_quad_order: int = 10

    @property
    def permeability(self) -> np.ndarray:
        K = np.array(
            [[self.K11, self.K12], [self.K12, self.K22]], dtype=float
        )
        eigenvalues = np.linalg.eigvalsh(K)
        if np.min(eigenvalues) <= 0.0:
            raise ValueError(
                "Permeability tensor K must be symmetric positive definite."
            )
        return K

    @property
    def inverse_permeability(self) -> np.ndarray:
        return np.linalg.inv(self.permeability)


def exact_pressure(x, y):
    """The exact pressure has zero mean on every square (0,L)^2."""
    x = np.asarray(x)
    y = np.asarray(y)
    return x * x - y * y


def exact_pressure_gradient(x, y) -> np.ndarray:
    x = np.asarray(x)
    y = np.asarray(y)
    return np.stack((2.0 * x, -2.0 * y), axis=-1)


def exact_potential(x, y, cfg: Config):
    """Manufactured potential psi used to define u=K*grad(psi)."""
    x = np.asarray(x)
    y = np.asarray(y)
    return (
        cfg.potential_scale_x * np.sin(np.pi * x)
        + cfg.potential_scale_y * np.sin(np.pi * y)
    )


def potential_gradient(x, y, cfg: Config) -> np.ndarray:
    """Gradient of psi=ax*sin(pi*x)+ay*sin(pi*y)."""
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
    """Manufactured Darcy velocity u=K*grad(psi)."""
    grad_psi = potential_gradient(x, y, cfg)
    return grad_psi @ cfg.permeability.T


def divergence_source(x, y, cfg: Config):
    """Darcy mass source f=div(K*grad(psi))."""
    x = np.asarray(x)
    y = np.asarray(y)
    # psi_xy=0, so K12 does not contribute to div(K grad(psi)).
    return -np.pi**2 * (
        cfg.K11 * cfg.potential_scale_x * np.sin(np.pi * x)
        + cfg.K22 * cfg.potential_scale_y * np.sin(np.pi * y)
    )


def momentum_source(x, y, cfg: Config) -> np.ndarray:
    """Darcy momentum source g=K^{-1}u+grad(p)=grad(psi)+grad(p)."""
    return potential_gradient(x, y, cfg) + exact_pressure_gradient(x, y)


# ----------------------------------------------------------------------
# Exact concentration and characteristic data for future transport solve
# ----------------------------------------------------------------------
def exact_concentration(x, y, time, cfg: Config):
    """c=16*exp(-lambda*t)*x(1-x)y(1-y), with 0<=c<=1 for t>=0."""
    x, y, time = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        np.asarray(time, dtype=float),
    )
    factor = 16.0 * np.exp(-cfg.concentration_decay * time)
    return factor * x * (1.0 - x) * y * (1.0 - y)


def exact_concentration_time_derivative(x, y, time, cfg: Config):
    """Exact time derivative c_t."""
    return -cfg.concentration_decay * exact_concentration(x, y, time, cfg)


def exact_concentration_gradient(x, y, time, cfg: Config) -> np.ndarray:
    """Exact spatial gradient grad(c)."""
    x, y, time = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        np.asarray(time, dtype=float),
    )
    factor = 16.0 * np.exp(-cfg.concentration_decay * time)
    x_shape = x * (1.0 - x)
    y_shape = y * (1.0 - y)
    dc_dx = factor * (1.0 - 2.0 * x) * y_shape
    dc_dy = factor * x_shape * (1.0 - 2.0 * y)
    return np.stack((dc_dx, dc_dy), axis=-1)


def exact_concentration_hessian(x, y, time, cfg: Config) -> np.ndarray:
    """Exact Hessian of c; useful if D is later generalized to a tensor."""
    x, y, time = np.broadcast_arrays(
        np.asarray(x, dtype=float),
        np.asarray(y, dtype=float),
        np.asarray(time, dtype=float),
    )
    factor = 16.0 * np.exp(-cfg.concentration_decay * time)
    x_shape = x * (1.0 - x)
    y_shape = y * (1.0 - y)
    c_xx = -2.0 * factor * y_shape
    c_xy = factor * (1.0 - 2.0 * x) * (1.0 - 2.0 * y)
    c_yy = -2.0 * factor * x_shape

    hessian = np.empty(x.shape + (2, 2), dtype=float)
    hessian[..., 0, 0] = c_xx
    hessian[..., 0, 1] = c_xy
    hessian[..., 1, 0] = c_xy
    hessian[..., 1, 1] = c_yy
    return hessian


def exact_concentration_laplacian(x, y, time, cfg: Config):
    """Exact Laplacian Delta(c)."""
    hessian = exact_concentration_hessian(x, y, time, cfg)
    return hessian[..., 0, 0] + hessian[..., 1, 1]


def concentration_diffusion_operator(x, y, time, cfg: Config):
    """div(D grad(c)); currently D=d_c*I is constant and isotropic."""
    return cfg.concentration_diffusion * exact_concentration_laplacian(
        x, y, time, cfg
    )


def characteristic_transport_velocity(x, y, cfg: Config) -> np.ndarray:
    """Spatial characteristic velocity dX/dt=u/phi."""
    if cfg.porosity <= 0.0:
        raise ValueError("porosity must be positive for characteristics.")
    return exact_velocity(x, y, cfg) / cfg.porosity


def characteristic_spacetime_direction(x, y, cfg: Config) -> np.ndarray:
    """Unnormalized space-time direction tau=(1,u_1/phi,u_2/phi)."""
    transport_velocity = characteristic_transport_velocity(x, y, cfg)
    ones = np.ones(transport_velocity.shape[:-1], dtype=float)
    return np.concatenate((ones[..., None], transport_velocity), axis=-1)


def exact_concentration_characteristic_derivative(x, y, time, cfg: Config):
    """c_tau=c_t+(u/phi).grad(c), with time as characteristic parameter."""
    c_t = exact_concentration_time_derivative(x, y, time, cfg)
    grad_c = exact_concentration_gradient(x, y, time, cfg)
    transport_velocity = characteristic_transport_velocity(x, y, cfg)
    return c_t + np.sum(transport_velocity * grad_c, axis=-1)


def concentration_advective_term(x, y, time, cfg: Config):
    """Nonconservative convection term u.grad(c)."""
    velocity = exact_velocity(x, y, cfg)
    grad_c = exact_concentration_gradient(x, y, time, cfg)
    return np.sum(velocity * grad_c, axis=-1)


def concentration_diffusive_flux(x, y, time, cfg: Config) -> np.ndarray:
    """Fickian diffusive flux -D grad(c), with D=d_c*I."""
    return -cfg.concentration_diffusion * exact_concentration_gradient(
        x, y, time, cfg
    )


def concentration_source(x, y, time, cfg: Config):
    """Manufactured s for phi*c_t+u.grad(c)-div(D grad(c))=s."""
    c_t = exact_concentration_time_derivative(x, y, time, cfg)
    convection = concentration_advective_term(x, y, time, cfg)
    diffusion = concentration_diffusion_operator(x, y, time, cfg)
    return cfg.porosity * c_t + convection - diffusion


def concentration_source_characteristic(x, y, time, cfg: Config):
    """Same source evaluated as phi*c_tau-div(D grad(c))."""
    c_tau = exact_concentration_characteristic_derivative(x, y, time, cfg)
    diffusion = concentration_diffusion_operator(x, y, time, cfg)
    return cfg.porosity * c_tau - diffusion


def concentration_manufactured_residual(x, y, time, cfg: Config):
    """Pointwise residual; should be zero up to roundoff."""
    return (
        cfg.porosity
        * exact_concentration_time_derivative(x, y, time, cfg)
        + concentration_advective_term(x, y, time, cfg)
        - concentration_diffusion_operator(x, y, time, cfg)
        - concentration_source(x, y, time, cfg)
    )


def initial_concentration(x, y, cfg: Config):
    """Initial condition c(x,y,0)=16*x(1-x)y(1-y)."""
    return exact_concentration(x, y, 0.0, cfg)


def concentration_dirichlet_boundary(x, y, time, cfg: Config):
    """Dirichlet trace of the exact concentration; it is zero on boundary."""
    return exact_concentration(x, y, time, cfg)

def gauss_legendre(order: int) -> Tuple[np.ndarray, np.ndarray]:
    if order < 1:
        raise ValueError("Gauss quadrature order must be at least one.")
    return np.polynomial.legendre.leggauss(order)


class MixedDarcyVEMK1:
    """k=1 H(div)-conforming mixed VEM on a uniform square mesh."""

    NUM_LOCAL_EDGES = 4
    NUM_LOCAL_VELOCITY_DOFS = 9
    NUM_PROJECTED_POLYNOMIALS = 5

    def __init__(self, cfg: Config, num_nodes: int):
        if num_nodes < 3:
            raise ValueError("num_nodes must be at least 3.")

        self.cfg = cfg
        self.K = cfg.permeability
        self.K_inv = cfg.inverse_permeability
        self.num_nodes = int(num_nodes)
        self.nx = self.num_nodes - 1
        self.ny = self.num_nodes - 1
        self.L = float(cfg.L)
        if self.L <= 0.0:
            raise ValueError("L must be positive.")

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

    # ------------------------------------------------------------------
    # Structured mesh and global edge orientation
    # ------------------------------------------------------------------
    def cell_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def vertical_edge_id(self, i: int, j: int) -> int:
        # Global orientation: bottom -> top.
        return i * self.ny + j

    def horizontal_edge_id(self, i: int, j: int) -> int:
        # Global orientation: left -> right.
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
        # Only the zero-order normal moment changes sign when orientation reverses.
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

    # ------------------------------------------------------------------
    # Scaled scalar monomials and K grad(P2) basis
    # ------------------------------------------------------------------
    @staticmethod
    def _scaled_monomials(x: float, y: float, xk: float, yk: float, hk: float):
        xi = (x - xk) / hk
        eta = (y - yk) / hk
        return np.array([xi, eta, xi * xi, xi * eta, eta * eta], dtype=float)

    @staticmethod
    def _scaled_gradient_basis(
        x: float, y: float, xk: float, yk: float, hk: float
    ) -> np.ndarray:
        """Columns are grad(hK*m2),...,grad(hK*m6)."""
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
        """Columns are K grad(hK*m2),...,K grad(hK*m6)."""
        return self.K @ self._scaled_gradient_basis(x, y, xk, yk, hk)

    # ------------------------------------------------------------------
    # Local projection and bilinear form
    # ------------------------------------------------------------------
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

        # Ne=|e|n_out and Te=|e|t_ccw for the local counter-clockwise boundary.
        normals_scaled = np.column_stack((y[next_vertex] - y, x - x[next_vertex]))
        tangents_scaled = np.column_stack(
            (-normals_scaled[:, 1], normals_scaled[:, 0])
        )

        # D[i,a] = dof_i(K grad(hK*m_{a+2})).
        D = np.zeros((ndof, npoly), dtype=float)
        for edge in range(4):
            a = edge
            b = next_vertex[edge]
            qa = self._projected_vector_basis(x[a], y[a], xk, yk, hk)
            qb = self._projected_vector_basis(x[b], y[b], xk, yk, hk)

            D[edge] = 0.5 * normals_scaled[edge] @ (qa + qb)
            D[4 + edge] = normals_scaled[edge] @ (qb - qa) / 12.0
            # The ninth DOF is the integral of rot(v), evaluated by Stokes.
            D[8] += 0.5 * tangents_scaled[edge] @ (qa + qb)

        # Bs[a,i]=(grad(hK*m_{a+2}),phi_i), computable by integration by parts.
        points, weights = gauss_legendre(self.cfg.geometry_quad_order)
        jacobian = 0.25 * self.h**2
        integrated_monomials = np.zeros(npoly, dtype=float)
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                integrated_monomials += (
                    wx
                    * wy
                    * jacobian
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

        # Pi coefficients: coeff = Pis @ local_dofs.
        Pis = np.linalg.solve(Gs, Bs)
        Pi_dof = D @ Pis

        consistency = Pis.T @ Gs @ Pis
        kernel = np.eye(ndof) - Pi_dof
        stabilization_weight = (
            self.cfg.stabilization_scale * np.linalg.norm(self.K_inv, ord="fro")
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

    # ------------------------------------------------------------------
    # Element load vectors and assembly
    # ------------------------------------------------------------------
    def _local_momentum_rhs(self, cell: int) -> np.ndarray:
        xk, yk = self.cell_centers[cell]
        hk = self.cell_diameter
        points, weights = gauss_legendre(self.cfg.rhs_quad_order)
        jacobian = 0.25 * self.h**2
        source_moments = np.zeros(self.NUM_PROJECTED_POLYNOMIALS, dtype=float)

        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                weight = wx * wy * jacobian
                q = self._projected_vector_basis(xq, yq, xk, yk, hk)
                source_moments += weight * (
                    q.T @ momentum_source(xq, yq, self.cfg)
                )

        return self.local_projector.T @ source_moments

    def _local_divergence_rhs(self, cell: int) -> float:
        xk, yk = self.cell_centers[cell]
        points, weights = gauss_legendre(self.cfg.rhs_quad_order)
        jacobian = 0.25 * self.h**2
        value = 0.0
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                value += (
                    wx * wy * jacobian * float(divergence_source(xq, yq, self.cfg))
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
        return A, C, momentum_rhs, divergence_rhs

    # ------------------------------------------------------------------
    # Essential normal-flux boundary DOFs
    # ------------------------------------------------------------------
    def _boundary_velocity_values(self) -> np.ndarray:
        values = np.zeros(self.num_velocity_dofs, dtype=float)
        points, weights = gauss_legendre(self.cfg.boundary_quad_order)

        for edge in self.boundary_edges:
            z0 = self.edge_start[edge]
            z1 = self.edge_end[edge]
            tangent = z1 - z0
            edge_length = np.linalg.norm(tangent)
            if edge_length <= 0.0:
                raise RuntimeError("Zero-length edge detected.")

            # Clockwise normal associated with the global edge orientation,
            # multiplied by edge length.
            normal_scaled = np.array([tangent[1], -tangent[0]])
            dof0 = 0.0
            dof1 = 0.0
            for t, weight in zip(points, weights):
                point = 0.5 * ((1.0 - t) * z0 + (1.0 + t) * z1)
                un_scaled = float(exact_velocity(point[0], point[1], self.cfg) @ normal_scaled)
                dof0 += 0.5 * weight * un_scaled
                # Edge polynomial is (s-s_mid)/|e| = t/2.
                dof1 += 0.25 * weight * t * un_scaled

            values[edge] = dof0
            values[self.num_edges + edge] = dof1

        values[np.abs(values) < 1.0e-14] = 0.0
        return values

    # ------------------------------------------------------------------
    # Saddle-point solve with zero-mean pressure constraint
    # ------------------------------------------------------------------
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

        # p_tilde=-p gives the MATLAB block convention [A B; B^T 0].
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
            raise RuntimeError("Sparse solve failed: NaN or Inf encountered.")

        num_free = free_velocity_dofs.size
        velocity_dofs = boundary_values.copy()
        velocity_dofs[free_velocity_dofs] = saddle_solution[:num_free]
        pressure = -saddle_solution[num_free : num_free + self.num_cells]
        pressure -= np.mean(pressure)

        mass_residual = C @ velocity_dofs - divergence_rhs
        return {
            "velocity_dofs": velocity_dofs,
            "pressure": pressure,
            "free_velocity_dofs": free_velocity_dofs,
            "h": self.h,
            "mass_residual_l2": float(np.linalg.norm(mass_residual)),
        }

    # ------------------------------------------------------------------
    # Projected velocity and true L2 errors
    # ------------------------------------------------------------------
    def local_velocity_coefficients(
        self, velocity_dofs: np.ndarray, cell: int
    ) -> np.ndarray:
        local_to_global, signs = self._cell_velocity_map(cell)
        local_dofs = signs * velocity_dofs[local_to_global]
        return self.local_projector @ local_dofs

    def compute_errors(self, solution: Dict[str, np.ndarray | float]):
        velocity_dofs = np.asarray(solution["velocity_dofs"])
        pressure = np.asarray(solution["pressure"])
        points, weights = gauss_legendre(self.cfg.error_quad_order)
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



# ======================================================================
# Coupled concentration solver: characteristic method + conforming VEM
# ======================================================================
@dataclass(frozen=True)
class TransportConfig:
    """Time-integration and output parameters for the concentration equation."""

    final_time: float = 0.10
    num_time_steps: int = 80
    scalar_stabilization: float = 1.0
    scalar_quad_order: int = 4
    characteristic_quad_order: int = 4
    use_midpoint_backtracking: bool = False

    # Save a concentration snapshot every N time steps for visualization.
    # Set to 0 to disable intermediate snapshots. Step 0 and the final step
    # are still retained when visualization is enabled.
    visualization_interval: int = 0

    @property
    def dt(self) -> float:
        if self.final_time <= 0.0:
            raise ValueError("final_time must be positive.")
        if self.num_time_steps < 1:
            raise ValueError("num_time_steps must be at least one.")
        if self.visualization_interval < 0:
            raise ValueError("visualization_interval must be nonnegative.")
        return self.final_time / self.num_time_steps


class ConformingScalarVEMK1:
    """k=1 conforming scalar VEM on the same square mesh as the Darcy mVEM.

    Vertex values are the scalar degrees of freedom.  The local H1 projector is
    computed from boundary traces, the stiffness form uses the standard
    consistency-plus-stabilization split, and the mass form uses an enhanced
    k=1 polynomial projection plus stabilization.
    """

    NUM_LOCAL_DOFS = 4
    NUM_POLYNOMIALS = 3

    def __init__(
        self,
        darcy: MixedDarcyVEMK1,
        transport_cfg: TransportConfig,
    ) -> None:
        self.darcy = darcy
        self.cfg = darcy.cfg
        self.transport_cfg = transport_cfg
        self.nx = darcy.nx
        self.ny = darcy.ny
        self.h = darcy.h
        self.L = darcy.L
        self.num_vertices_x = self.nx + 1
        self.num_vertices_y = self.ny + 1
        self.num_vertices = self.num_vertices_x * self.num_vertices_y
        self.num_cells = darcy.num_cells
        self.cell_area = darcy.cell_area
        self.cell_diameter = darcy.cell_diameter

        self._build_scalar_topology()
        (
            self.local_D,
            self.local_projector,
            self.local_mass,
            self.local_stiffness,
            self.scalar_projection_condition,
        ) = self._build_local_scalar_vem_matrices()
        self.global_mass, self.global_stiffness = self._assemble_global_matrices()

    def vertex_id(self, i: int, j: int) -> int:
        return i * self.num_vertices_y + j

    def _build_scalar_topology(self) -> None:
        self.vertex_coordinates = np.empty((self.num_vertices, 2), dtype=float)
        for i in range(self.num_vertices_x):
            for j in range(self.num_vertices_y):
                self.vertex_coordinates[self.vertex_id(i, j)] = (
                    i * self.h,
                    j * self.h,
                )

        self.cell_vertices_ids = np.empty((self.num_cells, 4), dtype=np.int64)
        for i in range(self.nx):
            for j in range(self.ny):
                cell = self.darcy.cell_id(i, j)
                self.cell_vertices_ids[cell] = np.array(
                    [
                        self.vertex_id(i, j),
                        self.vertex_id(i + 1, j),
                        self.vertex_id(i + 1, j + 1),
                        self.vertex_id(i, j + 1),
                    ],
                    dtype=np.int64,
                )

        x = self.vertex_coordinates[:, 0]
        y = self.vertex_coordinates[:, 1]
        tol = 10.0 * np.finfo(float).eps * max(1.0, self.L)
        self.is_boundary_vertex = (
            (np.abs(x) <= tol)
            | (np.abs(x - self.L) <= tol)
            | (np.abs(y) <= tol)
            | (np.abs(y - self.L) <= tol)
        )
        self.boundary_vertices = np.flatnonzero(self.is_boundary_vertex)
        self.interior_vertices = np.flatnonzero(~self.is_boundary_vertex)

    def _scaled_scalar_basis(
        self,
        x: float,
        y: float,
        xk: float,
        yk: float,
    ) -> np.ndarray:
        return np.array(
            [
                1.0,
                (x - xk) / self.cell_diameter,
                (y - yk) / self.cell_diameter,
            ],
            dtype=float,
        )

    def _build_local_scalar_vem_matrices(self):
        vertices = self.darcy.cell_vertices[0]
        xk, yk = self.darcy.cell_centers[0]
        hk = self.cell_diameter
        area = self.cell_area
        nloc = self.NUM_LOCAL_DOFS
        npoly = self.NUM_POLYNOMIALS

        D = np.vstack(
            [self._scaled_scalar_basis(x, y, xk, yk) for x, y in vertices]
        )

        # H1 projector: the first row fixes the vertex-average, while the two
        # gradient rows are obtained by integration by parts on each edge.
        G = np.zeros((npoly, npoly), dtype=float)
        G[0, :] = np.mean(D, axis=0)
        G[1, 1] = area / hk**2
        G[2, 2] = area / hk**2

        B = np.zeros((npoly, nloc), dtype=float)
        B[0, :] = 1.0 / nloc
        for edge in range(nloc):
            a = edge
            b = (edge + 1) % nloc
            edge_vector = vertices[b] - vertices[a]
            edge_length = float(np.linalg.norm(edge_vector))
            if edge_length <= 0.0:
                raise RuntimeError("Degenerate scalar VEM edge.")
            outward_normal = np.array(
                [edge_vector[1], -edge_vector[0]], dtype=float
            ) / edge_length
            dn_m1 = outward_normal[0] / hk
            dn_m2 = outward_normal[1] / hk
            B[1, a] += 0.5 * edge_length * dn_m1
            B[1, b] += 0.5 * edge_length * dn_m1
            B[2, a] += 0.5 * edge_length * dn_m2
            B[2, b] += 0.5 * edge_length * dn_m2

        condition = float(np.linalg.cond(G))
        if not np.isfinite(condition) or condition > 1.0e12:
            raise RuntimeError(
                f"Scalar VEM projection is ill-conditioned: {condition:.3e}"
            )
        projector = np.linalg.solve(G, B)
        reproduction_error = np.linalg.norm(projector @ D - np.eye(npoly), ord=np.inf)
        if reproduction_error > 1.0e-11:
            raise RuntimeError(
                "Scalar P1 reproduction failed: "
                f"{reproduction_error:.3e}"
            )

        gradient_gram = np.zeros((npoly, npoly), dtype=float)
        gradient_gram[1, 1] = area / hk**2
        gradient_gram[2, 2] = area / hk**2
        stiffness_consistency = projector.T @ gradient_gram @ projector
        kernel = np.eye(nloc) - D @ projector
        alpha_k = self.transport_cfg.scalar_stabilization * max(
            np.trace(stiffness_consistency) / 2.0,
            1.0e-12,
        )
        local_stiffness = (
            stiffness_consistency + alpha_k * (kernel.T @ kernel)
        )
        local_stiffness = 0.5 * (local_stiffness + local_stiffness.T)

        # Enhanced k=1 mass form: exact moments of projected P1 polynomials,
        # plus a kernel stabilization with the proper area scaling.
        points, weights = gauss_legendre(self.transport_cfg.scalar_quad_order)
        jacobian = 0.25 * self.h**2
        mass_gram = np.zeros((npoly, npoly), dtype=float)
        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                m = self._scaled_scalar_basis(xq, yq, xk, yk)
                mass_gram += wx * wy * jacobian * np.outer(m, m)
        mass_consistency = projector.T @ mass_gram @ projector
        alpha_m = self.transport_cfg.scalar_stabilization * area / nloc
        local_mass = mass_consistency + alpha_m * (kernel.T @ kernel)
        local_mass = 0.5 * (local_mass + local_mass.T)

        if np.min(np.linalg.eigvalsh(local_mass)) <= 0.0:
            raise RuntimeError("Scalar VEM local mass matrix is not positive definite.")
        return D, projector, local_mass, local_stiffness, condition

    def _assemble_global_matrices(self) -> Tuple[csr_matrix, csr_matrix]:
        nloc = self.NUM_LOCAL_DOFS
        entries = self.num_cells * nloc * nloc
        rows = np.empty(entries, dtype=np.int64)
        cols = np.empty(entries, dtype=np.int64)
        mass_values = np.empty(entries, dtype=float)
        stiffness_values = np.empty(entries, dtype=float)

        for cell in range(self.num_cells):
            ids = self.cell_vertices_ids[cell]
            sl = slice(cell * nloc * nloc, (cell + 1) * nloc * nloc)
            rows[sl] = np.repeat(ids, nloc)
            cols[sl] = np.tile(ids, nloc)
            mass_values[sl] = self.local_mass.ravel()
            stiffness_values[sl] = self.local_stiffness.ravel()

        mass = coo_matrix(
            (mass_values, (rows, cols)),
            shape=(self.num_vertices, self.num_vertices),
        ).tocsr()
        stiffness = coo_matrix(
            (stiffness_values, (rows, cols)),
            shape=(self.num_vertices, self.num_vertices),
        ).tocsr()
        return mass, stiffness

    def cell_polynomial_coefficients(self, nodal_values: np.ndarray) -> np.ndarray:
        coefficients = np.empty((self.num_cells, self.NUM_POLYNOMIALS), dtype=float)
        for cell in range(self.num_cells):
            coefficients[cell] = (
                self.local_projector @ nodal_values[self.cell_vertices_ids[cell]]
            )
        return coefficients

    def _point_cell_id(self, x: float, y: float) -> int:
        i = min(max(int(np.floor(x / self.h)), 0), self.nx - 1)
        j = min(max(int(np.floor(y / self.h)), 0), self.ny - 1)
        return self.darcy.cell_id(i, j)

    def evaluate_projected_scalar(
        self,
        point: np.ndarray,
        coefficients: np.ndarray,
        time: float,
    ) -> float:
        x, y = float(point[0]), float(point[1])
        tol = 100.0 * np.finfo(float).eps * max(1.0, self.L)
        if x < -tol or x > self.L + tol or y < -tol or y > self.L + tol:
            # The characteristic foot lies outside Omega.  For this
            # manufactured problem the Dirichlet trace is zero; clipping also
            # makes the routine valid for a nonzero supplied boundary trace.
            xb = min(max(x, 0.0), self.L)
            yb = min(max(y, 0.0), self.L)
            return float(concentration_dirichlet_boundary(xb, yb, time, self.cfg))
        x = min(max(x, 0.0), self.L)
        y = min(max(y, 0.0), self.L)
        cell = self._point_cell_id(x, y)
        xk, yk = self.darcy.cell_centers[cell]
        m = self._scaled_scalar_basis(x, y, xk, yk)
        return float(m @ coefficients[cell])

    def assemble_projected_source(self, time: float) -> np.ndarray:
        rhs = np.zeros(self.num_vertices, dtype=float)
        points, weights = gauss_legendre(self.transport_cfg.scalar_quad_order)
        jacobian = 0.25 * self.h**2

        for cell in range(self.num_cells):
            xk, yk = self.darcy.cell_centers[cell]
            moments = np.zeros(self.NUM_POLYNOMIALS, dtype=float)
            for xi_q, wx in zip(points, weights):
                xq = xk + 0.5 * self.h * xi_q
                for eta_q, wy in zip(points, weights):
                    yq = yk + 0.5 * self.h * eta_q
                    m = self._scaled_scalar_basis(xq, yq, xk, yk)
                    moments += (
                        wx
                        * wy
                        * jacobian
                        * float(concentration_source(xq, yq, time, self.cfg))
                        * m
                    )
            local_rhs = self.local_projector.T @ moments
            np.add.at(rhs, self.cell_vertices_ids[cell], local_rhs)
        return rhs

    def assemble_characteristic_rhs(
        self,
        previous_coefficients: np.ndarray,
        previous_time: float,
        dt: float,
        projected_velocity_coefficients: np.ndarray,
    ) -> np.ndarray:
        """Assemble int_K c_h^{n-1}(xbar) Pi(v_h) dx on every cell."""
        rhs = np.zeros(self.num_vertices, dtype=float)
        points, weights = gauss_legendre(
            self.transport_cfg.characteristic_quad_order
        )
        jacobian = 0.25 * self.h**2
        phi = self.cfg.porosity

        for cell in range(self.num_cells):
            xk, yk = self.darcy.cell_centers[cell]
            velocity_coeff = projected_velocity_coefficients[cell]
            local_rhs = np.zeros(self.NUM_LOCAL_DOFS, dtype=float)
            for xi_q, wx in zip(points, weights):
                xq = xk + 0.5 * self.h * xi_q
                for eta_q, wy in zip(points, weights):
                    yq = yk + 0.5 * self.h * eta_q
                    point = np.array([xq, yq], dtype=float)
                    q = self.darcy._projected_vector_basis(
                        xq, yq, xk, yk, self.darcy.cell_diameter
                    )
                    velocity = q @ velocity_coeff
                    departure = point - dt * velocity / phi

                    if self.transport_cfg.use_midpoint_backtracking:
                        midpoint = point - 0.5 * dt * velocity / phi
                        if (
                            0.0 <= midpoint[0] <= self.L
                            and 0.0 <= midpoint[1] <= self.L
                        ):
                            mid_cell = self._point_cell_id(midpoint[0], midpoint[1])
                            mxk, myk = self.darcy.cell_centers[mid_cell]
                            mq = self.darcy._projected_vector_basis(
                                midpoint[0],
                                midpoint[1],
                                mxk,
                                myk,
                                self.darcy.cell_diameter,
                            )
                            mid_velocity = mq @ projected_velocity_coefficients[mid_cell]
                            departure = point - dt * mid_velocity / phi

                    c_departure = self.evaluate_projected_scalar(
                        departure,
                        previous_coefficients,
                        previous_time,
                    )
                    m = self._scaled_scalar_basis(xq, yq, xk, yk)
                    projected_test_values = m @ self.local_projector
                    local_rhs += (
                        wx * wy * jacobian * c_departure * projected_test_values
                    )
            np.add.at(rhs, self.cell_vertices_ids[cell], local_rhs)
        return rhs

    def compute_l2_error(self, nodal_values: np.ndarray, time: float) -> Dict[str, float]:
        coefficients = self.cell_polynomial_coefficients(nodal_values)
        points, weights = gauss_legendre(self.cfg.error_quad_order)
        jacobian = 0.25 * self.h**2
        error_sq = 0.0
        exact_sq = 0.0
        for cell in range(self.num_cells):
            xk, yk = self.darcy.cell_centers[cell]
            coeff = coefficients[cell]
            for xi_q, wx in zip(points, weights):
                xq = xk + 0.5 * self.h * xi_q
                for eta_q, wy in zip(points, weights):
                    yq = yk + 0.5 * self.h * eta_q
                    weight = wx * wy * jacobian
                    m = self._scaled_scalar_basis(xq, yq, xk, yk)
                    numerical = float(m @ coeff)
                    exact = float(exact_concentration(xq, yq, time, self.cfg))
                    error_sq += weight * (numerical - exact) ** 2
                    exact_sq += weight * exact**2
        error = float(np.sqrt(error_sq))
        return {
            "concentration_l2": error,
            "concentration_relative": error / max(np.sqrt(exact_sq), 1.0e-30),
        }


class CoupledMVEMCMVEMSolver:
    """Sequentially coupled mVEM-Darcy / CM-VEM transport solver.

    In the supplied manufactured model K, g and f_Darcy do not depend on c, so
    the mathematical coupling is triangular: Darcy is solved once, and its
    projected numerical velocity drives all concentration characteristics.
    """

    def __init__(
        self,
        num_cells_per_direction: int = 16,
        darcy_cfg: Config | None = None,
        transport_cfg: TransportConfig | None = None,
    ) -> None:
        if num_cells_per_direction < 2:
            raise ValueError("num_cells_per_direction must be at least two.")
        self.darcy_cfg = Config() if darcy_cfg is None else darcy_cfg
        self.transport_cfg = (
            TransportConfig() if transport_cfg is None else transport_cfg
        )
        self.darcy = MixedDarcyVEMK1(
            self.darcy_cfg,
            num_cells_per_direction + 1,
        )
        self.scalar = ConformingScalarVEMK1(self.darcy, self.transport_cfg)

    def run(self, progress: bool = True) -> Dict[str, object]:
        start = wall_time.perf_counter()
        darcy_solution = self.darcy.solve()
        darcy_errors = self.darcy.compute_errors(darcy_solution)
        velocity_dofs = np.asarray(darcy_solution["velocity_dofs"])
        projected_velocity_coefficients = np.vstack(
            [
                self.darcy.local_velocity_coefficients(velocity_dofs, cell)
                for cell in range(self.darcy.num_cells)
            ]
        )

        dt = self.transport_cfg.dt
        phi = self.darcy_cfg.porosity
        diffusion = self.darcy_cfg.concentration_diffusion
        system = (
            (phi / dt) * self.scalar.global_mass
            + diffusion * self.scalar.global_stiffness
        ).tocsr()

        interior = self.scalar.interior_vertices
        boundary = self.scalar.boundary_vertices
        system_ii = system[interior][:, interior].tocsc()
        system_ib = system[interior][:, boundary].tocsr()
        factorization = splu(system_ii)

        coords = self.scalar.vertex_coordinates
        concentration = initial_concentration(
            coords[:, 0], coords[:, 1], self.darcy_cfg
        ).astype(float)
        concentration[boundary] = concentration_dirichlet_boundary(
            coords[boundary, 0],
            coords[boundary, 1],
            0.0,
            self.darcy_cfg,
        )

        history: List[Dict[str, float]] = []
        concentration_snapshots: List[Dict[str, object]] = []
        if self.transport_cfg.visualization_interval > 0:
            concentration_snapshots.append(
                {
                    "step": 0,
                    "time": 0.0,
                    "concentration": concentration.copy(),
                }
            )

        initial_error = self.scalar.compute_l2_error(concentration, 0.0)
        history.append(
            {
                "step": 0.0,
                "time": 0.0,
                **initial_error,
                "minimum": float(np.min(concentration)),
                "maximum": float(np.max(concentration)),
            }
        )

        for step in range(1, self.transport_cfg.num_time_steps + 1):
            previous_time = (step - 1) * dt
            time = step * dt
            previous_coefficients = self.scalar.cell_polynomial_coefficients(
                concentration
            )
            characteristic_rhs = self.scalar.assemble_characteristic_rhs(
                previous_coefficients,
                previous_time,
                dt,
                projected_velocity_coefficients,
            )
            source_rhs = self.scalar.assemble_projected_source(time)
            rhs = (phi / dt) * characteristic_rhs + source_rhs

            boundary_values = np.asarray(
                concentration_dirichlet_boundary(
                    coords[boundary, 0],
                    coords[boundary, 1],
                    time,
                    self.darcy_cfg,
                ),
                dtype=float,
            )
            interior_rhs = rhs[interior] - system_ib @ boundary_values
            next_concentration = np.empty_like(concentration)
            next_concentration[boundary] = boundary_values
            next_concentration[interior] = factorization.solve(interior_rhs)
            if not np.all(np.isfinite(next_concentration)):
                raise RuntimeError(
                    f"Concentration solve failed at step {step}: NaN/Inf detected."
                )
            concentration = next_concentration

            error = self.scalar.compute_l2_error(concentration, time)
            history.append(
                {
                    "step": float(step),
                    "time": time,
                    **error,
                    "minimum": float(np.min(concentration)),
                    "maximum": float(np.max(concentration)),
                }
            )

            visualization_interval = self.transport_cfg.visualization_interval
            if visualization_interval > 0 and (
                step % visualization_interval == 0
                or step == self.transport_cfg.num_time_steps
            ):
                concentration_snapshots.append(
                    {
                        "step": step,
                        "time": time,
                        "concentration": concentration.copy(),
                    }
                )

            if progress and (
                step == 1
                or step == self.transport_cfg.num_time_steps
                or step % max(1, self.transport_cfg.num_time_steps // 10) == 0
            ):
                print(
                    f"step {step:4d}/{self.transport_cfg.num_time_steps}: "
                    f"t={time:.5f}, "
                    f"||c-c_h||_0={error['concentration_l2']:.6e}, "
                    f"range=[{np.min(concentration):.4e}, {np.max(concentration):.4e}]"
                )

        elapsed = wall_time.perf_counter() - start
        return {
            "darcy_solution": darcy_solution,
            "darcy_errors": darcy_errors,
            "concentration": concentration,
            "history": history,
            "concentration_snapshots": concentration_snapshots,
            "projected_velocity_coefficients": projected_velocity_coefficients,
            "elapsed_seconds": elapsed,
            "dt": dt,
        }

    def save_outputs(
        self,
        result: Dict[str, object],
        output_dir: str | Path,
        prefix: str = "mvem_cm_vem",
    ) -> Dict[str, Path]:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        history = result["history"]
        history_path = output_dir / f"{prefix}_history.csv"
        columns = [
            "step",
            "time",
            "concentration_l2",
            "concentration_relative",
            "minimum",
            "maximum",
        ]
        history_array = np.array(
            [[float(row[column]) for column in columns] for row in history],
            dtype=float,
        )
        np.savetxt(
            history_path,
            history_array,
            delimiter=",",
            header=",".join(columns),
            comments="",
        )

        npz_path = output_dir / f"{prefix}_solution.npz"
        darcy_solution = result["darcy_solution"]
        snapshots = result.get("concentration_snapshots", [])
        if snapshots:
            snapshot_steps = np.asarray(
                [int(snapshot["step"]) for snapshot in snapshots], dtype=int
            )
            snapshot_times = np.asarray(
                [float(snapshot["time"]) for snapshot in snapshots], dtype=float
            )
            snapshot_concentrations = np.stack(
                [np.asarray(snapshot["concentration"]) for snapshot in snapshots]
            )
        else:
            snapshot_steps = np.empty(0, dtype=int)
            snapshot_times = np.empty(0, dtype=float)
            snapshot_concentrations = np.empty(
                (0, self.scalar.num_vertices), dtype=float
            )

        np.savez_compressed(
            npz_path,
            vertex_coordinates=self.scalar.vertex_coordinates,
            concentration=np.asarray(result["concentration"]),
            pressure=np.asarray(darcy_solution["pressure"]),
            velocity_dofs=np.asarray(darcy_solution["velocity_dofs"]),
            cell_centers=self.darcy.cell_centers,
            dt=float(result["dt"]),
            final_time=self.transport_cfg.final_time,
            snapshot_steps=snapshot_steps,
            snapshot_times=snapshot_times,
            snapshot_concentrations=snapshot_concentrations,
        )

        figure_path = output_dir / f"{prefix}_final.png"
        self._plot_final_result(result, figure_path)

        comparison_dir = output_dir / f"{prefix}_concentration_comparisons"
        comparison_paths = self._plot_concentration_comparisons(
            result,
            comparison_dir,
            prefix,
        )

        outputs = {
            "history_csv": history_path,
            "solution_npz": npz_path,
            "figure_png": figure_path,
        }
        if comparison_paths:
            outputs["comparison_figures_dir"] = comparison_dir
        return outputs

    def _plot_concentration_comparisons(
        self,
        result: Dict[str, object],
        output_dir: str | Path,
        prefix: str,
    ) -> List[Path]:
        """Plot numerical, exact and absolute concentration error snapshots."""
        snapshots = result.get("concentration_snapshots", [])
        if not snapshots:
            return []

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        coords = self.scalar.vertex_coordinates
        extent = (0.0, self.darcy.L, 0.0, self.darcy.L)
        saved_paths: List[Path] = []

        history_by_step = {
            int(round(float(row["step"]))): row for row in result["history"]
        }

        for snapshot in snapshots:
            step = int(snapshot["step"])
            time = float(snapshot["time"])
            numerical = np.asarray(snapshot["concentration"], dtype=float)
            exact = np.asarray(
                exact_concentration(
                    coords[:, 0],
                    coords[:, 1],
                    time,
                    self.darcy_cfg,
                ),
                dtype=float,
            )
            absolute_error = np.abs(numerical - exact)

            numerical_grid = numerical.reshape(
                (self.scalar.num_vertices_x, self.scalar.num_vertices_y)
            ).T
            exact_grid = exact.reshape(
                (self.scalar.num_vertices_x, self.scalar.num_vertices_y)
            ).T
            error_grid = absolute_error.reshape(
                (self.scalar.num_vertices_x, self.scalar.num_vertices_y)
            ).T

            common_min = float(min(np.min(numerical_grid), np.min(exact_grid)))
            common_max = float(max(np.max(numerical_grid), np.max(exact_grid)))
            if np.isclose(common_min, common_max):
                common_max = common_min + 1.0e-14

            fig, axes = plt.subplots(
                1,
                3,
                figsize=(15.5, 4.8),
                constrained_layout=True,
            )
            image_numerical = axes[0].imshow(
                numerical_grid,
                origin="lower",
                extent=extent,
                aspect="equal",
                vmin=common_min,
                vmax=common_max,
            )
            axes[0].set_title("Numerical concentration $c_h$")

            axes[1].imshow(
                exact_grid,
                origin="lower",
                extent=extent,
                aspect="equal",
                vmin=common_min,
                vmax=common_max,
            )
            axes[1].set_title("Exact concentration $c$")

            image_error = axes[2].imshow(
                error_grid,
                origin="lower",
                extent=extent,
                aspect="equal",
                vmin=0.0,
            )
            axes[2].set_title("Absolute error $|c_h-c|$")

            fig.colorbar(
                image_numerical,
                ax=axes[:2],
                shrink=0.86,
                label="concentration",
            )
            fig.colorbar(
                image_error,
                ax=axes[2],
                shrink=0.86,
                label="absolute error",
            )

            for ax in axes:
                ax.set_xlabel("x")
                ax.set_ylabel("y")

            history_row = history_by_step.get(step)
            if history_row is None:
                l2_text = ""
            else:
                l2_text = (
                    f", $L^2$ error={float(history_row['concentration_l2']):.3e}"
                )
            fig.suptitle(
                f"Concentration comparison: step={step}, t={time:.6g}"
                f"{l2_text}, max error={np.max(absolute_error):.3e}"
            )

            figure_path = output_dir / (
                f"{prefix}_concentration_step_{step:06d}_t_{time:.6f}.png"
            )
            fig.savefig(figure_path, dpi=220)
            plt.close(fig)
            saved_paths.append(figure_path)

        return saved_paths

    def _plot_final_result(
        self,
        result: Dict[str, object],
        filename: str | Path,
    ) -> None:
        concentration = np.asarray(result["concentration"])
        pressure = np.asarray(result["darcy_solution"]["pressure"])
        velocity_coefficients = np.asarray(
            result["projected_velocity_coefficients"]
        )

        c_grid = concentration.reshape(
            (self.scalar.num_vertices_x, self.scalar.num_vertices_y)
        ).T
        p_grid = pressure.reshape((self.darcy.nx, self.darcy.ny)).T
        centers = self.darcy.cell_centers
        velocity_at_centers = np.empty((self.darcy.num_cells, 2), dtype=float)
        for cell in range(self.darcy.num_cells):
            xk, yk = centers[cell]
            q = self.darcy._projected_vector_basis(
                xk, yk, xk, yk, self.darcy.cell_diameter
            )
            velocity_at_centers[cell] = q @ velocity_coefficients[cell]

        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        extent = (0.0, self.darcy.L, 0.0, self.darcy.L)
        image_c = axes[0].imshow(
            c_grid,
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        axes[0].set_title(
            f"CM-VEM concentration, t={self.transport_cfg.final_time:g}"
        )
        fig.colorbar(image_c, ax=axes[0], shrink=0.85)

        image_p = axes[1].imshow(
            p_grid,
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        axes[1].set_title("mVEM pressure")
        fig.colorbar(image_p, ax=axes[1], shrink=0.85)

        stride = max(1, self.darcy.nx // 16)
        ids = np.arange(self.darcy.num_cells).reshape(
            (self.darcy.nx, self.darcy.ny)
        )[::stride, ::stride].ravel()
        axes[2].quiver(
            centers[ids, 0],
            centers[ids, 1],
            velocity_at_centers[ids, 0],
            velocity_at_centers[ids, 1],
        )
        axes[2].set_xlim(0.0, self.darcy.L)
        axes[2].set_ylim(0.0, self.darcy.L)
        axes[2].set_aspect("equal")
        axes[2].set_title("Projected mVEM velocity")

        for ax in axes:
            ax.set_xlabel("x")
            ax.set_ylabel("y")
        fig.tight_layout()
        fig.savefig(filename, dpi=180)
        plt.close(fig)



# ======================================================================
# Deep characteristic transport with a separate diffusion-increment net
# ======================================================================
import copy
import random

import torch
import torch.nn as nn

try:
    # Use the console backend explicitly. ``tqdm.auto`` may select a notebook
    # renderer in some IDE environments and PyCharm can then print every
    # refresh as a new line.
    from tqdm import tqdm
except ImportError as exc:
    raise ImportError(
        "This program requires tqdm for training progress bars. "
        "Install it with: pip install tqdm"
    ) from exc


TQDM_NCOLS = 118
TQDM_MININTERVAL = 1.0
TQDM_BAR_FORMAT = (
    "{desc:<24.24} {percentage:3.0f}%|{bar:24}| "
    "{n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]"
)


def make_single_line_tqdm(*args, **kwargs):
    """Create a compact console progress bar suitable for PyCharm.

    The complete neural solve uses one shared instance of this bar, so DCM,
    DiffNet and time stepping never create nested tqdm rows. A fixed width is
    used deliberately: dynamic terminal-width probing is unreliable in the
    PyCharm output console and can cause wrapping or repeated rows.
    """
    defaults = {
        "file": sys.stdout,
        "position": 0,
        "leave": False,
        "dynamic_ncols": False,
        "ncols": TQDM_NCOLS,
        "mininterval": TQDM_MININTERVAL,
        "maxinterval": 2.0,
        "ascii": True,
        "bar_format": TQDM_BAR_FORMAT,
    }
    defaults.update(kwargs)
    return tqdm(*args, **defaults)


@dataclass(frozen=True)
class DeepCharacteristicConfig:
    """Configuration of the pure-transport DCM networks.

    At time t_n, the full neural concentration is represented by

        c_neural^n = c_DCM^n + Delta c_Diff^n.

    The next DCM network is trained only from the characteristic identity

        c_DCM^{n+1}(x) = c_neural^n(X_d^n(x)),

    and is frozen after training.  It is never synchronized with the corrected
    VEM concentration.
    """

    hidden_layers: int = 4
    hidden_width: int = 80
    activation: str = "tanh"
    learning_rate: float = 5.0e-4
    weight_decay: float = 0.0

    initial_epochs: int = 800
    transport_epochs: int = 250

    # Fast default: train DCM on VEM vertices only, as in the revised single-DCM
    # implementation.  Set include_interior_training_points=True to recover the
    # original vertex+Gauss dataset.
    training_quad_order: int = 2
    include_interior_training_points: bool = False
    neural_load_quad_order: int = 3
    inference_batch_size: int = 65536
    reuse_optimizer_state: bool = True
    warm_start: bool = True
    hard_zero_dirichlet: bool = False

    range_penalty: float = 1.0e-5
    concentration_lower: float = 0.0
    concentration_upper: float = 1.0

    characteristic_integrator: str = "rk4"
    seed: int = 42
    device: str = "auto"
    dtype: str = "float32"
    show_progress: bool = True
    verbose_training: bool = False

    def validate(self) -> None:
        if self.hidden_layers < 1 or self.hidden_width < 2:
            raise ValueError("DCM network must have at least one hidden layer and width >= 2.")
        if self.learning_rate <= 0.0:
            raise ValueError("DCM learning_rate must be positive.")
        if self.initial_epochs < 0 or self.transport_epochs < 0:
            raise ValueError("DCM epoch counts must be nonnegative.")
        if self.training_quad_order < 1 or self.neural_load_quad_order < 1:
            raise ValueError("DCM quadrature orders must be positive.")
        if self.inference_batch_size < 1:
            raise ValueError("DCM inference_batch_size must be positive.")
        if self.characteristic_integrator not in {"euler", "midpoint", "rk4"}:
            raise ValueError("characteristic_integrator must be euler, midpoint, or rk4.")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64.")


@dataclass(frozen=True)
class DiffNetConfig:
    """Configuration of the diffusion/source increment networks.

    DiffNet^{n+1} learns

        Delta c^{n+1} = c_h^{n+1} - c_DCM^{n+1}.

    Its physics residual is the strong form of the same split correction used
    by VEM:

        phi/dt * Delta c
        - div(D grad(c_DCM + Delta c))
        - s(t_{n+1}) = 0.
    """

    hidden_layers: int = 4
    hidden_width: int = 64
    activation: str = "tanh"
    learning_rate: float = 5.0e-4
    weight_decay: float = 0.0
    epochs: int = 400

    # Fast defaults retain the same losses but use vertex data and one
    # collocation point per cell.  A deterministic cap prevents the second-order
    # autograd graph from growing with very fine meshes.
    data_quad_order: int = 2
    include_interior_data_points: bool = False
    physics_quad_order: int = 1
    max_physics_points: int = 16384
    boundary_quad_order: int = 3
    reuse_optimizer_state: bool = True

    data_weight: float = 1.0
    physics_weight: float = 1.0
    boundary_weight: float = 10.0
    range_penalty: float = 1.0e-5

    warm_start: bool = True
    seed_offset: int = 10000
    show_progress: bool = True
    verbose_training: bool = False

    def validate(self) -> None:
        if self.hidden_layers < 1 or self.hidden_width < 2:
            raise ValueError("DiffNet must have at least one hidden layer and width >= 2.")
        if self.learning_rate <= 0.0:
            raise ValueError("DiffNet learning_rate must be positive.")
        if self.epochs < 0:
            raise ValueError("DiffNet epochs must be nonnegative.")
        if min(
            self.data_quad_order,
            self.physics_quad_order,
            self.boundary_quad_order,
        ) < 1:
            raise ValueError("DiffNet quadrature orders must be positive.")
        if self.max_physics_points < 0:
            raise ValueError("DiffNet max_physics_points must be nonnegative.")
        if min(self.data_weight, self.physics_weight, self.boundary_weight) < 0.0:
            raise ValueError("DiffNet loss weights must be nonnegative.")


class SpatialMLP(nn.Module):
    """Continuous scalar representation on the square domain."""

    def __init__(
        self,
        hidden_layers: int,
        hidden_width: int,
        activation: str,
        domain_length: float,
        hard_zero_dirichlet: bool = False,
    ) -> None:
        super().__init__()
        self.domain_length = float(domain_length)
        self.hard_zero_dirichlet = bool(hard_zero_dirichlet)

        activation_name = activation.lower()
        if activation_name == "tanh":
            activation_factory = nn.Tanh
        elif activation_name == "silu":
            activation_factory = nn.SiLU
        elif activation_name == "gelu":
            activation_factory = nn.GELU
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        layers: List[nn.Module] = []
        input_width = 2
        for _ in range(hidden_layers):
            layers.append(nn.Linear(input_width, hidden_width))
            layers.append(activation_factory())
            input_width = hidden_width
        layers.append(nn.Linear(input_width, 1))
        self.network = nn.Sequential(*layers)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_normal_(module.weight)
                nn.init.zeros_(module.bias)
        if self.hard_zero_dirichlet:
            final_layer = self.network[-1]
            if isinstance(final_layer, nn.Linear):
                nn.init.zeros_(final_layer.weight)
                nn.init.ones_(final_layer.bias)

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        xy = coordinates / self.domain_length
        normalized = 2.0 * xy - 1.0
        value = self.network(normalized).squeeze(-1)
        if self.hard_zero_dirichlet:
            x = xy[..., 0]
            y = xy[..., 1]
            value = 16.0 * x * (1.0 - x) * y * (1.0 - y) * value
        return value


class DeepCharacteristicDiffusionTransport:
    """Manage frozen DCM and DiffNet networks for all time layers.

    The mathematical split is unchanged from the original implementation:
    DCM stores only the characteristic transport field and DiffNet stores only
    the VEM diffusion/source increment.  The implementation is optimized by
    batching, vectorization, persistent Adam-state transfer, and reuse of all
    quantities that are constant during one time-layer training problem.
    """

    def __init__(
        self,
        darcy: MixedDarcyVEMK1,
        scalar: ConformingScalarVEMK1,
        dcm_cfg: DeepCharacteristicConfig,
        diffnet_cfg: DiffNetConfig,
    ) -> None:
        dcm_cfg.validate()
        diffnet_cfg.validate()
        self.darcy = darcy
        self.scalar = scalar
        self.dcm_cfg = dcm_cfg
        self.diffnet_cfg = diffnet_cfg
        self.device = self._resolve_device(dcm_cfg.device)
        self.dtype = torch.float64 if dcm_cfg.dtype == "float64" else torch.float32
        self._set_seed(dcm_cfg.seed)

        # Unlike the original version, CPU execution is not forced to one
        # thread.  PyTorch may use its optimized multi-threaded BLAS backend.
        self.vertex_points = np.asarray(scalar.vertex_coordinates, dtype=float)

        if dcm_cfg.include_interior_training_points:
            self.dcm_interior_points = self._cell_gauss_points(
                dcm_cfg.training_quad_order
            )
            self.dcm_training_points = np.vstack(
                (self.vertex_points, self.dcm_interior_points)
            )
        else:
            self.dcm_interior_points = np.empty((0, 2), dtype=float)
            self.dcm_training_points = self.vertex_points.copy()

        if diffnet_cfg.include_interior_data_points:
            self.diff_data_interior_points = self._cell_gauss_points(
                diffnet_cfg.data_quad_order
            )
            self.diff_data_points = np.vstack(
                (self.vertex_points, self.diff_data_interior_points)
            )
        else:
            self.diff_data_interior_points = np.empty((0, 2), dtype=float)
            self.diff_data_points = self.vertex_points.copy()

        physics_points = self._cell_gauss_points(diffnet_cfg.physics_quad_order)
        max_physics = int(diffnet_cfg.max_physics_points)
        if max_physics > 0 and physics_points.shape[0] > max_physics:
            # Evenly spaced deterministic subsampling keeps coverage of the
            # entire structured domain and makes runs reproducible.
            indices = np.linspace(
                0,
                physics_points.shape[0] - 1,
                max_physics,
                dtype=np.int64,
            )
            physics_points = physics_points[indices]
        self.physics_points = physics_points
        self.boundary_points = self._boundary_gauss_points(
            diffnet_cfg.boundary_quad_order
        )

        self.current_dcm: SpatialMLP | None = None
        self.current_diffnet: SpatialMLP | None = None
        self.dcm_optimizer: torch.optim.Optimizer | None = None
        self.diffnet_optimizer: torch.optim.Optimizer | None = None
        self._pending_dcm_optimizer: torch.optim.Optimizer | None = None
        self._pending_diffnet_optimizer: torch.optim.Optimizer | None = None
        self._shared_progress = None

        self.layer_times: List[float] = []
        self.dcm_state_history: List[Dict[str, torch.Tensor]] = []
        self.diffnet_state_history: List[Dict[str, torch.Tensor] | None] = []

        # The neural VEM load quadrature geometry and projected test values do
        # not change with time, so build them once instead of once per step.
        (
            self._load_points,
            self._load_weighted_tests,
        ) = self._build_neural_load_cache(dcm_cfg.neural_load_quad_order)

    def set_shared_progress(self, progress_bar) -> None:
        """Attach/detach the single progress bar used by the full solver."""
        self._shared_progress = progress_bar

    def _progress_update(
        self,
        amount: int = 1,
        *,
        description: str | None = None,
        postfix: Dict[str, str] | None = None,
    ) -> None:
        bar = self._shared_progress
        if bar is None:
            return
        if description is not None:
            bar.set_description_str(description, refresh=False)
        if postfix is not None:
            bar.set_postfix(postfix, refresh=False)
        bar.update(amount)

    @staticmethod
    def _resolve_device(name: str) -> torch.device:
        if name == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable.")
        return device

    @staticmethod
    def _set_seed(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _new_dcm_network(self) -> SpatialMLP:
        network = SpatialMLP(
            self.dcm_cfg.hidden_layers,
            self.dcm_cfg.hidden_width,
            self.dcm_cfg.activation,
            self.darcy.L,
            self.dcm_cfg.hard_zero_dirichlet,
        )
        return network.to(device=self.device, dtype=self.dtype)

    def _new_diffnet(self) -> SpatialMLP:
        network = SpatialMLP(
            self.diffnet_cfg.hidden_layers,
            self.diffnet_cfg.hidden_width,
            self.diffnet_cfg.activation,
            self.darcy.L,
            False,
        )
        return network.to(device=self.device, dtype=self.dtype)

    @staticmethod
    def _freeze(network: SpatialMLP) -> SpatialMLP:
        network.eval()
        for parameter in network.parameters():
            parameter.requires_grad_(False)
        return network

    @staticmethod
    def _activate(network: SpatialMLP) -> SpatialMLP:
        network.train()
        for parameter in network.parameters():
            parameter.requires_grad_(True)
        return network

    @staticmethod
    def _cpu_state_dict(network: SpatialMLP) -> Dict[str, torch.Tensor]:
        return {
            key: value.detach().cpu().clone()
            for key, value in network.state_dict().items()
        }

    def _new_optimizer(
        self,
        network: SpatialMLP,
        learning_rate: float,
        weight_decay: float,
    ) -> torch.optim.Optimizer:
        return torch.optim.Adam(
            network.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
        )

    def _candidate_with_optimizer(
        self,
        current: SpatialMLP | None,
        previous_optimizer: torch.optim.Optimizer | None,
        kind: str,
    ) -> Tuple[SpatialMLP, torch.optim.Optimizer]:
        if kind == "dcm":
            warm_start = self.dcm_cfg.warm_start
            reuse_optimizer = self.dcm_cfg.reuse_optimizer_state
            learning_rate = self.dcm_cfg.learning_rate
            weight_decay = self.dcm_cfg.weight_decay
            network = self._new_dcm_network()
        elif kind == "diffnet":
            warm_start = self.diffnet_cfg.warm_start
            reuse_optimizer = self.diffnet_cfg.reuse_optimizer_state
            learning_rate = self.diffnet_cfg.learning_rate
            weight_decay = self.diffnet_cfg.weight_decay
            network = self._new_diffnet()
        else:
            raise ValueError("kind must be 'dcm' or 'diffnet'.")

        if current is not None and warm_start:
            network.load_state_dict(current.state_dict())

        optimizer = self._new_optimizer(network, learning_rate, weight_decay)
        if (
            current is not None
            and warm_start
            and reuse_optimizer
            and previous_optimizer is not None
        ):
            # Adam state_dict is indexed by parameter order.  The cloned model
            # has identical architecture/order, so this transfers m and v to
            # the new time-layer network without mutating the frozen old one.
            optimizer.load_state_dict(copy.deepcopy(previous_optimizer.state_dict()))
        return network, optimizer

    def _append_layer_snapshot(self, time: float) -> None:
        if self.current_dcm is None:
            raise RuntimeError("Cannot snapshot an uninitialized DCM network.")
        self.layer_times.append(float(time))
        self.dcm_state_history.append(self._cpu_state_dict(self.current_dcm))
        if self.current_diffnet is None:
            self.diffnet_state_history.append(None)
        else:
            self.diffnet_state_history.append(
                self._cpu_state_dict(self.current_diffnet)
            )

    def _tensor(self, values: np.ndarray, requires_grad: bool = False) -> torch.Tensor:
        tensor = torch.as_tensor(values, device=self.device, dtype=self.dtype)
        if requires_grad:
            tensor = tensor.clone().detach().requires_grad_(True)
        return tensor

    def _cell_gauss_points(self, order: int) -> np.ndarray:
        points_1d, _ = gauss_legendre(order)
        centers = self.darcy.cell_centers
        xi, eta = np.meshgrid(points_1d, points_1d, indexing="ij")
        offsets = 0.5 * self.darcy.h * np.column_stack(
            (xi.ravel(), eta.ravel())
        )
        return (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 2)

    def _boundary_gauss_points(self, order: int) -> np.ndarray:
        points_1d, _ = gauss_legendre(order)
        coordinate = 0.5 * self.darcy.L * (points_1d + 1.0)
        values = np.vstack(
            (
                np.column_stack((coordinate, np.zeros_like(coordinate))),
                np.column_stack((np.full_like(coordinate, self.darcy.L), coordinate)),
                np.column_stack((coordinate, np.full_like(coordinate, self.darcy.L))),
                np.column_stack((np.zeros_like(coordinate), coordinate)),
                self.vertex_points[self.scalar.boundary_vertices],
            )
        )
        return np.unique(values.astype(float), axis=0)

    def _build_neural_load_cache(
        self,
        order: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        points_1d, weights_1d = gauss_legendre(order)
        nq = order * order
        points = np.empty((self.darcy.num_cells, nq, 2), dtype=float)
        weighted_tests = np.empty(
            (self.darcy.num_cells, nq, self.scalar.NUM_LOCAL_DOFS),
            dtype=float,
        )
        jacobian = 0.25 * self.darcy.h**2
        qindex = 0
        for xi, wx in zip(points_1d, weights_1d):
            for eta, wy in zip(points_1d, weights_1d):
                xq = self.darcy.cell_centers[:, 0] + 0.5 * self.darcy.h * xi
                yq = self.darcy.cell_centers[:, 1] + 0.5 * self.darcy.h * eta
                points[:, qindex, 0] = xq
                points[:, qindex, 1] = yq
                m = np.column_stack(
                    (
                        np.ones(self.darcy.num_cells),
                        (xq - self.darcy.cell_centers[:, 0])
                        / self.scalar.cell_diameter,
                        (yq - self.darcy.cell_centers[:, 1])
                        / self.scalar.cell_diameter,
                    )
                )
                weighted_tests[:, qindex, :] = (
                    wx * wy * jacobian * (m @ self.scalar.local_projector)
                )
                qindex += 1
        return points.reshape(-1, 2), weighted_tests

    def evaluate(self, network: SpatialMLP | None, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        original_shape = points.shape[:-1]
        flat = points.reshape(-1, 2)
        if network is None:
            return np.zeros(original_shape, dtype=float)
        network.eval()
        batch_size = int(self.dcm_cfg.inference_batch_size)
        output = np.empty(flat.shape[0], dtype=float)
        with torch.no_grad():
            for start in range(0, flat.shape[0], batch_size):
                stop = min(start + batch_size, flat.shape[0])
                values = network(self._tensor(flat[start:stop]))
                output[start:stop] = values.detach().cpu().numpy().astype(float)
        return output.reshape(original_shape)

    def evaluate_current_full(self, points: np.ndarray) -> np.ndarray:
        if self.current_dcm is None:
            raise RuntimeError("DCM has not been initialized.")
        points = np.asarray(points, dtype=float)
        original_shape = points.shape[:-1]
        flat = points.reshape(-1, 2)
        batch_size = int(self.dcm_cfg.inference_batch_size)
        output = np.empty(flat.shape[0], dtype=float)
        self.current_dcm.eval()
        if self.current_diffnet is not None:
            self.current_diffnet.eval()
        with torch.no_grad():
            for start in range(0, flat.shape[0], batch_size):
                stop = min(start + batch_size, flat.shape[0])
                query = self._tensor(flat[start:stop])
                values = self.current_dcm(query)
                if self.current_diffnet is not None:
                    values = values + self.current_diffnet(query)
                output[start:stop] = values.detach().cpu().numpy().astype(float)
        return output.reshape(original_shape)

    def _network_from_snapshot(
        self,
        state: Dict[str, torch.Tensor] | None,
        kind: str,
    ) -> SpatialMLP | None:
        if state is None:
            return None
        if kind == "dcm":
            network = self._new_dcm_network()
        elif kind == "diffnet":
            network = self._new_diffnet()
        else:
            raise ValueError("kind must be 'dcm' or 'diffnet'.")
        network.load_state_dict(state)
        return self._freeze(network)

    def evaluate_time_layer(
        self,
        step: int,
        points: np.ndarray,
        component: str = "full",
    ) -> np.ndarray:
        if step < 0 or step >= len(self.layer_times):
            raise IndexError(f"Time-layer step {step} is unavailable.")
        dcm = self._network_from_snapshot(self.dcm_state_history[step], "dcm")
        diffnet = self._network_from_snapshot(
            self.diffnet_state_history[step], "diffnet"
        )
        if component == "dcm":
            return self.evaluate(dcm, points)
        if component == "diffnet":
            return self.evaluate(diffnet, points)
        if component == "full":
            return self.evaluate(dcm, points) + self.evaluate(diffnet, points)
        raise ValueError("component must be 'dcm', 'diffnet', or 'full'.")

    def _projected_vem_values_at_points(
        self,
        nodal_values: np.ndarray,
        points: np.ndarray,
    ) -> np.ndarray:
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        if points.shape[0] == 0:
            return np.empty(0, dtype=float)
        coefficients = self.scalar.cell_polynomial_coefficients(nodal_values)
        clipped = np.clip(points, 0.0, self.darcy.L)
        i = np.floor(clipped[:, 0] / self.darcy.h).astype(np.int64)
        j = np.floor(clipped[:, 1] / self.darcy.h).astype(np.int64)
        i = np.clip(i, 0, self.darcy.nx - 1)
        j = np.clip(j, 0, self.darcy.ny - 1)
        cell_ids = i * self.darcy.ny + j
        centers = self.darcy.cell_centers[cell_ids]
        m = np.column_stack(
            (
                np.ones(points.shape[0]),
                (clipped[:, 0] - centers[:, 0]) / self.scalar.cell_diameter,
                (clipped[:, 1] - centers[:, 1]) / self.scalar.cell_diameter,
            )
        )
        return np.einsum("ni,ni->n", m, coefficients[cell_ids])

    def _vem_dataset(
        self,
        nodal_values: np.ndarray,
        interior_points: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        vertex_targets = np.asarray(nodal_values, dtype=float)
        if interior_points.shape[0] == 0:
            return self.vertex_points.copy(), vertex_targets.copy()
        interior_targets = self._projected_vem_values_at_points(
            nodal_values,
            interior_points,
        )
        return (
            np.vstack((self.vertex_points, interior_points)),
            np.concatenate((vertex_targets, interior_targets)),
        )

    def _fit_dcm_data(
        self,
        network: SpatialMLP,
        optimizer: torch.optim.Optimizer,
        points: np.ndarray,
        targets: np.ndarray,
        epochs: int,
        label: str,
    ) -> Dict[str, float]:
        self._activate(network)
        x = self._tensor(points)
        y = self._tensor(targets)
        last_total = np.nan
        last_data = np.nan
        last_range = np.nan

        shared_bar = self._shared_progress
        local_bar = None
        if shared_bar is None:
            local_bar = make_single_line_tqdm(
                range(1, epochs + 1),
                desc=label,
                unit="epoch",
                disable=not self.dcm_cfg.show_progress,
            )
            iterator = local_bar
        else:
            shared_bar.set_description_str(label, refresh=False)
            iterator = range(1, epochs + 1)

        report_interval = max(1, epochs // 20) if epochs > 0 else 1
        for epoch in iterator:
            network.train()
            optimizer.zero_grad(set_to_none=True)
            prediction = network(x)
            data_loss = torch.mean((prediction - y) ** 2)
            if self.dcm_cfg.range_penalty > 0.0:
                lower = torch.relu(self.dcm_cfg.concentration_lower - prediction)
                upper = torch.relu(prediction - self.dcm_cfg.concentration_upper)
                range_loss = torch.mean(lower**2 + upper**2)
                loss = data_loss + self.dcm_cfg.range_penalty * range_loss
            else:
                range_loss = torch.zeros((), device=self.device, dtype=self.dtype)
                loss = data_loss
            loss.backward()
            optimizer.step()

            should_report = (
                epoch == 1 or epoch == epochs or epoch % report_interval == 0
            )
            if should_report:
                # Avoid forcing a GPU synchronization on every epoch.
                last_total = loss.detach().item()
                last_data = data_loss.detach().item()
                last_range = range_loss.detach().item()
                postfix = {
                    "loss": f"{last_total:.3e}",
                    "data": f"{last_data:.3e}",
                    "range": f"{last_range:.3e}",
                }
                if shared_bar is not None:
                    shared_bar.set_postfix(postfix, refresh=False)
                elif local_bar is not None:
                    local_bar.set_postfix(postfix, refresh=False)
                if self.dcm_cfg.verbose_training:
                    tqdm.write(
                        f"    {label}: epoch={epoch:5d}, total={last_total:.6e}, "
                        f"data={last_data:.6e}, range={last_range:.6e}"
                    )

            if shared_bar is not None:
                shared_bar.update(1)

        if local_bar is not None:
            local_bar.close()

        self._freeze(network)
        prediction = self.evaluate(network, points)
        last_data = float(np.mean((prediction - targets) ** 2))
        lower_np = np.maximum(
            self.dcm_cfg.concentration_lower - prediction,
            0.0,
        )
        upper_np = np.maximum(
            prediction - self.dcm_cfg.concentration_upper,
            0.0,
        )
        last_range = float(np.mean(lower_np**2 + upper_np**2))
        last_total = last_data + self.dcm_cfg.range_penalty * last_range
        return {
            "loss": float(last_total),
            "data_loss": float(last_data),
            "range_loss": float(last_range),
            "epochs": float(epochs),
            "minimum": float(np.min(prediction)),
            "maximum": float(np.max(prediction)),
            "num_training_points": float(points.shape[0]),
        }

    def initialize_from_vem(
        self,
        concentration: np.ndarray,
        time: float = 0.0,
    ) -> Dict[str, float]:
        points, targets = self._vem_dataset(
            concentration,
            self.dcm_interior_points,
        )
        network, optimizer = self._candidate_with_optimizer(None, None, "dcm")
        diagnostics = self._fit_dcm_data(
            network,
            optimizer,
            points,
            targets,
            self.dcm_cfg.initial_epochs,
            "initial DCM representation",
        )
        self.current_dcm = network
        self.current_diffnet = None
        self.dcm_optimizer = optimizer
        self.diffnet_optimizer = None
        self._append_layer_snapshot(time)
        return diagnostics

    def _velocity_at_points(
        self,
        points: np.ndarray,
        projected_velocity_coefficients: np.ndarray,
    ) -> np.ndarray:
        """Vectorized evaluation of the cellwise mVEM projected velocity."""
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        clipped = np.clip(points, 0.0, self.darcy.L)
        i = np.floor(clipped[:, 0] / self.darcy.h).astype(np.int64)
        j = np.floor(clipped[:, 1] / self.darcy.h).astype(np.int64)
        i = np.clip(i, 0, self.darcy.nx - 1)
        j = np.clip(j, 0, self.darcy.ny - 1)
        cell_ids = i * self.darcy.ny + j
        centers = self.darcy.cell_centers[cell_ids]
        xi = (clipped[:, 0] - centers[:, 0]) / self.darcy.cell_diameter
        eta = (clipped[:, 1] - centers[:, 1]) / self.darcy.cell_diameter
        gradient_basis = np.zeros((points.shape[0], 2, 5), dtype=float)
        gradient_basis[:, 0, 0] = 1.0
        gradient_basis[:, 1, 1] = 1.0
        gradient_basis[:, 0, 2] = 2.0 * xi
        gradient_basis[:, 0, 3] = eta
        gradient_basis[:, 1, 3] = xi
        gradient_basis[:, 1, 4] = 2.0 * eta
        projected_basis = np.einsum(
            "ab,nbf->naf",
            self.darcy.K,
            gradient_basis,
        )
        return np.einsum(
            "naf,nf->na",
            projected_basis,
            projected_velocity_coefficients[cell_ids],
        )

    def departure_points(
        self,
        arrival_points: np.ndarray,
        dt: float,
        projected_velocity_coefficients: np.ndarray,
    ) -> np.ndarray:
        arrival = np.asarray(arrival_points, dtype=float)
        phi = self.darcy.cfg.porosity

        def characteristic_velocity(points: np.ndarray) -> np.ndarray:
            return self._velocity_at_points(
                points,
                projected_velocity_coefficients,
            ) / phi

        integrator = self.dcm_cfg.characteristic_integrator
        if integrator == "euler":
            return arrival - dt * characteristic_velocity(arrival)
        if integrator == "midpoint":
            k1 = characteristic_velocity(arrival)
            return arrival - dt * characteristic_velocity(arrival - 0.5 * dt * k1)

        k1 = characteristic_velocity(arrival)
        k2 = characteristic_velocity(arrival - 0.5 * dt * k1)
        k3 = characteristic_velocity(arrival - 0.5 * dt * k2)
        k4 = characteristic_velocity(arrival - dt * k3)
        return arrival - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def advect(
        self,
        previous_time: float,
        dt: float,
        projected_velocity_coefficients: np.ndarray,
    ) -> Tuple[SpatialMLP, Dict[str, float]]:
        if self.current_dcm is None:
            raise RuntimeError("The initial DCM network has not been trained.")

        arrival = self.dcm_training_points
        departure = self.departure_points(
            arrival,
            dt,
            projected_velocity_coefficients,
        )
        inside = (
            (departure[:, 0] >= 0.0)
            & (departure[:, 0] <= self.darcy.L)
            & (departure[:, 1] >= 0.0)
            & (departure[:, 1] <= self.darcy.L)
        )

        targets = np.empty(arrival.shape[0], dtype=float)
        if np.any(inside):
            targets[inside] = self.evaluate_current_full(departure[inside])
        if np.any(~inside):
            clipped = np.clip(departure[~inside], 0.0, self.darcy.L)
            targets[~inside] = np.asarray(
                concentration_dirichlet_boundary(
                    clipped[:, 0],
                    clipped[:, 1],
                    previous_time,
                    self.darcy.cfg,
                ),
                dtype=float,
            )

        tol = 100.0 * np.finfo(float).eps * max(1.0, self.darcy.L)
        on_arrival_boundary = (
            (np.abs(arrival[:, 0]) <= tol)
            | (np.abs(arrival[:, 0] - self.darcy.L) <= tol)
            | (np.abs(arrival[:, 1]) <= tol)
            | (np.abs(arrival[:, 1] - self.darcy.L) <= tol)
        )
        if np.any(on_arrival_boundary):
            targets[on_arrival_boundary] = np.asarray(
                concentration_dirichlet_boundary(
                    arrival[on_arrival_boundary, 0],
                    arrival[on_arrival_boundary, 1],
                    previous_time + dt,
                    self.darcy.cfg,
                ),
                dtype=float,
            )

        transported, optimizer = self._candidate_with_optimizer(
            self.current_dcm,
            self.dcm_optimizer,
            "dcm",
        )
        diagnostics = self._fit_dcm_data(
            transported,
            optimizer,
            arrival,
            targets,
            self.dcm_cfg.transport_epochs,
            "DCM characteristic projection",
        )
        self._pending_dcm_optimizer = optimizer
        diagnostics["outside_fraction"] = float(np.mean(~inside))
        return transported, diagnostics

    @staticmethod
    def _laplacian(values: torch.Tensor, coordinates: torch.Tensor) -> torch.Tensor:
        gradient = torch.autograd.grad(
            values,
            coordinates,
            grad_outputs=torch.ones_like(values),
            create_graph=True,
        )[0]
        second_x = torch.autograd.grad(
            gradient[:, 0],
            coordinates,
            grad_outputs=torch.ones_like(gradient[:, 0]),
            create_graph=True,
            retain_graph=True,
        )[0][:, 0]
        second_y = torch.autograd.grad(
            gradient[:, 1],
            coordinates,
            grad_outputs=torch.ones_like(gradient[:, 1]),
            create_graph=True,
        )[0][:, 1]
        return second_x + second_y

    def train_diffnet(
        self,
        transported_dcm: SpatialMLP,
        corrected_concentration: np.ndarray,
        time: float,
        dt: float,
    ) -> Tuple[SpatialMLP, Dict[str, float]]:
        data_points, corrected_targets = self._vem_dataset(
            corrected_concentration,
            self.diff_data_interior_points,
        )
        cstar_data = self.evaluate(transported_dcm, data_points)
        increment_targets = corrected_targets - cstar_data

        diffnet, optimizer = self._candidate_with_optimizer(
            self.current_diffnet,
            self.diffnet_optimizer,
            "diffnet",
        )
        self._activate(diffnet)

        x_data = self._tensor(data_points)
        y_increment = self._tensor(increment_targets)
        cstar_data_tensor = self._tensor(cstar_data)

        # The DCM is frozen during DiffNet training.  Its Laplacian is therefore
        # constant for this time layer and can be computed exactly once:
        # Delta(c_DCM + Delta c) = Delta(c_DCM) + Delta(Delta c).
        x_cstar = self._tensor(self.physics_points, requires_grad=True)
        cstar_physics = transported_dcm(x_cstar)
        laplacian_cstar = self._laplacian(cstar_physics, x_cstar).detach()
        del x_cstar, cstar_physics

        x_physics = self._tensor(self.physics_points, requires_grad=True)
        source_values = np.asarray(
            concentration_source(
                self.physics_points[:, 0],
                self.physics_points[:, 1],
                time,
                self.darcy.cfg,
            ),
            dtype=float,
        )
        source_tensor = self._tensor(source_values)

        x_boundary = self._tensor(self.boundary_points)
        cstar_boundary = self.evaluate(transported_dcm, self.boundary_points)
        exact_boundary = np.asarray(
            concentration_dirichlet_boundary(
                self.boundary_points[:, 0],
                self.boundary_points[:, 1],
                time,
                self.darcy.cfg,
            ),
            dtype=float,
        )
        boundary_increment = self._tensor(exact_boundary - cstar_boundary)

        phi = self.darcy.cfg.porosity
        diffusion = self.darcy.cfg.concentration_diffusion
        residual_scale = max(
            phi / dt,
            diffusion / max(self.darcy.h**2, 1.0e-30),
            1.0,
        )

        last_total = np.nan
        last_data = np.nan
        last_physics = np.nan
        last_boundary = np.nan
        last_range = np.nan

        label = f"DiffNet t={time:.5f}"
        shared_bar = self._shared_progress
        local_bar = None
        if shared_bar is None:
            local_bar = make_single_line_tqdm(
                range(1, self.diffnet_cfg.epochs + 1),
                desc=label,
                unit="epoch",
                disable=not self.diffnet_cfg.show_progress,
            )
            iterator = local_bar
        else:
            shared_bar.set_description_str(label, refresh=False)
            iterator = range(1, self.diffnet_cfg.epochs + 1)

        report_interval = (
            max(1, self.diffnet_cfg.epochs // 20)
            if self.diffnet_cfg.epochs > 0
            else 1
        )
        for epoch in iterator:
            diffnet.train()
            optimizer.zero_grad(set_to_none=True)
            x_physics.grad = None

            increment_data = diffnet(x_data)
            data_loss = torch.mean((increment_data - y_increment) ** 2)

            increment_physics = diffnet(x_physics)
            laplacian_increment = self._laplacian(
                increment_physics,
                x_physics,
            )
            residual = (
                (phi / dt) * increment_physics
                - diffusion * (laplacian_cstar + laplacian_increment)
                - source_tensor
            )
            physics_loss = torch.mean((residual / residual_scale) ** 2)

            increment_boundary = diffnet(x_boundary)
            boundary_loss = torch.mean(
                (increment_boundary - boundary_increment) ** 2
            )

            total_data = cstar_data_tensor + increment_data
            lower = torch.relu(self.dcm_cfg.concentration_lower - total_data)
            upper = torch.relu(total_data - self.dcm_cfg.concentration_upper)
            range_loss = torch.mean(lower**2 + upper**2)

            loss = (
                self.diffnet_cfg.data_weight * data_loss
                + self.diffnet_cfg.physics_weight * physics_loss
                + self.diffnet_cfg.boundary_weight * boundary_loss
                + self.diffnet_cfg.range_penalty * range_loss
            )
            loss.backward()
            optimizer.step()

            should_report = (
                epoch == 1
                or epoch == self.diffnet_cfg.epochs
                or epoch % report_interval == 0
            )
            if should_report:
                last_total = loss.detach().item()
                last_data = data_loss.detach().item()
                last_physics = physics_loss.detach().item()
                last_boundary = boundary_loss.detach().item()
                last_range = range_loss.detach().item()
                postfix = {
                    "loss": f"{last_total:.3e}",
                    "data": f"{last_data:.3e}",
                    "phys": f"{last_physics:.3e}",
                    "bc": f"{last_boundary:.3e}",
                }
                if shared_bar is not None:
                    shared_bar.set_postfix(postfix, refresh=False)
                elif local_bar is not None:
                    local_bar.set_postfix(postfix, refresh=False)
                if self.diffnet_cfg.verbose_training:
                    tqdm.write(
                        f"    DiffNet: epoch={epoch:5d}, total={last_total:.6e}, "
                        f"data={last_data:.6e}, physics={last_physics:.6e}, "
                        f"boundary={last_boundary:.6e}, range={last_range:.6e}"
                    )

            if shared_bar is not None:
                shared_bar.update(1)

        if local_bar is not None:
            local_bar.close()

        self._freeze(diffnet)
        self._pending_diffnet_optimizer = optimizer

        increment_prediction = self.evaluate(diffnet, data_points)
        full_prediction = cstar_data + increment_prediction
        last_data = float(np.mean((increment_prediction - increment_targets) ** 2))
        boundary_prediction = self.evaluate(diffnet, self.boundary_points)
        last_boundary = float(
            np.mean((boundary_prediction - (exact_boundary - cstar_boundary)) ** 2)
        )
        lower_np = np.maximum(
            self.dcm_cfg.concentration_lower - full_prediction,
            0.0,
        )
        upper_np = np.maximum(
            full_prediction - self.dcm_cfg.concentration_upper,
            0.0,
        )
        last_range = float(np.mean(lower_np**2 + upper_np**2))
        if self.diffnet_cfg.epochs == 0:
            last_physics = np.nan
        last_total = (
            self.diffnet_cfg.data_weight * last_data
            + self.diffnet_cfg.physics_weight
            * (0.0 if np.isnan(last_physics) else last_physics)
            + self.diffnet_cfg.boundary_weight * last_boundary
            + self.diffnet_cfg.range_penalty * last_range
        )
        return diffnet, {
            "loss": float(last_total),
            "data_loss": float(last_data),
            "physics_loss": float(last_physics),
            "boundary_loss": float(last_boundary),
            "range_loss": float(last_range),
            "epochs": float(self.diffnet_cfg.epochs),
            "increment_minimum": float(np.min(increment_prediction)),
            "increment_maximum": float(np.max(increment_prediction)),
            "full_minimum": float(np.min(full_prediction)),
            "full_maximum": float(np.max(full_prediction)),
            "data_reconstruction_mse": float(
                np.mean((full_prediction - corrected_targets) ** 2)
            ),
            "num_data_points": float(data_points.shape[0]),
            "num_physics_points": float(self.physics_points.shape[0]),
            "num_boundary_points": float(self.boundary_points.shape[0]),
        }

    def accept_time_layer(
        self,
        transported_dcm: SpatialMLP,
        diffnet: SpatialMLP,
        time: float,
    ) -> None:
        self.current_dcm = self._freeze(transported_dcm)
        self.current_diffnet = self._freeze(diffnet)
        if self._pending_dcm_optimizer is not None:
            self.dcm_optimizer = self._pending_dcm_optimizer
        if self._pending_diffnet_optimizer is not None:
            self.diffnet_optimizer = self._pending_diffnet_optimizer
        self._pending_dcm_optimizer = None
        self._pending_diffnet_optimizer = None
        self._append_layer_snapshot(time)

    def assemble_neural_vem_load(self, network: SpatialMLP) -> np.ndarray:
        """Assemble sum_K int_K c_DCM^{n+1} Pi(v_h) dx in one neural batch."""
        values = self.evaluate(network, self._load_points).reshape(
            self.darcy.num_cells,
            -1,
        )
        local_rhs = np.einsum(
            "cq,cqk->ck",
            values,
            self._load_weighted_tests,
        )
        rhs = np.zeros(self.scalar.num_vertices, dtype=float)
        np.add.at(
            rhs,
            self.scalar.cell_vertices_ids.ravel(),
            local_rhs.ravel(),
        )
        return rhs


class CoupledMVEMDCMDiffNetVEMSolver(CoupledMVEMCMVEMSolver):
    """Sequential mVEM--DCM--DiffNet--VEM solver."""

    def __init__(
        self,
        num_cells_per_direction: int = 16,
        darcy_cfg: Config | None = None,
        transport_cfg: TransportConfig | None = None,
        dcm_cfg: DeepCharacteristicConfig | None = None,
        diffnet_cfg: DiffNetConfig | None = None,
    ) -> None:
        super().__init__(
            num_cells_per_direction=num_cells_per_direction,
            darcy_cfg=darcy_cfg,
            transport_cfg=transport_cfg,
        )
        self.dcm_cfg = DeepCharacteristicConfig() if dcm_cfg is None else dcm_cfg
        self.diffnet_cfg = DiffNetConfig() if diffnet_cfg is None else diffnet_cfg
        self.neural = DeepCharacteristicDiffusionTransport(
            self.darcy,
            self.scalar,
            self.dcm_cfg,
            self.diffnet_cfg,
        )

    def run(self, progress: bool = True) -> Dict[str, object]:
        start = wall_time.perf_counter()
        darcy_solution = self.darcy.solve()
        darcy_errors = self.darcy.compute_errors(darcy_solution)
        velocity_dofs = np.asarray(darcy_solution["velocity_dofs"])
        projected_velocity_coefficients = np.vstack(
            [
                self.darcy.local_velocity_coefficients(velocity_dofs, cell)
                for cell in range(self.darcy.num_cells)
            ]
        )

        dt = self.transport_cfg.dt
        phi = self.darcy_cfg.porosity
        diffusion = self.darcy_cfg.concentration_diffusion
        system = (
            phi * self.scalar.global_mass
            + dt * diffusion * self.scalar.global_stiffness
        ).tocsr()
        interior = self.scalar.interior_vertices
        boundary = self.scalar.boundary_vertices
        system_ii = system[interior][:, interior].tocsc()
        system_ib = system[interior][:, boundary].tocsr()
        factorization = splu(system_ii)

        coords = self.scalar.vertex_coordinates
        concentration = initial_concentration(
            coords[:, 0],
            coords[:, 1],
            self.darcy_cfg,
        ).astype(float)
        concentration[boundary] = concentration_dirichlet_boundary(
            coords[boundary, 0],
            coords[boundary, 1],
            0.0,
            self.darcy_cfg,
        )

        show_single_bar = bool(
            progress
            and (self.dcm_cfg.show_progress or self.diffnet_cfg.show_progress)
        )
        total_progress_units = (
            self.dcm_cfg.initial_epochs
            + self.transport_cfg.num_time_steps
            * (
                self.dcm_cfg.transport_epochs
                + self.diffnet_cfg.epochs
                + 1  # one unit for the VEM correction/time-layer acceptance
            )
        )
        shared_progress = None
        if show_single_bar:
            shared_progress = make_single_line_tqdm(
                total=total_progress_units,
                desc="Initialize",
                unit="work",
                leave=True,
            )
        self.neural.set_shared_progress(shared_progress)

        initial_fit = self.neural.initialize_from_vem(concentration, time=0.0)
        initial_error = self.scalar.compute_l2_error(concentration, 0.0)
        history: List[Dict[str, float]] = [
            {
                "step": 0.0,
                "time": 0.0,
                **initial_error,
                "minimum": float(np.min(concentration)),
                "maximum": float(np.max(concentration)),
                "dcm_transport_loss": float(initial_fit["loss"]),
                "dcm_outside_fraction": 0.0,
                "diffnet_loss": 0.0,
                "diffnet_data_loss": 0.0,
                "diffnet_physics_loss": 0.0,
                "diffnet_boundary_loss": 0.0,
                "diffnet_increment_minimum": 0.0,
                "diffnet_increment_maximum": 0.0,
                "neural_reconstruction_mse": float(initial_fit["data_loss"]),
            }
        ]

        concentration_snapshots: List[Dict[str, object]] = []
        cstar_snapshots: List[Dict[str, object]] = []
        diffnet_snapshots: List[Dict[str, object]] = []
        neural_full_snapshots: List[Dict[str, object]] = []

        final_cstar = self.neural.evaluate(self.neural.current_dcm, coords)
        final_diff = np.zeros_like(final_cstar)
        final_neural = final_cstar.copy()
        if self.transport_cfg.visualization_interval > 0:
            concentration_snapshots.append(
                {"step": 0, "time": 0.0, "concentration": concentration.copy()}
            )

        for step in range(1, self.transport_cfg.num_time_steps + 1):
            previous_time = (step - 1) * dt
            time = step * dt
            if shared_progress is not None:
                shared_progress.set_description_str(
                    f"Step {step}/{self.transport_cfg.num_time_steps}",
                    refresh=False,
                )

            # 1) Pure transport: use the previous frozen DCM+DiffNet field at
            # characteristic departure points.  The new DCM network stores c*.
            transported_dcm, transport_fit = self.neural.advect(
                previous_time,
                dt,
                projected_velocity_coefficients,
            )
            final_cstar = self.neural.evaluate(transported_dcm, coords)

            # 2) VEM correction remains unchanged and is driven by c* only.
            cstar_load = self.neural.assemble_neural_vem_load(transported_dcm)
            source_rhs = self.scalar.assemble_projected_source(time)
            rhs = phi * cstar_load + dt * source_rhs

            boundary_values = np.asarray(
                concentration_dirichlet_boundary(
                    coords[boundary, 0],
                    coords[boundary, 1],
                    time,
                    self.darcy_cfg,
                ),
                dtype=float,
            )
            interior_rhs = rhs[interior] - system_ib @ boundary_values
            next_concentration = np.empty_like(concentration)
            next_concentration[boundary] = boundary_values
            next_concentration[interior] = factorization.solve(interior_rhs)
            if not np.all(np.isfinite(next_concentration)):
                raise RuntimeError(
                    f"DCM-DiffNet-VEM solve failed at step {step}: NaN/Inf."
                )
            concentration = next_concentration

            # 3) DiffNet learns only the VEM correction Delta c, using both VEM
            # data and the strong residual of the split diffusion-source equation.
            diffnet, diff_fit = self.neural.train_diffnet(
                transported_dcm,
                concentration,
                time,
                dt,
            )
            self.neural.accept_time_layer(transported_dcm, diffnet, time)

            final_diff = self.neural.evaluate(diffnet, coords)
            final_neural = final_cstar + final_diff
            error = self.scalar.compute_l2_error(concentration, time)
            row = {
                "step": float(step),
                "time": time,
                **error,
                "minimum": float(np.min(concentration)),
                "maximum": float(np.max(concentration)),
                "dcm_transport_loss": float(transport_fit["loss"]),
                "dcm_outside_fraction": float(transport_fit["outside_fraction"]),
                "diffnet_loss": float(diff_fit["loss"]),
                "diffnet_data_loss": float(diff_fit["data_loss"]),
                "diffnet_physics_loss": float(diff_fit["physics_loss"]),
                "diffnet_boundary_loss": float(diff_fit["boundary_loss"]),
                "diffnet_increment_minimum": float(
                    diff_fit["increment_minimum"]
                ),
                "diffnet_increment_maximum": float(
                    diff_fit["increment_maximum"]
                ),
                "neural_reconstruction_mse": float(
                    diff_fit["data_reconstruction_mse"]
                ),
            }
            history.append(row)

            interval = self.transport_cfg.visualization_interval
            if interval > 0 and (
                step % interval == 0 or step == self.transport_cfg.num_time_steps
            ):
                concentration_snapshots.append(
                    {
                        "step": step,
                        "time": time,
                        "concentration": concentration.copy(),
                    }
                )
                cstar_snapshots.append(
                    {
                        "step": step,
                        "time": time,
                        "concentration_star": final_cstar.copy(),
                    }
                )
                diffnet_snapshots.append(
                    {
                        "step": step,
                        "time": time,
                        "diffusion_increment": final_diff.copy(),
                    }
                )
                neural_full_snapshots.append(
                    {
                        "step": step,
                        "time": time,
                        "neural_concentration": final_neural.copy(),
                    }
                )

            if shared_progress is not None:
                shared_progress.set_description_str(
                    f"Step {step}/{self.transport_cfg.num_time_steps} done",
                    refresh=False,
                )
                shared_progress.set_postfix(
                    {
                        "t": f"{time:.4f}",
                        "L2": f"{error['concentration_l2']:.2e}",
                        "DCM": f"{transport_fit['loss']:.2e}",
                        "Diff": f"{diff_fit['loss']:.2e}",
                    },
                    refresh=False,
                )
                shared_progress.update(1)

            if (self.dcm_cfg.verbose_training or self.diffnet_cfg.verbose_training) and (
                step == 1
                or step == self.transport_cfg.num_time_steps
                or step % max(1, self.transport_cfg.num_time_steps // 10) == 0
            ):
                tqdm.write(
                    f"step {step:4d}/{self.transport_cfg.num_time_steps}: "
                    f"t={time:.5f}, ||c-c_h||_0={error['concentration_l2']:.6e}, "
                    f"range=[{np.min(concentration):.4e}, {np.max(concentration):.4e}], "
                    f"L_DCM={transport_fit['loss']:.3e}, "
                    f"L_Diff={diff_fit['loss']:.3e}, "
                    f"L_phys={diff_fit['physics_loss']:.3e}"
                )

        self.neural.set_shared_progress(None)
        if shared_progress is not None:
            shared_progress.close()

        elapsed = wall_time.perf_counter() - start
        return {
            "darcy_solution": darcy_solution,
            "darcy_errors": darcy_errors,
            "concentration": concentration,
            "history": history,
            "concentration_snapshots": concentration_snapshots,
            "cstar_snapshots": cstar_snapshots,
            "diffnet_snapshots": diffnet_snapshots,
            "neural_full_snapshots": neural_full_snapshots,
            "concentration_star": final_cstar,
            "diffusion_increment": final_diff,
            "neural_concentration": final_neural,
            "projected_velocity_coefficients": projected_velocity_coefficients,
            "elapsed_seconds": elapsed,
            "dt": dt,
            "layer_times": np.asarray(self.neural.layer_times, dtype=float),
            "dcm_state_history": self.neural.dcm_state_history,
            "diffnet_state_history": self.neural.diffnet_state_history,
            "device": str(self.neural.device),
        }

    @staticmethod
    def _stack_snapshot_field(
        snapshots: List[Dict[str, object]],
        field: str,
        width: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not snapshots:
            return (
                np.empty(0, dtype=int),
                np.empty(0, dtype=float),
                np.empty((0, width), dtype=float),
            )
        steps = np.asarray([int(row["step"]) for row in snapshots], dtype=int)
        times = np.asarray([float(row["time"]) for row in snapshots], dtype=float)
        values = np.stack([np.asarray(row[field], dtype=float) for row in snapshots])
        return steps, times, values

    def save_outputs(
        self,
        result: Dict[str, object],
        output_dir: str | Path,
        prefix: str = "mvem_dcm_diffnet_vem",
    ) -> Dict[str, Path]:
        output_dir = Path(output_dir)
        outputs = super().save_outputs(result, output_dir, prefix=prefix)

        history_path = output_dir / f"{prefix}_neural_history.csv"
        columns = [
            "step",
            "time",
            "concentration_l2",
            "concentration_relative",
            "minimum",
            "maximum",
            "dcm_transport_loss",
            "dcm_outside_fraction",
            "diffnet_loss",
            "diffnet_data_loss",
            "diffnet_physics_loss",
            "diffnet_boundary_loss",
            "diffnet_increment_minimum",
            "diffnet_increment_maximum",
            "neural_reconstruction_mse",
        ]
        history_array = np.asarray(
            [
                [float(row[column]) for column in columns]
                for row in result["history"]
            ],
            dtype=float,
        )
        np.savetxt(
            history_path,
            history_array,
            delimiter=",",
            header=",".join(columns),
            comments="",
        )

        checkpoint_path = output_dir / f"{prefix}_all_time_layers.pt"
        torch.save(
            {
                "layer_times": result["layer_times"],
                "dcm_state_history": result["dcm_state_history"],
                "diffnet_state_history": result["diffnet_state_history"],
                "dcm_config": self.dcm_cfg.__dict__,
                "diffnet_config": self.diffnet_cfg.__dict__,
                "darcy_config": self.darcy_cfg.__dict__,
                "transport_config": self.transport_cfg.__dict__,
            },
            checkpoint_path,
        )

        width = self.scalar.num_vertices
        cstar_steps, cstar_times, cstar_values = self._stack_snapshot_field(
            result["cstar_snapshots"],
            "concentration_star",
            width,
        )
        diff_steps, diff_times, diff_values = self._stack_snapshot_field(
            result["diffnet_snapshots"],
            "diffusion_increment",
            width,
        )
        full_steps, full_times, full_values = self._stack_snapshot_field(
            result["neural_full_snapshots"],
            "neural_concentration",
            width,
        )
        neural_fields_path = output_dir / f"{prefix}_neural_fields.npz"
        np.savez_compressed(
            neural_fields_path,
            vertex_coordinates=self.scalar.vertex_coordinates,
            final_concentration_star=np.asarray(
                result["concentration_star"], dtype=float
            ),
            final_diffusion_increment=np.asarray(
                result["diffusion_increment"], dtype=float
            ),
            final_neural_concentration=np.asarray(
                result["neural_concentration"], dtype=float
            ),
            final_vem_concentration=np.asarray(result["concentration"], dtype=float),
            cstar_steps=cstar_steps,
            cstar_times=cstar_times,
            cstar_values=cstar_values,
            diffnet_steps=diff_steps,
            diffnet_times=diff_times,
            diffnet_values=diff_values,
            neural_full_steps=full_steps,
            neural_full_times=full_times,
            neural_full_values=full_values,
        )

        outputs["neural_history_csv"] = history_path
        outputs["all_time_layer_networks_pt"] = checkpoint_path
        outputs["neural_fields_npz"] = neural_fields_path
        return outputs

    def _plot_final_result(
        self,
        result: Dict[str, object],
        filename: str | Path,
    ) -> None:
        concentration = np.asarray(result["concentration"])
        pressure = np.asarray(result["darcy_solution"]["pressure"])
        velocity_coefficients = np.asarray(
            result["projected_velocity_coefficients"]
        )

        c_grid = concentration.reshape(
            (self.scalar.num_vertices_x, self.scalar.num_vertices_y)
        ).T
        p_grid = pressure.reshape((self.darcy.nx, self.darcy.ny)).T
        centers = self.darcy.cell_centers
        velocity_at_centers = np.empty((self.darcy.num_cells, 2), dtype=float)
        for cell in range(self.darcy.num_cells):
            xk, yk = centers[cell]
            q = self.darcy._projected_vector_basis(
                xk,
                yk,
                xk,
                yk,
                self.darcy.cell_diameter,
            )
            velocity_at_centers[cell] = q @ velocity_coefficients[cell]

        fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.5))
        extent = (0.0, self.darcy.L, 0.0, self.darcy.L)
        image_c = axes[0].imshow(
            c_grid,
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        axes[0].set_title(
            f"DCM-DiffNet-VEM concentration, t={self.transport_cfg.final_time:g}"
        )
        fig.colorbar(image_c, ax=axes[0], shrink=0.85)

        image_p = axes[1].imshow(
            p_grid,
            origin="lower",
            extent=extent,
            aspect="equal",
        )
        axes[1].set_title("mVEM pressure")
        fig.colorbar(image_p, ax=axes[1], shrink=0.85)

        stride = max(1, self.darcy.nx // 16)
        ids = np.arange(self.darcy.num_cells).reshape(
            (self.darcy.nx, self.darcy.ny)
        )[::stride, ::stride].ravel()
        axes[2].quiver(
            centers[ids, 0],
            centers[ids, 1],
            velocity_at_centers[ids, 0],
            velocity_at_centers[ids, 1],
        )
        axes[2].set_xlim(0.0, self.darcy.L)
        axes[2].set_ylim(0.0, self.darcy.L)
        axes[2].set_aspect("equal")
        axes[2].set_title("Projected mVEM velocity")

        for axis in axes:
            axis.set_xlabel("x")
            axis.set_ylabel("y")
        fig.tight_layout()
        fig.savefig(filename, dpi=180)
        plt.close(fig)


def evaluate_saved_time_layer(
    checkpoint_path: str | Path,
    step: int,
    points: np.ndarray,
    component: str = "full",
    device: str = "cpu",
) -> np.ndarray:
    """Evaluate a frozen DCM/DiffNet layer from a saved checkpoint.

    This helper makes the per-time-step frozen networks reusable after the
    simulation process has ended.  component may be "dcm", "diffnet", or
    "full".
    """
    checkpoint = torch.load(
        Path(checkpoint_path),
        map_location=device,
        weights_only=False,
    )
    layer_times = np.asarray(checkpoint["layer_times"], dtype=float)
    if step < 0 or step >= layer_times.size:
        raise IndexError(
            f"Requested step {step}; checkpoint contains steps 0 through "
            f"{layer_times.size - 1}."
        )
    if component not in {"dcm", "diffnet", "full"}:
        raise ValueError("component must be 'dcm', 'diffnet', or 'full'.")

    dcm_config = checkpoint["dcm_config"]
    diffnet_config = checkpoint["diffnet_config"]
    domain_length = float(checkpoint["darcy_config"]["L"])
    torch_device = torch.device(device)
    dtype = (
        torch.float64
        if dcm_config["dtype"] == "float64"
        else torch.float32
    )

    def build_dcm() -> SpatialMLP:
        model = SpatialMLP(
            int(dcm_config["hidden_layers"]),
            int(dcm_config["hidden_width"]),
            str(dcm_config["activation"]),
            domain_length,
            bool(dcm_config["hard_zero_dirichlet"]),
        )
        model.load_state_dict(checkpoint["dcm_state_history"][step])
        return model.to(device=torch_device, dtype=dtype).eval()

    def build_diffnet() -> SpatialMLP | None:
        state = checkpoint["diffnet_state_history"][step]
        if state is None:
            return None
        model = SpatialMLP(
            int(diffnet_config["hidden_layers"]),
            int(diffnet_config["hidden_width"]),
            str(diffnet_config["activation"]),
            domain_length,
            False,
        )
        model.load_state_dict(state)
        return model.to(device=torch_device, dtype=dtype).eval()

    query = torch.as_tensor(
        np.asarray(points, dtype=float),
        device=torch_device,
        dtype=dtype,
    )
    with torch.no_grad():
        dcm_values = build_dcm()(query)
        if component == "dcm":
            result = dcm_values
        else:
            diffnet = build_diffnet()
            diff_values = (
                torch.zeros_like(dcm_values)
                if diffnet is None
                else diffnet(query)
            )
            result = diff_values if component == "diffnet" else dcm_values + diff_values
    return result.detach().cpu().numpy().astype(float)



def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Solve the manufactured Darcy-miscible problem using k=1 mVEM, "
            "frozen DCM transport networks, physics/data-driven DiffNet "
            "increments, and k=1 conforming VEM correction."
        )
    )
    parser.add_argument("--cells", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--final-time", type=float, default=1)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("dcm_diffnet_output"),
    )
    parser.add_argument("--plot-interval", type=int, default=10)

    parser.add_argument("--dcm-width", type=int, default=80)
    parser.add_argument("--dcm-layers", type=int, default=4)
    parser.add_argument("--dcm-init-epochs", type=int, default=30000)
    parser.add_argument("--dcm-transport-epochs", type=int, default=15000)
    parser.add_argument("--dcm-learning-rate", type=float, default=1.0e-3)

    parser.add_argument("--diff-width", type=int, default=80)
    parser.add_argument("--diff-layers", type=int, default=4)
    parser.add_argument("--diff-epochs", type=int, default=10000)
    parser.add_argument("--diff-learning-rate", type=float, default=1e-3)
    parser.add_argument("--diff-data-weight", type=float, default=1.0)
    parser.add_argument("--diff-physics-weight", type=float, default=1.0)
    parser.add_argument("--diff-boundary-weight", type=float, default=10.0)

    parser.add_argument(
        "--integrator",
        choices=("euler", "midpoint", "rk4"),
        default="rk4",
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument(
        "--float64",
        action="store_true",
        help="Use float64 neural training; float32 is the optimized default.",
    )
    # Backward-compatible no-op: float32 is already the default.
    parser.add_argument("--float32", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--dcm-interior-training",
        action="store_true",
        help="Add cell Gauss points to DCM data; default uses VEM vertices only.",
    )
    parser.add_argument("--dcm-training-quad", type=int, default=2)
    parser.add_argument("--neural-load-quad", type=int, default=3)
    parser.add_argument("--inference-batch-size", type=int, default=65536)
    parser.add_argument(
        "--diff-interior-data",
        action="store_true",
        help="Add cell Gauss points to DiffNet VEM-data supervision.",
    )
    parser.add_argument("--diff-data-quad", type=int, default=2)
    parser.add_argument("--diff-physics-quad", type=int, default=1)
    parser.add_argument("--diff-max-physics-points", type=int, default=16384)
    parser.add_argument("--diff-boundary-quad", type=int, default=3)
    parser.add_argument("--no-optimizer-state-reuse", action="store_true")
    parser.add_argument("--hard-zero-dirichlet", action="store_true")
    parser.add_argument("--no-dcm-warm-start", action="store_true")
    parser.add_argument("--no-diff-warm-start", action="store_true")
    parser.add_argument("--verbose-training", action="store_true")
    parser.add_argument(
        "--no-tqdm",
        action="store_true",
        help="Disable tqdm progress bars for non-interactive batch runs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    transport_cfg = TransportConfig(
        final_time=args.final_time,
        num_time_steps=args.steps,
        visualization_interval=args.plot_interval,
    )
    dcm_cfg = DeepCharacteristicConfig(
        hidden_layers=args.dcm_layers,
        hidden_width=args.dcm_width,
        learning_rate=args.dcm_learning_rate,
        initial_epochs=args.dcm_init_epochs,
        transport_epochs=args.dcm_transport_epochs,
        warm_start=not args.no_dcm_warm_start,
        hard_zero_dirichlet=args.hard_zero_dirichlet,
        characteristic_integrator=args.integrator,
        device=args.device,
        training_quad_order=args.dcm_training_quad,
        include_interior_training_points=args.dcm_interior_training,
        neural_load_quad_order=args.neural_load_quad,
        inference_batch_size=args.inference_batch_size,
        reuse_optimizer_state=not args.no_optimizer_state_reuse,
        dtype="float64" if args.float64 else "float32",
        show_progress=not args.no_tqdm,
        verbose_training=args.verbose_training,
    )
    diffnet_cfg = DiffNetConfig(
        hidden_layers=args.diff_layers,
        hidden_width=args.diff_width,
        learning_rate=args.diff_learning_rate,
        epochs=args.diff_epochs,
        data_quad_order=args.diff_data_quad,
        include_interior_data_points=args.diff_interior_data,
        physics_quad_order=args.diff_physics_quad,
        max_physics_points=args.diff_max_physics_points,
        boundary_quad_order=args.diff_boundary_quad,
        reuse_optimizer_state=not args.no_optimizer_state_reuse,
        data_weight=args.diff_data_weight,
        physics_weight=args.diff_physics_weight,
        boundary_weight=args.diff_boundary_weight,
        warm_start=not args.no_diff_warm_start,
        show_progress=not args.no_tqdm,
        verbose_training=args.verbose_training,
    )
    solver = CoupledMVEMDCMDiffNetVEMSolver(
        num_cells_per_direction=args.cells,
        transport_cfg=transport_cfg,
        dcm_cfg=dcm_cfg,
        diffnet_cfg=diffnet_cfg,
    )

    print(f"Sparse Darcy solver: {SOLVER_NAME}")
    print(f"Neural device: {solver.neural.device}, dtype={dcm_cfg.dtype}")
    print(
        f"mesh={args.cells}x{args.cells}, dt={transport_cfg.dt:.6e}, "
        f"T={transport_cfg.final_time:.6e}, "
        f"integrator={dcm_cfg.characteristic_integrator}"
    )
    print(
        "neural samples: "
        f"DCM={solver.neural.dcm_training_points.shape[0]}, "
        f"Diff-data={solver.neural.diff_data_points.shape[0]}, "
        f"Diff-physics={solver.neural.physics_points.shape[0]}, "
        f"boundary={solver.neural.boundary_points.shape[0]}"
    )
    result = solver.run(progress=not args.no_tqdm)
    outputs = solver.save_outputs(result, args.output_dir)
    final_error = result["history"][-1]

    print("\nFinal diagnostics")
    print(f"  velocity L2 error       = {result['darcy_errors']['velocity_l2']:.6e}")
    print(f"  pressure L2 error       = {result['darcy_errors']['pressure_l2']:.6e}")
    print(f"  concentration L2 error  = {final_error['concentration_l2']:.6e}")
    print(f"  Darcy mass residual     = {result['darcy_solution']['mass_residual_l2']:.6e}")
    print(f"  final DCM loss          = {final_error['dcm_transport_loss']:.6e}")
    print(f"  final DiffNet loss      = {final_error['diffnet_loss']:.6e}")
    print(f"  final DiffNet PDE loss  = {final_error['diffnet_physics_loss']:.6e}")
    print(f"  neural reconstruction   = {final_error['neural_reconstruction_mse']:.6e}")
    print(f"  elapsed time [s]        = {result['elapsed_seconds']:.3f}")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    main()
