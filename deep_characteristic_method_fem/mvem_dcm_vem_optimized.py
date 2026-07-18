"""
k=1 mixed virtual element method (mVEM) for the Darcy subsystem of a
Darcy--miscible-transport manufactured test.

The model on Omega=(0,1)^2 is

    K^{-1} u + grad(p) = g                              in Omega,
    div(u)              = f                              in Omega,
    phi*c_t + u.grad(c) - div(D grad(c)) = s             in Omega x (0,T].

Only the Darcy subsystem is solved in this program.  The concentration exact
solution, its derivatives, characteristic derivative, initial/boundary data,
and manufactured source are supplied for a later characteristic-method
transport discretization.  At this stage K, g, and f do not depend on c.

The strongly anisotropic permeability is

    K = diag(1,1000).

Choose the Darcy manufactured fields

    psi = sin(pi*x) + 10^{-3} sin(pi*y),
    u   = K grad(psi)
        = (pi*cos(pi*x), pi*cos(pi*y)),
    p   = x^2-y^2.

Thus both velocity components are nonzero functions, and

    f = div(u) = -pi^2[sin(pi*x)+sin(pi*y)],

    g = K^{-1}u + grad(p)
      = (pi*cos(pi*x)+2*x,
         10^{-3}*pi*cos(pi*y)-2*y).

For the concentration equation take the present diffusion tensor to be
isotropic and constant,

    D = d_c I,    d_c = 10^{-2},

and choose the smooth manufactured concentration

    c(x,y,t) = 16 exp(-lambda_c*t) x(1-x)y(1-y).

It satisfies 0<=c<=1 for t>=0 and c=0 on the whole boundary.  Set

    X=x(1-x),  Y=y(1-y),  E=exp(-lambda_c*t).

Then

    c_t     = -lambda_c*c,
    grad(c) = 16 E ((1-2x)Y, X(1-2y)),
    Delta c = -32 E (X+Y),

and the nonconservative manufactured source is

    s = phi*c_t + u.grad(c) - d_c*Delta(c).

For the characteristic formulation, parameterize the characteristic by time:

    dX/dt = u(X,t)/phi.

Define the (unnormalized) space-time characteristic direction

    tau = (1, u_1/phi, u_2/phi),

so that

    partial c/partial tau = c_t + (u/phi).grad(c),

and therefore

    phi*partial c/partial tau - div(D grad(c)) = s.

If a unit space-time direction is used instead, an additional factor
sqrt(phi^2+|u|^2) must multiply the unit-direction derivative; hence the code
uses the unnormalized characteristic derivative above.

Because u=K grad(psi), its local first-order Taylor polynomial belongs to the
computable projection space K grad(P2)/R.  The expected Darcy rates remain

    ||u-Pi_K u_h||_0 = O(h^2),
    ||p-p_h||_0      = O(h).
"""

from __future__ import annotations

from dataclasses import dataclass
import argparse
import time as wall_time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import splu, spsolve as scipy_spsolve
from types import SimpleNamespace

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
    porosity: float = 0.25
    concentration_diffusion: float = 1.0e-2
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


def run_transport_convergence(
    cells_list: Iterable[int],
    final_time: float = 0.025,
    time_step_factor: float = 0.20,
    output_csv: str | Path | None = None,
) -> List[Dict[str, float]]:
    """Optional coupled convergence study with dt = factor*h^2."""
    rows: List[Dict[str, float]] = []
    previous: Dict[str, float] | None = None
    print(
        f"{'cells':>7s} {'h':>11s} {'steps':>8s} {'dt':>11s} "
        f"{'velocity L2':>14s} {'pressure L2':>14s} "
        f"{'concentration L2':>17s} {'rate c':>9s}"
    )
    print("-" * 104)
    for cells in cells_list:
        h = 1.0 / cells
        steps = max(1, int(np.ceil(final_time / (time_step_factor * h * h))))
        transport_cfg = TransportConfig(
            final_time=final_time,
            num_time_steps=steps,
        )
        solver = CoupledMVEMCMVEMSolver(
            num_cells_per_direction=cells,
            transport_cfg=transport_cfg,
        )
        result = solver.run(progress=False)
        final_error = result["history"][-1]
        row = {
            "cells": float(cells),
            "h": h,
            "steps": float(steps),
            "dt": transport_cfg.dt,
            "velocity_l2": float(result["darcy_errors"]["velocity_l2"]),
            "pressure_l2": float(result["darcy_errors"]["pressure_l2"]),
            "concentration_l2": float(final_error["concentration_l2"]),
            "elapsed_seconds": float(result["elapsed_seconds"]),
        }
        if previous is None:
            row["rate_c"] = np.nan
        else:
            row["rate_c"] = np.log(
                previous["concentration_l2"] / row["concentration_l2"]
            ) / np.log(previous["h"] / row["h"])
        rows.append(row)
        rate_text = "--" if np.isnan(row["rate_c"]) else f"{row['rate_c']:.3f}"
        print(
            f"{cells:7d} {h:11.4e} {steps:8d} {transport_cfg.dt:11.4e} "
            f"{row['velocity_l2']:14.6e} {row['pressure_l2']:14.6e} "
            f"{row['concentration_l2']:17.6e} {rate_text:>9s}"
        )
        previous = row

    if output_csv is not None:
        columns = [
            "cells",
            "h",
            "steps",
            "dt",
            "velocity_l2",
            "pressure_l2",
            "concentration_l2",
            "rate_c",
            "elapsed_seconds",
        ]
        data = np.array([[row[col] for col in columns] for row in rows])
        np.savetxt(
            output_csv,
            data,
            delimiter=",",
            header=",".join(columns),
            comments="",
        )
    return rows


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Solve a manufactured Darcy-miscible system with k=1 mixed VEM "
            "for Darcy and characteristic k=1 conforming VEM for transport."
        )
    )
    parser.add_argument("--cells", type=int, default=8)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--final-time", type=float, default=0.10)
    parser.add_argument("--output-dir", type=Path, default=Path("coupled_output"))
    parser.add_argument(
        "--plot-interval",
        type=int,
        default=10,
        help=(
            "Save numerical/exact/error concentration plots every N time steps; "
            "use 0 to disable."
        ),
    )
    parser.add_argument(
        "--midpoint-backtracking",
        action="store_true",
        help="Use a midpoint characteristic foot instead of the paper's Euler foot.",
    )
    parser.add_argument(
        "--convergence",
        action="store_true",
        help="Run the optional coupled convergence study on 4, 8 and 12 cells.",
    )
    return parser.parse_args()


def main() -> None:
    # Parameters are defined at the end of this file in USER PARAMETERS.
    # The original command-line parser is kept unchanged for compatibility.
    args = USER_PARAMETERS

    if args["convergence"]:
        Path(args["output_dir"]).mkdir(parents=True, exist_ok=True)
        run_transport_convergence(
            (4, 8, 12),
            final_time=min(args["final_time"], 0.025),
            output_csv=Path(args["output_dir"]) / "mvem_cm_vem_convergence.csv",
        )
        return

    transport_cfg = TransportConfig(
        final_time=args["final_time"],
        num_time_steps=args["steps"],
        use_midpoint_backtracking=args["midpoint_backtracking"],
        visualization_interval=args["plot_interval"],
    )
    solver = CoupledMVEMCMVEMSolver(
        num_cells_per_direction=args["cells"],
        transport_cfg=transport_cfg,
    )
    print(f"Sparse Darcy solver: {SOLVER_NAME}")
    print(
        f"mesh={args['cells']}x{args['cells']}, dt={transport_cfg.dt:.6e}, "
        f"T={transport_cfg.final_time:.6e}"
    )
    result = solver.run(progress=True)
    outputs = solver.save_outputs(result, args["output_dir"])
    final_error = result["history"][-1]
    print("\nFinal diagnostics")
    print(f"  velocity L2 error      = {result['darcy_errors']['velocity_l2']:.6e}")
    print(f"  pressure L2 error      = {result['darcy_errors']['pressure_l2']:.6e}")
    print(f"  concentration L2 error = {final_error['concentration_l2']:.6e}")
    print(f"  Darcy mass residual    = {result['darcy_solution']['mass_residual_l2']:.6e}")
    print(f"  elapsed time [s]       = {result['elapsed_seconds']:.3f}")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


def convergence_study(
    num_nodes_list: Iterable[int] = (9, 17, 33, 65),
    cfg: Config | None = None,
) -> List[Dict[str, float]]:
    cfg = Config() if cfg is None else cfg
    if cfg.porosity <= 0.0:
        raise ValueError("porosity must be positive.")
    if cfg.concentration_diffusion < 0.0:
        raise ValueError("concentration_diffusion must be nonnegative.")
    if cfg.concentration_decay < 0.0:
        raise ValueError("concentration_decay must be nonnegative.")
    results: List[Dict[str, float]] = []

    # Algebraic check of the two equivalent source evaluations.
    check_x = np.array([0.17, 0.43, 0.81])
    check_y = np.array([0.29, 0.62, 0.74])
    check_t = np.array([0.0, 0.2, 0.7])
    source_difference = np.max(
        np.abs(
            concentration_source(check_x, check_y, check_t, cfg)
            - concentration_source_characteristic(
                check_x, check_y, check_t, cfg
            )
        )
    )
    if source_difference > 1.0e-12:
        raise RuntimeError(
            "Characteristic and Eulerian concentration sources disagree: "
            f"{source_difference:.3e}"
        )

    print(f"Sparse solver: {SOLVER_NAME}")
    print(f"K =\n{cfg.permeability}")
    print(f"anisotropy ratio cond(K) = {np.linalg.cond(cfg.permeability):.1f}")
    print(
        "Darcy manufactured velocity: "
        "u=K*grad(sin(pi*x)+1e-3*sin(pi*y)); both components are nonzero."
    )
    print(
        "Concentration data prepared but not solved: "
        "phi*c_t+u.grad(c)-div(D grad(c))=s, "
        "c=16*exp(-lambda_c*t)*x(1-x)*y(1-y)."
    )
    print(
        f"{'nodes':>7s} {'cells':>9s} {'h':>11s} "
        f"{'||u-Pi uh||':>14s} {'rate_u':>9s} "
        f"{'||p-ph||':>14s} {'rate_p':>9s} {'mass_res':>11s}"
    )
    print("-" * 96)

    previous = None
    for num_nodes in num_nodes_list:
        solver = MixedDarcyVEMK1(cfg, int(num_nodes))
        solution = solver.solve()
        errors = solver.compute_errors(solution)
        row = {
            "num_nodes": float(num_nodes),
            "num_cells": float(solver.num_cells),
            "h": solver.h,
            "projection_condition": solver.local_projection_condition,
            "mass_residual_l2": float(solution["mass_residual_l2"]),
            **errors,
        }

        if previous is None:
            rate_u = np.nan
            rate_p = np.nan
        else:
            denominator = np.log(previous["h"] / row["h"])
            rate_u = np.log(previous["velocity_l2"] / row["velocity_l2"]) / denominator
            rate_p = np.log(previous["pressure_l2"] / row["pressure_l2"]) / denominator
        row["rate_u"] = rate_u
        row["rate_p"] = rate_p
        results.append(row)

        text_u = "--" if np.isnan(rate_u) else f"{rate_u:9.3f}"
        text_p = "--" if np.isnan(rate_p) else f"{rate_p:9.3f}"
        print(
            f"{num_nodes:7d} {solver.num_cells:9d} {solver.h:11.4e} "
            f"{errors['velocity_l2']:14.6e} {text_u:>9s} "
            f"{errors['pressure_l2']:14.6e} {text_p:>9s} "
            f"{solution['mass_residual_l2']:11.3e}"
        )
        previous = row

    return results


def save_results_csv(results: List[Dict[str, float]], filename: str | Path) -> None:
    columns = [
        "num_nodes",
        "num_cells",
        "h",
        "velocity_l2",
        "rate_u",
        "pressure_l2",
        "rate_p",
        "velocity_relative",
        "pressure_relative",
        "mass_residual_l2",
        "projection_condition",
    ]
    data = np.array([[row[column] for column in columns] for row in results])
    np.savetxt(filename, data, delimiter=",", header=",".join(columns), comments="")


def plot_convergence(
    results: List[Dict[str, float]], filename: str | Path = "mvem_Kdiag_1_1000_convergence.png"
) -> None:
    h = np.array([row["h"] for row in results])
    velocity_error = np.array([row["velocity_l2"] for row in results])
    pressure_error = np.array([row["pressure_l2"] for row in results])
    reference_u = velocity_error[-1] * (h / h[-1]) ** 2
    reference_p = pressure_error[-1] * (h / h[-1])

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.loglog(h, velocity_error, "o-", label=r"$\|u-\Pi_K u_h\|_0$")
    ax.loglog(h, pressure_error, "s-", label=r"$\|p-p_h\|_0$")
    ax.loglog(h, reference_u, "--", label=r"$O(h^2)$")
    ax.loglog(h, reference_p, ":", label=r"$O(h)$")
    ax.set_xlabel("h")
    ax.set_ylabel("L2 error")
    ax.set_title(r"Darcy part of miscible flow: k=1 mVEM, $K=\mathrm{diag}(1,1000)$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=180)
    plt.close(fig)

# ======================================================================
# USER PARAMETERS (modify only this section for experiments)
# ======================================================================
# Mesh resolution: cells x cells
# Larger values improve accuracy but increase CPU cost.
USER_PARAMETERS = {
    "cells": 8,

    # Number of characteristic time steps
    "steps": 100,

    # Final simulation time
    "final_time": 1,

    # Output directory
    "output_dir": "coupled_output",

    # Draw numerical concentration, exact concentration and absolute error
    # every N time steps. Step 0 and the final step are also included.
    # Set to 0 to disable these comparison figures.
    "plot_interval": 5,

    # True: use midpoint characteristic tracing;
    # False: use first-order Euler characteristic foot (paper formulation).
    "midpoint_backtracking": True,

    # True: run coupled convergence test instead of one simulation.
    "convergence": False,
}




# NOTE: The original CM implementation is retained below as a verification
# baseline.  The executable entry point at the end of this file runs the new
# mVEM + DCM + VEM solver.

# ======================================================================
# Deep characteristic extension: mVEM + DCM + conforming VEM
# ======================================================================
from dataclasses import dataclass as _dataclass
import copy as _copy
import random as _random

import torch
import torch.nn as nn


@_dataclass(frozen=True)
class DeepCharacteristicConfig:
    """Optimized neural semi-Lagrangian/deep-characteristic configuration.

    Compared with the original coordinate MLP, the optimized INR uses

      * tensor-product polynomial features (degree <= 2 in each coordinate),
      * multiscale Fourier features,
      * residual hidden blocks,
      * an exact ridge-regression update of the final linear head,
      * short Adam refinement followed by optional full-batch L-BFGS.

    The linear-head solve is particularly useful in DCM because consecutive
    transported fields share the same spatial feature basis.  It removes most
    of the epoch dependence of repeatedly fitting c_theta(x) at every time step.
    """

    hidden_layers: int = 3
    hidden_width: int = 64
    activation: str = "silu"
    learning_rate: float = 1.0e-3
    weight_decay: float = 0.0

    initial_sync_epochs: int = 80
    transport_epochs: int = 30
    correction_sync_epochs: int = 20
    early_stopping_patience: int = 20
    early_stopping_tolerance: float = 1.0e-11
    relative_fit_tolerance: float = 1.0e-7

    # The same quadrature cloud is used for network fitting and neural-VEM load
    # assembly, avoiding an unnecessary train/integration-point mismatch.
    training_quad_order: int = 4
    neural_load_quad_order: int = 4

    # Coordinate feature map.
    polynomial_degree: int = 2
    fourier_frequencies: Tuple[float, ...] = (1.0, 2.0, 4.0, 8.0)
    residual_scale: float = 0.5

    # Fast least-squares update of the last layer and optional quasi-Newton polish.
    use_linear_head_fit: bool = True
    head_ridge: float = 1.0e-7
    lbfgs_max_iter: int = 0
    lbfgs_history_size: int = 40

    warm_start: bool = True
    hard_zero_dirichlet: bool = False

    range_penalty: float = 1.0e-4
    mass_penalty: float = 1.0e-3
    concentration_lower: float = 0.0
    concentration_upper: float = 1.0

    characteristic_integrator: str = "rk4"

    seed: int = 20260718
    device: str = "auto"
    dtype: str = "float64"
    verbose_training: bool = False

    def validate(self) -> None:
        if self.hidden_layers < 1 or self.hidden_width < 4:
            raise ValueError("DCM residual network requires layers >= 1 and width >= 4.")
        if self.learning_rate <= 0.0:
            raise ValueError("DCM learning_rate must be positive.")
        if self.training_quad_order < 1 or self.neural_load_quad_order < 1:
            raise ValueError("DCM quadrature orders must be positive.")
        if self.polynomial_degree < 0:
            raise ValueError("polynomial_degree must be nonnegative.")
        if any(freq <= 0.0 for freq in self.fourier_frequencies):
            raise ValueError("Fourier frequencies must be positive.")
        if self.head_ridge < 0.0 or self.lbfgs_max_iter < 0:
            raise ValueError("head_ridge and lbfgs_max_iter must be nonnegative.")
        if self.characteristic_integrator not in {"euler", "midpoint", "rk4"}:
            raise ValueError("characteristic_integrator must be euler, midpoint, or rk4.")
        if self.dtype not in {"float32", "float64"}:
            raise ValueError("dtype must be float32 or float64.")


class _DCMResidualBlock(nn.Module):
    def __init__(self, width: int, activation_factory, scale: float) -> None:
        super().__init__()
        self.linear1 = nn.Linear(width, width)
        self.linear2 = nn.Linear(width, width)
        self.activation = activation_factory()
        self.scale = float(scale)

        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)
        # A small second map makes the initial block close to the identity,
        # which is desirable when warm-starting adjacent DCM time levels.
        nn.init.xavier_normal_(self.linear2.weight, gain=0.1)
        nn.init.zeros_(self.linear2.bias)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        update = self.linear2(self.activation(self.linear1(values)))
        return values + self.scale * update


class ConcentrationMLP(nn.Module):
    """Multiscale residual implicit representation of concentration.

    The final output is linear in a rich feature vector.  Therefore the output
    head can be updated by one ridge-regression solve before nonlinear
    fine-tuning.  For the manufactured homogeneous Dirichlet test, multiplying
    by 16*x(1-x)y(1-y) enforces the boundary exactly and allows the initial
    concentration to be represented by a constant raw output.
    """

    def __init__(self, cfg: DeepCharacteristicConfig, domain_length: float):
        super().__init__()
        self.cfg = cfg
        self.domain_length = float(domain_length)

        if cfg.activation.lower() == "tanh":
            activation_factory = nn.Tanh
        elif cfg.activation.lower() == "silu":
            activation_factory = nn.SiLU
        elif cfg.activation.lower() == "gelu":
            activation_factory = nn.GELU
        else:
            raise ValueError(f"Unsupported activation: {cfg.activation}")
        self.activation = activation_factory()

        poly_count = (cfg.polynomial_degree + 1) ** 2
        # For each frequency: sin/cos of x, y, x+y and x-y.
        fourier_count = 8 * len(cfg.fourier_frequencies)
        self.embedding_dimension = poly_count + fourier_count

        self.input_projection = nn.Linear(self.embedding_dimension, cfg.hidden_width)
        self.blocks = nn.ModuleList(
            [
                _DCMResidualBlock(
                    cfg.hidden_width, activation_factory, cfg.residual_scale
                )
                for _ in range(cfg.hidden_layers)
            ]
        )
        self.output = nn.Linear(
            self.embedding_dimension + cfg.hidden_width, 1, bias=False
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_normal_(self.input_projection.weight)
        nn.init.zeros_(self.input_projection.bias)
        nn.init.zeros_(self.output.weight)

    def _normalized_xy(self, coordinates: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        xy = coordinates / self.domain_length
        return xy, 2.0 * xy - 1.0

    def embedding(self, coordinates: torch.Tensor) -> torch.Tensor:
        xy, normalized = self._normalized_xy(coordinates)
        x = normalized[..., 0]
        y = normalized[..., 1]

        polynomial = []
        for i in range(self.cfg.polynomial_degree + 1):
            for j in range(self.cfg.polynomial_degree + 1):
                polynomial.append((x**i) * (y**j))

        fourier = []
        for frequency in self.cfg.fourier_frequencies:
            omega = np.pi * float(frequency)
            for phase in (x, y, x + y, x - y):
                fourier.append(torch.sin(omega * phase))
                fourier.append(torch.cos(omega * phase))

        features = polynomial + fourier
        return torch.stack(features, dim=-1)

    def latent_features(self, coordinates: torch.Tensor) -> torch.Tensor:
        embedded = self.embedding(coordinates)
        hidden = self.activation(self.input_projection(embedded))
        for block in self.blocks:
            hidden = block(hidden)
        return torch.cat((embedded, hidden), dim=-1)

    def boundary_factor(self, coordinates: torch.Tensor) -> torch.Tensor:
        xy = coordinates / self.domain_length
        x = xy[..., 0]
        y = xy[..., 1]
        return 16.0 * x * (1.0 - x) * y * (1.0 - y)

    def design_matrix(self, coordinates: torch.Tensor) -> torch.Tensor:
        features = self.latent_features(coordinates)
        if self.cfg.hard_zero_dirichlet:
            features = self.boundary_factor(coordinates)[..., None] * features
        return features

    def forward(self, coordinates: torch.Tensor) -> torch.Tensor:
        return self.output(self.design_matrix(coordinates)).squeeze(-1)


class DeepCharacteristicTransport:
    """Optimized training and evaluation of DCM concentration representations."""

    def __init__(
        self,
        darcy: MixedDarcyVEMK1,
        scalar: ConformingScalarVEMK1,
        cfg: DeepCharacteristicConfig,
    ) -> None:
        cfg.validate()
        self.darcy = darcy
        self.scalar = scalar
        self.cfg = cfg
        self.device = self._resolve_device(cfg.device)
        self.dtype = torch.float64 if cfg.dtype == "float64" else torch.float32
        self._set_seed(cfg.seed)
        if self.device.type == "cpu":
            torch.set_num_threads(1)

        self.vertex_points = np.asarray(scalar.vertex_coordinates, dtype=float)
        effective_order = max(cfg.training_quad_order, cfg.neural_load_quad_order)
        self.interior_training_points = self._cell_gauss_points(effective_order)
        self.training_points = np.vstack((self.vertex_points, self.interior_training_points))

        self.current_network = self._new_network()
        self.initial_sync_loss = np.nan

    @staticmethod
    def _resolve_device(name: str) -> torch.device:
        if name == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(name)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested for DCM but is unavailable.")
        return device

    def _set_seed(self, seed: int) -> None:
        _random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    def _new_network(self) -> ConcentrationMLP:
        return ConcentrationMLP(self.cfg, self.darcy.L).to(
            device=self.device, dtype=self.dtype
        )

    def _clone_network(self, source: ConcentrationMLP | None = None) -> ConcentrationMLP:
        network = self._new_network()
        if source is not None and self.cfg.warm_start:
            network.load_state_dict(_copy.deepcopy(source.state_dict()))
        return network

    def _cell_gauss_points(self, order: int) -> np.ndarray:
        points_1d, _ = gauss_legendre(order)
        points = []
        for cell in range(self.darcy.num_cells):
            xk, yk = self.darcy.cell_centers[cell]
            for xi in points_1d:
                for eta in points_1d:
                    points.append(
                        [xk + 0.5 * self.darcy.h * xi, yk + 0.5 * self.darcy.h * eta]
                    )
        return np.asarray(points, dtype=float)

    def _tensor(self, values: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(values, device=self.device, dtype=self.dtype)

    def evaluate(self, network: ConcentrationMLP, points: np.ndarray) -> np.ndarray:
        network.eval()
        with torch.no_grad():
            values = network(self._tensor(np.asarray(points, dtype=float)))
        return values.detach().cpu().numpy().astype(float)

    def _square_vem_values_at_points(
        self, nodal_values: np.ndarray, points: np.ndarray
    ) -> np.ndarray:
        """Evaluate the k=1 conforming VEM function exactly on a square mesh.

        On a square, the local k=1 conforming VEM function is the harmonic
        extension of linear edge traces.  The Q1 bilinear interpolant has those
        traces and is harmonic because Delta(x*y)=0, hence it is the exact local
        VEM function.  This avoids synchronizing the neural field to only the P1
        projector, which discards the local x*y mode.
        """
        values = np.empty(points.shape[0], dtype=float)
        for index, point in enumerate(np.asarray(points, dtype=float)):
            x = min(max(float(point[0]), 0.0), self.darcy.L)
            y = min(max(float(point[1]), 0.0), self.darcy.L)
            i = min(max(int(np.floor(x / self.darcy.h)), 0), self.darcy.nx - 1)
            j = min(max(int(np.floor(y / self.darcy.h)), 0), self.darcy.ny - 1)
            cell = self.darcy.cell_id(i, j)
            ids = self.scalar.cell_vertices_ids[cell]
            x0 = i * self.darcy.h
            y0 = j * self.darcy.h
            sx = min(max((x - x0) / self.darcy.h, 0.0), 1.0)
            sy = min(max((y - y0) / self.darcy.h, 0.0), 1.0)
            v0, v1, v2, v3 = np.asarray(nodal_values, dtype=float)[ids]
            values[index] = (
                (1.0 - sx) * (1.0 - sy) * v0
                + sx * (1.0 - sy) * v1
                + sx * sy * v2
                + (1.0 - sx) * sy * v3
            )
        return values

    def _synchronization_dataset(
        self, nodal_values: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        vertex_targets = np.asarray(nodal_values, dtype=float)
        interior_targets = self._square_vem_values_at_points(
            nodal_values, self.interior_training_points
        )
        return self.training_points, np.concatenate((vertex_targets, interior_targets))

    def _objective(
        self, network: ConcentrationMLP, x: torch.Tensor, y: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        prediction = network(x)
        data_loss = torch.mean((prediction - y) ** 2)
        lower_violation = torch.relu(self.cfg.concentration_lower - prediction)
        upper_violation = torch.relu(prediction - self.cfg.concentration_upper)
        range_loss = torch.mean(lower_violation**2 + upper_violation**2)
        mass_loss = (torch.mean(prediction) - torch.mean(y)) ** 2
        total = (
            data_loss
            + self.cfg.range_penalty * range_loss
            + self.cfg.mass_penalty * mass_loss
        )
        return total, data_loss

    def _fit_linear_head(
        self, network: ConcentrationMLP, x: torch.Tensor, y: torch.Tensor
    ) -> float:
        if not self.cfg.use_linear_head_fit:
            with torch.no_grad():
                return float(torch.mean((network(x) - y) ** 2).cpu())

        network.eval()
        with torch.no_grad():
            design = network.design_matrix(x)
            gram = design.T @ design
            scale = torch.trace(gram) / max(1, gram.shape[0])
            ridge = self.cfg.head_ridge * torch.clamp(scale, min=1.0)
            identity = torch.eye(
                gram.shape[0], device=gram.device, dtype=gram.dtype
            )
            rhs = design.T @ y
            try:
                weights = torch.linalg.solve(gram + ridge * identity, rhs)
            except RuntimeError:
                weights = torch.linalg.lstsq(design, y[:, None]).solution[:, 0]
            network.output.weight.copy_(weights[None, :])
            return float(torch.mean((network(x) - y) ** 2).cpu())

    def _fit(
        self,
        network: ConcentrationMLP,
        points: np.ndarray,
        targets: np.ndarray,
        epochs: int,
        label: str,
    ) -> Dict[str, float]:
        network.train()
        x = self._tensor(np.asarray(points, dtype=float))
        y = self._tensor(np.asarray(targets, dtype=float))

        head_loss = self._fit_linear_head(network, x, y)
        best_loss = head_loss
        best_state = _copy.deepcopy(network.state_dict())
        target_energy = float(torch.mean(y**2).detach().cpu())
        stopping_goal = self.cfg.early_stopping_tolerance + (
            self.cfg.relative_fit_tolerance * max(target_energy, 1.0e-16)
        )

        adam_epochs = 0
        if epochs > 0 and best_loss > stopping_goal:
            optimizer = torch.optim.AdamW(
                network.parameters(),
                lr=self.cfg.learning_rate,
                weight_decay=self.cfg.weight_decay,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs), eta_min=0.1 * self.cfg.learning_rate
            )
            stale = 0
            for epoch in range(1, epochs + 1):
                optimizer.zero_grad(set_to_none=True)
                total_loss, data_loss = self._objective(network, x, y)
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(network.parameters(), max_norm=10.0)
                optimizer.step()
                scheduler.step()
                adam_epochs = epoch

                current = float(data_loss.detach().cpu())
                relative_delta = max(1.0e-12, 1.0e-4 * max(best_loss, 1.0e-16))
                if current < best_loss - relative_delta:
                    best_loss = current
                    best_state = _copy.deepcopy(network.state_dict())
                    stale = 0
                else:
                    stale += 1

                if self.cfg.verbose_training and (
                    epoch == 1 or epoch == epochs or epoch % max(1, epochs // 4) == 0
                ):
                    print(
                        f"    {label}: Adam epoch={epoch:4d}, "
                        f"data={current:.6e}, head={head_loss:.6e}"
                    )
                if best_loss <= stopping_goal or stale >= self.cfg.early_stopping_patience:
                    break

        network.load_state_dict(best_state)

        lbfgs_iterations = 0
        if self.cfg.lbfgs_max_iter > 0 and best_loss > stopping_goal:
            optimizer = torch.optim.LBFGS(
                network.parameters(),
                lr=0.8,
                max_iter=self.cfg.lbfgs_max_iter,
                history_size=self.cfg.lbfgs_history_size,
                tolerance_grad=1.0e-10,
                tolerance_change=1.0e-12,
                line_search_fn="strong_wolfe",
            )

            def closure() -> torch.Tensor:
                optimizer.zero_grad(set_to_none=True)
                total_loss, _ = self._objective(network, x, y)
                total_loss.backward()
                return total_loss

            optimizer.step(closure)
            lbfgs_iterations = self.cfg.lbfgs_max_iter
            with torch.no_grad():
                _, final_data_loss = self._objective(network, x, y)
                final_value = float(final_data_loss.cpu())
            if final_value < best_loss:
                best_loss = final_value
                best_state = _copy.deepcopy(network.state_dict())

        network.load_state_dict(best_state)
        return {
            "loss": float(best_loss),
            "head_loss": float(head_loss),
            "epochs": float(adam_epochs),
            "lbfgs_iterations": float(lbfgs_iterations),
        }

    def initialize_from_vem(self, concentration: np.ndarray) -> Dict[str, float]:
        points, targets = self._synchronization_dataset(concentration)
        diagnostics = self._fit(
            self.current_network,
            points,
            targets,
            self.cfg.initial_sync_epochs,
            "initial synchronization",
        )
        self.initial_sync_loss = diagnostics["loss"]
        return diagnostics

    def synchronize_from_vem(
        self,
        concentration: np.ndarray,
        starting_network: ConcentrationMLP | None = None,
    ) -> Tuple[ConcentrationMLP, Dict[str, float]]:
        network = self._clone_network(starting_network)
        points, targets = self._synchronization_dataset(concentration)
        diagnostics = self._fit(
            network,
            points,
            targets,
            self.cfg.correction_sync_epochs,
            "correction synchronization",
        )
        self.current_network = network
        return network, diagnostics

    def _velocity_at_points(
        self,
        points: np.ndarray,
        projected_velocity_coefficients: np.ndarray,
    ) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        clipped = np.clip(points, 0.0, self.darcy.L)
        velocity = np.empty((points.shape[0], 2), dtype=float)
        for index, (x, y) in enumerate(clipped):
            i = min(max(int(np.floor(x / self.darcy.h)), 0), self.darcy.nx - 1)
            j = min(max(int(np.floor(y / self.darcy.h)), 0), self.darcy.ny - 1)
            cell = self.darcy.cell_id(i, j)
            xk, yk = self.darcy.cell_centers[cell]
            q = self.darcy._projected_vector_basis(
                x, y, xk, yk, self.darcy.cell_diameter
            )
            velocity[index] = q @ projected_velocity_coefficients[cell]
        return velocity

    def departure_points(
        self,
        arrival_points: np.ndarray,
        dt: float,
        projected_velocity_coefficients: np.ndarray,
    ) -> np.ndarray:
        x = np.asarray(arrival_points, dtype=float)
        phi = self.darcy.cfg.porosity

        def b(points: np.ndarray) -> np.ndarray:
            return self._velocity_at_points(points, projected_velocity_coefficients) / phi

        integrator = self.cfg.characteristic_integrator
        if integrator == "euler":
            return x - dt * b(x)
        if integrator == "midpoint":
            k1 = b(x)
            return x - dt * b(x - 0.5 * dt * k1)

        k1 = b(x)
        k2 = b(x - 0.5 * dt * k1)
        k3 = b(x - 0.5 * dt * k2)
        k4 = b(x - dt * k3)
        return x - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def advect(
        self,
        previous_time: float,
        dt: float,
        projected_velocity_coefficients: np.ndarray,
    ) -> Tuple[ConcentrationMLP, Dict[str, float]]:
        previous_network = self.current_network
        arrival = self.training_points
        departure = self.departure_points(arrival, dt, projected_velocity_coefficients)

        inside = (
            (departure[:, 0] >= 0.0)
            & (departure[:, 0] <= self.darcy.L)
            & (departure[:, 1] >= 0.0)
            & (departure[:, 1] <= self.darcy.L)
        )
        targets = np.empty(arrival.shape[0], dtype=float)
        if np.any(inside):
            targets[inside] = self.evaluate(previous_network, departure[inside])
        if np.any(~inside):
            clipped = np.clip(departure[~inside], 0.0, self.darcy.L)
            targets[~inside] = np.asarray(
                concentration_dirichlet_boundary(
                    clipped[:, 0], clipped[:, 1], previous_time, self.darcy.cfg
                ),
                dtype=float,
            )

        tol = 100.0 * np.finfo(float).eps * max(1.0, self.darcy.L)
        arrival_boundary = (
            (np.abs(arrival[:, 0]) <= tol)
            | (np.abs(arrival[:, 0] - self.darcy.L) <= tol)
            | (np.abs(arrival[:, 1]) <= tol)
            | (np.abs(arrival[:, 1] - self.darcy.L) <= tol)
        )
        if np.any(arrival_boundary):
            targets[arrival_boundary] = np.asarray(
                concentration_dirichlet_boundary(
                    arrival[arrival_boundary, 0],
                    arrival[arrival_boundary, 1],
                    previous_time + dt,
                    self.darcy.cfg,
                ),
                dtype=float,
            )

        transported = self._clone_network(previous_network)
        fit = self._fit(
            transported,
            arrival,
            targets,
            self.cfg.transport_epochs,
            "DCM advection projection",
        )
        predicted = self.evaluate(transported, arrival)
        fit.update(
            {
                "target_mse": float(np.mean((predicted - targets) ** 2)),
                "minimum": float(np.min(predicted)),
                "maximum": float(np.max(predicted)),
                "outside_fraction": float(np.mean(~inside)),
            }
        )
        return transported, fit

    def assemble_neural_vem_load(self, network: ConcentrationMLP) -> np.ndarray:
        """Assemble b_i = sum_K int_K c_theta^* Pi(v_i) dx."""
        rhs = np.zeros(self.scalar.num_vertices, dtype=float)
        points_1d, weights_1d = gauss_legendre(self.cfg.neural_load_quad_order)
        jacobian = 0.25 * self.darcy.h**2

        for cell in range(self.darcy.num_cells):
            xk, yk = self.darcy.cell_centers[cell]
            quadrature_points = []
            quadrature_weights = []
            projected_tests = []
            for xi, wx in zip(points_1d, weights_1d):
                xq = xk + 0.5 * self.darcy.h * xi
                for eta, wy in zip(points_1d, weights_1d):
                    yq = yk + 0.5 * self.darcy.h * eta
                    m = self.scalar._scaled_scalar_basis(xq, yq, xk, yk)
                    quadrature_points.append((xq, yq))
                    quadrature_weights.append(wx * wy * jacobian)
                    projected_tests.append(m @ self.scalar.local_projector)

            values = self.evaluate(network, np.asarray(quadrature_points, dtype=float))
            local_rhs = np.zeros(self.scalar.NUM_LOCAL_DOFS, dtype=float)
            for value, weight, tests in zip(values, quadrature_weights, projected_tests):
                local_rhs += weight * value * tests
            np.add.at(rhs, self.scalar.cell_vertices_ids[cell], local_rhs)
        return rhs



class CoupledMVEMDCMVEMSolver(CoupledMVEMCMVEMSolver):
    """Sequential mVEM--DCM--VEM solver for the manufactured miscible test."""

    def __init__(
        self,
        num_cells_per_direction: int = 16,
        darcy_cfg: Config | None = None,
        transport_cfg: TransportConfig | None = None,
        dcm_cfg: DeepCharacteristicConfig | None = None,
    ) -> None:
        super().__init__(
            num_cells_per_direction=num_cells_per_direction,
            darcy_cfg=darcy_cfg,
            transport_cfg=transport_cfg,
        )
        self.dcm_cfg = DeepCharacteristicConfig() if dcm_cfg is None else dcm_cfg
        self.dcm = DeepCharacteristicTransport(self.darcy, self.scalar, self.dcm_cfg)

    def run(self, progress: bool = True) -> Dict[str, object]:
        start = wall_time.perf_counter()

        # For the supplied manufactured model K, g and f do not depend on c, so
        # this Darcy solve is performed once.  In a true miscible displacement
        # model with mu(c), move this solve inside the time loop.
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

        # Lie/characteristic split correction:
        #   phi(c^{n+1}-c*)/dt - div(D grad c^{n+1}) = s^{n+1}.
        # Multiplying by dt yields the constant matrix below.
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
            coords[:, 0], coords[:, 1], self.darcy_cfg
        ).astype(float)
        concentration[boundary] = concentration_dirichlet_boundary(
            coords[boundary, 0], coords[boundary, 1], 0.0, self.darcy_cfg
        )

        initial_fit = self.dcm.initialize_from_vem(concentration)
        initial_error = self.scalar.compute_l2_error(concentration, 0.0)
        history: List[Dict[str, float]] = [
            {
                "step": 0.0,
                "time": 0.0,
                **initial_error,
                "minimum": float(np.min(concentration)),
                "maximum": float(np.max(concentration)),
                "dcm_transport_loss": np.nan,
                "dcm_sync_loss": float(initial_fit["loss"]),
                "dcm_cstar_minimum": float(np.min(concentration)),
                "dcm_cstar_maximum": float(np.max(concentration)),
                "dcm_outside_fraction": 0.0,
            }
        ]

        concentration_snapshots: List[Dict[str, object]] = []
        cstar_snapshots: List[Dict[str, object]] = []
        final_cstar = concentration.copy()
        if self.transport_cfg.visualization_interval > 0:
            concentration_snapshots.append(
                {"step": 0, "time": 0.0, "concentration": concentration.copy()}
            )

        for step in range(1, self.transport_cfg.num_time_steps + 1):
            previous_time = (step - 1) * dt
            time = step * dt

            # 1) DCM pure-advection substep: obtain a continuous c*(x).
            transported_network, transport_fit = self.dcm.advect(
                previous_time,
                dt,
                projected_velocity_coefficients,
            )
            final_cstar = self.dcm.evaluate(transported_network, coords)
            if self.dcm_cfg.hard_zero_dirichlet:
                final_cstar[boundary] = concentration_dirichlet_boundary(
                    coords[boundary, 0], coords[boundary, 1], time, self.darcy_cfg
                )

            # 2) Couple c* directly into the VEM weak right-hand side.
            cstar_load = self.dcm.assemble_neural_vem_load(transported_network)
            source_rhs = self.scalar.assemble_projected_source(time)
            rhs = phi * cstar_load + dt * source_rhs

            # 3) Implicit VEM diffusion-source correction.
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
                    f"DCM-VEM concentration solve failed at step {step}: NaN/Inf."
                )
            concentration = next_concentration

            # 4) Synchronize the network with the corrected VEM field so the
            # next advection step starts from c_h^{n+1}, not from c*.
            _, sync_fit = self.dcm.synchronize_from_vem(
                concentration, starting_network=transported_network
            )

            error = self.scalar.compute_l2_error(concentration, time)
            row = {
                "step": float(step),
                "time": time,
                **error,
                "minimum": float(np.min(concentration)),
                "maximum": float(np.max(concentration)),
                "dcm_transport_loss": float(transport_fit["loss"]),
                "dcm_sync_loss": float(sync_fit["loss"]),
                "dcm_cstar_minimum": float(transport_fit["minimum"]),
                "dcm_cstar_maximum": float(transport_fit["maximum"]),
                "dcm_outside_fraction": float(transport_fit["outside_fraction"]),
            }
            history.append(row)

            interval = self.transport_cfg.visualization_interval
            if interval > 0 and (
                step % interval == 0 or step == self.transport_cfg.num_time_steps
            ):
                concentration_snapshots.append(
                    {"step": step, "time": time, "concentration": concentration.copy()}
                )
                cstar_snapshots.append(
                    {"step": step, "time": time, "concentration_star": final_cstar.copy()}
                )

            if progress and (
                step == 1
                or step == self.transport_cfg.num_time_steps
                or step % max(1, self.transport_cfg.num_time_steps // 10) == 0
            ):
                print(
                    f"step {step:4d}/{self.transport_cfg.num_time_steps}: "
                    f"t={time:.5f}, ||c-c_h||_0={error['concentration_l2']:.6e}, "
                    f"range=[{np.min(concentration):.4e}, {np.max(concentration):.4e}], "
                    f"L_DCM={transport_fit['loss']:.3e}, "
                    f"L_sync={sync_fit['loss']:.3e}"
                )

        elapsed = wall_time.perf_counter() - start
        return {
            "darcy_solution": darcy_solution,
            "darcy_errors": darcy_errors,
            "concentration": concentration,
            "history": history,
            "concentration_snapshots": concentration_snapshots,
            "cstar_snapshots": cstar_snapshots,
            "concentration_star": final_cstar,
            "projected_velocity_coefficients": projected_velocity_coefficients,
            "elapsed_seconds": elapsed,
            "dt": dt,
            "dcm_network": self.dcm.current_network,
            "dcm_device": str(self.dcm.device),
        }

    def save_outputs(
        self,
        result: Dict[str, object],
        output_dir: str | Path,
        prefix: str = "mvem_dcm_vem",
    ) -> Dict[str, Path]:
        output_dir = Path(output_dir)
        outputs = super().save_outputs(result, output_dir, prefix=prefix)

        history = result["history"]
        dcm_path = output_dir / f"{prefix}_dcm_history.csv"
        columns = [
            "step",
            "time",
            "concentration_l2",
            "concentration_relative",
            "minimum",
            "maximum",
            "dcm_transport_loss",
            "dcm_sync_loss",
            "dcm_cstar_minimum",
            "dcm_cstar_maximum",
            "dcm_outside_fraction",
        ]
        data = np.array(
            [[float(row[column]) for column in columns] for row in history], dtype=float
        )
        np.savetxt(dcm_path, data, delimiter=",", header=",".join(columns), comments="")

        model_path = output_dir / f"{prefix}_network.pt"
        torch.save(
            {
                "state_dict": result["dcm_network"].state_dict(),
                "dcm_config": self.dcm_cfg.__dict__,
                "darcy_config": self.darcy_cfg.__dict__,
                "transport_config": self.transport_cfg.__dict__,
            },
            model_path,
        )
        fields_path = output_dir / f"{prefix}_dcm_fields.npz"
        cstar_snapshots = result.get("cstar_snapshots", [])
        if cstar_snapshots:
            cstar_steps = np.asarray([int(row["step"]) for row in cstar_snapshots], dtype=int)
            cstar_times = np.asarray([float(row["time"]) for row in cstar_snapshots], dtype=float)
            cstar_values = np.stack(
                [np.asarray(row["concentration_star"], dtype=float) for row in cstar_snapshots]
            )
        else:
            cstar_steps = np.empty(0, dtype=int)
            cstar_times = np.empty(0, dtype=float)
            cstar_values = np.empty((0, self.scalar.num_vertices), dtype=float)
        np.savez_compressed(
            fields_path,
            vertex_coordinates=self.scalar.vertex_coordinates,
            final_concentration_star=np.asarray(result["concentration_star"], dtype=float),
            final_concentration=np.asarray(result["concentration"], dtype=float),
            cstar_steps=cstar_steps,
            cstar_times=cstar_times,
            cstar_values=cstar_values,
        )
        outputs["dcm_history_csv"] = dcm_path
        outputs["dcm_network_pt"] = model_path
        outputs["dcm_fields_npz"] = fields_path
        return outputs

    def _plot_final_result(self, result: Dict[str, object], filename: str | Path) -> None:
        concentration = np.asarray(result["concentration"])
        pressure = np.asarray(result["darcy_solution"]["pressure"])
        velocity_coefficients = np.asarray(result["projected_velocity_coefficients"])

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
        image_c = axes[0].imshow(c_grid, origin="lower", extent=extent, aspect="equal")
        axes[0].set_title(f"DCM-VEM concentration, t={self.transport_cfg.final_time:g}")
        fig.colorbar(image_c, ax=axes[0], shrink=0.85)

        image_p = axes[1].imshow(p_grid, origin="lower", extent=extent, aspect="equal")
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


def parse_dcm_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Solve a manufactured Darcy-miscible system with k=1 mVEM, "
            "deep characteristic pure-advection transport, and k=1 VEM correction."
        )
    )
    parser.add_argument("--cells", type=int, default=64)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--final-time", type=float, default=1)
    parser.add_argument("--output-dir", type=Path, default=Path("dcm_output"))
    parser.add_argument("--plot-interval", type=int, default=5)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--init-epochs", type=int, default=2000)
    parser.add_argument("--transport-epochs", type=int, default=1000)
    parser.add_argument("--sync-epochs", type=int, default=100)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--activation", choices=("tanh", "silu", "gelu"), default="silu")
    parser.add_argument("--training-quad-order", type=int, default=4)
    parser.add_argument("--fourier-levels", type=int, default=3)
    parser.add_argument("--lbfgs-steps", type=int, default=0)
    parser.add_argument("--head-ridge", type=float, default=1.0e-7)
    parser.add_argument("--range-penalty", type=float, default=1.0e-4)
    parser.add_argument("--mass-penalty", type=float, default=1.0e-3)
    parser.add_argument("--no-linear-head-fit", action="store_true")
    parser.add_argument(
        "--integrator", choices=("euler", "midpoint", "rk4"), default="rk4"
    )
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--float32", action="store_true")
    parser.add_argument(
        "--hard-zero-dirichlet",
        action="store_true",
        help="Enforce c_theta=0 on the whole square boundary (manufactured test only).",
    )
    parser.add_argument("--verbose-training", action="store_true")
    return parser.parse_args()


def dcm_main() -> None:
    args = parse_dcm_arguments()
    transport_cfg = TransportConfig(
        final_time=args.final_time,
        num_time_steps=args.steps,
        visualization_interval=args.plot_interval,
    )
    dcm_cfg = DeepCharacteristicConfig(
        hidden_layers=args.layers,
        hidden_width=args.width,
        learning_rate=args.learning_rate,
        activation=args.activation,
        training_quad_order=args.training_quad_order,
        neural_load_quad_order=args.training_quad_order,
        fourier_frequencies=tuple(2.0**k for k in range(args.fourier_levels)),
        lbfgs_max_iter=args.lbfgs_steps,
        head_ridge=args.head_ridge,
        range_penalty=args.range_penalty,
        mass_penalty=args.mass_penalty,
        use_linear_head_fit=not args.no_linear_head_fit,
        initial_sync_epochs=args.init_epochs,
        transport_epochs=args.transport_epochs,
        correction_sync_epochs=args.sync_epochs,
        characteristic_integrator=args.integrator,
        device=args.device,
        dtype="float32" if args.float32 else "float64",
        hard_zero_dirichlet=args.hard_zero_dirichlet,
        verbose_training=args.verbose_training,
    )
    solver = CoupledMVEMDCMVEMSolver(
        num_cells_per_direction=args.cells,
        transport_cfg=transport_cfg,
        dcm_cfg=dcm_cfg,
    )
    print(f"Sparse Darcy solver: {SOLVER_NAME}")
    print(f"DCM device: {solver.dcm.device}, dtype={dcm_cfg.dtype}")
    print(
        f"mesh={args.cells}x{args.cells}, dt={transport_cfg.dt:.6e}, "
        f"T={transport_cfg.final_time:.6e}, integrator={dcm_cfg.characteristic_integrator}"
    )
    result = solver.run(progress=True)
    outputs = solver.save_outputs(result, args.output_dir)
    final_error = result["history"][-1]
    print("\nFinal diagnostics")
    print(f"  velocity L2 error      = {result['darcy_errors']['velocity_l2']:.6e}")
    print(f"  pressure L2 error      = {result['darcy_errors']['pressure_l2']:.6e}")
    print(f"  concentration L2 error = {final_error['concentration_l2']:.6e}")
    print(f"  Darcy mass residual    = {result['darcy_solution']['mass_residual_l2']:.6e}")
    print(f"  final DCM loss         = {final_error['dcm_transport_loss']:.6e}")
    print(f"  final sync loss        = {final_error['dcm_sync_loss']:.6e}")
    print(f"  elapsed time [s]       = {result['elapsed_seconds']:.3f}")
    for name, path in outputs.items():
        print(f"  {name}: {path}")


if __name__ == "__main__":
    dcm_main()
