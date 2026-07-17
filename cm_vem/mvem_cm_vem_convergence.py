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

    @property
    def dt(self) -> float:
        if self.final_time <= 0.0:
            raise ValueError("final_time must be positive.")
        if self.num_time_steps < 1:
            raise ValueError("num_time_steps must be at least one.")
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
        np.savez_compressed(
            npz_path,
            vertex_coordinates=self.scalar.vertex_coordinates,
            concentration=np.asarray(result["concentration"]),
            pressure=np.asarray(darcy_solution["pressure"]),
            velocity_dofs=np.asarray(darcy_solution["velocity_dofs"]),
            cell_centers=self.darcy.cell_centers,
            dt=float(result["dt"]),
            final_time=self.transport_cfg.final_time,
        )

        figure_path = output_dir / f"{prefix}_final.png"
        self._plot_final_result(result, figure_path)
        return {
            "history_csv": history_path,
            "solution_npz": npz_path,
            "figure_png": figure_path,
        }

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


def _observed_order(
    previous_error: float,
    current_error: float,
    previous_h: float,
    current_h: float,
) -> float:
    """Return log(e_old/e_new)/log(h_old/h_new)."""
    if (
        previous_error <= 0.0
        or current_error <= 0.0
        or previous_h <= 0.0
        or current_h <= 0.0
        or np.isclose(previous_h, current_h)
    ):
        return np.nan
    return float(
        np.log(previous_error / current_error)
        / np.log(previous_h / current_h)
    )


def _plot_test3_convergence(
    rows: List[Dict[str, float]],
    filename: str | Path,
) -> None:
    """Save the log-log error plot for the fully coupled Test 3 study."""
    if len(rows) < 2:
        return

    h = np.asarray([row["h"] for row in rows], dtype=float)
    velocity_error = np.asarray(
        [row["velocity_l2"] for row in rows], dtype=float
    )
    pressure_error = np.asarray(
        [row["pressure_l2"] for row in rows], dtype=float
    )
    concentration_error = np.asarray(
        [row["concentration_l2"] for row in rows], dtype=float
    )

    # Anchor the theoretical reference lines at the finest-grid errors.
    reference_h2_velocity = velocity_error[-1] * (h / h[-1]) ** 2
    reference_h1_pressure = pressure_error[-1] * (h / h[-1])
    reference_h2_concentration = concentration_error[-1] * (h / h[-1]) ** 2

    fig, ax = plt.subplots(figsize=(8.0, 5.8))
    ax.loglog(h, velocity_error, "o-", label=r"$\|u-\Pi_Ku_h\|_{0}$")
    ax.loglog(h, pressure_error, "s-", label=r"$\|p-p_h\|_{0}$")
    ax.loglog(h, concentration_error, "^-", label=r"$\|c-c_h\|_{0}$")
    ax.loglog(h, reference_h2_velocity, "--", label=r"velocity $O(h^2)$")
    ax.loglog(h, reference_h1_pressure, ":", label=r"pressure $O(h)$")
    ax.loglog(
        h,
        reference_h2_concentration,
        "-.",
        label=r"concentration $O(h^2)$",
    )
    ax.set_xlabel("mesh size h")
    ax.set_ylabel("L2 error")
    ax.set_title("Test 3: fully coupled mVEM-CM-VEM convergence")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=200)
    plt.close(fig)


def _save_test3_markdown_summary(
    rows: List[Dict[str, float]],
    filename: str | Path,
    final_time: float,
    time_step_factor: float,
    time_step_power: float,
) -> None:
    """Write a compact Markdown table that can be copied into a report."""
    lines = [
        "# Test 3: fully coupled mVEM-CM-VEM convergence",
        "",
        f"- Final time: `T = {final_time:g}`",
        (
            "- Time-step rule: "
            f"`target_dt = {time_step_factor:g} * h^{time_step_power:g}`; "
            "the actual step is `dt = T / ceil(T / target_dt)`."
        ),
        "- Darcy discretization: k=1 mixed VEM.",
        "- Transport discretization: characteristic method + k=1 conforming VEM.",
        "",
        (
            "| cells | h | steps | dt | velocity L2 | order u | "
            "pressure L2 | order p | concentration L2 | order c | mass residual | CPU (s) |"
        ),
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        def fmt_order(value: float) -> str:
            return "--" if np.isnan(value) else f"{value:.4f}"

        lines.append(
            "| "
            f"{int(row['cells'])} | "
            f"{row['h']:.6e} | "
            f"{int(row['steps'])} | "
            f"{row['dt']:.6e} | "
            f"{row['velocity_l2']:.6e} | "
            f"{fmt_order(row['rate_u'])} | "
            f"{row['pressure_l2']:.6e} | "
            f"{fmt_order(row['rate_p'])} | "
            f"{row['concentration_l2']:.6e} | "
            f"{fmt_order(row['rate_c'])} | "
            f"{row['mass_residual_l2']:.3e} | "
            f"{row['elapsed_seconds']:.3f} |"
        )
    Path(filename).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_test3_coupled_convergence(
    cells_list: Iterable[int],
    final_time: float,
    time_step_factor: float,
    time_step_power: float,
    output_dir: str | Path,
    use_midpoint_backtracking: bool = False,
    scalar_stabilization: float = 1.0,
    scalar_quad_order: int = 4,
    characteristic_quad_order: int = 4,
    minimum_time_steps: int = 1,
    save_each_mesh_solution: bool = False,
    progress_each_mesh: bool = False,
    darcy_cfg: Config | None = None,
) -> List[Dict[str, float]]:
    """Run Test 3: the complete mVEM-CM-VEM coupled convergence study.

    The concentration scheme is first order in time and second order in space
    for the smooth manufactured problem.  Therefore the recommended setting is
    dt = C*h^2, implemented through the target time-step rule below, so that
    the temporal truncation error does not mask the spatial O(h^2) behavior.
    """
    cfg = Config() if darcy_cfg is None else darcy_cfg
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    meshes = [int(value) for value in cells_list]
    if len(meshes) < 2:
        raise ValueError("Test 3 needs at least two mesh levels.")
    if any(value < 2 for value in meshes):
        raise ValueError("Every cells_list entry must be at least 2.")
    if any(meshes[i] >= meshes[i + 1] for i in range(len(meshes) - 1)):
        raise ValueError("cells_list must be strictly increasing.")
    if final_time <= 0.0:
        raise ValueError("final_time must be positive.")
    if time_step_factor <= 0.0:
        raise ValueError("time_step_factor must be positive.")
    if time_step_power <= 0.0:
        raise ValueError("time_step_power must be positive.")
    if minimum_time_steps < 1:
        raise ValueError("minimum_time_steps must be at least one.")

    rows: List[Dict[str, float]] = []
    previous: Dict[str, float] | None = None

    print("\nTest 3: full mVEM-CM-VEM coupled convergence")
    print(
        f"time-step rule: target_dt = {time_step_factor:g} * "
        f"h^{time_step_power:g}, T = {final_time:g}"
    )
    print(f"Darcy sparse solver: {SOLVER_NAME}")
    print(
        f"{'cells':>7s} {'h':>11s} {'steps':>8s} {'dt':>11s} "
        f"{'velocity L2':>14s} {'ord_u':>8s} "
        f"{'pressure L2':>14s} {'ord_p':>8s} "
        f"{'concentration L2':>17s} {'ord_c':>8s} {'CPU[s]':>9s}"
    )
    print("-" * 137)

    for cells in meshes:
        h = cfg.L / cells
        target_dt = time_step_factor * h**time_step_power
        steps = max(
            int(minimum_time_steps),
            int(np.ceil(final_time / target_dt)),
        )
        transport_cfg = TransportConfig(
            final_time=final_time,
            num_time_steps=steps,
            scalar_stabilization=scalar_stabilization,
            scalar_quad_order=scalar_quad_order,
            characteristic_quad_order=characteristic_quad_order,
            use_midpoint_backtracking=use_midpoint_backtracking,
        )
        solver = CoupledMVEMCMVEMSolver(
            num_cells_per_direction=cells,
            darcy_cfg=cfg,
            transport_cfg=transport_cfg,
        )
        result = solver.run(progress=progress_each_mesh)
        final_error = result["history"][-1]
        darcy_errors = result["darcy_errors"]
        darcy_solution = result["darcy_solution"]

        row = {
            "cells": float(cells),
            "num_cells_total": float(cells * cells),
            "h": float(h),
            "steps": float(steps),
            "target_dt": float(target_dt),
            "dt": float(transport_cfg.dt),
            "velocity_l2": float(darcy_errors["velocity_l2"]),
            "velocity_relative": float(darcy_errors["velocity_relative"]),
            "pressure_l2": float(darcy_errors["pressure_l2"]),
            "pressure_relative": float(darcy_errors["pressure_relative"]),
            "concentration_l2": float(final_error["concentration_l2"]),
            "concentration_relative": float(
                final_error["concentration_relative"]
            ),
            "mass_residual_l2": float(darcy_solution["mass_residual_l2"]),
            "darcy_projection_condition": float(
                solver.darcy.local_projection_condition
            ),
            "scalar_projection_condition": float(
                solver.scalar.scalar_projection_condition
            ),
            "elapsed_seconds": float(result["elapsed_seconds"]),
        }

        if previous is None:
            row["rate_u"] = np.nan
            row["rate_p"] = np.nan
            row["rate_c"] = np.nan
        else:
            row["rate_u"] = _observed_order(
                previous["velocity_l2"],
                row["velocity_l2"],
                previous["h"],
                row["h"],
            )
            row["rate_p"] = _observed_order(
                previous["pressure_l2"],
                row["pressure_l2"],
                previous["h"],
                row["h"],
            )
            row["rate_c"] = _observed_order(
                previous["concentration_l2"],
                row["concentration_l2"],
                previous["h"],
                row["h"],
            )

        rows.append(row)
        previous = row

        def rate_text(value: float) -> str:
            return "--" if np.isnan(value) else f"{value:.3f}"

        print(
            f"{cells:7d} {h:11.4e} {steps:8d} {transport_cfg.dt:11.4e} "
            f"{row['velocity_l2']:14.6e} {rate_text(row['rate_u']):>8s} "
            f"{row['pressure_l2']:14.6e} {rate_text(row['rate_p']):>8s} "
            f"{row['concentration_l2']:17.6e} {rate_text(row['rate_c']):>8s} "
            f"{row['elapsed_seconds']:9.3f}"
        )

        if save_each_mesh_solution:
            mesh_dir = output_dir / f"mesh_{cells:04d}"
            solver.save_outputs(
                result,
                mesh_dir,
                prefix=f"test3_mesh_{cells:04d}",
            )

    columns = [
        "cells",
        "num_cells_total",
        "h",
        "steps",
        "target_dt",
        "dt",
        "velocity_l2",
        "rate_u",
        "velocity_relative",
        "pressure_l2",
        "rate_p",
        "pressure_relative",
        "concentration_l2",
        "rate_c",
        "concentration_relative",
        "mass_residual_l2",
        "darcy_projection_condition",
        "scalar_projection_condition",
        "elapsed_seconds",
    ]
    csv_path = output_dir / "test3_full_coupled_convergence.csv"
    data = np.asarray(
        [[float(row[column]) for column in columns] for row in rows],
        dtype=float,
    )
    np.savetxt(
        csv_path,
        data,
        delimiter=",",
        header=",".join(columns),
        comments="",
    )

    figure_path = output_dir / "test3_full_coupled_convergence.png"
    _plot_test3_convergence(rows, figure_path)

    markdown_path = output_dir / "test3_full_coupled_convergence.md"
    _save_test3_markdown_summary(
        rows,
        markdown_path,
        final_time,
        time_step_factor,
        time_step_power,
    )

    print("\nSaved Test 3 outputs")
    print(f"  CSV      : {csv_path}")
    print(f"  figure   : {figure_path}")
    print(f"  Markdown : {markdown_path}")
    return rows


# Backward-compatible wrapper retained for older calls.
def run_transport_convergence(
    cells_list: Iterable[int],
    final_time: float = 0.025,
    time_step_factor: float = 0.20,
    output_csv: str | Path | None = None,
) -> List[Dict[str, float]]:
    output_dir = (
        Path(output_csv).parent
        if output_csv is not None
        else Path("coupled_convergence_output")
    )
    rows = run_test3_coupled_convergence(
        cells_list=cells_list,
        final_time=final_time,
        time_step_factor=time_step_factor,
        time_step_power=2.0,
        output_dir=output_dir,
    )
    if output_csv is not None:
        generated = output_dir / "test3_full_coupled_convergence.csv"
        requested = Path(output_csv)
        if generated.resolve() != requested.resolve():
            requested.write_bytes(generated.read_bytes())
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
    """Run only Test 3 using the user parameters at the end of this file."""
    parameters = USER_PARAMETERS
    run_test3_coupled_convergence(
        cells_list=parameters["mesh_cells"],
        final_time=parameters["final_time"],
        time_step_factor=parameters["time_step_factor"],
        time_step_power=parameters["time_step_power"],
        output_dir=parameters["output_dir"],
        use_midpoint_backtracking=parameters["midpoint_backtracking"],
        scalar_stabilization=parameters["scalar_stabilization"],
        scalar_quad_order=parameters["scalar_quad_order"],
        characteristic_quad_order=parameters["characteristic_quad_order"],
        minimum_time_steps=parameters["minimum_time_steps"],
        save_each_mesh_solution=parameters["save_each_mesh_solution"],
        progress_each_mesh=parameters["progress_each_mesh"],
    )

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
# USER PARAMETERS: modify only this section for Test 3
# ======================================================================
USER_PARAMETERS = {
    # Spatial meshes.  Each value N means an N x N square mesh.
    # Keep the sequence strictly increasing.  Add more levels directly here,
    # for example: [4, 8, 12, 16, 24, 32].
    "mesh_cells": [4, 8, 16, 32, 64],

    # Final time of the coupled manufactured test.
    "final_time": 0.025,

    # Characteristic Euler stepping is first order in time.  To verify the
    # expected O(h^2) concentration spatial rate, use dt approximately C*h^2.
    # The code computes:
    #   target_dt = time_step_factor * h**time_step_power
    #   steps     = ceil(final_time / target_dt)
    #   actual_dt = final_time / steps
    "time_step_factor": 0.20,
    "time_step_power": 2.0,
    "minimum_time_steps": 1,

    # False reproduces the first-order characteristic foot used in the paper:
    # x_bar = x - dt*u_h/phi.
    # True uses the optional midpoint tracing implemented in this program.
    "midpoint_backtracking": False,

    # Scalar VEM and characteristic quadrature parameters.
    "scalar_stabilization": 1.0,
    "scalar_quad_order": 4,
    "characteristic_quad_order": 4,

    # Output directory.  The program always writes a CSV table, a log-log
    # convergence figure and a Markdown table here.
    "output_dir": "test3_coupled_convergence_output",

    # Save the full solution/history/figure for every mesh level.  This can
    # consume substantial disk space, so the default is False.
    "save_each_mesh_solution": False,

    # Print time-step progress inside every mesh solve.  False gives a compact
    # convergence table only.
    "progress_each_mesh": False,
}


if __name__ == "__main__":
    main()
