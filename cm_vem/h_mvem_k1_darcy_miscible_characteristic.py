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
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve as scipy_spsolve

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


if __name__ == "__main__":
    configuration = Config()
    convergence_results = convergence_study((9, 17, 33, 65, 129), configuration)
    output_dir = Path(__file__).resolve().parent
    save_results_csv(
        convergence_results, output_dir / "mvem_Kdiag_1_1000_convergence.csv"
    )
    plot_convergence(
        convergence_results, output_dir / "mvem_Kdiag_1_1000_convergence.png"
    )
