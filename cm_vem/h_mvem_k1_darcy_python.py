"""
k=1 混合虚拟元法（mVEM）求解二维 Darcy 方程。

模型（沿用原 Python 算例）：
    u + lambda * grad(p) = f       in Omega
    div(u) = 0                     in Omega
    u · n = 0                      on boundary(Omega)

其中 Omega=[0,L]^2，lambda=kappa/mu。制造解为
    p  = sin(pi*x) sin(pi*y),
    ux = sin(pi*x) cos(pi*y),
    uy = -cos(pi*x) sin(pi*y).

离散空间：
    - 每条边两个法向矩自由度；
    - 每个单元一个旋度自由度；
    - 每个单元一个常压力自由度。

与原 MATLAB 程序相比，本程序将局部多项式投影从
    grad(P2)（维数 5）
补全为
    [P1]^2 = grad(P2) + span{(eta,-xi)}（维数 6）。
这是必要的，因为本制造解的速度旋度不为零。若只保留 MATLAB 代码中的
5 个梯度型基函数，则该算例的速度真实 L2 误差只能表现为一阶。

理论/数值预期：
    ||u-u_h^Pi||_L2 = O(h^2),
    ||p-p_h||_L2    = O(h).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import spsolve as scipy_spsolve


# -----------------------------------------------------------------------------
# 稀疏线性求解器
# -----------------------------------------------------------------------------
try:
    import pypardiso

    def sparse_solve(matrix, rhs):
        return pypardiso.spsolve(matrix, rhs)

    SOLVER_NAME = "pardiso"
except ImportError:

    def sparse_solve(matrix, rhs):
        return scipy_spsolve(matrix, rhs)

    SOLVER_NAME = "superlu"


# -----------------------------------------------------------------------------
# 配置、精确解和制造右端项
# -----------------------------------------------------------------------------
@dataclass(frozen=True)
class Config:
    L: float = 2.0
    kappa: float = 1.0
    mu: float = 1.0
    stabilization_scale: float = 1.0
    geometry_quad_order: int = 5
    rhs_quad_order: int = 6
    boundary_quad_order: int = 8
    error_quad_order: int = 7

    @property
    def mobility(self) -> float:
        if self.kappa <= 0.0 or self.mu <= 0.0:
            raise ValueError("kappa 和 mu 必须为正数。")
        return self.kappa / self.mu


def exact_pressure(x, y):
    x = np.asarray(x)
    y = np.asarray(y)
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def exact_velocity(x, y):
    """返回最后一维长度为 2 的速度数组。"""
    x = np.asarray(x)
    y = np.asarray(y)
    ux = np.sin(np.pi * x) * np.cos(np.pi * y)
    uy = -np.cos(np.pi * x) * np.sin(np.pi * y)
    return np.stack((ux, uy), axis=-1)


def forcing(x, y, cfg: Config):
    """由 u + lambda*grad(p)=f 得到制造体力。"""
    velocity = exact_velocity(x, y)
    grad_px = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
    grad_py = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
    grad_p = np.stack((grad_px, grad_py), axis=-1)
    return velocity + cfg.mobility * grad_p


def divergence_source(x, y):
    """制造解满足 div(u)=0。"""
    shape = np.broadcast(np.asarray(x), np.asarray(y)).shape
    return np.zeros(shape, dtype=float)


def gauss_legendre(order: int) -> Tuple[np.ndarray, np.ndarray]:
    if order < 1:
        raise ValueError("Gauss 积分阶数必须至少为 1。")
    return np.polynomial.legendre.leggauss(order)


# -----------------------------------------------------------------------------
# k=1 mixed VEM 求解器
# -----------------------------------------------------------------------------
class MixedDarcyVEMK1:
    """
    结构化正方形网格上的 k=1 mixed VEM。

    全局速度自由度顺序：
        0 ... NE-1               每条边的零阶法向矩
        NE ... 2*NE-1            每条边的一阶法向矩
        2*NE ... 2*NE+NT-1       每个单元的旋度矩

    压力：每个单元一个常数。
    """

    NUM_LOCAL_EDGES = 4
    NUM_LOCAL_VELOCITY_DOFS = 9
    NUM_VECTOR_POLYNOMIALS = 6

    def __init__(self, cfg: Config, num_nodes: int):
        if num_nodes < 3:
            raise ValueError("num_nodes 必须至少为 3。")

        self.cfg = cfg
        self.num_nodes = int(num_nodes)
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
        ) = self._build_local_mvem_matrices()

    # ------------------------------------------------------------------
    # 网格拓扑
    # ------------------------------------------------------------------
    def cell_id(self, i: int, j: int) -> int:
        return i * self.ny + j

    def vertical_edge_id(self, i: int, j: int) -> int:
        """竖边统一从下向上定向。"""
        return i * self.ny + j

    def horizontal_edge_id(self, i: int, j: int) -> int:
        """横边统一从左向右定向。"""
        return self.num_vertical_edges + i * (self.ny + 1) + j

    def _build_mesh_topology(self) -> None:
        self.num_vertical_edges = (self.nx + 1) * self.ny
        self.num_horizontal_edges = self.nx * (self.ny + 1)
        self.num_edges = self.num_vertical_edges + self.num_horizontal_edges

        self.cell_edges = np.empty((self.num_cells, 4), dtype=np.int64)
        self.cell_edge_signs = np.empty((self.num_cells, 4), dtype=float)
        self.cell_centers = np.empty((self.num_cells, 2), dtype=float)
        self.cell_vertices = np.empty((self.num_cells, 4, 2), dtype=float)

        # 局部顶点和边均按逆时针排列：下、右、上、左。
        # 全局边方向与局部方向一致时第一法向矩符号为 +1；反向时为 -1。
        local_signs = np.array([1.0, 1.0, -1.0, -1.0])

        for i in range(self.nx):
            for j in range(self.ny):
                c = self.cell_id(i, j)
                x0, x1 = i * self.h, (i + 1) * self.h
                y0, y1 = j * self.h, (j + 1) * self.h

                self.cell_vertices[c] = np.array(
                    [[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=float
                )
                self.cell_centers[c] = (0.5 * (x0 + x1), 0.5 * (y0 + y1))
                self.cell_edges[c] = np.array(
                    [
                        self.horizontal_edge_id(i, j),
                        self.vertical_edge_id(i + 1, j),
                        self.horizontal_edge_id(i, j + 1),
                        self.vertical_edge_id(i, j),
                    ],
                    dtype=np.int64,
                )
                self.cell_edge_signs[c] = local_signs

        # 全局有向边端点。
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
    # 局部多项式
    # ------------------------------------------------------------------
    @staticmethod
    def _scaled_monomials(x: float, y: float, xk: float, yk: float, hk: float):
        xi = (x - xk) / hk
        eta = (y - yk) / hk
        return np.array([xi, eta, xi * xi, xi * eta, eta * eta], dtype=float)

    @staticmethod
    def _vector_polynomial_basis(
        x: float, y: float, xk: float, yk: float, hk: float
    ) -> np.ndarray:
        """
        [P1]^2 的 6 个缩放基函数。

        前 5 个是 grad(hK*m2),...,grad(hK*m6)：
            (1,0), (0,1), (2xi,0), (eta,xi), (0,2eta)
        第 6 个是旋转补空间基：
            (eta,-xi)
        """
        xi = (x - xk) / hk
        eta = (y - yk) / hk
        return np.array(
            [
                [1.0, 0.0, 2.0 * xi, eta, 0.0, eta],
                [0.0, 1.0, 0.0, xi, 2.0 * eta, -xi],
            ],
            dtype=float,
        )

    # ------------------------------------------------------------------
    # 局部 VEM 投影和矩阵
    # ------------------------------------------------------------------
    def _build_local_mvem_matrices(self):
        vertices = self.cell_vertices[0]
        xk, yk = self.cell_centers[0]
        hk = self.cell_diameter
        area = self.cell_area
        ndof = self.NUM_LOCAL_VELOCITY_DOFS
        npoly = self.NUM_VECTOR_POLYNOMIALS

        next_vertex = np.roll(np.arange(4), -1)
        x = vertices[:, 0]
        y = vertices[:, 1]
        edge_midpoints = 0.5 * (vertices + vertices[next_vertex])

        # Ne = |e| n_out，Te = |e| t_ccw。
        normals_scaled = np.column_stack(
            (y[next_vertex] - y, x - x[next_vertex])
        )
        tangents_scaled = np.column_stack(
            (-normals_scaled[:, 1], normals_scaled[:, 0])
        )

        # D[i,a] = 第 i 个局部自由度作用于第 a 个向量多项式。
        D = np.zeros((ndof, npoly), dtype=float)
        for edge in range(4):
            a = edge
            b = next_vertex[edge]
            qa = self._vector_polynomial_basis(x[a], y[a], xk, yk, hk)
            qb = self._vector_polynomial_basis(x[b], y[b], xk, yk, hk)

            # 零阶法向矩：int_e q·n ds。
            D[edge] = 0.5 * normals_scaled[edge] @ (qa + qb)

            # 一阶法向矩：int_e q·n * ((s-s_mid)/h_e) ds。
            D[4 + edge] = (
                normals_scaled[edge] @ (qb - qa)
            ) / 12.0

            # 单元旋度自由度：int_K rot(q) dx = int_boundary q·t ds。
            D[8] += 0.5 * tangents_scaled[edge] @ (qa + qb)

        # 前 5 个投影方程通过分部积分计算：
        # (grad(hK*m),v) = -hK*(m,div v) + hK*int_boundary m v·n.
        points, weights = gauss_legendre(self.cfg.geometry_quad_order)
        jacobian = 0.25 * self.h**2

        integrated_monomials = np.zeros(5, dtype=float)
        polynomial_gram = np.zeros((npoly, npoly), dtype=float)

        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                weight = wx * wy * jacobian
                integrated_monomials += weight * self._scaled_monomials(
                    xq, yq, xk, yk, hk
                )
                q = self._vector_polynomial_basis(xq, yq, xk, yk, hk)
                polynomial_gram += weight * (q.T @ q)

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

        boundary_term = np.zeros((5, ndof), dtype=float)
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

        gradient_moment_matrix = hk * (-interior_term + boundary_term)

        # 6×9 投影约束矩阵：前五行是梯度矩，最后一行是缩放旋度矩。
        # 乘 hk 仅用于改善条件数，不改变投影结果。
        projector_rhs = np.zeros((npoly, ndof), dtype=float)
        projector_rhs[:5] = gradient_moment_matrix
        projector_rhs[5, 8] = hk

        projector_system = projector_rhs @ D
        projector_condition = np.linalg.cond(projector_system)
        if not np.isfinite(projector_condition) or projector_condition > 1.0e10:
            raise RuntimeError(
                f"局部投影矩阵病态，条件数={projector_condition:.3e}。"
            )

        # 系数投影：coefficients = local_projector @ local_dofs。
        local_projector = np.linalg.solve(projector_system, projector_rhs)
        dof_projector = D @ local_projector

        # 一致性项使用完整 [P1]^2 多项式 Gram 矩阵。
        consistency = local_projector.T @ polynomial_gram @ local_projector

        # 与 MATLAB 代码中的 norm(K_inv,'fro') 对应；当前速度质量项系数为 I。
        stabilization_weight = (
            self.cfg.stabilization_scale * np.sqrt(2.0)
        )
        kernel = np.eye(ndof) - dof_projector
        local_A = consistency + stabilization_weight * (kernel.T @ kernel)
        local_A = 0.5 * (local_A + local_A.T)

        # int_K div(phi_i) dx。只有每条边的零阶外向法向矩有贡献。
        local_divergence = np.zeros(ndof, dtype=float)
        local_divergence[:4] = 1.0

        reproduction_error = np.linalg.norm(local_projector @ D - np.eye(npoly))
        if reproduction_error > 1.0e-10:
            raise RuntimeError(
                f"局部 P1 多项式再现失败，误差={reproduction_error:.3e}。"
            )

        return D, local_projector, local_A, local_divergence

    # ------------------------------------------------------------------
    # 单元积分和全局组装
    # ------------------------------------------------------------------
    def _local_force_vector(self, cell: int) -> np.ndarray:
        xk, yk = self.cell_centers[cell]
        hk = self.cell_diameter
        points, weights = gauss_legendre(self.cfg.rhs_quad_order)
        jacobian = 0.25 * self.h**2
        force_moments = np.zeros(self.NUM_VECTOR_POLYNOMIALS, dtype=float)

        for xi_q, wx in zip(points, weights):
            xq = xk + 0.5 * self.h * xi_q
            for eta_q, wy in zip(points, weights):
                yq = yk + 0.5 * self.h * eta_q
                weight = wx * wy * jacobian
                q = self._vector_polynomial_basis(xq, yq, xk, yk, hk)
                force_moments += weight * (q.T @ forcing(xq, yq, self.cfg))

        # (f,Pi phi_i) = sum_a projector[a,i]*(f,q_a)。
        return self.local_projector.T @ force_moments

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
                    wx
                    * wy
                    * jacobian
                    * float(divergence_source(xq, yq))
                )
        return value

    def assemble(self):
        ndof = self.NUM_LOCAL_VELOCITY_DOFS
        entries_per_cell = ndof * ndof

        rows_A = np.empty(self.num_cells * entries_per_cell, dtype=np.int64)
        cols_A = np.empty_like(rows_A)
        vals_A = np.empty(self.num_cells * entries_per_cell, dtype=float)

        rows_C = np.empty(self.num_cells * ndof, dtype=np.int64)
        cols_C = np.empty_like(rows_C)
        vals_C = np.empty(self.num_cells * ndof, dtype=float)

        force_rhs = np.zeros(self.num_velocity_dofs, dtype=float)
        divergence_rhs = np.zeros(self.num_cells, dtype=float)

        for cell in range(self.num_cells):
            edges = self.cell_edges[cell]
            local_to_global = np.concatenate(
                (
                    edges,
                    self.num_edges + edges,
                    np.array([2 * self.num_edges + cell], dtype=np.int64),
                )
            )

            # 第一边矩在局部/全局边反向时变号；第二边矩反向两次，符号不变。
            signs = np.concatenate(
                (self.cell_edge_signs[cell], np.ones(5, dtype=float))
            )

            signed_A = signs[:, None] * self.local_A * signs[None, :]
            signed_divergence = self.local_divergence * signs
            signed_force = signs * self._local_force_vector(cell)

            a_slice = slice(
                cell * entries_per_cell, (cell + 1) * entries_per_cell
            )
            rows_A[a_slice] = np.repeat(local_to_global, ndof)
            cols_A[a_slice] = np.tile(local_to_global, ndof)
            vals_A[a_slice] = signed_A.ravel()

            c_slice = slice(cell * ndof, (cell + 1) * ndof)
            rows_C[c_slice] = cell
            cols_C[c_slice] = local_to_global
            vals_C[c_slice] = signed_divergence

            np.add.at(force_rhs, local_to_global, signed_force)
            divergence_rhs[cell] = self._local_divergence_rhs(cell)

        A = coo_matrix(
            (vals_A, (rows_A, cols_A)),
            shape=(self.num_velocity_dofs, self.num_velocity_dofs),
        ).tocsr()
        C = coo_matrix(
            (vals_C, (rows_C, cols_C)),
            shape=(self.num_cells, self.num_velocity_dofs),
        ).tocsr()

        return A, C, force_rhs, divergence_rhs

    # ------------------------------------------------------------------
    # 边界法向矩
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
                raise RuntimeError("检测到零长度边。")

            # 全局有向边的顺时针法向乘边长。
            normal_scaled = np.array([tangent[1], -tangent[0]])
            dof0 = 0.0
            dof1 = 0.0

            for t, weight in zip(points, weights):
                point = 0.5 * ((1.0 - t) * z0 + (1.0 + t) * z1)
                velocity = exact_velocity(point[0], point[1])
                velocity_dot_normal_scaled = float(velocity @ normal_scaled)

                # ds 映射给出 1/2；一阶基为 (s-s_mid)/h_e=t/2。
                dof0 += 0.5 * weight * velocity_dot_normal_scaled
                dof1 += 0.25 * weight * t * velocity_dot_normal_scaled

            values[edge] = dof0
            values[self.num_edges + edge] = dof1

        values[np.abs(values) < 1.0e-14] = 0.0
        return values

    # ------------------------------------------------------------------
    # 求解
    # ------------------------------------------------------------------
    def solve(self) -> Dict[str, np.ndarray | float]:
        A, C, force_rhs, divergence_rhs = self.assemble()
        boundary_values = self._boundary_velocity_values()

        boundary_velocity_dofs = np.concatenate(
            (self.boundary_edges, self.num_edges + self.boundary_edges)
        )
        is_boundary = np.zeros(self.num_velocity_dofs, dtype=bool)
        is_boundary[boundary_velocity_dofs] = True
        free_velocity_dofs = np.flatnonzero(~is_boundary)

        prescribed = boundary_values[boundary_velocity_dofs]
        A_free = A[free_velocity_dofs][:, free_velocity_dofs].tocsr()
        A_free_boundary = A[free_velocity_dofs][:, boundary_velocity_dofs]
        C_free = C[:, free_velocity_dofs].tocsr()
        C_boundary = C[:, boundary_velocity_dofs]

        rhs_velocity = (
            force_rhs[free_velocity_dofs] - A_free_boundary @ prescribed
        )
        rhs_divergence = divergence_rhs - C_boundary @ prescribed

        # 为保持对称形式，将 div 方程乘以 mobility。
        C_scaled = self.cfg.mobility * C_free
        rhs_divergence_scaled = self.cfg.mobility * rhs_divergence

        zero_pressure = csr_matrix((self.num_cells, self.num_cells), dtype=float)
        pressure_mean_column = csr_matrix(
            np.full((self.num_cells, 1), self.cell_area, dtype=float)
        )
        zero_scalar = csr_matrix((1, 1), dtype=float)

        # 内部压力变量 p_tilde=-p，从而系统与 MATLAB 的正 B 块约定一致。
        system = bmat(
            [
                [A_free, C_scaled.T, None],
                [C_scaled, zero_pressure, pressure_mean_column],
                [None, pressure_mean_column.T, zero_scalar],
            ],
            format="csr",
        )
        rhs = np.concatenate(
            (rhs_velocity, rhs_divergence_scaled, np.zeros(1, dtype=float))
        )

        solution = sparse_solve(system, rhs)
        if not np.all(np.isfinite(solution)):
            raise RuntimeError("线性系统求解失败：结果包含 NaN 或 Inf。")

        num_free = free_velocity_dofs.size
        velocity_dofs = boundary_values.copy()
        velocity_dofs[free_velocity_dofs] = solution[:num_free]

        pressure_tilde = solution[num_free : num_free + self.num_cells]
        pressure = -pressure_tilde.copy()
        pressure -= np.sum(self.cell_area * pressure) / (
            self.num_cells * self.cell_area
        )

        return {
            "velocity_dofs": velocity_dofs,
            "pressure": pressure,
            "free_velocity_dofs": free_velocity_dofs,
            "h": self.h,
            "cell_centers": self.cell_centers,
        }

    # ------------------------------------------------------------------
    # 速度多项式重构与真实 L2 误差
    # ------------------------------------------------------------------
    def local_velocity_coefficients(
        self, velocity_dofs: np.ndarray, cell: int
    ) -> np.ndarray:
        edges = self.cell_edges[cell]
        local_to_global = np.concatenate(
            (
                edges,
                self.num_edges + edges,
                np.array([2 * self.num_edges + cell], dtype=np.int64),
            )
        )
        signs = np.concatenate(
            (self.cell_edge_signs[cell], np.ones(5, dtype=float))
        )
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

                    q = self._vector_polynomial_basis(
                        xq, yq, xk, yk, self.cell_diameter
                    )
                    velocity_h = q @ coefficients
                    velocity_ex = exact_velocity(xq, yq)
                    pressure_ex = float(exact_pressure(xq, yq))

                    velocity_error_sq += weight * np.dot(
                        velocity_h - velocity_ex, velocity_h - velocity_ex
                    )
                    pressure_error_sq += weight * (
                        pressure[cell] - pressure_ex
                    ) ** 2
                    velocity_exact_sq += weight * np.dot(
                        velocity_ex, velocity_ex
                    )
                    pressure_exact_sq += weight * pressure_ex**2

        velocity_error = np.sqrt(velocity_error_sq)
        pressure_error = np.sqrt(pressure_error_sq)
        velocity_relative = velocity_error / np.sqrt(velocity_exact_sq)
        pressure_relative = pressure_error / np.sqrt(pressure_exact_sq)

        return {
            "velocity_l2": velocity_error,
            "pressure_l2": pressure_error,
            "velocity_relative": velocity_relative,
            "pressure_relative": pressure_relative,
        }

    def projected_velocity_at_cell_centers(
        self, solution: Dict[str, np.ndarray | float]
    ) -> np.ndarray:
        velocity_dofs = np.asarray(solution["velocity_dofs"])
        values = np.empty((self.num_cells, 2), dtype=float)
        for cell in range(self.num_cells):
            xk, yk = self.cell_centers[cell]
            coefficients = self.local_velocity_coefficients(velocity_dofs, cell)
            q = self._vector_polynomial_basis(
                xk, yk, xk, yk, self.cell_diameter
            )
            values[cell] = q @ coefficients
        return values


# -----------------------------------------------------------------------------
# 收敛实验和绘图
# -----------------------------------------------------------------------------
def convergence_study(
    num_nodes_list: Iterable[int] = (9, 17, 33, 65, 129),
    cfg: Config | None = None,
):
    cfg = Config() if cfg is None else cfg
    results: List[Dict[str, float]] = []

    print(f"稀疏求解器: {SOLVER_NAME}")
    print(
        f"{'nodes':>7s} {'cells':>9s} {'h':>11s} "
        f"{'||u-u_h||':>14s} {'rate_u':>9s} "
        f"{'||p-p_h||':>14s} {'rate_p':>9s}"
    )
    print("-" * 82)

    previous = None
    for num_nodes in num_nodes_list:
        solver = MixedDarcyVEMK1(cfg, int(num_nodes))
        solution = solver.solve()
        errors = solver.compute_errors(solution)

        row = {
            "num_nodes": float(num_nodes),
            "num_cells": float(solver.num_cells),
            "h": solver.h,
            **errors,
        }

        if previous is None:
            rate_u = np.nan
            rate_p = np.nan
        else:
            rate_u = np.log(
                previous["velocity_l2"] / row["velocity_l2"]
            ) / np.log(previous["h"] / row["h"])
            rate_p = np.log(
                previous["pressure_l2"] / row["pressure_l2"]
            ) / np.log(previous["h"] / row["h"])

        row["rate_u"] = rate_u
        row["rate_p"] = rate_p
        results.append(row)

        rate_u_text = "--" if np.isnan(rate_u) else f"{rate_u:9.3f}"
        rate_p_text = "--" if np.isnan(rate_p) else f"{rate_p:9.3f}"
        print(
            f"{num_nodes:7d} {solver.num_cells:9d} {solver.h:11.4e} "
            f"{errors['velocity_l2']:14.6e} {rate_u_text:>9s} "
            f"{errors['pressure_l2']:14.6e} {rate_p_text:>9s}"
        )
        previous = row

    return results


def plot_convergence(results, filename: str = "mvem_k1_convergence.png") -> None:
    h = np.array([row["h"] for row in results])
    velocity_error = np.array([row["velocity_l2"] for row in results])
    pressure_error = np.array([row["pressure_l2"] for row in results])

    reference_u = velocity_error[-1] * (h / h[-1]) ** 2
    reference_p = pressure_error[-1] * (h / h[-1])

    fig, ax = plt.subplots(figsize=(7.2, 5.2))
    ax.loglog(h, velocity_error, "o-", label=r"$\|u-u_h^\Pi\|_{0}$")
    ax.loglog(h, pressure_error, "s-", label=r"$\|p-p_h\|_{0}$")
    ax.loglog(h, reference_u, "--", label=r"$O(h^2)$")
    ax.loglog(h, reference_p, ":", label=r"$O(h)$")
    ax.set_xlabel("h")
    ax.set_ylabel("L2 error")
    ax.set_title("k=1 mixed VEM for Darcy equation")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(filename, dpi=160)
    plt.show()


if __name__ == "__main__":
    configuration = Config()
    convergence_results = convergence_study((9, 17, 33, 65, 129), configuration)
    plot_convergence(convergence_results)
