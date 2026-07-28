"""
DCM (Deep Characteristic Method) + mixed VEM Darcy + scalar VEM concentration
with MMS (Method of Manufactured Solutions) exact solution.

PDE system (MMS):
  Darcy:   u + (K/μ)∇p = f        (body force f = (f_u, f_v))
           ∇·u = 0                 (divergence-free)
  Transport: ∂c/∂t + u·∇c - D∇²c = S(t,x,y)   (MMS source)

Exact solutions:
  p(x,y)   = sin(πx)·sin(πy)
  u(x,y)   = sin(πx)·cos(πy)
  v(x,y)   = -cos(πx)·sin(πy)
  c(t,x,y) = exp(-t)·cos(πx)·cos(πy) + 2.0

Domain: [0, L]², L = 2.0
BCs: no-flux (u·n = 0, ∇c·n = 0) — consistent with exact solutions.

Method:
  - Mixed VEM (lowest-order) for Darcy flow
  - VEM + characteristic method (RK4) for concentration transport
  - MLP neural network (PyTorch, Adam) to represent concentration field
  - Neural synchronization after each time step

Based on dcm_mvem_vem_mlp.py, with mathematical model from dcm_fem_multi_pinn_adptive.py

Dependencies: numpy, scipy, matplotlib, torch, fealpy.
"""

from __future__ import annotations

import os
import copy
import math
import time
from dataclasses import dataclass
from typing import Callable, Optional, Dict, List, Tuple

import numpy as np
from scipy.sparse import lil_matrix, csr_matrix, coo_matrix, bmat
from scipy.sparse.linalg import spsolve as _spsolve_fallback

# Prefer PARDISO (Intel MKL) over SuperLU for large sparse solves — 2-5x faster
try:
    import pypardiso
    _SPARSE_SOLVER = "pardiso"
    def _spsolve(A, b):
        return pypardiso.spsolve(A, b)
except ImportError:
    _SPARSE_SOLVER = "superlu"
    def _spsolve(A, b):
        return _spsolve_fallback(A, b)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover
    def tqdm(iterable=None, **kwargs):
        return iterable if iterable is not None else []

import torch
import torch.nn as nn

try:
    from fealpy.mesh import QuadrangleMesh, PolygonMesh
    from fealpy.functionspace import ConformingScalarVESpace2d
    from fealpy.vem import LinearForm, ScalarSourceIntegrator
    _FEALPY_AVAILABLE = True
except ImportError:  # Darcy-only convergence tests do not require FEALPy
    QuadrangleMesh = PolygonMesh = ConformingScalarVESpace2d = None
    LinearForm = ScalarSourceIntegrator = None
    _FEALPY_AVAILABLE = False

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"  # Avoid MKL duplicate lib error on macOS
# ============================================================
# 1. Configuration
# ============================================================
@dataclass
class Config:
    """Master configuration for DCM-MLP MMS simulation."""

    # --- Domain ---
    L: float = 2.0

    # --- Mesh (h = L/(N-1)) ---
    N: int = 128

    # --- Time ---
    T_end: float = 1.0
    dt: float = 2e-3

    # --- Physical parameters (MMS) ---
    phi: float = 1.0              # porosity (φ=1 for MMS PDE)
    kappa_x: float = 1.0          # permeability x-direction
    kappa_y: float = 1.0          # permeability y-direction
    mu: float = 1.0               # fluid viscosity (constant)
    D: float = 0.005              # molecular diffusion coefficient

    # --- MLP parameters ---
    mlp_hidden_width: int = 128
    mlp_depth: int = 4
    mlp_activation: str = "tanh"
    mlp_lr: float = 5e-4
    mlp_epochs_init: int = 60000
    mlp_epochs_adv: int = 25000
    mlp_epochs_sync: int = 800
    mlp_predict_batch: int = 32768

    # --- Ablation switches ---
    sync_enabled: bool = True     # Neural synchronization on/off
    use_rk4: bool = True          # RK4 vs first-order Euler for characteristics

    # --- VEM parameters ---
    vem_order: int = 1
    vem_quad_order: int = 4
    mass_stab_scale: float = 1.0

    # --- Mixed VEM Darcy parameters ---
    mvem_stab_scale: float = 1.0
    mvem_source_quad_order: int = 6

    # --- Output ---
    vis_every: int = 500
    error_every: int = 20
    save_figures: bool = True
    output_dir: str = "outputs/mms_default"
    figure_dpi: int = 120

    # --- Reproducibility ---
    seed: int = 42


# ============================================================
# 2. Exact solutions and MMS source functions
# ============================================================
def exact_p(x, y):
    """Exact pressure: p(x,y) = sin(πx) sin(πy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.sin(np.pi * x) * np.sin(np.pi * y)


def exact_u(x, y):
    """Exact x-velocity: u(x,y) = sin(πx) cos(πy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.sin(np.pi * x) * np.cos(np.pi * y)


def exact_v(x, y):
    """Exact y-velocity: v(x,y) = -cos(πx) sin(πy)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return -np.cos(np.pi * x) * np.sin(np.pi * y)


def exact_c(t, x, y):
    """Exact concentration: c(t,x,y) = exp(-t) cos(πx) cos(πy) + 2.0."""
    t_val = float(t)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y) + 2.0


def source_f_u(x, y, cfg: Config):
    """MMS body force for u-equation: f_u = u + (κ_x/μ) ∂p/∂x."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (exact_u(x, y)
            + (cfg.kappa_x / cfg.mu) * np.pi * np.cos(np.pi * x) * np.sin(np.pi * y))


def source_f_v(x, y, cfg: Config):
    """MMS body force for v-equation: f_v = v + (κ_y/μ) ∂p/∂y."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return (exact_v(x, y)
            + (cfg.kappa_y / cfg.mu) * np.pi * np.sin(np.pi * x) * np.cos(np.pi * y))


def source_g(x, y):
    """Mass source: g = ∇·u = 0 (divergence-free)."""
    return np.zeros_like(np.asarray(x, dtype=float))


def source_S(t, x, y, cfg: Config):
    """MMS source for concentration equation: S = c_t + u·∇c - D∇²c."""
    t_val = float(t)
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    c_t = -np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y)
    c_x = -np.pi * np.exp(-t_val) * np.sin(np.pi * x) * np.cos(np.pi * y)
    c_y = -np.pi * np.exp(-t_val) * np.cos(np.pi * x) * np.sin(np.pi * y)
    c_xx = -np.pi**2 * np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y)
    c_yy = -np.pi**2 * np.exp(-t_val) * np.cos(np.pi * x) * np.cos(np.pi * y)

    u_val = exact_u(x, y)
    v_val = exact_v(x, y)

    return c_t + u_val * c_x + v_val * c_y - cfg.D * (c_xx + c_yy)


# ============================================================
# 3. Mesh helpers
# ============================================================
def make_polygon_mesh_from_box(box, nx: int, ny: int):
    quad_mesh = QuadrangleMesh.from_box(box=box, nx=nx, ny=ny)
    return PolygonMesh.from_mesh(quad_mesh)


def to_numpy(a):
    if isinstance(a, np.ndarray):
        return a
    if hasattr(a, "detach") and callable(getattr(a, "detach")):
        try:
            return a.detach().cpu().numpy()
        except Exception:
            pass
    try:
        return np.asarray(a)
    except Exception:
        return np.array(a)


def get_cell_to_dof(space):
    try:
        c2d, loc = space.cell_to_dof()
    except Exception:
        c2d, loc = space.cell2dof, space.cell2dofLocation
    return to_numpy(c2d).astype(np.int64), to_numpy(loc).astype(np.int64)


def split_cell_dofs(space):
    c2d, loc = get_cell_to_dof(space)
    return np.split(c2d, loc[1:-1])


def get_mesh_nodes(mesh):
    try:
        return to_numpy(mesh.entity("node"))
    except Exception:
        return to_numpy(mesh.node)


def get_cell_measures(mesh, space=None):
    if space is not None and hasattr(space, "cellmeasure"):
        return to_numpy(space.cellmeasure).astype(float)
    try:
        return to_numpy(mesh.entity_measure("cell")).astype(float)
    except Exception as exc:
        raise RuntimeError("Cannot get cell measures from the FEALPy mesh.") from exc


def get_cell_barycenters(mesh):
    try:
        return to_numpy(mesh.entity_barycenter("cell")).astype(float)
    except Exception:
        nodes = get_mesh_nodes(mesh)
        try:
            cell, loc = mesh.entity("cell")
            cell = to_numpy(cell).astype(np.int64)
            loc = to_numpy(loc).astype(np.int64)
            cells = np.split(cell, loc[1:-1])
            return np.array([nodes[c].mean(axis=0) for c in cells])
        except Exception as exc:
            raise RuntimeError("Cannot compute cell barycenters.") from exc


def dof_points(space):
    if hasattr(space, "interpolation_points"):
        return to_numpy(space.interpolation_points()).astype(float)
    return get_mesh_nodes(space.mesh).astype(float)


def grid_values_from_points(points, values, N: int, L: float):
    points = np.asarray(points)
    values = np.asarray(values).reshape(-1)
    grid = np.zeros((N, N), dtype=float)
    xs = np.linspace(0.0, L, N)
    ys = np.linspace(0.0, L, N)
    for k, (px, py) in enumerate(points):
        i = int(np.argmin(np.abs(xs - px)))
        j = int(np.argmin(np.abs(ys - py)))
        grid[i, j] = values[k]
    return grid


def sample_grid_bilinear(field, points, L: float):
    field = np.asarray(field)
    points = np.asarray(points, dtype=float)
    original_shape = points.shape[:-1]
    pts = points.reshape(-1, 2)
    N0, N1 = field.shape
    assert N0 == N1, "Only square grids are supported."
    Ng = N0
    hx = L / (Ng - 1)
    xp = np.clip(pts[:, 0], 0.0, L) / hx
    yp = np.clip(pts[:, 1], 0.0, L) / hx
    i0 = np.floor(xp).astype(int)
    j0 = np.floor(yp).astype(int)
    i0 = np.clip(i0, 0, Ng - 2)
    j0 = np.clip(j0, 0, Ng - 2)
    i1 = i0 + 1
    j1 = j0 + 1
    tx = xp - i0
    ty = yp - j0
    v00 = field[i0, j0]
    v10 = field[i1, j0]
    v01 = field[i0, j1]
    v11 = field[i1, j1]
    vals = ((1.0 - tx) * (1.0 - ty) * v00 + tx * (1.0 - ty) * v10 +
            (1.0 - tx) * ty * v01 + tx * ty * v11)
    return vals.reshape(original_shape)


# ============================================================
# 4. VEM matrix assembly
# ============================================================
def assemble_vem_mass_matrix(space, mass_stab_scale: float = 1.0) -> csr_matrix:
    gdof = space.number_of_global_dofs()
    cdofs_list = split_cell_dofs(space)
    cell_area = get_cell_measures(space.mesh, space)
    M = lil_matrix((gdof, gdof), dtype=np.float64)
    for icell, dofs in enumerate(cdofs_list):
        PI0 = to_numpy(space.PI0[icell]).astype(float)
        SM = to_numpy(space.SM[icell]).astype(float)
        stab = to_numpy(space.stab[icell]).astype(float)
        MK = PI0.T @ SM @ PI0
        if mass_stab_scale != 0.0:
            MK = MK + mass_stab_scale * cell_area[icell] * stab
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                M[a_global, b_global] += MK[a_local, b_local]
    return M.tocsr()


def assemble_vem_diffusion_matrix(space, cell_diffusion=None) -> csr_matrix:
    gdof = space.number_of_global_dofs()
    cdofs_list = split_cell_dofs(space)
    nc = len(cdofs_list)
    if cell_diffusion is None:
        cell_diffusion = np.ones(nc, dtype=float)
    else:
        cell_diffusion = np.asarray(cell_diffusion, dtype=float).reshape(nc)
    Kmat = lil_matrix((gdof, gdof), dtype=np.float64)
    for icell, dofs in enumerate(cdofs_list):
        PI1 = to_numpy(space.PI1[icell]).astype(float)
        SS = to_numpy(space.SS[icell]).astype(float)
        stab = to_numpy(space.stab[icell]).astype(float)
        KK = PI1.T @ SS @ PI1 + stab
        KK = cell_diffusion[icell] * KK
        for a_local, a_global in enumerate(dofs):
            for b_local, b_global in enumerate(dofs):
                Kmat[a_global, b_global] += KK[a_local, b_local]
    return Kmat.tocsr()


def assemble_vem_source_vector(space, source_fun, q: int = 4):
    lform = LinearForm(space)
    lform.add_integrator(ScalarSourceIntegrator(source_fun, q=q))
    return to_numpy(lform.assembly()).astype(float)


# ============================================================
# 5. Mixed VEM Darcy solver (MATLAB specification)
# ============================================================
def _polygon_area_centroid(vertices: np.ndarray):
    v = np.asarray(vertices, dtype=float)
    x = v[:, 0]; y = v[:, 1]
    xn = np.roll(x, -1); yn = np.roll(y, -1)
    cross = x * yn - xn * y
    signed_area = 0.5 * np.sum(cross)
    if abs(signed_area) < 1e-14:
        raise ValueError('Degenerate polygon')
    if signed_area < 0:
        raise ValueError('Polygon vertices must be counter-clockwise')
    cx = np.sum((x + xn) * cross) / (6.0 * signed_area)
    cy = np.sum((y + yn) * cross) / (6.0 * signed_area)
    return signed_area, np.array([cx, cy], dtype=float)


def _polygon_diameter(vertices: np.ndarray) -> float:
    diff = vertices[:, None, :] - vertices[None, :, :]
    return float(np.sqrt(np.max(np.sum(diff * diff, axis=-1))))


def _triangle_duffy_quadrature(tri: np.ndarray, order: int = 6):
    """Tensor Gauss rule on a triangle using a Duffy map."""
    q, w = np.polynomial.legendre.leggauss(max(2, int(order)))
    rvals = 0.5 * (q + 1.0)
    rw = 0.5 * w
    a, b, c = np.asarray(tri, dtype=float)
    det = abs((b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0]))
    pts = []
    ws = []
    for ir, r in enumerate(rvals):
        for js, s in enumerate(rvals):
            p = a + r * (b - a) + (1.0 - r) * s * (c - a)
            pts.append(p)
            ws.append(rw[ir] * rw[js] * det * (1.0 - r))
    return np.asarray(pts), np.asarray(ws)


def _integrate_polygon(vertices: np.ndarray, center: np.ndarray, func: Callable, order: int = 6):
    total = None
    nv = len(vertices)
    for i in range(nv):
        tri = np.vstack([center, vertices[i], vertices[(i + 1) % nv]])
        pts, ws = _triangle_duffy_quadrature(tri, order)
        vals = np.asarray(func(pts), dtype=float)
        part = np.tensordot(ws, vals, axes=(0, 0))
        total = part if total is None else total + part
    return total


@dataclass
class MVEMPolygonMesh:
    nodes: np.ndarray
    cells: list
    edges: np.ndarray
    cell_to_edges: list
    cell_edge_sign0: list
    boundary_edges: np.ndarray
    centroids: np.ndarray
    areas: np.ndarray
    diameters: np.ndarray
    nx: int
    ny: int
    L: float


def build_mvem_structured_quad_mesh(L: float, nx: int, ny: Optional[int] = None) -> MVEMPolygonMesh:
    ny = nx if ny is None else int(ny)
    nx = int(nx)
    xs = np.linspace(0.0, L, nx + 1)
    ys = np.linspace(0.0, L, ny + 1)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    nodes = np.column_stack([X.ravel(), Y.ravel()])
    def nid(i, j): return i * (ny + 1) + j
    cells = []
    for i in range(nx):
        for j in range(ny):
            # CCW: bottom-left, bottom-right, top-right, top-left
            cells.append(np.array([nid(i,j), nid(i+1,j), nid(i+1,j+1), nid(i,j+1)], dtype=np.int64))

    edge_map = {}
    edges = []
    c2e = []
    signs = []
    counts = []
    centroids=[]; areas=[]; diameters=[]
    for c, cell in enumerate(cells):
        verts = nodes[cell]
        area, center = _polygon_area_centroid(verts)
        centroids.append(center); areas.append(area); diameters.append(_polygon_diameter(verts))
        le=[]; ls=[]
        for k in range(len(cell)):
            a = int(cell[k]); b = int(cell[(k+1)%len(cell)])
            key = (min(a,b), max(a,b))
            if key not in edge_map:
                eid = len(edges); edge_map[key]=eid; edges.append(key); counts.append(0)
            eid = edge_map[key]; counts[eid]+=1
            ga, gb = edges[eid]
            local_edge = nodes[b] - nodes[a]
            global_edge = nodes[gb] - nodes[ga]
            local_N = np.array([local_edge[1], -local_edge[0]])
            global_N = np.array([global_edge[1], -global_edge[0]])
            sigma = 1.0 if np.dot(local_N, global_N) > 0 else -1.0
            le.append(eid); ls.append(sigma)
        c2e.append(np.asarray(le, dtype=np.int64))
        signs.append(np.asarray(ls, dtype=float))
    return MVEMPolygonMesh(
        nodes=nodes, cells=cells, edges=np.asarray(edges,dtype=np.int64),
        cell_to_edges=c2e, cell_edge_sign0=signs,
        boundary_edges=np.where(np.asarray(counts)==1)[0],
        centroids=np.asarray(centroids), areas=np.asarray(areas), diameters=np.asarray(diameters),
        nx=nx, ny=ny, L=float(L))


class SpecificationMVEMCore:
    """k=1 H(div)-conforming mixed VEM from the supplied MATLAB specification."""
    def __init__(self, L, nx, K, momentum_source, divergence_source, boundary_velocity, quad_order=6, stab_scale=1.0):
        self.mesh = build_mvem_structured_quad_mesh(L, nx, nx)
        self.L=float(L); self.nx=nx; self.ny=nx
        self.K=np.asarray(K,dtype=float); self.K_inv=np.linalg.inv(self.K)
        if not np.allclose(self.K,self.K.T,atol=1e-13) or np.min(np.linalg.eigvalsh(self.K))<=0:
            raise ValueError('K must be symmetric positive definite')
        self.momentum_source=momentum_source
        self.divergence_source=divergence_source
        self.boundary_velocity=boundary_velocity
        self.quad_order=int(quad_order); self.stab_scale=float(stab_scale)
        self.NE=len(self.mesh.edges); self.NT=len(self.mesh.cells)
        self.Nu=2*self.NE+self.NT; self.Np=self.NT
        self.projection_data=[]
        self._assemble()

    @staticmethod
    def _scaled_monomials(points, center, hk):
        p=np.asarray(points,float)
        xi=(p[...,0]-center[0])/hk; eta=(p[...,1]-center[1])/hk
        return np.stack([xi,eta,xi*xi,xi*eta,eta*eta],axis=-1)

    def _projected_basis(self, points, center, hk):
        p=np.asarray(points,float)
        xi=(p[...,0]-center[0])/hk; eta=(p[...,1]-center[1])/hk
        shape=p.shape[:-1]
        grad=np.zeros(shape+(2,5),float)
        grad[...,0,0]=1.0; grad[...,1,1]=1.0
        grad[...,0,2]=2.0*xi
        grad[...,0,3]=eta; grad[...,1,3]=xi
        grad[...,1,4]=2.0*eta
        return np.einsum('ij,...jk->...ik',self.K,grad)

    def _build_local(self, cid):
        mesh=self.mesh; cell=mesh.cells[cid]; verts=mesh.nodes[cell]
        center=mesh.centroids[cid]; area=mesh.areas[cid]; hk=mesh.diameters[cid]
        nv=len(cell); ndof=2*nv+1
        D=np.zeros((ndof,5))
        for i in range(nv):
            j=(i+1)%nv; za=verts[i]; zb=verts[j]; edge=zb-za
            N=np.array([edge[1],-edge[0]]); T=edge.copy()
            Qa=self._projected_basis(za,center,hk)
            Qb=self._projected_basis(zb,center,hk)
            D[i,:]=0.5*N@(Qa+Qb)
            D[nv+i,:]=(N@(Qb-Qa))/12.0
            D[-1,:]+=0.5*T@(Qa+Qb)

        integrated_m=_integrate_polygon(verts,center,lambda pts:self._scaled_monomials(pts,center,hk),max(4,self.quad_order))
        cvec=np.zeros(ndof); cvec[:nv]=1.0/area
        I1=np.outer(integrated_m,cvec)
        rij=np.zeros((ndof,nv)); sij=np.zeros((ndof,nv))
        rij[:nv,:]=np.eye(nv); sij[nv:2*nv,:]=np.eye(nv)
        va=rij-6.0*sij; vm=rij; vb=rij+6.0*sij
        I2=np.zeros((5,ndof))
        for i in range(nv):
            j=(i+1)%nv; mid=0.5*(verts[i]+verts[j])
            ma=self._scaled_monomials(verts[i],center,hk)
            mm=self._scaled_monomials(mid,center,hk)
            mb=self._scaled_monomials(verts[j],center,hk)
            I2+=(np.outer(ma,va[:,i])+4*np.outer(mm,vm[:,i])+np.outer(mb,vb[:,i]))/6.0
        Bs=hk*(-I1+I2)
        G=Bs@D
        # preserve formulas, only remove roundoff skew
        G=0.5*(G+G.T)
        Pi_star=np.linalg.solve(G,Bs)
        Pi_dof=D@Pi_star
        repro=np.linalg.norm(Pi_star@D-np.eye(5),ord=np.inf)
        idem=np.linalg.norm(Pi_dof@Pi_dof-Pi_dof,ord=np.inf)
        if repro>5e-10 or idem>5e-10:
            raise RuntimeError(f'Projection test failed in cell {cid}: {repro=:.3e}, {idem=:.3e}')
        kernel=np.eye(ndof)-Pi_dof
        alpha=self.stab_scale*np.linalg.norm(self.K_inv,ord='fro')
        A=Pi_star.T@G@Pi_star+alpha*(kernel.T@kernel)
        A=0.5*(A+A.T)
        B=np.zeros(ndof); B[:nv]=1.0
        source_mom=_integrate_polygon(verts,center,lambda pts: np.einsum('...i,...ij->...j',self.momentum_source(pts[:,0],pts[:,1]),self._projected_basis(pts,center,hk)),self.quad_order)
        Fg=Pi_star.T@source_mom
        Ff=float(_integrate_polygon(verts,center,lambda pts:self.divergence_source(pts[:,0],pts[:,1]),self.quad_order))
        eids=mesh.cell_to_edges[cid]
        gdofs=np.concatenate([eids,self.NE+eids,np.array([2*self.NE+cid])])
        s=np.concatenate([mesh.cell_edge_sign0[cid],np.ones(nv+1)])
        return dict(D=D,Bs=Bs,G=G,Pi_star=Pi_star,Pi_dof=Pi_dof,A=A,B=B,Fg=Fg,Ff=Ff,global_u=gdofs,signs=s,center=center,hk=hk,verts=verts)

    def _assemble(self):
        rA=[]; cA=[]; vA=[]; rB=[]; cB=[]; vB=[]
        rhs_u=np.zeros(self.Nu); rhs_p=np.zeros(self.Np)
        self.projection_data=[]
        for cid in range(self.NT):
            loc=self._build_local(cid); gu=loc['global_u']; s=loc['signs']; nd=len(gu)
            As=s[:,None]*loc['A']*s[None,:]
            Bs=s*loc['B']; Fgs=s*loc['Fg']
            rA.extend(np.repeat(gu,nd)); cA.extend(np.tile(gu,nd)); vA.extend(As.ravel())
            rB.extend(gu); cB.extend(np.full(nd,cid)); vB.extend(Bs)
            np.add.at(rhs_u,gu,Fgs); rhs_p[cid]+=loc['Ff']
            self.projection_data.append(loc)
        self.A=coo_matrix((vA,(rA,cA)),shape=(self.Nu,self.Nu)).tocsr()
        self.B=coo_matrix((vB,(rB,cB)),shape=(self.Nu,self.Np)).tocsr()
        dcol=csr_matrix(self.mesh.areas.reshape(-1,1))
        self.system=bmat([[self.A,self.B,None],[self.B.T,csr_matrix((self.Np,self.Np)),dcol],[None,dcol.T,csr_matrix((1,1))]],format='csr')
        self.rhs=np.concatenate([rhs_u,rhs_p,np.zeros(1)])

    def _boundary_dofs(self):
        q,w=np.polynomial.legendre.leggauss(max(4,self.quad_order))
        known=[]; vals=[]
        for eid in self.mesh.boundary_edges:
            a,b=self.mesh.edges[eid]; za=self.mesh.nodes[a]; zb=self.mesh.nodes[b]
            edge=zb-za; N=np.array([edge[1],-edge[0]])
            pts=0.5*((1-q)[:,None]*za+(1+q)[:,None]*zb)
            uv=np.asarray(self.boundary_velocity(pts[:,0],pts[:,1]),float)
            un=uv@N
            d0=0.5*np.dot(w,un)
            d1=0.25*np.dot(w,q*un)
            known.extend([eid,self.NE+eid]); vals.extend([d0,d1])
        return np.asarray(known,dtype=np.int64),np.asarray(vals,float)

    def solve(self):
        known,known_vals=self._boundary_dofs()
        n=self.Nu+self.Np+1
        x=np.zeros(n); x[known]=known_vals
        rhs_mod=self.rhs-self.system@x
        mask=np.ones(n,dtype=bool); mask[known]=False
        free=np.where(mask)[0]
        x[free]=_spsolve(self.system[free][:,free],rhs_mod[free])
        vel=x[:self.Nu]
        p=-x[self.Nu:self.Nu+self.Np]
        p-=np.dot(self.mesh.areas,p)/np.sum(self.mesh.areas)
        self.solution=dict(velocity=vel,pressure=p,p_tilde=-p,lagrange=x[-1])
        return self.solution

    def evaluate_projected_velocity(self,cid,points):
        loc=self.projection_data[cid]; ug=self.solution['velocity'][loc['global_u']]
        coeff=loc['Pi_star']@(loc['signs']*ug)
        return np.einsum('...ij,j->...i',self._projected_basis(np.asarray(points),loc['center'],loc['hk']),coeff)

    def compute_l2_errors(self, exact_velocity, exact_pressure, order=8):
        eu2=ep2=0.0
        for cid,cell in enumerate(self.mesh.cells):
            verts=self.mesh.nodes[cell]; center=self.mesh.centroids[cid]
            for i in range(len(cell)):
                tri=np.vstack([center,verts[i],verts[(i+1)%len(cell)]])
                pts,ws=_triangle_duffy_quadrature(tri,order)
                uh=self.evaluate_projected_velocity(cid,pts)
                ue=np.asarray(exact_velocity(pts[:,0],pts[:,1]))
                ph=self.solution['pressure'][cid]
                pe=np.asarray(exact_pressure(pts[:,0],pts[:,1]))
                eu2+=np.dot(ws,np.sum((uh-ue)**2,axis=1))
                ep2+=np.dot(ws,(ph-pe)**2)
        mass=np.linalg.norm(self.B.T@self.solution['velocity']-self.rhs[self.Nu:self.Nu+self.Np])
        return dict(velocity_l2=math.sqrt(eu2),pressure_l2=math.sqrt(ep2),mass_residual=mass,pressure_mean=float(np.dot(self.mesh.areas,self.solution['pressure'])))

    def nodal_projected_fields(self):
        N=self.nx+1; xs=np.linspace(0,self.L,N); ys=np.linspace(0,self.L,N)
        accum=np.zeros((N,N,2)); pacc=np.zeros((N,N)); count=np.zeros((N,N))
        for cid,cell in enumerate(self.mesh.cells):
            pts=self.mesh.nodes[cell]
            uv=self.evaluate_projected_velocity(cid,pts)
            for k,nodeid in enumerate(cell):
                i=nodeid//(self.ny+1); j=nodeid%(self.ny+1)
                accum[i,j]+=uv[k]; pacc[i,j]+=self.solution['pressure'][cid]; count[i,j]+=1
        accum/=count[...,None]; pacc/=count
        X,Y=np.meshgrid(xs,ys,indexing='ij')
        return X,Y,accum[...,0],accum[...,1],pacc



class MixedDarcyVEMSolver:
    """Darcy wrapper using the MATLAB-specification k=1 mixed VEM.

    The core unknowns are two normal-flux moments on every edge, one cell
    rotation moment, and one cellwise-constant pressure.  The transport
    solver receives the nodal average of the explicitly evaluable projected
    velocity Pi_K u_h; this nodal field is only a transport interpolation and
    is not used for Darcy convergence measurements.
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.N = int(cfg.N)
        self.nx = self.N - 1
        self.ny = self.N - 1
        self.L = float(cfg.L)
        self.h = self.L / self.nx

        lam_x = float(cfg.kappa_x) / float(cfg.mu)
        lam_y = float(cfg.kappa_y) / float(cfg.mu)
        if lam_x <= 0.0 or lam_y <= 0.0:
            raise ValueError("kappa_x/mu and kappa_y/mu must be positive.")
        self.K = np.diag([lam_x, lam_y])
        self.K_inv = np.diag([1.0 / lam_x, 1.0 / lam_y])

        def momentum_source(x, y):
            x = np.asarray(x, dtype=float)
            y = np.asarray(y, dtype=float)
            ux = exact_u(x, y)
            uy = exact_v(x, y)
            px = np.pi * np.cos(np.pi * x) * np.sin(np.pi * y)
            py = np.pi * np.sin(np.pi * x) * np.cos(np.pi * y)
            return np.stack([ux / lam_x + px, uy / lam_y + py], axis=-1)

        def divergence_source(x, y):
            return source_g(x, y)

        def boundary_velocity(x, y):
            return np.stack([exact_u(x, y), exact_v(x, y)], axis=-1)

        self.core = SpecificationMVEMCore(
            L=self.L,
            nx=self.nx,
            K=self.K,
            momentum_source=momentum_source,
            divergence_source=divergence_source,
            boundary_velocity=boundary_velocity,
            quad_order=int(getattr(cfg, "mvem_source_quad_order", 6)),
            stab_scale=float(getattr(cfg, "mvem_stab_scale", 1.0)),
        )
        self._cached_result = None

    def solve(self):
        """Solve once and return projected velocity on the concentration grid."""
        if self._cached_result is not None:
            return self._cached_result

        self.core.solve()
        X, Y, u_grid, v_grid, p_grid = self.core.nodal_projected_fields()

        # Preserve the exact normal-flux boundary data in the nodal transport
        # interpolation.  Darcy convergence is always measured from Pi_K u_h,
        # never from this boundary-adjusted nodal field.
        u_grid[0, :] = exact_u(0.0, Y[0, :])
        u_grid[-1, :] = exact_u(self.L, Y[-1, :])
        v_grid[:, 0] = exact_v(X[:, 0], 0.0)
        v_grid[:, -1] = exact_v(X[:, -1], self.L)

        cell_centers = self.core.mesh.centroids
        uv_cell = np.vstack([
            self.core.evaluate_projected_velocity(cid, cell_centers[cid:cid + 1])[0]
            for cid in range(self.core.NT)
        ])
        p_cell = self.core.solution["pressure"].reshape(self.nx, self.ny)
        u_cell = uv_cell[:, 0].reshape(self.nx, self.ny)
        v_cell = uv_cell[:, 1].reshape(self.nx, self.ny)

        speed_grid = np.sqrt(u_grid ** 2 + v_grid ** 2)
        self._cached_result = {
            "p_grid": p_grid,
            "p_cell": p_cell,
            "u_grid": u_grid,
            "v_grid": v_grid,
            "u_cell": u_cell,
            "v_cell": v_cell,
            "flux_edge": self.core.solution["velocity"][:self.core.NE].copy(),
            "velocity_dofs": self.core.solution["velocity"].copy(),
            "speed_grid": speed_grid,
            "X": X,
            "Y": Y,
            "x": np.linspace(0.0, self.L, self.N),
            "y": np.linspace(0.0, self.L, self.N),
        }
        return self._cached_result


# Alias for backward compatibility
DarcyNeumannVEMSolver = MixedDarcyVEMSolver


# ============================================================
# 6. VEM Characteristic Diffusion Solver (adapted for MMS)
# ============================================================
class VEMCharacteristicDiffusionSolver:
    """Characteristic tracing + VEM diffusion for MMS concentration."""

    def __init__(self, space, cfg: Config, u_grid, v_grid,
                 mass_stab_scale=1.0, source_quad_order=4):
        self.space = space
        self.mesh = space.mesh
        self.cfg = cfg
        self.dt = cfg.dt
        self.L = cfg.L
        self.porosity = cfg.phi
        self.u_grid = u_grid
        self.v_grid = v_grid
        self.diffusion_coef = cfg.D
        self.source_quad_order = source_quad_order
        self.points = dof_points(space)

        cell_bc = get_cell_barycenters(self.mesh)
        cell_diffusion = np.full(cell_bc.shape[0], self.diffusion_coef, dtype=float)

        print("  Assembling VEM mass matrix...")
        self.M = assemble_vem_mass_matrix(space, mass_stab_scale=mass_stab_scale)
        print("  Assembling VEM diffusion matrix...")
        self.K = assemble_vem_diffusion_matrix(space, cell_diffusion=cell_diffusion)
        self.A_base = self.porosity * self.M + self.dt * self.K

    def update_velocity(self, u_grid, v_grid):
        self.u_grid = u_grid
        self.v_grid = v_grid

    def _transport_velocity_at(self, points):
        pts = np.asarray(points, dtype=np.float64)
        u = sample_grid_bilinear(self.u_grid, pts, self.L) / self.porosity
        v = sample_grid_bilinear(self.v_grid, pts, self.L) / self.porosity
        return np.stack([u, v], axis=1)

    def departure_points_rk4(self):
        """RK4 characteristic departure points."""
        x0 = self.points.copy()
        dt = self.dt
        k1 = self._transport_velocity_at(x0)
        k2 = self._transport_velocity_at(x0 - 0.5 * dt * k1)
        k3 = self._transport_velocity_at(x0 - 0.5 * dt * k2)
        k4 = self._transport_velocity_at(x0 - dt * k3)
        dep = x0 - (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def departure_points_euler(self):
        """First-order Euler characteristic departure points."""
        x0 = self.points.copy()
        dt = self.dt
        b = self._transport_velocity_at(x0)
        dep = x0 - dt * b
        dep[:, 0] = np.clip(dep[:, 0], 0.0, self.L)
        dep[:, 1] = np.clip(dep[:, 1], 0.0, self.L)
        return dep

    def departure_points(self):
        """Dispatch to RK4 or Euler based on config."""
        if self.cfg.use_rk4:
            return self.departure_points_rk4()
        else:
            return self.departure_points_euler()

    def step(self, c_char_dof, source_fun):
        F = assemble_vem_source_vector(self.space, source_fun, q=self.source_quad_order)
        rhs = self.porosity * (self.M @ c_char_dof.reshape(-1)) + self.dt * F
        return _spsolve(self.A_base, rhs)


# ============================================================
# 7. MLP Neural Network (PyTorch)
# ============================================================
class MLPNet:
    """
    MLP neural network for concentration field c(x,y), trained by Adam.

    Architecture:
        Input(2) -> Linear(2, W) -> Act -> [Linear(W, W) -> Act] * (D-1)
                 -> Linear(W, 1)

    Separate epoch budgets for:
      - fit_init():    initial condition fitting (most epochs)
      - fit_advection():  advection step fitting
      - fit_sync():    synchronization step fitting (fewest epochs)
    """

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.input_dim = 2
        self.hidden_width = cfg.mlp_hidden_width
        self.depth = cfg.mlp_depth
        self.lr = cfg.mlp_lr
        self.epochs_init = cfg.mlp_epochs_init
        self.epochs_adv = cfg.mlp_epochs_adv
        self.epochs_sync = cfg.mlp_epochs_sync
        self.predict_batch = cfg.mlp_predict_batch

        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  MLP device: {self.device}")

        act_map = {
            "tanh": nn.Tanh,
            "relu": nn.ReLU,
            "sigmoid": nn.Sigmoid,
        }
        act_name = str(cfg.mlp_activation).lower()
        if act_name not in act_map:
            raise ValueError(
                f"Unsupported MLP activation '{cfg.mlp_activation}'. "
                "Use tanh, relu, or sigmoid."
            )

        layers = [nn.Linear(2, self.hidden_width), act_map[act_name]()]
        for _ in range(self.depth - 1):
            layers.append(nn.Linear(self.hidden_width, self.hidden_width))
            layers.append(act_map[act_name]())
        layers.append(nn.Linear(self.hidden_width, 1))
        # No activation at output — physical clipping done externally

        self.net = nn.Sequential(*layers).to(self.device)
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        self.mse = nn.MSELoss()

    def _to_tensor(self, x):
        return torch.as_tensor(np.asarray(x, dtype=np.float32), device=self.device)

    def predict(self, points, batch_size=None):
        self.net.eval()
        pts_in = np.asarray(points, dtype=np.float32)
        original_shape = pts_in.shape[:-1]
        pts = pts_in.reshape(-1, 2)

        if batch_size is None:
            batch_size = self.predict_batch
        if batch_size is None or pts.shape[0] <= batch_size:
            with torch.no_grad():
                out = self.net(self._to_tensor(pts)).cpu().numpy()
            return out.reshape(original_shape)

        out = np.empty((pts.shape[0], 1), dtype=np.float32)
        for start in range(0, pts.shape[0], batch_size):
            stop = min(start + batch_size, pts.shape[0])
            with torch.no_grad():
                out[start:stop] = self.net(self._to_tensor(pts[start:stop])).cpu().numpy()
        return out.reshape(original_shape)

    def _train_epochs(self, points, values, epochs, desc="Training"):
        self.net.train()
        pts_t = self._to_tensor(points)
        val_t = self._to_tensor(values).reshape(-1, 1)

        pbar = tqdm(range(epochs), desc=desc, leave=False)
        final_loss = 0.0
        for _ in pbar:
            self.optimizer.zero_grad()
            pred = self.net(pts_t)
            loss = self.mse(pred, val_t)
            loss.backward()
            self.optimizer.step()
            final_loss = float(loss.item())
            pbar.set_postfix(loss=f"{final_loss:.3e}")
        return final_loss

    def fit_init(self, points, values):
        """Initial condition fitting."""
        return self._train_epochs(points, values, self.epochs_init, "MLP init")

    def fit_advection(self, points, values):
        """Advection step fitting."""
        return self._train_epochs(points, values, self.epochs_adv, "MLP adv")

    def fit_sync(self, points, values):
        """Synchronization step fitting."""
        return self._train_epochs(points, values, self.epochs_sync, "MLP sync")

    def deepcopy(self):
        """Create a frozen copy of the model with identical weights."""
        new_net = MLPNet(self.cfg)
        new_net.net.load_state_dict(copy.deepcopy(self.net.state_dict()))
        return new_net


# ============================================================
# 8. Error metrics and visualization
# ============================================================
def compute_mms_error(c_num_grid, t, X, Y, M_vem, cfg):
    """Compute error metrics against MMS exact solution."""
    c_ex_grid = exact_c(t, X, Y)
    c_ex_flat = np.asarray(c_ex_grid, dtype=float).reshape(-1)
    num = np.asarray(c_num_grid, dtype=float).reshape(-1)
    diff = num - c_ex_flat
    l2 = math.sqrt(max(float(diff @ (M_vem @ diff)), 0.0))
    ref_l2 = math.sqrt(max(float(c_ex_flat @ (M_vem @ c_ex_flat)), 0.0))
    rel_l2 = l2 / (ref_l2 + 1e-14)
    linf = float(np.max(np.abs(diff)))
    rms = float(np.sqrt(np.mean(diff ** 2)))
    return {
        "l2": l2, "rel_l2": rel_l2, "linf": linf, "rms": rms,
        "c_ex_grid": c_ex_grid,
    }


def save_snapshot(step, current_time, p_grid, u_grid, v_grid, c_grid,
                  X, Y, x, cfg, output_dir):
    """Save concentration-only diagnostics.

    Darcy pressure and velocity are internal transport inputs.  Their
    convergence is tested separately by ``darcy_mvem_convergence.py``.
    """
    N = cfg.N
    mid_j = N // 2
    c_ex_grid = exact_c(current_time, X, Y)
    err_grid = c_grid - c_ex_grid

    fig, axes = plt.subplots(2, 3, figsize=(17, 10))

    im_num = axes[0, 0].pcolormesh(
        X, Y, c_grid, shading="auto", cmap="viridis", vmin=1.0, vmax=3.0)
    axes[0, 0].set_title(f"Numerical concentration, t={current_time:.3f}")
    axes[0, 0].set_aspect("equal")
    fig.colorbar(im_num, ax=axes[0, 0])

    im_ex = axes[0, 1].pcolormesh(
        X, Y, c_ex_grid, shading="auto", cmap="viridis", vmin=1.0, vmax=3.0)
    axes[0, 1].set_title("Exact concentration")
    axes[0, 1].set_aspect("equal")
    fig.colorbar(im_ex, ax=axes[0, 1])

    vmax_err = max(float(np.max(np.abs(err_grid))), 1e-15)
    im_err = axes[0, 2].pcolormesh(
        X, Y, err_grid, shading="auto", cmap="coolwarm",
        vmin=-vmax_err, vmax=vmax_err)
    axes[0, 2].set_title("Concentration error")
    axes[0, 2].set_aspect("equal")
    fig.colorbar(im_err, ax=axes[0, 2])

    axes[1, 0].plot(x, c_grid[:, mid_j], label="Numerical")
    axes[1, 0].plot(
        x, exact_c(current_time, X[:, mid_j], Y[:, mid_j]), "--", label="Exact")
    axes[1, 0].set_title("Centerline y = L/2")
    axes[1, 0].set_xlabel("x")
    axes[1, 0].set_ylabel("c")
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    axes[1, 1].contour(X, Y, c_grid, levels=20)
    axes[1, 1].set_title("Numerical concentration contours")
    axes[1, 1].set_aspect("equal")

    axes[1, 2].hist(err_grid.ravel(), bins=50, alpha=0.75)
    axes[1, 2].axvline(0.0, linestyle="--", linewidth=1.2)
    axes[1, 2].set_title("Concentration-error distribution")
    axes[1, 2].set_xlabel("c_h - c_exact")
    axes[1, 2].set_ylabel("Count")
    axes[1, 2].grid(True, alpha=0.3)

    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 1]):
        ax.set_xlabel("x")
        ax.set_ylabel("y")

    fig.tight_layout()
    fig.savefig(
        os.path.join(output_dir, f"concentration_step_{step:06d}.png"),
        dpi=cfg.figure_dpi, bbox_inches="tight")
    plt.close(fig)

def save_error_history(error_history, output_dir):
    if not error_history:
        return
    csv_path = os.path.join(output_dir, "error_history.csv")
    keys = ["step", "time", "l2", "rel_l2", "linf", "rms"]
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write(",".join(keys) + "\n")
        for row in error_history:
            f.write(",".join(str(row[k]) for k in keys) + "\n")

    t_arr = np.array([row["time"] for row in error_history], dtype=float)
    l2 = np.array([row["l2"] for row in error_history], dtype=float)
    rel_l2 = np.array([row["rel_l2"] for row in error_history], dtype=float)
    linf = np.array([row["linf"] for row in error_history], dtype=float)

    fig, ax = plt.subplots(1, 1, figsize=(7.5, 5.0))
    ax.semilogy(t_arr, l2, label="L2 error")
    ax.semilogy(t_arr, rel_l2, label="Relative L2 error")
    ax.semilogy(t_arr, linf, label="Linf error")
    ax.set_xlabel("time"); ax.set_ylabel("error")
    ax.set_title("Error history: DCM vs MMS exact solution")
    ax.grid(True, which="both", alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, "error_history.png"), dpi=120, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 9. Main simulation runner
# ============================================================

def run_simulation(cfg: Config):
    """Run a DCM-MLP MMS simulation with the given configuration.

    Returns:
        Dict with 'final_metrics', 'error_history', 'c_final', 'wall_time', etc.
    """
    if not _FEALPY_AVAILABLE:
        raise ImportError(
            "The concentration simulation requires FEALPy. "
            "Darcy-only convergence testing can run without FEALPy.")

    os.makedirs(cfg.output_dir, exist_ok=True)
    np.random.seed(cfg.seed)
    print(f"  Sparse solver: {_SPARSE_SOLVER}")

    L = cfg.L
    N = cfg.N
    num_steps = int(round(cfg.T_end / cfg.dt))
    wall_start = time.perf_counter()
    training_times: List[Dict[str, float]] = []

    # --- Build VEM space ---
    print("\n[Stage 1] Building VEM space for concentration...")
    mesh_c = make_polygon_mesh_from_box(box=[0.0, L, 0.0, L], nx=N - 1, ny=N - 1)
    space_c = ConformingScalarVESpace2d(mesh_c, p=cfg.vem_order)
    c_dof_pts = dof_points(space_c)

    # --- Build Darcy solver ---
    print("\n[Stage 2] Building mixed VEM Darcy solver (MMS body force)...")
    darcy_solver = MixedDarcyVEMSolver(cfg)

    x = np.linspace(0.0, L, N)
    y = np.linspace(0.0, L, N)
    X, Y = np.meshgrid(x, y, indexing="ij")

    # Initial Darcy solve
    darcy = darcy_solver.solve()
    p_grid = darcy["p_grid"]
    u_grid = darcy["u_grid"]
    v_grid = darcy["v_grid"]
    speed_grid = darcy["speed_grid"]

    # --- Build VEM concentration solver ---
    print("\n[Stage 3] Building VEM characteristic-diffusion solver...")
    vem_c_solver = VEMCharacteristicDiffusionSolver(
        space=space_c, cfg=cfg, u_grid=u_grid, v_grid=v_grid,
        mass_stab_scale=cfg.mass_stab_scale,
        source_quad_order=cfg.vem_quad_order)

    # Mass lumping vector for mass computation
    mass_vec_c = assemble_vem_source_vector(
        space_c, lambda pts: np.ones(pts.shape[:-1], dtype=float), q=cfg.vem_quad_order)

    # --- MLP neural model ---
    print(f"\n[Stage 4] Preparing MLP neural model...")
    pts_grid_np = np.stack([X.ravel(), Y.ravel()], axis=1)

    neural = MLPNet(cfg)
    print(f"  MLP width={cfg.mlp_hidden_width}, depth={cfg.mlp_depth}, "
          f"activation={cfg.mlp_activation}, lr={cfg.mlp_lr}")

    # --- Initial condition ---
    print("\n[Stage 5] Fitting initial concentration (t=0)...")
    C0_exact = exact_c(0.0, c_dof_pts[:, 0], c_dof_pts[:, 1])
    C0_dof_np = C0_exact.reshape(-1, 1).astype(np.float32)

    t0 = time.perf_counter()
    loss_init = neural.fit_init(c_dof_pts, C0_dof_np)
    t1 = time.perf_counter()
    training_times.append({"step": 0, "phase": "init", "time": t1 - t0, "loss": loss_init})
    print(f"  Init fit loss: {loss_init:.3e}, time: {t1 - t0:.3f}s")

    C_prev_dof = C0_exact.reshape(-1).astype(np.float64)
    C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, N, L)
    c0_grid = neural.predict(pts_grid_np).reshape(N, N)

    save_snapshot(0, 0.0, p_grid, u_grid, v_grid, c0_grid, X, Y, x, cfg, cfg.output_dir)

    # --- Time stepping ---
    print(f"\n[Stage 6] Time stepping ({num_steps} steps, dt={cfg.dt}, "
          f"sync={cfg.sync_enabled}, rk4={cfg.use_rk4})...")
    main_bar = tqdm(range(1, num_steps + 1), desc="Time stepping", ncols=145)

    error_history: List[Dict] = []

    for step in main_bar:
        current_time = step * cfg.dt

        # A. Darcy is steady and independent of concentration in this MMS.
        #    Assemble and solve it once before time stepping, then reuse its
        #    projected velocity throughout the concentration calculation.
        vem_c_solver.update_velocity(u_grid, v_grid)

        # B. Characteristic tracing
        neural_prev = neural.deepcopy()
        dep_np = vem_c_solver.departure_points()
        C_char_target = neural_prev.predict(dep_np).reshape(-1, 1)

        t0 = time.perf_counter()
        loss_adv = neural.fit_advection(c_dof_pts, C_char_target)
        t1 = time.perf_counter()
        training_times.append({"step": step, "phase": "adv", "time": t1 - t0, "loss": loss_adv})

        C_char_dof = neural.predict(c_dof_pts).reshape(-1)

        # C. MMS source term
        def source_mms(points):
            return source_S(current_time, points[..., 0], points[..., 1], cfg)

        # D. VEM diffusion solve
        C_new_dof = vem_c_solver.step(c_char_dof=C_char_dof, source_fun=source_mms)
        C_prev_dof = C_new_dof.reshape(-1)
        C_prev_grid = grid_values_from_points(c_dof_pts, C_prev_dof, N, L)

        # E. Neural synchronization (configurable)
        if cfg.sync_enabled:
            t0 = time.perf_counter()
            loss_sync = neural.fit_sync(c_dof_pts, C_prev_dof.reshape(-1, 1))
            t1 = time.perf_counter()
            training_times.append({"step": step, "phase": "sync", "time": t1 - t0, "loss": loss_sync})
        else:
            loss_sync = 0.0

        # F. Error against exact solution
        latest_metrics = None
        if step == 1 or step % max(1, cfg.error_every) == 0 or step == num_steps:
            latest_metrics = compute_mms_error(C_prev_grid, current_time, X, Y,
                                               vem_c_solver.M, cfg)
            latest_metrics.update({"step": step, "time": current_time})
            error_history.append(latest_metrics)

        # Progress bar
        if step == 1 or step % max(1, num_steps // 50) == 0 or step == num_steps:
            mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)
            postfix = dict(t=f"{current_time:.3f}", adv=f"{loss_adv:.2e}",
                           sync=f"{loss_sync:.2e}", cmin=f"{C_prev_grid.min():.3f}",
                           cmax=f"{C_prev_grid.max():.3f}", mass=f"{mass_c:.3e}")
            if latest_metrics is not None:
                postfix.update(l2=f"{latest_metrics['l2']:.2e}",
                               rel=f"{latest_metrics['rel_l2']:.2e}",
                               linf=f"{latest_metrics['linf']:.2e}")
            main_bar.set_postfix(**postfix)

        # Snapshots
        if step % cfg.vis_every == 0 or step == num_steps:
            save_snapshot(step, current_time, p_grid, u_grid, v_grid, C_prev_grid,
                          X, Y, x, cfg, cfg.output_dir)

    wall_end = time.perf_counter()
    wall_time = wall_end - wall_start

    # --- Final diagnostics ---
    print(f"\n[Stage 7] Final diagnostics...")
    mass_c = cfg.phi * float(mass_vec_c @ C_prev_dof)

    total_train_time = sum(d["time"] for d in training_times)
    print("=" * 80)
    print(f"Configuration: model=MLP, sync={cfg.sync_enabled}, rk4={cfg.use_rk4}")
    print(f"  N={cfg.N}, dt={cfg.dt}, T={cfg.T_end}, L={cfg.L}")
    print(f"  Wall time: {wall_time:.2f}s, Total training time: {total_train_time:.2f}s")

    # Final error
    final_metrics = compute_mms_error(C_prev_grid, cfg.T_end, X, Y, vem_c_solver.M, cfg)
    print(f"  L2 error: {final_metrics['l2']:.6e}")
    print(f"  Relative L2 error: {final_metrics['rel_l2']:.6e}")
    print(f"  Linf error: {final_metrics['linf']:.6e}")
    print(f"  Grid RMS error: {final_metrics['rms']:.6e}")

    save_error_history(error_history, cfg.output_dir)
    print("=" * 80)

    # Final snapshots
    save_snapshot(num_steps, cfg.T_end, p_grid, u_grid, v_grid, C_prev_grid,
                  X, Y, x, cfg, cfg.output_dir)

    return {
        "final_metrics": final_metrics,
        "error_history": error_history,
        "c_final": C_prev_grid,
        "wall_time": wall_time,
        "training_times": training_times,
        "config": cfg,
    }


# ============================================================
# 10. Simplified verification script
# ============================================================
def run_verification():
    """Run a simplified (low-resolution, short time) test to verify correctness."""
    print("=" * 80)
    print("MMS DCM + Mixed VEM + VEM + MLP — Verification Run")
    print("=" * 80)

    cfg = Config()

    # --- Mesh (coarse for fast verification) ---
    cfg.N = 100
    cfg.L = 2.0

    # --- Time (short simulation) ---
    cfg.T_end = 1
    cfg.dt = 0.005

    # --- Physics (MMS) ---
    cfg.phi = 1.0
    cfg.kappa_x = 1.0
    cfg.kappa_y = 1.0
    cfg.mu = 1.0
    cfg.D = 0.005

    # --- MLP (reduced epochs for fast test) ---
    cfg.mlp_hidden_width = 64
    cfg.mlp_depth = 3
    cfg.mlp_activation = "tanh"
    cfg.mlp_lr = 5e-4
    cfg.mlp_epochs_init = 30000
    cfg.mlp_epochs_adv = 12000
    cfg.mlp_epochs_sync = 300
    cfg.mlp_predict_batch = 8192

    # --- Switches ---
    cfg.sync_enabled = True
    cfg.use_rk4 = True

    # --- Output ---
    cfg.output_dir = "outputs/mms_verification"
    cfg.vis_every = 20
    cfg.error_every = 5
    cfg.figure_dpi = 100
    cfg.seed = 42

    # Print config summary
    num_steps = int(round(cfg.T_end / cfg.dt))
    print(f"  Domain: [{0}, {cfg.L}]^2, N = {cfg.N}")
    print(f"  Time: T={cfg.T_end}, dt={cfg.dt}, steps={num_steps}")
    print(f"  Physics: φ={cfg.phi}, κ=({cfg.kappa_x},{cfg.kappa_y}), μ={cfg.mu}, D={cfg.D}")
    print(f"  MLP: width={cfg.mlp_hidden_width}, depth={cfg.mlp_depth}, "
          f"lr={cfg.mlp_lr}")
    print(f"  Training epochs: init={cfg.mlp_epochs_init}, "
          f"adv={cfg.mlp_epochs_adv}, sync={cfg.mlp_epochs_sync}")
    print()

    try:
        result = run_simulation(cfg)
        fm = result["final_metrics"]
        print(f"\n{'='*80}")
        print(f"VERIFICATION COMPLETE")
        print(f"  Final L2 error:       {fm['l2']:.6e}")
        print(f"  Final relative L2:    {fm['rel_l2']:.6e}")
        print(f"  Final Linf error:     {fm['linf']:.6e}")
        print(f"  Wall time:            {result['wall_time']:.1f}s")
        print(f"{'='*80}")

        # Sanity checks
        assert fm["rel_l2"] < 1.0, f"Relative L2 error {fm['rel_l2']:.4e} is unreasonably large"
        print("\n✓ All sanity checks passed — code runs without errors.")

        return result

    except Exception as e:
        print(f"\n✗ VERIFICATION FAILED: {e}")
        import traceback
        traceback.print_exc()
        raise


# ============================================================
# 11. __main__ block
# ============================================================
if __name__ == "__main__":
    run_verification()
