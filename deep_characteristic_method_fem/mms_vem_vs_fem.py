"""
manufactured_solution_verification_simple.py

简化版制造解验证：mVEM + DCM (PINN) + VEM/FEM 扩散
无自适应采样、无速度更新、无传统CM对比
"""

import math
import os
from typing import Callable, List, Tuple, Dict, Optional
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix, bmat, diags
from scipy.sparse.linalg import spsolve, factorized
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

Array = np.ndarray

# =============================================================================
# 1. 多边形积分与网格工具
# =============================================================================

def tri_quad_rule_degree5():
    r = math.sqrt(15.0)
    a1 = (6.0 - r) / 21.0; b1 = (9.0 + 2.0 * r) / 21.0
    a2 = (6.0 + r) / 21.0; b2 = (9.0 - 2.0 * r) / 21.0
    bary = np.array([
        [1/3, 1/3, 1/3],
        [a1, a1, b1], [a1, b1, a1], [b1, a1, a1],
        [a2, a2, b2], [a2, b2, a2], [b2, a2, a2],
    ], dtype=float)
    w = np.array([
        9.0/80.0,
        (155.0 + r)/2400.0, (155.0 + r)/2400.0, (155.0 + r)/2400.0,
        (155.0 - r)/2400.0, (155.0 - r)/2400.0, (155.0 - r)/2400.0,
    ], dtype=float)
    return bary, w

def polygon_area_centroid(poly: Array) -> Tuple[float, Array]:
    x, y = poly[:, 0], poly[:, 1]
    xp, yp = np.roll(x, -1), np.roll(y, -1)
    cross = x * yp - xp * y
    A = 0.5 * np.sum(cross)
    Cx = np.sum((x + xp) * cross) / (6.0 * A + 1e-14)
    Cy = np.sum((y + yp) * cross) / (6.0 * A + 1e-14)
    return A, np.array([Cx, Cy])

def polygon_diameter(poly: Array) -> float:
    d2 = 0.0
    for i in range(len(poly)):
        diff = poly[i+1:] - poly[i]
        if diff.size:
            d2 = max(d2, float(np.max(np.sum(diff * diff, axis=1))))
    return math.sqrt(d2)

def cross2d(u, v):
    return u[0] * v[1] - u[1] * v[0]

def integral_polygon(fun: Callable[[Array], Array], poly: Array) -> Array:
    A_signed, c = polygon_area_centroid(poly)
    if A_signed < 0:
        poly = poly[::-1].copy()
        A_signed, c = polygon_area_centroid(poly)
    bary, w = tri_quad_rule_degree5()
    out = None
    n = len(poly)
    for i in range(n):
        a, b, d = c, poly[i], poly[(i + 1) % n]
        detJ = abs(cross2d(b - a, d - a))
        pts = bary[:, [0]] * a + bary[:, [1]] * b + bary[:, [2]] * d
        vals = np.asarray(fun(pts), dtype=float)
        if vals.ndim == 0:
            vals = vals.reshape(1, 1)
        elif vals.ndim == 1:
            vals = vals.reshape(-1, 1)
        contrib = detJ * np.tensordot(w, vals, axes=(0, 0))
        out = contrib if out is None else out + contrib
    return np.asarray(out).squeeze()

def make_quad_mesh(nx: int, ny: int, L: float = 1.0) -> Tuple[Array, List[List[int]]]:
    nodes = []
    for j in range(ny + 1):
        for i in range(nx + 1):
            nodes.append([L * i / nx, L * j / ny])
    node = np.asarray(nodes, dtype=float)
    def vid(i, j): return j * (nx + 1) + i
    elem = [[vid(i, j), vid(i+1, j), vid(i+1, j+1), vid(i, j+1)]
            for j in range(ny) for i in range(nx)]
    return node, elem

# =============================================================================
# 2. 网格数据结构
# =============================================================================

class MeshData:
    def __init__(self, node, elem):
        self.node = np.asarray(node, dtype=float)
        self.elem = []
        self.centroid = []
        self.area = []
        self.diameter = []
        for ids in elem:
            ids2 = list(ids)
            poly = self.node[ids2]
            A, c = polygon_area_centroid(poly)
            if A < 0:
                ids2 = ids2[::-1]
                poly = self.node[ids2]
                A, c = polygon_area_centroid(poly)
            self.elem.append(ids2)
            self.centroid.append(c)
            self.area.append(abs(A))
            self.diameter.append(polygon_diameter(poly))
        self.centroid = np.asarray(self.centroid, dtype=float)
        self.area = np.asarray(self.area, dtype=float)
        self.diameter = np.asarray(self.diameter, dtype=float)

        edge_dict = {}
        self.elem2edge = []
        edges = []
        self.edge2elem = []
        for k, ids in enumerate(self.elem):
            n = len(ids)
            loc = []
            for i in range(n):
                a, b = ids[i], ids[(i+1)%n]
                key = (a, b) if a < b else (b, a)
                if key not in edge_dict:
                    edge_dict[key] = len(edges)
                    edges.append(key)
                    self.edge2elem.append([])
                eid = edge_dict[key]
                loc.append(eid)
                self.edge2elem[eid].append(k)
            self.elem2edge.append(loc)
        self.edge = np.asarray(edges, dtype=int)
        bd = [i for i, cells in enumerate(self.edge2elem) if len(cells) == 1]
        self.bd_edge_idx = np.asarray(bd, dtype=int)

# =============================================================================
# 3. 问题数据（含制造解）
# =============================================================================

class ProblemData:
    def __init__(self, K_fun, K_inv_fun, div_u, g_f, boundary_flux,
                 c_initial, c_source, phi, d_m, L,
                 exact_p, exact_u, exact_c):
        self.K_fun = K_fun
        self.K_inv_fun = K_inv_fun
        self.div_u = div_u
        self.g_f = g_f
        self.boundary_flux = boundary_flux
        self.c_initial = c_initial
        self.c_source = c_source
        self.phi = phi
        self.d_m = d_m
        self.L = L
        self.concentration_sampler = None
        self.exact_p = exact_p
        self.exact_u = exact_u
        self.exact_c = exact_c

def manufactured_solution_problem(L=1.0, phi=1.0, d_m=1e-4):
    # 精确解
    def exact_p(pts):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return -np.cos(np.pi*x) * np.cos(np.pi*y)

    def exact_u(pts):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        ux = np.pi * np.sin(np.pi*x) * np.cos(np.pi*y)
        uy = np.pi * np.cos(np.pi*x) * np.sin(np.pi*y)
        return np.column_stack([ux, uy])

    def exact_c(pts, t):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return 0.5 + 0.5 * np.cos(np.pi*x) * np.cos(np.pi*y) * np.exp(-t)

    def K_fun(pts):
        pts = np.atleast_2d(pts)
        out = np.zeros((pts.shape[0], 2, 2))
        out[:, 0, 0] = 1.0; out[:, 1, 1] = 1.0
        return out

    def K_inv_fun(pts):
        return K_fun(pts)

    def div_u(pts):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        return (np.pi**2) * (np.cos(np.pi*x)*np.cos(np.pi*y) - np.sin(np.pi*x)*np.sin(np.pi*y))

    def g_f(pts):
        return np.zeros((pts.shape[0], 2))

    def boundary_flux(pts):
        return np.zeros(pts.shape[0])

    def c_initial(pts):
        return exact_c(pts, 0.0)

    def c_source(pts, t):
        pts = np.atleast_2d(pts)
        x, y = pts[:, 0], pts[:, 1]
        et = np.exp(-t)
        ct = -0.5 * np.cos(np.pi*x) * np.cos(np.pi*y) * et
        ux = np.pi * np.sin(np.pi*x) * np.cos(np.pi*y)
        uy = np.pi * np.cos(np.pi*x) * np.sin(np.pi*y)
        cx = -0.5 * np.pi * np.sin(np.pi*x) * np.cos(np.pi*y) * et
        cy = -0.5 * np.pi * np.cos(np.pi*x) * np.sin(np.pi*y) * et
        lap = -np.pi**2 * np.cos(np.pi*x) * np.cos(np.pi*y) * et
        return phi * ct + ux*cx + uy*cy - d_m * lap

    return ProblemData(K_fun, K_inv_fun, div_u, g_f, boundary_flux,
                       c_initial, c_source, phi, d_m, L,
                       exact_p, exact_u, exact_c)

# =============================================================================
# 4. Darcy 求解器 (mVEM)
# =============================================================================

def mh_eval_factory(K, xK, yK, hK):
    def mh(points):
        pts = np.atleast_2d(points)
        x, y = pts[:, 0], pts[:, 1]
        m2 = (x - xK) / hK
        m3 = (y - yK) / hK
        out = np.zeros((pts.shape[0], 5, 2))
        out[:, 0, :] = K @ [1.0, 0.0]
        out[:, 1, :] = K @ [0.0, 1.0]
        out[:, 2, :] = np.outer(2*m2, K @ [1.0, 0.0])
        out[:, 3, 0] = K[0,0]*m3 + K[0,1]*m2
        out[:, 3, 1] = K[1,0]*m3 + K[1,1]*m2
        out[:, 4, :] = np.outer(2*m3, K @ [0.0, 1.0])
        return out
    return mh

def scaled_m_eval(points, xK, yK, hK):
    pts = np.atleast_2d(points)
    x, y = pts[:, 0], pts[:, 1]
    m2 = (x - xK) / hK
    m3 = (y - yK) / hK
    return np.column_stack([m2, m3, m2**2, m2*m3, m3**2])

def solve_darcy_mixed_vem(mesh: MeshData, pde: ProblemData):
    node, elem = mesh.node, mesh.elem
    NT, NE = len(elem), len(mesh.edge)
    bd_set = set(mesh.bd_edge_idx.tolist())

    sgn_base = []
    for ids, eids in zip(elem, mesh.elem2edge):
        Nv = len(ids)
        sgnedge = np.array([1.0 if ids[i] < ids[(i+1)%Nv] else -1.0 for i in range(Nv)])
        for j, eid in enumerate(eids):
            if eid in bd_set:
                sgnedge[j] = 1.0
        sgnelem = np.ones(2*Nv + 1)
        sgnelem[:Nv] = sgnedge
        sgn_base.append(sgnelem)

    NNdofA = 2*NE + NT
    NNdofB = NT
    iiA, jjA, ssA = [], [], []
    iiB, jjB, ssB = [], [], []
    rhs_u = np.zeros(NNdofA)
    rhs_p = np.zeros(NNdofB)
    Ph = []
    elem2dof = []

    for iel, ids in enumerate(elem):
        ids = list(ids)
        Nv = len(ids)
        NdofA = 2*Nv + 1
        poly = node[ids]
        xK, yK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        areaK = mesh.area[iel]
        # 渗透率
        K_base = pde.K_fun(np.array([[xK, yK]]))[0]
        mu = 1.0
        if pde.concentration_sampler is not None:
            cK = pde.concentration_sampler(np.array([[xK, yK]])).ravel()[0]
            mu = (cK * 1.0**(-0.25) + (1-cK) * 1.0**(-0.25))**(-4)  # 都是1，简化
        K = K_base / mu
        K_inv = np.linalg.inv(K)

        mh_fun = mh_eval_factory(K, xK, yK, hK)
        v1 = np.arange(Nv); v2 = np.roll(v1, -1)
        x, y = poly[:,0], poly[:,1]
        Ne = np.column_stack([y[v2]-y[v1], x[v1]-x[v2]])
        Te = np.column_stack([-Ne[:,1], Ne[:,0]])

        D = np.zeros((NdofA, 5))
        for j in range(Nv):
            pa = poly[v1[j]].reshape(1,2); pb = poly[v2[j]].reshape(1,2)
            va = mh_fun(pa)[0]; vb = mh_fun(pb)[0]
            D[j, :] = 0.5 * ((va + vb) @ Ne[j])
            D[Nv+j, :] = (1.0/12.0) * ((vb - va) @ Ne[j])
            D[-1, :] += 0.5 * ((va + vb) @ Te[j])

        ci = np.zeros(NdofA); ci[:Nv] = 1.0/areaK
        Intm = integral_polygon(lambda pts: scaled_m_eval(pts, xK, yK, hK), poly)
        I1 = np.outer(Intm, ci)

        rij = np.zeros((NdofA, Nv)); rij[:Nv, :] = np.eye(Nv)
        sij = np.zeros((NdofA, Nv)); sij[Nv:2*Nv, :] = np.eye(Nv)
        rija = rij - 6*sij
        rije = rij
        rijb = rij + 6*sij
        I2 = np.zeros((5, NdofA))
        for j in range(Nv):
            ma = scaled_m_eval(poly[v1[j]].reshape(1,2), xK, yK, hK)[0]
            me = scaled_m_eval(np.array([[0.5*(x[v1[j]]+x[v2[j]]), 0.5*(y[v1[j]]+y[v2[j]])]]), xK, yK, hK)[0]
            mb = scaled_m_eval(poly[v2[j]].reshape(1,2), xK, yK, hK)[0]
            I2 += (np.outer(ma, rija[:,j]) + 4*np.outer(me, rije[:,j]) + np.outer(mb, rijb[:,j])) / 6.0

        Bs = hK * (-I1 + I2)
        Gs = Bs @ D
        Pis = np.linalg.solve(Gs, Bs)
        Pi = D @ Pis
        I = np.eye(NdofA)
        AK = Pis.T @ Gs @ Pis + np.linalg.norm(K_inv, ord='fro') * ((I - Pi).T @ (I - Pi))
        sgnelem = sgn_base[iel]
        AK *= np.outer(sgnelem, sgnelem)

        BK = np.zeros(NdofA); BK[:Nv] = 1.0; BK *= sgnelem

        def gf_dot_mh(pts):
            return np.einsum("ni,nai->na", pde.g_f(pts), mh_fun(pts))
        gf_mh = np.asarray(integral_polygon(gf_dot_mh, poly)).reshape(5)
        gK = Pis.T @ gf_mh
        gK *= sgnelem

        fK = float(integral_polygon(lambda pts: pde.div_u(pts), poly))

        indexDofA = np.array(mesh.elem2edge[iel] + [eid+NE for eid in mesh.elem2edge[iel]] + [iel+2*NE], dtype=int)
        for a_loc, a_glob in enumerate(indexDofA):
            rhs_u[a_glob] += gK[a_loc]
            iiB.append(a_glob); jjB.append(iel); ssB.append(BK[a_loc])
            for b_loc, b_glob in enumerate(indexDofA):
                iiA.append(a_glob); jjA.append(b_glob); ssA.append(AK[a_loc, b_loc])
        rhs_p[iel] += fK

        Ph.append(Pis * sgnelem.reshape(1,-1))
        elem2dof.append(indexDofA)

    A = coo_matrix((ssA, (iiA, jjA)), shape=(NNdofA, NNdofA)).tocsr()
    B = coo_matrix((ssB, (iiB, jjB)), shape=(NNdofA, NNdofB)).tocsr()
    d = mesh.area.reshape(-1,1)
    zeroBB = csr_matrix((NNdofB, NNdofB))
    system = bmat([[A, B, None], [B.T, zeroBB, d], [None, d.T, None]], format='csr')
    ff = np.concatenate([rhs_u, rhs_p, [0.0]])

    is_bd = np.zeros(NNdofA+NNdofB+1, dtype=bool)
    is_bd[mesh.bd_edge_idx] = True
    is_bd[mesh.bd_edge_idx + NE] = True
    sol = np.zeros(NNdofA+NNdofB+1)
    ff2 = ff - system @ sol
    free = ~is_bd
    sol[free] = spsolve(system[free][:, free], ff2[free])

    uh = sol[:NNdofA]
    ph = -sol[NNdofA:NNdofA+NNdofB]
    ph -= float(np.sum(ph * mesh.area) / np.sum(mesh.area))

    return uh, ph, Ph, elem2dof

def projected_velocity_at_cell_centers(mesh, uh, Ph, elem2dof):
    vel = np.zeros((len(mesh.elem), 2))
    for iel in range(len(mesh.elem)):
        xK, yK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        K = np.eye(2)  # 这里渗透率常为1
        mh_fun = mh_eval_factory(K, xK, yK, hK)
        coeff = Ph[iel] @ uh[elem2dof[iel]]
        mhv = mh_fun(np.array([[xK, yK]]))[0]
        vel[iel, :] = coeff @ mhv
    return vel

# =============================================================================
# 5. 速度采样与特征追踪
# =============================================================================

def cell_center_sampler(mesh, u_cell):
    from scipy.interpolate import LinearNDInterpolator, NearestNDInterpolator
    centers = mesh.centroid
    lin_u = LinearNDInterpolator(centers, u_cell[:,0], fill_value=np.nan)
    lin_v = LinearNDInterpolator(centers, u_cell[:,1], fill_value=np.nan)
    near_u = NearestNDInterpolator(centers, u_cell[:,0])
    near_v = NearestNDInterpolator(centers, u_cell[:,1])
    def sample(pts):
        pts2 = np.atleast_2d(pts)
        u = lin_u(pts2); v = lin_v(pts2)
        bad = ~np.isfinite(u)
        u[bad] = near_u(pts2[bad])
        bad = ~np.isfinite(v)
        v[bad] = near_v(pts2[bad])
        return np.column_stack([u, v])
    return sample

def departure_points_rk4(points, velocity, dt, phi, L=1.0):
    x0 = np.asarray(points, dtype=float)
    def a(p): return velocity(p) / phi
    k1 = a(x0)
    k2 = a(x0 - 0.5*dt*k1)
    k3 = a(x0 - 0.5*dt*k2)
    k4 = a(x0 - dt*k3)
    dep = x0 - (dt/6)*(k1 + 2*k2 + 2*k3 + k4)
    dep[:,0] = np.clip(dep[:,0], 0, L)
    dep[:,1] = np.clip(dep[:,1], 0, L)
    return dep

# =============================================================================
# 6. 扩散组装 (VEM / FEM)
# =============================================================================

def assemble_scalar_vem(mesh, diffusion):
    NN = mesh.node.shape[0]
    Mdiag = np.zeros(NN)
    ii, jj, ss = [], [], []
    for iel, ids in enumerate(mesh.elem):
        Nv = len(ids)
        poly = mesh.node[np.array(ids)]
        xK, yK = mesh.centroid[iel]
        hK = mesh.diameter[iel]
        areaK = mesh.area[iel]
        x, y = poly[:,0], poly[:,1]
        v1 = np.arange(Nv); v2 = np.roll(v1, -1)
        Ne = np.column_stack([y[v2]-y[v1], x[v1]-x[v2]])

        D = np.column_stack([np.ones(Nv), (x - xK)/hK, (y - yK)/hK])
        B = np.zeros((3, Nv))
        B[0,:] = 1.0/Nv
        int_phi_n = np.zeros((Nv,2))
        for e in range(Nv):
            int_phi_n[e] += 0.5*Ne[e]
            int_phi_n[(e+1)%Nv] += 0.5*Ne[e]
        B[1,:] = int_phi_n[:,0] / hK
        B[2,:] = int_phi_n[:,1] / hK
        G = B @ D
        Pis = np.linalg.solve(G, B)
        Pi = D @ Pis
        Ggrad = G.copy(); Ggrad[0,:]=0; Ggrad[:,0]=0
        Acons = Pis.T @ Ggrad @ Pis
        alpha = max(float(np.trace(Acons))/max(Nv,1), 1.0)
        Astab = alpha * ((np.eye(Nv)-Pi).T @ (np.eye(Nv)-Pi))
        AK = diffusion * (Acons + Astab)
        for a, ia in enumerate(ids):
            Mdiag[ia] += areaK/Nv
            for b, ib in enumerate(ids):
                ii.append(ia); jj.append(ib); ss.append(AK[a,b])
    M = csr_matrix((Mdiag, (np.arange(NN), np.arange(NN))), shape=(NN, NN))
    K = coo_matrix((ss, (ii, jj)), shape=(NN, NN)).tocsr()
    return M, K

def assemble_diffusion_fem(mesh, diffusion):
    node = mesh.node
    N = node.shape[0]
    gauss_xi = np.array([-1, 1])/np.sqrt(3)
    gauss_w = np.array([1.0, 1.0])
    iiM, jjM, valM = [], [], []
    iiK, jjK, valK = [], [], []
    for ids in mesh.elem:
        p = node[np.array(ids)]
        def J(xi, eta):
            Nxi = np.array([-(1-eta)/4, (1-eta)/4, (1+eta)/4, -(1+eta)/4])
            Neta = np.array([-(1-xi)/4, -(1+xi)/4, (1+xi)/4, (1-xi)/4])
            J11 = Nxi @ p[:,0]; J12 = Nxi @ p[:,1]
            J21 = Neta @ p[:,0]; J22 = Neta @ p[:,1]
            return np.array([[J11, J12], [J21, J22]])
        for ig in range(2):
            xi = gauss_xi[ig]
            for jg in range(2):
                eta = gauss_xi[jg]
                w = gauss_w[ig] * gauss_w[jg]
                Jmat = J(xi, eta)
                detJ = np.linalg.det(Jmat)
                invJ = np.linalg.inv(Jmat)
                Nval = np.array([(1-xi)*(1-eta)/4, (1+xi)*(1-eta)/4,
                                 (1+xi)*(1+eta)/4, (1-xi)*(1+eta)/4])
                Nxi = np.array([-(1-eta)/4, (1-eta)/4, (1+eta)/4, -(1+eta)/4])
                Neta = np.array([-(1-xi)/4, -(1+xi)/4, (1+xi)/4, (1-xi)/4])
                gradN = np.zeros((4,2))
                for i in range(4):
                    gradN[i,:] = invJ @ [Nxi[i], Neta[i]]
                for i in range(4):
                    for j in range(4):
                        iiM.append(ids[i]); jjM.append(ids[j])
                        valM.append(Nval[i]*Nval[j]*detJ*w)
                        iiK.append(ids[i]); jjK.append(ids[j])
                        valK.append(diffusion * np.dot(gradN[i], gradN[j]) * detJ * w)
    M = coo_matrix((valM, (iiM, jjM)), shape=(N,N)).tocsr()
    K = coo_matrix((valK, (iiK, jjK)), shape=(N,N)).tocsr()
    return M, K

# =============================================================================
# 7. PINN 浓度网络
# =============================================================================

class PINNConcentrationNet(nn.Module):
    def __init__(self, hidden_dim=64, activation='tanh', seed=42):
        super().__init__()
        torch.manual_seed(seed)
        act = nn.Tanh if activation == 'tanh' else nn.ReLU
        self.net = nn.Sequential(
            nn.Linear(2, hidden_dim), act(),
            nn.Linear(hidden_dim, hidden_dim), act(),
            nn.Linear(hidden_dim, 1), nn.Sigmoid()
        )
    def forward(self, x):
        return self.net(x)

def train_pinn(net, optimizer, pts_t, target, epochs):
    net.train()
    loss_fn = nn.MSELoss()
    for _ in range(epochs):
        optimizer.zero_grad()
        pred = net(pts_t)
        loss = loss_fn(pred, target)
        loss.backward()
        optimizer.step()

def predict_numpy(net, pts):
    net.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(pts, dtype=np.float32).reshape(-1,2)).to(device)
        return net(x).cpu().numpy().astype(np.float64).reshape(-1)

# =============================================================================
# 8. DCM 运输求解器
# =============================================================================

def solve_transport_dcm(mesh, pde, uh, Ph, elem2dof, T_end, dt,
                        diffusion_solver='vem',
                        pinn_hidden=64, pinn_lr=1e-3,
                        epochs_init=20000, epochs_ncm=5000, epochs_sync=100):
    # 组装扩散矩阵
    if diffusion_solver == 'vem':
        M, Kdiff = assemble_scalar_vem(mesh, pde.d_m)
    else:
        M, Kdiff = assemble_diffusion_fem(mesh, pde.d_m)

    # 初始速度场
    u_cell = projected_velocity_at_cell_centers(mesh, uh, Ph, elem2dof)
    velocity_sampler = cell_center_sampler(mesh, u_cell)

    nsteps = max(1, int(math.ceil(T_end / dt)))
    A_mat = pde.phi * M + dt * Kdiff
    solve_free = factorized(A_mat.tocsc())

    # 初始化PINN到初始浓度
    net = PINNConcentrationNet(hidden_dim=pinn_hidden).to(device)
    optimizer = optim.Adam(net.parameters(), lr=pinn_lr)
    dof_pts = mesh.node
    dof_pts_t = torch.from_numpy(dof_pts.astype(np.float32)).to(device)
    C0 = pde.c_initial(dof_pts)
    C0_t = torch.from_numpy(C0.astype(np.float32).reshape(-1,1)).to(device)
    train_pinn(net, optimizer, dof_pts_t, C0_t, epochs_init)

    for n in range(1, nsteps+1):
        t_np1 = n * dt
        # A. 特征追踪
        dep = departure_points_rk4(dof_pts, velocity_sampler, dt, pde.phi, pde.L)
        C_target_np = predict_numpy(net, dep).reshape(-1,1)
        C_target_t = torch.from_numpy(C_target_np.astype(np.float32)).to(device)

        # B. 训练网络到C_target (DCM advection)
        train_pinn(net, optimizer, dof_pts_t, C_target_t, epochs_ncm)

        # C. 评估网络在DOF点
        C_char = predict_numpy(net, dof_pts)

        # D. 体积源项
        def source_fun(pts): return pde.c_source(pts, t_np1)
        F_source = np.zeros(len(dof_pts))
        for ids in mesh.elem:
            poly = mesh.node[np.array(ids)]
            val = float(integral_polygon(source_fun, poly))
            for i in ids:
                F_source[i] += val / len(ids)

        # E. 隐式扩散
        rhs = pde.phi * (M @ C_char) + dt * F_source
        C_new = solve_free(rhs)
        C_new = np.clip(C_new, 0.0, 1.0)

        # F. 同步训练
        C_new_t = torch.from_numpy(C_new.astype(np.float32).reshape(-1,1)).to(device)
        train_pinn(net, optimizer, dof_pts_t, C_new_t, epochs_sync)

    # 最终解
    C_final = predict_numpy(net, dof_pts)
    return C_final, net

# =============================================================================
# 9. 误差计算
# =============================================================================

def compute_error(C_num, mesh, pde, t, M):
    C_exact = pde.exact_c(mesh.node, t)
    diff = C_num - C_exact
    l2 = math.sqrt(diff @ (M @ diff))
    norm_exact = math.sqrt(C_exact @ (M @ C_exact))
    return {
        'l2': l2,
        'rel_l2': l2 / max(norm_exact, 1e-14),
        'linf': float(np.max(np.abs(diff)))
    }

# =============================================================================
# 10. 主实验
# =============================================================================

def run_experiment(n=40, T_end=1.0, dt=0.01, d_m=1e-4, phi=1.0,
                   diffusion_solver='vem',
                   pinn_hidden=64, pinn_lr=1e-3,
                   epochs_init=20000, epochs_ncm=5000, epochs_sync=100):
    pde = manufactured_solution_problem(L=1.0, phi=phi, d_m=d_m)
    node, elem = make_quad_mesh(n, n, L=1.0)
    mesh = MeshData(node, elem)

    print(f"=== 网格 {n}x{n}, 扩散求解器: {diffusion_solver} ===")

    # 初始浓度采样器（仅用于首次Darcy，这里浓度为常数0.5，不影响粘度）
    def init_sampler(pts): return pde.c_initial(pts)
    pde.concentration_sampler = init_sampler

    uh, ph, Ph, elem2dof = solve_darcy_mixed_vem(mesh, pde)

    C_final, net = solve_transport_dcm(
        mesh, pde, uh, Ph, elem2dof, T_end, dt,
        diffusion_solver=diffusion_solver,
        pinn_hidden=pinn_hidden, pinn_lr=pinn_lr,
        epochs_init=epochs_init, epochs_ncm=epochs_ncm, epochs_sync=epochs_sync
    )

    # 误差
    if diffusion_solver == 'vem':
        M, _ = assemble_scalar_vem(mesh, d_m)
    else:
        M, _ = assemble_diffusion_fem(mesh, d_m)
    err = compute_error(C_final, mesh, pde, T_end, M)
    print(f"L2 error: {err['l2']:.6e}, rel L2: {err['rel_l2']:.6e}, Linf: {err['linf']:.6e}")

    # 简单保存误差图
    fig, ax = plt.subplots()
    ax.bar(['L2', 'rel_L2', 'Linf'], [err['l2'], err['rel_l2'], err['linf']])
    ax.set_title(f"Error vs exact ({diffusion_solver})")
    fig.tight_layout()
    os.makedirs("results", exist_ok=True)
    fig.savefig(f"results/error_{diffusion_solver}.png")
    plt.close(fig)

    return err

if __name__ == "__main__":
    # 参数
    n = 100
    T_end = 1.0
    dt = 0.001
    d_m = 1e-4
    phi = 1.0

    print("===== VEM 扩散 =====")
    err_vem = run_experiment(n=n, T_end=T_end, dt=dt, d_m=d_m, phi=phi,
                             diffusion_solver='vem',
                             pinn_hidden=100, pinn_lr=5e-4,
                             epochs_init=35000, epochs_ncm=15000, epochs_sync=350)

    print("\n===== FEM 扩散 =====")
    err_fem = run_experiment(n=n, T_end=T_end, dt=dt, d_m=d_m, phi=phi,
                             diffusion_solver='fem',
                             pinn_hidden=100, pinn_lr=5e-4,
                             epochs_init=35000, epochs_ncm=15000, epochs_sync=350)

    print("\n完成。")