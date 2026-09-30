from dataclasses import dataclass
import numpy as np
from ..core.quadrature import PolygonQuadrature, edge_rule


def q_basis(x, center, h):
    X,Y = ((x-center)/h).T
    return np.column_stack((X,Y,X*X,X*Y,Y*Y))


def grad_basis(x, center, h):
    X,Y = ((x-center)/h).T
    a = np.zeros((len(x),5,2))
    a[:,0,0] = 1; a[:,1,1] = 1
    a[:,2,0] = 2*X; a[:,3,0] = Y; a[:,3,1] = X; a[:,4,1] = 2*Y
    return a/h


@dataclass
class MixedLocalData:
    A: np.ndarray
    B: np.ndarray
    G: np.ndarray
    D: np.ndarray
    Pi: np.ndarray
    C: np.ndarray
    tensor: np.ndarray
    identity_error: float

    @property
    def Bproj(self):
        return self.B


class MixedVEMElement:
    """Specification's 5-mode K grad(P2) projector, with global xi on every edge."""
    projection_name='five-mode K grad(P2)'
    internal_dof='integral(curl(v))'
    basis=staticmethod(grad_basis)
    def __init__(self, order=1, stabilization="bfm", stabilization_scale=1., debug=True):
        if order != 1 or stabilization != "bfm" or stabilization_scale <= 0:
            raise ValueError("Only order=1, stabilization='bfm', positive scale supported")
        self.order, self.scale, self.debug = order, stabilization_scale, debug
        self._cache = {}

    def build_local(self, mesh, cell, K_tensor=1.):
        K = np.asarray(K_tensor, dtype=float)
        K = float(K)*np.eye(2) if K.ndim == 0 else K
        if K.shape != (2,2) or not np.isfinite(K).all() or not np.allclose(K,K.T) or np.linalg.eigvalsh(K).min() <= 0:
            raise ValueError("Permeability must be symmetric positive definite")
        if np.array_equal(K, np.eye(2)*K[0,0]):
            key = (id(mesh), cell)
            if key not in self._cache:
                self._cache[key] = self._build(mesh,cell,np.eye(2))
            unit = self._cache[key]; lam = K[0,0]
            return MixedLocalData(unit.A/lam,unit.B,unit.G*lam,unit.D*lam,
                                  unit.Pi/lam,unit.C,K,unit.identity_error)
        return self._build(mesh,cell,K)

    def _build(self, mesh, k, K):
        edges, signs = mesh.cell_edges[k], mesh.cell_edge_signs[k]
        nd = 2*len(edges)+1
        center,h,area = mesh.centroids[k],mesh.diameters[k],mesh.areas[k]
        x,w = PolygonQuadrature(mesh,5).cell(k)
        grad = grad_basis(x,center,h)
        G = np.einsum('q,qai,ij,qbj->ab',w,grad,K,grad)
        C = np.zeros(nd); C[:-1:2] = signs
        B = -np.outer(w @ q_basis(x,center,h)/area,C)
        D = np.zeros((nd,5))
        for i,(edge,sign) in enumerate(zip(edges,signs)):
            xe,we,xi = edge_rule(mesh,edge)
            q = q_basis(xe,center,h)
            length = mesh.edge_lengths[edge]
            B[:,2*i] += sign*(we@q)/length
            B[:,2*i+1] += sign*((we*xi)@q)*12/length
            g = grad_basis(xe,center,h) @ K.T
            flux = g @ mesh.edge_normals[edge]
            D[2*i] = we @ flux
            D[2*i+1] = (we*xi) @ flux
        D[-1] = area/h**2*np.array([0,0,2*K[1,0],K[1,1]-K[0,0],-2*K[0,1]])
        err = np.linalg.norm(B@D-G)/np.linalg.norm(G)
        if self.debug and err > 1e-11:
            raise ArithmeticError(f"B D != G in cell {k}: {err:.3e}")
        Pi = np.linalg.solve(G,B)
        R = np.eye(nd)-D@Pi
        A = B.T@Pi + self.scale*np.linalg.norm(np.linalg.inv(K),2)*(R.T@R)
        return MixedLocalData((A+A.T)/2,B,G,D,Pi,C,K,float(err))


MixedVEMElementK1 = MixedVEMElement
