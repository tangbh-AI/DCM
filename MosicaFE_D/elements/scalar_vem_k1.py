from dataclasses import dataclass
import numpy as np
from ..core.quadrature import PolygonQuadrature


def linear_basis(x, center, h):
    return np.column_stack((np.ones(len(x)),(x-center)/h))


@dataclass
class ScalarLocalData:
    Pi: np.ndarray
    D: np.ndarray
    M: np.ndarray
    K: np.ndarray
    H_M: np.ndarray


class ConformingVEMElement:
    def __init__(self, order=1, mass_stabilization=1., stiffness_stabilization=1.):
        if order != 1 or mass_stabilization <= 0 or stiffness_stabilization <= 0:
            raise ValueError("Only order one and positive stabilizations supported")
        self.order = order
        self.mass_scale, self.stiffness_scale = mass_stabilization, stiffness_stabilization
        self._geometry_cache={}

    def build_local(self, mesh, k, diffusion=1.):
        key=(id(mesh),k)
        if key in self._geometry_cache:
            base,R=self._geometry_cache[key]
            tensor=np.asarray(diffusion)
            tensor=float(tensor)*np.eye(2) if tensor.ndim==0 else tensor
            if tensor.shape!=(2,2) or not np.allclose(tensor,tensor.T) or np.linalg.eigvalsh(tensor).min() < -1e-14:
                raise ValueError("Diffusion must be symmetric nonnegative definite")
            H_D=np.zeros((3,3)); H_D[1:,1:]=mesh.areas[k]/mesh.diameters[k]**2*tensor
            K=base.Pi.T@H_D@base.Pi+self.stiffness_scale*np.linalg.norm(tensor,2)*(R.T@R)
            return ScalarLocalData(base.Pi,base.D,base.M,(K+K.T)/2,base.H_M)
        p = mesh.vertices[mesh.cells[k]]; n = len(p)
        h, area, center = mesh.diameters[k],mesh.areas[k],mesh.centroids[k]
        D = linear_basis(p,center,h)
        grad = np.zeros((2,n))
        for i in range(n):
            edge = np.roll(p,-1,axis=0)[i]-p[i]
            normal_ds = np.array([edge[1],-edge[0]])
            grad[:,i] += normal_ds/(2*area)
            grad[:,(i+1)%n] += normal_ds/(2*area)
        Pi = np.vstack((np.zeros(n),h*grad))
        Pi[0] = 1/n - D[:,1:].mean(axis=0)@Pi[1:]
        R = np.eye(n)-D@Pi
        x,w = PolygonQuadrature(mesh,5).cell(k)
        m = linear_basis(x,center,h)
        H = m.T@(w[:,None]*m)
        M = Pi.T@H@Pi + self.mass_scale*area/n*(R.T@R)
        tensor = np.asarray(diffusion)
        tensor = float(tensor)*np.eye(2) if tensor.ndim == 0 else tensor
        if tensor.shape != (2,2) or not np.allclose(tensor,tensor.T) or np.linalg.eigvalsh(tensor).min() < -1e-14:
            raise ValueError("Diffusion must be symmetric nonnegative definite")
        H_D = np.zeros((3,3)); H_D[1:,1:] = area/h**2*tensor
        K = Pi.T@H_D@Pi + self.stiffness_scale*np.linalg.norm(tensor,2)*(R.T@R)
        data=ScalarLocalData(Pi,D,(M+M.T)/2,(K+K.T)/2,H)
        self._geometry_cache[key]=(data,R)
        return data
