import numpy as np
from .geometry import cross


def edge_rule(mesh, edge, order=6):
    z, w = np.polynomial.legendre.leggauss(max(2, (order+2)//2))
    xi = z/2
    x = mesh.edge_midpoints[edge] + xi[:,None]*mesh.edge_lengths[edge]*mesh.edge_tangents[edge]
    return x, w*mesh.edge_lengths[edge]/2, xi


class PolygonQuadrature:
    def __init__(self, mesh, order=5):
        self.mesh, self.order, self.cache = mesh, order, {}
        z,w = np.polynomial.legendre.leggauss(max(2, (order+3)//2))
        r,s = np.meshgrid((z+1)/2, (z+1)/2, indexing="ij")
        self.r, self.s = r.ravel(), s.ravel()
        self.w = (w[:,None]*w[None,:]/4).ravel()*(1-self.r)

    def cell(self, k):
        if k not in self.cache:
            p = self.mesh.vertices[self.mesh.cells[k]]
            center = self.mesh.kernel_points[k]
            a,b = p-center, np.roll(p,-1,axis=0)-center
            x = center + self.r[None,:,None]*a[:,None,:] + ((1-self.r)*self.s)[None,:,None]*b[:,None,:]
            w = cross(a,b)[:,None]*self.w
            self.cache[k] = x.reshape(-1,2), w.ravel()
        return self.cache[k]
