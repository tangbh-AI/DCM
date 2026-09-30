import numpy as np
from ..core.locator import PointLocator
from ..elements.scalar_vem_k1 import ConformingVEMElement, linear_basis


class VEMContinuousReconstruction:
    def __init__(self, mesh, values=None, locator=None, locals=None):
        self.mesh, self.values = mesh, values
        self.locator = locator or PointLocator(mesh)
        self.locals = locals or [ConformingVEMElement().build_local(mesh,k) for k in range(mesh.n_cells)]

    def __call__(self, points):
        return self.evaluate(points)

    def evaluate(self, points, values=None):
        points = np.atleast_2d(points)
        v = self.values if values is None else np.asarray(values)
        if v is None:
            raise ValueError("Provide nodal values")
        loc = self.locator.locate(points)
        if not loc.inside_mask.all():
            raise ValueError("Concentration requested outside mesh; use a boundary policy")
        result = np.empty(len(points))
        for k in np.unique(loc.cell_ids):
            mask = loc.cell_ids == k; ids = self.mesh.cells[k]
            center_value = (linear_basis(self.mesh.kernel_points[k:k+1],self.mesh.centroids[k],
                            self.mesh.diameters[k])@self.locals[k].Pi@v[ids]).item()
            tri = loc.triangle_ids[mask]
            fv = np.column_stack((np.full(mask.sum(),center_value),v[ids[tri]],v[ids[(tri+1)%len(ids)]]))
            result[mask] = np.sum(fv*loc.barycentric[mask],axis=1)
        return result
