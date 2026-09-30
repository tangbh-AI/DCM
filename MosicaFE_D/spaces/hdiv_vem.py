import numpy as np


class HDivVEMSpace:
    def __init__(self, mesh):
        self.mesh = mesh
        self.ndof = 2*mesh.n_edges + mesh.n_cells
        self.cell_dofs = [np.r_[np.column_stack((2*e,2*e+1)).ravel(),2*mesh.n_edges+k]
                          for k,e in enumerate(mesh.cell_edges)]
        self.boundary_dofs = np.column_stack((2*mesh.boundary_edges,2*mesh.boundary_edges+1)).ravel()
