class H1VEMSpace:
    def __init__(self, mesh):
        self.mesh, self.ndof, self.cell_dofs = mesh, mesh.n_vertices, mesh.cells
