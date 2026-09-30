import numpy as np
from scipy.sparse import coo_matrix
from ..core.sampling import Sampling
from ..core.quadrature import edge_rule
from ..elements.scalar_vem_k1 import ConformingVEMElement, linear_basis
from ..physics.darcy import as_tensor
from ..transport.reconstruction import VEMContinuousReconstruction
from .linear import LinearSolver


class VEMSolver:
    def __init__(self,mesh,element=None,model=None,order=1):
        if model is None and element is not None and hasattr(element,"diffusion"):
            model,element = element,None
        if model is None:
            raise ValueError("TransportModel required")
        self.mesh,self.model = mesh,model
        self.element = element or ConformingVEMElement(order)
        self.locals = [self.element.build_local(mesh,k) for k in range(mesh.n_cells)]
        self.sampling = Sampling.from_mesh(mesh)
        self.linear_solver = LinearSolver()
        self.M = self._assemble([d.M for d in self.locals])
        # Porosity is discretized by cell quadrature average in the storage matrix.
        phi_cells = [np.average(model.phi(self.sampling.points[sl]),weights=self.sampling.weights[sl])
                     for sl in self.sampling.slices]
        self.storage = self._assemble([p*d.M for p,d in zip(phi_cells,self.locals)])
        self.reconstruction = VEMContinuousReconstruction(mesh,locals=self.locals)

    def _assemble(self, matrices):
        rows,cols,vals = [],[],[]
        for ids,mat in zip(self.mesh.cells,matrices):
            rows.extend(np.repeat(ids,len(ids))); cols.extend(np.tile(ids,len(ids))); vals.extend(mat.ravel())
        return coo_matrix((vals,(rows,cols)),shape=(self.mesh.n_vertices,)*2).tocsr()

    def interpolate_initial(self,fun):
        return np.broadcast_to(fun(self.mesh.vertices),(self.mesh.n_vertices,)).copy()

    def solve_step(self,c_characteristic_nodes,c_characteristic_quadrature,velocity,t_next,dt,
                   previous_nodes=None,reference_quadrature=None):
        if dt <= 0:
            raise ValueError("dt must be positive")
        m = self.mesh; F = np.zeros(m.n_vertices); increment=np.zeros(m.n_vertices); matrices = []
        cn,cq = np.asarray(c_characteristic_nodes),np.asarray(c_characteristic_quadrature)
        if (previous_nodes is None)!=(reference_quadrature is None):
            raise ValueError('Provide previous_nodes and reference_quadrature together')
        for k,(ids,sl) in enumerate(zip(m.cells,self.sampling.slices)):
            x,w = self.sampling.points[sl],self.sampling.weights[sl]
            # In-cell evaluation avoids ambiguous ties on internal interfaces.
            u = velocity.in_cells(x,np.full(len(x),k)) if hasattr(velocity,"in_cells") else velocity(x)
            D = np.einsum('q,qij->ij',w,as_tensor(self.model.diffusion(x,t_next,u,cq[sl]),len(x)))/m.areas[k]
            matrices.append(self.element.build_local(m,k,D).K)
            projected_tests = linear_basis(x,m.centroids[k],m.diameters[k])@self.locals[k].Pi
            if previous_nodes is not None:
                phi=np.average(self.model.phi(x),weights=w)
                increment[ids]+=projected_tests.T@(w*phi*(cq[sl]-reference_quadrature[sl]))
            source = np.broadcast_to(self.model.source(x,t_next,cq[sl]),(len(x),))
            F[ids] += projected_tests.T@(w*source)
        self.reconstruction.values = cn
        for edge,normal in zip(m.boundary_edges,m.boundary_normals):
            x,w,xi = edge_rule(m,edge)
            flux = np.broadcast_to(self.model.diffusive_flux(x,normal,t_next,self.reconstruction(x)),(len(x),))
            F[m.edges[edge]] += np.array([w*(.5-xi),w*(.5+xi)])@flux
        K = self._assemble(matrices)
        A = self.storage+dt*K
        base=cn if previous_nodes is None else np.asarray(previous_nodes)
        rhs = self.storage@base + increment + dt*F
        if self.model.dirichlet is not None:
            fixed = np.unique(m.edges[m.boundary_edges]); free = np.setdiff1d(np.arange(m.n_vertices),fixed)
            answer = np.zeros(m.n_vertices)
            answer[fixed] = self.model.dirichlet(m.vertices[fixed],t_next)
            answer[free] = self.linear_solver.splu(A[free][:,free],(rhs-A@answer)[free])
        else:
            answer = self.linear_solver.splu(A,rhs)
        self.last_info = {"factor_reused":self.linear_solver.reused,
                          "storage_mass_residual":float(np.ones(m.n_vertices)@(self.storage@(answer-base)-increment-dt*F)),
                          "transport_mass_increment":float(increment.sum()),
                          "source_integral":float(F.sum())}
        return answer
