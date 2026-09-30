from dataclasses import dataclass
import time
import numpy as np
from scipy.sparse import coo_matrix, bmat, csr_matrix
from ..elements.mixed_vem_k1 import MixedVEMElement, grad_basis
from ..elements.enhanced_mixed_vem_k1 import EnhancedMixedVEMElement
from ..spaces.hdiv_vem import HDivVEMSpace
from ..core.quadrature import PolygonQuadrature, edge_rule
from ..core.locator import PointLocator
from ..transport.reconstruction import VEMContinuousReconstruction
from ..physics.darcy import as_tensor
from .linear import LinearSystem, LinearSolver


class CompatibilityError(ValueError):
    pass


class ProjectedVelocityEvaluator:
    def __init__(self, mesh, locals, space, dofs, locator=None, basis=grad_basis):
        self.mesh, self.locals = mesh, locals
        self.locator = locator or PointLocator(mesh)
        self.coefficients = np.array([data.Pi@dofs[ids] for data,ids in zip(locals,space.cell_dofs)])
        self.offset=np.empty((mesh.n_cells,2)); self.jacobian=np.empty((mesh.n_cells,2,2))
        for k,data in enumerate(locals):
            points=mesh.centroids[k]+mesh.diameters[k]*np.array([[0.,0.],[1.,0.],[0.,1.]])
            values=np.einsum('qai,a->qi',basis(points,mesh.centroids[k],mesh.diameters[k])@data.tensor.T,self.coefficients[k])
            self.offset[k]=values[0]
            self.jacobian[k]=(values[1:]-values[0]).T/mesh.diameters[k]

    def in_cells(self, points, cells):
        points=np.asarray(points,dtype=float); cells=np.asarray(cells,dtype=int)
        if np.any(cells<0) or np.any(cells>=self.mesh.n_cells):
            raise ValueError('Invalid velocity cell IDs')
        return self.offset[cells]+np.einsum('qij,qj->qi',self.jacobian[cells],points-self.mesh.centroids[cells])

    def __call__(self, points):
        points = np.atleast_2d(points)
        loc = self.locator.locate(points)
        if not loc.inside_mask.all():
            raise ValueError("Velocity requested outside mesh")
        return self.in_cells(points,loc.cell_ids)


@dataclass
class DarcySolution:
    velocity_dofs: np.ndarray
    pressure: np.ndarray
    velocity: ProjectedVelocityEvaluator
    pressure_mean: float
    local_balance_residual: np.ndarray
    global_balance_residual: float
    augmented_residual: float
    factorization_info: dict
    time: float


class MVEMSolver:
    def __init__(self, mesh, element=None, model=None, order=1, compatibility_tol=1e-10,
                 permeability_sampling="cell_average"):
        if model is None and element is not None and hasattr(element,"permeability"):
            model,element = element,None
        if model is None:
            raise ValueError("DarcyModel is required")
        if permeability_sampling not in ("cell_average","cell_center"):
            raise ValueError("Unknown permeability sampling")
        self.mesh,self.model = mesh,model
        self.element = element or EnhancedMixedVEMElement(order)
        self.space,self.linear_solver = HDivVEMSpace(mesh),LinearSolver()
        self.quad,self.locator = PolygonQuadrature(mesh),PointLocator(mesh)
        self.reconstruction = VEMContinuousReconstruction(mesh,locator=self.locator)
        self.compatibility_tol,self.permeability_sampling = compatibility_tol,permeability_sampling

    def assemble(self,t=0.,concentration=None):
        started = time.perf_counter()
        m,s = self.mesh,self.space
        if concentration is None:
            concentration = np.zeros(m.n_vertices)
        self.reconstruction.values = concentration
        sample = concentration if callable(concentration) else self.reconstruction
        rows,cols,vals,cr,cc,cv,locals = [],[],[],[],[],[],[]
        F,Q = np.zeros(s.ndof),np.zeros(m.n_cells)
        for k,ids in enumerate(s.cell_dofs):
            x,w = self.quad.cell(k); c = sample(x)
            if self.permeability_sampling == "cell_average":
                K = np.einsum('q,qij->ij',w,as_tensor(self.model.permeability(x,t,c),len(x)))/m.areas[k]
            else:
                p = m.kernel_points[k:k+1]
                K = as_tensor(self.model.permeability(p,t,sample(p)),1)[0]
            data = self.element.build_local(m,k,K); locals.append(data)
            rows.extend(np.repeat(ids,len(ids))); cols.extend(np.tile(ids,len(ids))); vals.extend(data.A.ravel())
            cr.extend([k]*len(ids)); cc.extend(ids); cv.extend(data.C)
            g = self.element.basis(x,m.centroids[k],m.diameters[k])@K.T
            force = np.broadcast_to(self.model.body_force(x,t,c),x.shape)
            F[ids] += data.Pi.T@np.einsum('q,qi,qai->a',w,force,g)
            Q[k] = w@np.broadcast_to(self.model.divergence_source(x,t,c),(len(x),))
        A = coo_matrix((vals,(rows,cols)),shape=(s.ndof,s.ndof)).tocsr()
        C = coo_matrix((cv,(cr,cc)),shape=(m.n_cells,s.ndof)).tocsr()
        U = np.zeros(s.ndof)
        for edge,normal in zip(m.boundary_edges,m.boundary_normals):
            x,w,xi = edge_rule(m,edge)
            v = np.broadcast_to(self.model.normal_flux(x,normal,t,sample(x)),(len(x),))
            sign = float(normal@m.edge_normals[edge])
            U[2*edge] = sign*(w@v); U[2*edge+1] = sign*((w*xi)@v)
        mismatch = Q.sum()-(C@U).sum()
        scale = max(1.,np.abs(Q).sum(),np.abs(C@U).sum())
        if abs(mismatch) > self.compatibility_tol*scale:
            raise CompatibilityError(f"Neumann incompatibility: integral(f)-boundary flux={mismatch:.6e}")
        free = np.setdiff1d(np.arange(s.ndof),s.boundary_dofs)
        Cf = C[:,free]; a = csr_matrix(m.areas[:,None])
        system_A = bmat([[A[free][:,free],-Cf.T,None],[Cf,None,a],[None,a.T,None]],format="csc")
        rhs = np.r_[F[free]-(A@U)[free],Q-C@U,0.]
        timing = time.perf_counter()-started
        def decode(x):
            velocity = U.copy(); velocity[free] = x[:len(free)]
            pressure = x[len(free):-1].copy()
            balance = C@velocity-Q
            return DarcySolution(velocity,pressure,
                ProjectedVelocityEvaluator(m,locals,s,velocity,self.locator,self.element.basis),
                float(m.areas@pressure/m.areas.sum()),balance,float(balance.sum()),
                float(np.linalg.norm(system_A@x-rhs)),
                {"factorizations": self.linear_solver.factorizations,"reused": self.linear_solver.reused,
                 "assembly_seconds": timing,"permeability_sampling": self.permeability_sampling,
                 "stabilization_scale": self.element.scale,
                 "element":type(self.element).__name__,"projection":self.element.projection_name,
                 "internal_dof":self.element.internal_dof,
                 "max_local_identity_error": max(d.identity_error for d in locals)},float(t))
        return LinearSystem(system_A,rhs,{"free_velocity":free,"velocity":s.ndof,"pressure":m.n_cells},
                            {"time":t,"compatibility_residual":float(mismatch)},decode)

    def solve(self,t=0.,concentration=None):
        system = self.assemble(t,concentration)
        start = time.perf_counter(); solution = self.linear_solver.solve(system)
        solution.factorization_info["solve_seconds"] = time.perf_counter()-start
        return solution
