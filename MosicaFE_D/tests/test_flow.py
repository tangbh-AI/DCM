import numpy as np
import pytest
from MosicaFE_D.core.mesh import MeshFactory
from MosicaFE_D.physics.darcy import DarcyModel
from MosicaFE_D.solvers.mvem import MVEMSolver, CompatibilityError


@pytest.mark.parametrize('kind',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_pressure_sign_conservation_and_tensor(kind):
    mesh=MeshFactory.create(kind,3)
    K=np.array([[2.,.2],[.2,1.]])
    # p=x+y-1, u=(1,2), g=K^-1 u+grad p.
    model=DarcyModel(permeability=lambda x,t,c:K,
        body_force=lambda x,t,c: np.broadcast_to(np.linalg.solve(K,[1,2])+1,x.shape),
        normal_flux=lambda x,n,t,c: np.full(len(x),n@[1,2]))
    solver=MVEMSolver(mesh,model=model)
    sol=solver.solve()
    assert np.max(np.abs(sol.velocity(mesh.centroids)-[1,2]))<1e-10
    assert np.max(np.abs(sol.pressure-(mesh.centroids.sum(axis=1)-1)))<1e-10
    assert abs(sol.pressure_mean)<1e-12
    assert np.linalg.norm(sol.local_balance_residual)<1e-10
    assert sol.augmented_residual<1e-10
    assert solver.solve().factorization_info['reused']


def test_neumann_incompatibility_rejected():
    solver=MVEMSolver(MeshFactory.quadrilateral(2),model=DarcyModel(divergence_source=lambda x,t,c:1.))
    with pytest.raises(CompatibilityError):
        solver.solve()


def test_mobility_reassembly():
    mesh=MeshFactory.quadrilateral(3)
    model=DarcyModel(permeability=lambda x,t,c:1+c,
                    body_force=lambda x,t,c:np.column_stack((x[:,1],-x[:,0])))
    solver=MVEMSolver(mesh,model=model)
    a=solver.solve(concentration=np.zeros(mesh.n_vertices))
    b=solver.solve(concentration=np.ones(mesh.n_vertices))
    assert not b.factorization_info['reused']
    assert np.allclose(b.velocity_dofs,2*a.velocity_dofs,atol=1e-11)
