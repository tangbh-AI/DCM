import numpy as np
import pytest
from MosicaFE_D import (MeshFactory, EnhancedMixedVEMElement, MVEMSolver,
                        DarcyModel, MiscibleModel)
from MosicaFE_D.core.quadrature import PolygonQuadrature, edge_rule
from MosicaFE_D.postprocess.errors import compute_errors


FAMILIES=['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4']


@pytest.mark.parametrize('family',FAMILIES)
@pytest.mark.parametrize('tensor',[np.eye(2),np.diag([1.,1000.]),np.array([[2.,.3],[.3,1.]])])
def test_full_affine_independent_moments_and_energy(family,tensor):
    mesh=MeshFactory.create(family,3,box=(2,4,-1,2))
    element=EnhancedMixedVEMElement(); quad=PolygonQuadrature(mesh,7)
    rng=np.random.default_rng(23)
    for k in range(mesh.n_cells):
        a=rng.normal(size=2); J=rng.normal(size=(2,2))
        field=lambda x: a+x@J.T
        data=element.build_local(mesh,k,tensor); dofs=[]
        for edge in mesh.cell_edges[k]:
            x,w,xi=edge_rule(mesh,edge,8); flux=field(x)@mesh.edge_normals[edge]
            dofs.extend([w@flux,(w*xi)@flux])
        x,w=quad.cell(k); h=mesh.diameters[k]; relative=x-mesh.centroids[k]
        rotation=np.column_stack((relative[:,1],-relative[:,0]))/h**2
        dofs.append(np.einsum('q,qi,qi->',w,field(x),rotation))
        dofs=np.array(dofs)
        projected=np.einsum('qai,a->qi',element.basis(x,mesh.centroids[k],h)@tensor.T,data.Pi@dofs)
        assert np.allclose(projected,field(x),rtol=1e-9,atol=1e-9)
        assert data.identity_error<1e-11
        assert np.linalg.eigvalsh(data.A).min()>0
        assert np.allclose(data.Pi@data.D,np.eye(6),atol=1e-10)
        energy=np.einsum('q,qi,ij,qj->',w,field(x),np.linalg.inv(tensor),field(x))
        assert np.isclose(dofs@data.A@dofs,energy,rtol=1e-9,atol=1e-9)


@pytest.mark.parametrize('family',FAMILIES)
def test_global_rotating_affine_field(family):
    mesh=MeshFactory.create(family,3)
    velocity=lambda x: np.column_stack((1-2*x[:,1],2*x[:,0]-1))
    K=np.array([[2.,.3],[.3,1.]])
    model=DarcyModel(permeability=lambda x,t,c:K,
        body_force=lambda x,t,c:velocity(x)@np.linalg.inv(K).T+1,
        normal_flux=lambda x,n,t,c:velocity(x)@n)
    sol=MVEMSolver(mesh,model=model).solve()
    assert np.allclose(sol.velocity(mesh.kernel_points),velocity(mesh.kernel_points),atol=1e-10)
    assert np.allclose(sol.pressure,mesh.centroids.sum(axis=1)-1,atol=1e-10)
    assert np.linalg.norm(sol.local_balance_residual)<1e-10


@pytest.mark.slow
@pytest.mark.parametrize('family',FAMILIES)
def test_example32_enhanced_flow_rates(family):
    errors=[]; sizes=[]
    for n in (8,16):
        mesh=MeshFactory.create(family,n); model=MiscibleModel.from_benchmark('example32')
        sol=MVEMSolver(mesh,model=model.darcy).solve(t=1.)
        assert np.linalg.norm(sol.local_balance_residual)<1e-9
        assert abs(sol.pressure_mean)<1e-11
        errors.append(compute_errors(mesh,sol,None,model.exact,1.)); sizes.append(mesh.h_max)
    rate=lambda name: np.log(getattr(errors[0],name)/getattr(errors[1],name))/np.log(sizes[0]/sizes[1])
    assert 1.6<rate('velocity_l2')<2.4
    assert .8<rate('pressure_l2')<1.3
