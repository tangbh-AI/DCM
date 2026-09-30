import numpy as np
import pytest
from MosicaFE_D.core.mesh import MeshFactory
from MosicaFE_D.core.quadrature import PolygonQuadrature, edge_rule
from MosicaFE_D.core.locator import PointLocator
from MosicaFE_D.elements.mixed_vem_k1 import MixedVEMElement, grad_basis
from MosicaFE_D.elements.scalar_vem_k1 import ConformingVEMElement
from MosicaFE_D.transport.reconstruction import VEMContinuousReconstruction


@pytest.mark.parametrize('kind',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_geometry_quadrature_locator(kind):
    mesh = MeshFactory.create(kind,4,box=(2,4,-1,2))
    assert abs(mesh.areas.sum()-6) < 1e-11
    assert mesh.n_vertices-mesh.n_edges+mesh.n_cells == 1
    q = PolygonQuadrature(mesh,5); locator = PointLocator(mesh)
    integral = np.zeros(6)
    for k in range(mesh.n_cells):
        x,w = q.cell(k)
        assert (w>0).all()
        assert np.all(locator.locate(x).cell_ids == k)
        assert abs(w.sum()-mesh.areas[k]) < 1e-12
        integral += w@np.column_stack((x[:,0]*0+1,x[:,0],x[:,1],x[:,0]**2,x[:,0]*x[:,1],x[:,1]**2))
    assert np.allclose(integral,[6,18,3,56,9,6],atol=2e-11)
    assert not locator.locate([[1,0]]).inside_mask[0]
    # Compare the spatial locator to independent ray crossing away from edges.
    points = np.random.default_rng(8).uniform([2,-1],[4,2],(300,2))
    loc = locator.locate(points)
    assert loc.inside_mask.all()
    for x,k in zip(points,loc.cell_ids):
        p=mesh.vertices[mesh.cells[k]]; b=np.roll(p,-1,axis=0)
        crossing=(p[:,1]>x[1]) != (b[:,1]>x[1])
        count=sum(x[0] < a[0]+(x[1]-a[1])*(bb[0]-a[0])/(bb[1]-a[1])
                  for a,bb in zip(p[crossing],b[crossing]))
        assert count%2 == 1


def test_original_t4_topology():
    for n in (2,4,8):
        m=MeshFactory.nonconvex_t4(n)
        assert (m.n_cells,m.n_vertices,m.n_edges,len(m.boundary_edges)) == (n*n,3*n*n+1,4*n*n,4*n)
        assert abs(m.h_max-np.sqrt(34)/(4*n)) < 1e-12
        if n>2:
            expected=np.array([[0,0],[.75,.25],[1,0],[1.25,.75],[1,1],[.75,1.25],[0,1],[.25,.75]])
            assert np.allclose(n*m.vertices[m.cells[n+1]]-[1,1],expected)


@pytest.mark.parametrize('kind',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
@pytest.mark.parametrize('tensor',[np.eye(2),np.diag([1.,1000.]),np.array([[2.,.3],[.3,1.]])])
def test_mvem_independent_polynomial_consistency(kind,tensor):
    mesh=MeshFactory.create(kind,3)
    element=MixedVEMElement(); rng=np.random.default_rng(7)
    for k in range(mesh.n_cells):
        data=element.build_local(mesh,k,tensor)
        assert data.identity_error < 1e-11
        assert np.allclose(data.A,data.A.T)
        assert np.linalg.eigvalsh(data.A).min()>0
        # Independently integrate physical v=K grad(a*x+b*y+c*x²+d*xy+e*y²).
        a,b,c,d,e=rng.normal(size=5)
        def v(x):
            return np.column_stack((a+2*c*x[:,0]+d*x[:,1],b+d*x[:,0]+2*e*x[:,1]))@tensor.T
        dofs=[]
        for edge in mesh.cell_edges[k]:
            x,w,xi=edge_rule(mesh,edge,8); flux=v(x)@mesh.edge_normals[edge]
            dofs.extend((w@flux,(w*xi)@flux))
        dofs.append(mesh.areas[k]*(2*c*tensor[1,0]+d*(tensor[1,1]-tensor[0,0])-2*e*tensor[0,1]))
        dofs=np.array(dofs)
        x,w=PolygonQuadrature(mesh,6).cell(k)
        projected=np.einsum('qai,a->qi',grad_basis(x,mesh.centroids[k],mesh.diameters[k])@tensor.T,data.Pi@dofs)
        assert np.allclose(projected,v(x),rtol=1e-10,atol=1e-9)
        energy=np.einsum('q,qi,ij,qj',w,v(x),np.linalg.inv(tensor),v(x))
        assert np.isclose(dofs@data.A@dofs,energy,rtol=1e-9,atol=1e-10)


@pytest.mark.parametrize('kind',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_scalar_vem_and_continuous_reconstruction(kind):
    mesh=MeshFactory.create(kind,3); element=ConformingVEMElement()
    f=lambda p: 2+3*p[:,0]-4*p[:,1]
    reconstruction=VEMContinuousReconstruction(mesh,f(mesh.vertices))
    for k in range(mesh.n_cells):
        data=element.build_local(mesh,k,np.array([[2.,.4],[.4,1.]]))
        assert np.allclose(data.Pi@data.D,np.eye(3),atol=2e-12)
        assert np.linalg.eigvalsh(data.M).min()>0
        assert np.linalg.norm(data.K@np.ones(len(mesh.cells[k]))) < 1e-11
        assert np.linalg.eigvalsh(data.K).min()>-1e-11
        assert np.allclose(data.D.T@data.M@data.D,data.H_M,atol=1e-12)
        x,w=PolygonQuadrature(mesh).cell(k)
        assert np.allclose(reconstruction(x),f(x),atol=1e-12)


def test_five_mode_projection_cannot_reproduce_rotation():
    """Documents a real spec conflict: second order for all affine fields is impossible."""
    mesh=MeshFactory.quadrilateral(1); data=MixedVEMElement().build_local(mesh,0)
    x,w=PolygonQuadrature(mesh).cell(0); v=np.column_stack((-x[:,1]+.5,x[:,0]-.5))
    basis=grad_basis(x,mesh.centroids[0],mesh.diameters[0])
    load=np.einsum('q,qi,qai->a',w,v,basis)
    fit=np.einsum('qai,a->qi',basis,np.linalg.solve(data.G,load))
    assert np.sqrt(np.sum(w*np.sum((fit-v)**2,axis=1))) > .4
