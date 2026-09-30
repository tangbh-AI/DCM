import numpy as np
from vem_t import make_mesh, Config, Example32
from vem_t.mesh import PolygonMesh
from vem_t.solver import MixedDarcyVEM, ScalarVEM, polygon_quadrature


def test_geometry_topology_quadrature_and_location():
    rng=np.random.default_rng(42)
    for kind in ('hexagon','nonconvex'):
        for n in (3,4,8):
            mesh=make_mesh(kind,n)
            assert abs(mesh.areas.sum()-1)<1e-12
            counts=np.bincount(np.concatenate(mesh.cell_edges))
            assert set(counts)<={1,2}
            signs=np.zeros(len(mesh.edges))
            for e,s in zip(mesh.cell_edges,mesh.cell_edge_signs): signs[e]+=s
            assert np.all(signs[counts==2]==0)
            for k,ids in enumerate(mesh.cells):
                v=mesh.vertices[ids]; q,w=polygon_quadrature(v,mesh.centers[k],4)
                assert np.all(w>0)
                assert np.isclose(w.sum(),mesh.areas[k],atol=1e-13)
                assert np.allclose(w@q,mesh.areas[k]*mesh.centers[k],atol=1e-13)
                assert np.all(mesh.locate(q)==k)
            pts=rng.random((2000,2)); loc=mesh.locate(pts)
            assert np.all(loc>=0)
            # Independent ray casting checks the owning polygon, not nearest center.
            for p,k in zip(pts,loc):
                v=mesh.vertices[mesh.cells[k]]; crossings=0
                for a,b in zip(v,np.roll(v,-1,axis=0)):
                    if (a[1]>p[1]) != (b[1]>p[1]):
                        crossings += p[0] < a[0]+(p[1]-a[1])*(b[0]-a[0])/(b[1]-a[1])
                assert crossings%2==1
            assert np.all(mesh.locate(np.array([[-.1,.5],[1.1,.5]]))==-1)


def test_orientation_and_scalar_consistency():
    rng=np.random.default_rng(9)
    for kind in ('hexagon','nonconvex'):
        m=make_mesh(kind,4)
        # Cycle starting vertices to include a reflex first corner; reverse winding.
        altered=PolygonMesh(m.vertices,[np.roll(c,i%len(c))[::-1] for i,c in enumerate(m.cells)],kind,4)
        assert np.allclose(altered.areas,m.areas)
        darcy=MixedDarcyVEM(Example32(),altered,Config()); scalar=ScalarVEM(darcy,Config())
        xy=m.vertices; affine=1+2*xy[:,0]-3*xy[:,1]
        for k,L in enumerate(scalar.locals):
            ids=altered.cells[k]; D=np.vstack([scalar.basis(p,k) for p in xy[ids]])
            assert np.allclose(L['P']@D,np.eye(3),atol=1e-11)
            assert np.linalg.eigvalsh(L['M']).min()>0
            assert np.linalg.eigvalsh(L['S']).min()>-1e-11
            assert np.allclose(L['S']@np.ones(len(ids)),0,atol=1e-11)
        co=(scalar.projector@affine).reshape(-1,3)
        vals=scalar._reconstruct(scalar.qpoints,np.r_[affine,co[:,0]])
        assert np.allclose(vals,1+2*scalar.qpoints[:,0]-3*scalar.qpoints[:,1],atol=1e-12)
        arbitrary=rng.normal(size=scalar.V); zero=np.zeros((m.num_cells,6))
        rhs=scalar.characteristic_rhs(arbitrary,0,.02,zero)
        assert np.allclose(rhs,scalar.M@arbitrary,atol=1e-12)
        vel=darcy.solve(.5)['projected_velocity_coefficients']
        assert np.allclose(scalar.characteristic_rhs(np.ones(scalar.V),0,1e-5,vel),scalar.M@np.ones(scalar.V),atol=1e-12)
        sol=darcy.solve(1)
        assert sol['mass_residual_l2']<1e-10
        assert abs(m.areas@sol['pressure'])<1e-12
