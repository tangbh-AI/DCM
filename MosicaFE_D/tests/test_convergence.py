import numpy as np
import pytest
from MosicaFE_D import *
from MosicaFE_D.postprocess.errors import compute_errors


@pytest.mark.parametrize('family',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_concentration_errors_against_analytic_integrals(family):
    from MosicaFE_D.benchmarks.example32 import ExactFields
    from MosicaFE_D.postprocess.errors import compute_concentration_errors
    mesh=MeshFactory.create(family,3,box=(-1,2,0,2))
    exact=ExactFields(lambda x,t:np.zeros(len(x)),lambda x,t:np.zeros_like(x),
        lambda x,t:x[:,0]+2*x[:,1]+t,lambda x,t:np.broadcast_to([1.,2.],x.shape))
    t=.7
    values=exact.concentration(mesh.vertices,t)+.2*(mesh.vertices[:,0]+1)
    error=compute_concentration_errors(mesh,values,exact,t)
    # Integral of (.2*(x+1))^2 on [-1,2] x [0,2] is .04*18.
    assert error['concentration_l2']==pytest.approx(.2*np.sqrt(18),abs=1e-12)
    assert error['concentration_h1_semi']==pytest.approx(.2*np.sqrt(6),abs=1e-12)
    assert error['concentration_linf_nodes']==pytest.approx(.6,abs=1e-12)
    exact_norm_squared=6*((.5+2+t)**2+3**2/12+4*2**2/12)
    assert error['concentration_relative_l2']==pytest.approx(np.sqrt(.04*18/exact_norm_squared))
    flow=MVEMSolver(mesh,model=DarcyModel()).solve(t=.1)
    combined=compute_errors(mesh,flow,values,exact,t).to_dict()
    for key,value in error.items(): assert combined[key]==value


@pytest.mark.slow
def test_anisotropic_darcy_rates():
    errors=[]
    for n in (4,8,16):
        mesh=MeshFactory.quadrilateral(n); model=MiscibleModel.from_benchmark('test2')
        sol=MVEMSolver(mesh,model=model.darcy).solve(t=1.)
        assert np.linalg.norm(sol.local_balance_residual)<1e-9
        errors.append(compute_errors(mesh,sol,None,model.exact,1.))
    # This velocity's Jacobian belongs to K grad(P2), unlike the vortex of Example32.
    assert 1.6<np.log2(errors[-2].velocity_l2/errors[-1].velocity_l2)<2.4
    assert .8<np.log2(errors[-2].pressure_l2/errors[-1].pressure_l2)<1.3
