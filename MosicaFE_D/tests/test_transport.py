import numpy as np
import pytest
from scipy.sparse import eye
from MosicaFE_D import *


def test_translation_and_rotation_rk4():
    points=np.array([[.3,.2],[.6,.4]])
    tracer=CharacteristicTracer(method='rk4')
    result=tracer.backward(points,.1,lambda x:np.broadcast_to([.5,.2],x.shape))
    assert np.allclose(result.departure,points-[.05,.02],atol=1e-14)
    v=lambda x:np.column_stack((-x[:,1],x[:,0]))
    errors=[]
    for dt in (.2,.1):
        exact=points@np.array([[np.cos(dt),-np.sin(dt)],[np.sin(dt),np.cos(dt)]])
        errors.append(np.linalg.norm(tracer.backward(points,dt,v).departure-exact))
    assert errors[0]/errors[1]>25


def test_no_flow_tangent_and_inflow():
    mesh=MeshFactory.quadrilateral(3)
    tracer=CharacteristicTracer(mesh=mesh,boundary=NoFlowBoundary())
    x=np.array([[.5,0.]])
    out=tracer.backward(x,.1,lambda x:np.broadcast_to([1.,.2],x.shape))
    assert np.allclose(out.departure,[[.4,0.]])
    tracer=CharacteristicTracer(mesh=mesh,boundary=InflowBoundary(lambda x,t:t))
    out=tracer.backward(np.array([[.05,.5]]),.1,lambda x:np.broadcast_to([1.,0.],x.shape),t=.3)
    assert out.exited_domain[0] and np.allclose(out.departure,[[0,.5]])
    assert abs(out.boundary_time[0]-.35)<1e-10


def test_benchmark_extension_is_explicit():
    from MosicaFE_D.transport.cm import evaluate_departure
    mesh=MeshFactory.quadrilateral(2)
    boundary=BenchmarkExtension(lambda x,t:x[:,0]+t,lambda x,t:np.broadcast_to([1.,0.],x.shape))
    tracer=CharacteristicTracer(mesh=mesh,boundary=boundary)
    nodes=np.array([[.02,.5],[.2,.5]])
    trace=tracer.backward(nodes,.1,lambda x:np.broadcast_to([1.,0.],x.shape),t=.3)
    assert np.allclose(trace.departure,[[-.08,.5],[.1,.5]])
    assert trace.exited_domain.tolist()==[True,False]
    rec=VEMContinuousReconstruction(mesh,mesh.vertices[:,0]+.3)
    bundle=TrajectoryBundle(trace,2,nodes,np.empty((0,2)),.3,.1)
    assert np.allclose(evaluate_departure(rec,bundle,boundary),[.22,.4])


def test_correction_and_infeasible():
    corrector=BoundCorrector(eye(4))
    raw=np.array([-.3,.4,.8,1.2]); c,info=corrector.apply(raw)
    assert c.min()>=0 and c.max()<=1
    assert abs(c.sum()-raw.sum())<1e-12 and abs(info.mass_change)<1e-12
    with pytest.raises(InfeasibleMassCorrection): corrector.apply(np.ones(4)*2)


def test_pure_diffusion_constant_and_source():
    m=MeshFactory.nonconvex_t4(3); model=TransportModel(source=lambda x,t,c:2.)
    solver=VEMSolver(m,model=model)
    c=np.full(m.n_vertices,.2)
    out=solver.solve_step(c,np.full(len(solver.sampling.points),.2),lambda x:np.zeros_like(x),.01,.01)
    assert np.allclose(out,.22,atol=1e-12)


def test_diffusive_flux_and_linear_reproduction():
    m=MeshFactory.nonconvex_t4(3)
    model=TransportModel(diffusion=lambda x,t,u,c:1.,diffusive_flux=lambda x,n,t,c:n@[1.,2.])
    solver=VEMSolver(m,model=model); f=lambda x:x[:,0]+2*x[:,1]
    out=solver.solve_step(f(m.vertices),f(solver.sampling.points),lambda x:np.zeros_like(x),.1,.1)
    assert np.allclose(out,f(m.vertices),atol=2e-11)


def test_coupling_schedule_and_resume(tmp_path):
    mesh=MeshFactory.quadrilateral(3)
    model=MiscibleModel(DarcyModel(),TransportModel(source=lambda x,t,c:1.),lambda x:np.zeros(len(x)))
    def make(final):
        cfg=SimulationConfig(dt=.01,final_time=final,darcy_update_interval=2,checkpoint_dir=str(tmp_path))
        return Simulation(MVEMSolver(mesh,model=model.darcy),ClassicalCharacteristic(),VEMSolver(mesh,model=model.transport),cfg,model=model)
    first=make(.02).solve(); continued=make(.04).solve(resume=tmp_path/'latest.json'); whole=make(.04).solve()
    assert np.allclose(continued.concentration,whole.concentration,atol=1e-13)
    assert np.allclose(first.concentration,.02)
    assert [h['darcy_updated'] for h in whole.history]==[True,False,True,False]


@pytest.mark.parametrize('kind',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_example32_smoke(kind):
    mesh=MeshFactory.create(kind,3); model=MiscibleModel.from_benchmark('example32')
    cfg=SimulationConfig(dt=.01,final_time=.02,c_max=2.)
    result=Simulation(MVEMSolver(mesh,model=model.darcy),ClassicalCharacteristic(),VEMSolver(mesh,model=model.transport),cfg,model=model).solve()
    assert np.isfinite(result.concentration).all()
    assert max(r['darcy_balance_l2'] for r in result.history)<1e-10
