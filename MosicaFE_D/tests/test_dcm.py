import numpy as np
import pytest
torch=pytest.importorskip('torch')
from MosicaFE_D import *


@pytest.mark.parametrize('optimizer',['adam','adamw','sgd','lbfgs'])
def test_three_stages_warm_start_shared_trace(optimizer):
    torch.set_num_threads(1)
    mesh=MeshFactory.quadrilateral(2); model=MiscibleModel(DarcyModel(),TransportModel(),lambda x:np.full(len(x),.4))
    transport=VEMSolver(mesh,model=model.transport); flow=MVEMSolver(mesh,model=model.darcy).solve()
    net=DCMField.mlp(width=8,depth=1,seed=7)
    dcm=DeepCharacteristic(net,training=DCMTrainingConfig(optimizer=optimizer,max_epochs=5,patience=5,seed=7))
    dcm.prepare(mesh,transport); cm=ClassicalCharacteristic(); cm.prepare(mesh,transport)
    c=model.c0(mesh.vertices); params=[id(p) for p in net.module.parameters()]
    initial=dcm.sync(mesh.vertices,c,phase='initial_sync')
    points=np.vstack((mesh.vertices,transport.sampling.points))
    trace=dcm.tracer.backward(points,.01,flow.velocity)
    bundle=TrajectoryBundle(trace,mesh.n_vertices,mesh.vertices,transport.sampling.points,0.,.01)
    adv=dcm.advect(c,bundle); adv_cm=cm.advect(c,bundle)
    assert adv.trajectory_id==adv_cm.trajectory_id==bundle.trajectory_id
    raw=transport.solve_step(adv.nodal_values,adv.quadrature_values,flow.velocity,.01,.01)
    c,_=BoundCorrector(transport.M).apply(raw); dcm.sync(mesh.vertices,c)
    assert [r['phase'] for r in dcm.records]==['initial_sync','advection_fit','synchronization']
    assert [id(p) for p in net.module.parameters()]==params
    assert np.isfinite(adv.quadrature_values).all()
    assert 'off_node_rmse' in initial


def test_seed_and_network_checkpoint(tmp_path):
    a=DCMField.mlp(width=8,depth=1,seed=21); b=DCMField.mlp(width=8,depth=1,seed=21)
    x=np.random.default_rng(0).random((10,2))
    assert np.array_equal(a(x),b(x))
    a.save(tmp_path/'network.pt'); restored=DCMField.load(tmp_path/'network.pt')
    assert np.array_equal(a(x),restored(x))


def test_dcm_resume_matches_uninterrupted(tmp_path):
    torch.set_num_threads(1)
    mesh=MeshFactory.quadrilateral(2)
    model=MiscibleModel(DarcyModel(),TransportModel(source=lambda x,t,c:.1),lambda x:np.full(len(x),.4))
    def make(end,directory):
        net=DCMField.mlp(width=8,depth=1,seed=2)
        method=DeepCharacteristic(net,training=DCMTrainingConfig(seed=2,max_epochs=4))
        cfg=SimulationConfig(final_time=end,dt=.01,concentration_mode='dcm',checkpoint_dir=str(directory))
        return Simulation(MVEMSolver(mesh,model=model.darcy),method,VEMSolver(mesh,model=model.transport),cfg,model=model)
    make(.01,tmp_path/'partial').solve()
    resumed=make(.02,tmp_path/'partial').solve(resume=tmp_path/'partial'/'latest.json')
    whole=make(.02,tmp_path/'whole').solve()
    assert np.allclose(resumed.concentration,whole.concentration,atol=1e-14)
    assert np.allclose(resumed.neural(mesh.vertices),whole.neural(mesh.vertices),atol=1e-14)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_training():
    mesh=MeshFactory.quadrilateral(2); transport=VEMSolver(mesh,model=TransportModel())
    net=DCMField.mlp(width=8,depth=1,device='cuda')
    dcm=DeepCharacteristic(net,training=DCMTrainingConfig(max_epochs=2)); dcm.prepare(mesh,transport)
    assert np.isfinite(dcm.sync(mesh.vertices,np.full(mesh.n_vertices,.5))['loss'])


def test_zero_initial_linear_field_is_exact_and_can_learn_source():
    torch.set_num_threads(1)
    mesh=MeshFactory.quadrilateral(2); transport=VEMSolver(mesh,model=TransportModel())
    net=DCMField.mlp(width=8,depth=1,output='linear',seed=3)
    dcm=DeepCharacteristic(net,training=DCMTrainingConfig(optimizer='lbfgs',lr=.5,max_epochs=20,target_mse=1e-8))
    dcm.prepare(mesh,transport)
    initial=dcm.sync(mesh.vertices,np.zeros(mesh.n_vertices),phase='initial_sync')
    assert initial['target_met'] and initial['epochs']==0
    assert np.array_equal(net(transport.sampling.points),np.zeros(len(transport.sampling.points)))
    record=dcm.sync(mesh.vertices,np.full(mesh.n_vertices,.1))
    assert record['target_met']
    assert np.max(abs(net(mesh.vertices)-.1))<5e-4


@pytest.mark.parametrize('family',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_dcm_coupled_source_on_every_mesh(family):
    torch.set_num_threads(1); mesh=MeshFactory.create(family,3)
    model=MiscibleModel(DarcyModel(),TransportModel(source=lambda x,t,c:.1),lambda x:np.zeros(len(x)))
    dcm=DeepCharacteristic(DCMField.mlp(width=8,depth=1,output='linear',seed=4),
        training=DCMTrainingConfig(optimizer='lbfgs',lr=.5,max_epochs=30,target_mse=1e-10))
    result=Simulation(MVEMSolver(mesh,model=model.darcy),dcm,VEMSolver(mesh,model=model.transport),
        SimulationConfig(dt=.01,final_time=.02,concentration_mode='dcm'),model=model).solve()
    assert np.allclose(result.concentration,.002,atol=1e-12)
    assert np.max(abs(result.neural(mesh.vertices)-.002))<5e-5


def test_joint_sync_reduces_independent_off_node_error():
    torch.set_num_threads(1)
    mesh=MeshFactory.quadrilateral(4); model=MiscibleModel.from_benchmark('test2')
    transport=VEMSolver(mesh,model=model.transport); errors=[]
    for joint in (False,True):
        net=DCMField.mlp(width=40,depth=2,output='linear',seed=0)
        dcm=DeepCharacteristic(net,training=DCMTrainingConfig(optimizer='lbfgs',lr=.5,
            max_epochs=60,quadrature_samples=256,sync_quadrature=joint))
        dcm.prepare(mesh,transport)
        record=dcm.sync(mesh.vertices,model.c0(mesh.vertices),phase='initial_sync')
        errors.append(record['off_node_rmse'])
    assert errors[1]<.75*errors[0]


def test_small_transport_increment_is_not_accepted_as_zero():
    torch.set_num_threads(1); nodes=np.array([[0.,0.],[1.,0.],[0.,1.]])
    net=DCMField.mlp(width=8,depth=1,output='linear',seed=5)
    target=net(nodes)+1e-5
    dcm=DeepCharacteristic(net,training=DCMTrainingConfig(optimizer='lbfgs',lr=.5,
        max_epochs=30,target_mse=1e-3))
    record=dcm._fit(nodes,target,'advection_fit')
    assert record['initial_loss']<1e-3
    assert record['epochs']>0 and record['target_met']
    assert record['loss']<=.01*record['initial_loss']


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA unavailable')
def test_cuda_resume_matches_uninterrupted(tmp_path):
    torch.set_num_threads(1); mesh=MeshFactory.quadrilateral(2)
    model=MiscibleModel(DarcyModel(),TransportModel(source=lambda x,t,c:.1),lambda x:np.zeros(len(x)))
    def make(end,path):
        dcm=DeepCharacteristic(DCMField.mlp(width=8,depth=1,output='linear',device='cuda',seed=4),
            training=DCMTrainingConfig(optimizer='lbfgs',lr=.5,max_epochs=10,target_mse=1e-8,seed=4))
        return Simulation(MVEMSolver(mesh,model=model.darcy),dcm,VEMSolver(mesh,model=model.transport),
            SimulationConfig(dt=.01,final_time=end,concentration_mode='dcm',checkpoint_dir=str(path)),model=model)
    make(.01,tmp_path/'partial').solve()
    resumed=make(.02,tmp_path/'partial').solve(resume=tmp_path/'partial/latest.json')
    whole=make(.02,tmp_path/'whole').solve()
    assert np.allclose(resumed.concentration,whole.concentration,atol=1e-13,rtol=0)
    assert np.allclose(resumed.neural(mesh.vertices),whole.neural(mesh.vertices),atol=1e-12,rtol=0)
