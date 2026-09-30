import json
import numpy as np
import pytest
from MosicaFE_D import *


@pytest.mark.parametrize('settings',[{'dt':0},{'dt':float('nan')},{'final_time':float('inf')},
    {'darcy_update_interval':1.5},{'char_cfl':0},{'characteristic_method':'invalid'},
    {'concentration_mode':'invalid'},{'c_min':2,'c_max':1}])
def test_invalid_simulation_configuration(settings):
    with pytest.raises(ValueError): SimulationConfig(**settings)


def test_empty_and_zero_duration_trace():
    tracer=CharacteristicTracer(); velocity=lambda x:np.zeros_like(x)
    assert tracer.backward(np.empty((0,2)),.1,velocity).departure.shape==(0,2)
    points=np.array([[.1,.2]])
    assert np.array_equal(tracer.backward(points,0,velocity).departure,points)
    with pytest.raises(ValueError): tracer.backward(points,float('nan'),velocity)
    with pytest.raises(ValueError): tracer.backward(points,.1,lambda x:x*np.nan)


def test_split_run_uses_identical_time_steps(tmp_path):
    mesh=MeshFactory.quadrilateral(2)
    model=MiscibleModel(DarcyModel(),TransportModel(source=lambda x,t,c:.1),lambda x:np.zeros(len(x)))
    def make(end):
        return Simulation(MVEMSolver(mesh,model=model.darcy),ClassicalCharacteristic(),
            VEMSolver(mesh,model=model.transport),
            SimulationConfig(dt=.001,final_time=end,checkpoint_dir=str(tmp_path)),model=model)
    first=make(.01).solve()
    resumed=make(.02).solve(resume=tmp_path/'latest.json')
    whole=make(.02).solve()
    assert first.time==.01
    assert [(r['time'],r['dt']) for r in resumed.history]==[(r['time'],r['dt']) for r in whole.history]
    assert np.array_equal(resumed.concentration,whole.concentration)


def test_resume_rejects_boundary_element_and_topology_changes(tmp_path):
    mesh=MeshFactory.quadrilateral(2)
    def make(value=0.,element=None):
        model=MiscibleModel(DarcyModel(),TransportModel(),lambda x:np.full(len(x),.4),
            boundary=InflowBoundary(lambda x,t:np.full(len(x),value)))
        return Simulation(MVEMSolver(mesh,model=model.darcy,element=element),ClassicalCharacteristic(),
            VEMSolver(mesh,model=model.transport),SimulationConfig(final_time=.01,checkpoint_dir=str(tmp_path)),model=model)
    make().solve(); checkpoint=tmp_path/'latest.json'
    with pytest.raises(ValueError,match='signature'): make(1.).solve(resume=checkpoint)
    with pytest.raises(ValueError,match='signature'): make(element=MixedVEMElement()).solve(resume=checkpoint)
    state=tmp_path/json.loads(checkpoint.read_text())['state']
    with np.load(state) as data: arrays={key:data[key] for key in data.files}
    arrays['offsets'][1]+=1
    np.savez_compressed(state,**arrays)
    with pytest.raises(ValueError,match='integrity mismatch'): make().solve(resume=checkpoint)
    # Legacy manifests without file hashes still validate topology.
    manifest=json.loads(checkpoint.read_text())
    manifest.pop('checkpoint_version'); manifest.pop('sha256')
    checkpoint.write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='mesh mismatch'): make().solve(resume=checkpoint)


def test_dcm_keeps_best_weights_below_patience_delta():
    torch=pytest.importorskip('torch'); torch.set_num_threads(1)
    nodes=np.array([[0.,0.],[1.,0.],[0.,1.]])
    def fit(epochs):
        net=DCMField.mlp(width=4,depth=1,output='linear',seed=3)
        method=DeepCharacteristic(net,training=DCMTrainingConfig(
            optimizer='sgd',lr=.01,max_epochs=epochs,min_delta=1e6,patience=10,target_mse=0.))
        record=method.sync(nodes,np.ones(3))
        assert np.isclose(record['loss'],np.mean((net(nodes)-1)**2))
        return record['loss']
    assert fit(3)<fit(1)


@pytest.mark.parametrize('family',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_increment_transport_preserves_exact_linear_translation(family):
    mesh=MeshFactory.create(family,3)
    field=lambda x,t:.4+.2*(x[:,0]-t)
    model=MiscibleModel(DarcyModel(normal_flux=lambda x,n,t,c:np.full(len(x),n[0])),
        TransportModel(diffusion=lambda x,t,u,c:0.,dirichlet=field),lambda x:field(x,0),
        boundary=InflowBoundary(field))
    model.darcy.body_force=lambda x,t,c:np.broadcast_to([1.,0.],x.shape)
    result=Simulation(MVEMSolver(mesh,model=model.darcy),ClassicalCharacteristic(),
        VEMSolver(mesh,model=model.transport),SimulationConfig(dt=.01,final_time=.03),model=model).solve()
    assert np.allclose(result.concentration,field(mesh.vertices,.03),atol=2e-12)


@pytest.mark.parametrize('family',['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4'])
def test_fast_locator_agrees_with_generic_interior_and_edges(family):
    mesh=MeshFactory.create(family,3,box=(2,4,-1,2))
    points=np.vstack((np.random.default_rng(13).uniform([1.9,-1.1],[4.1,2.1],(500,2)),
                      mesh.vertices,mesh.edge_midpoints,mesh.kernel_points))
    fast=PointLocator(mesh).locate(points); generic=PointLocator(mesh,use_fast=False).locate(points)
    assert np.array_equal(fast.cell_ids,generic.cell_ids)
    assert np.array_equal(fast.triangle_ids,generic.triangle_ids)
    assert np.allclose(fast.barycentric,generic.barycentric,atol=1e-12)
