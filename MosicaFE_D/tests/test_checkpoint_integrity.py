import json
import numpy as np
import pytest
from MosicaFE_D import (
    MeshFactory, MiscibleModel, DarcyModel, TransportModel, MVEMSolver, VEMSolver,
    Simulation, SimulationConfig, DCMField, DeepCharacteristic, DCMTrainingConfig,
)


def make_simulation(directory,end=.01):
    torch=pytest.importorskip('torch'); torch.set_num_threads(1)
    mesh=MeshFactory.quadrilateral(2)
    model=MiscibleModel(DarcyModel(),TransportModel(source=lambda x,t,c:.1),lambda x:np.zeros(len(x)))
    method=DeepCharacteristic(DCMField.mlp(width=8,depth=1,output='linear',seed=4),
        training=DCMTrainingConfig(optimizer='lbfgs',lr=.5,max_epochs=10,target_mse=1e-8))
    return Simulation(MVEMSolver(mesh,model=model.darcy),method,VEMSolver(mesh,model=model.transport),
        SimulationConfig(dt=.01,final_time=end,concentration_mode='dcm',checkpoint_dir=str(directory)),model=model)


def test_failed_rewrite_preserves_committed_checkpoint(tmp_path,monkeypatch):
    first=make_simulation(tmp_path).solve()
    manifest=tmp_path/'latest.json'; original=manifest.read_bytes()
    old=json.loads(original)
    state=(tmp_path/old['state']).read_bytes(); network=(tmp_path/old['network']).read_bytes()
    repeated=make_simulation(tmp_path)
    def fail_save(path):
        path.write_bytes(b'interrupted network write')
        raise OSError('simulated disk failure')
    monkeypatch.setattr(repeated.characteristic.net,'save',fail_save)
    with pytest.raises(OSError,match='simulated disk failure'):
        repeated.solve(c0=np.full(first.mesh.n_vertices,.2))
    assert manifest.read_bytes()==original
    assert (tmp_path/old['state']).read_bytes()==state
    assert (tmp_path/old['network']).read_bytes()==network
    recovered=make_simulation(tmp_path).solve(resume=manifest)
    assert np.array_equal(first.concentration,recovered.concentration)
    assert np.array_equal(first.neural(first.mesh.vertices),recovered.neural(recovered.mesh.vertices))


@pytest.mark.parametrize('key',['state','network'])
def test_checkpoint_rejects_corrupted_files(tmp_path,key):
    make_simulation(tmp_path).solve()
    manifest=tmp_path/'latest.json'; data=json.loads(manifest.read_text())
    with (tmp_path/data[key]).open('ab') as stream: stream.write(b'corrupted')
    with pytest.raises(ValueError,match='integrity mismatch'):
        make_simulation(tmp_path).solve(resume=manifest)


def test_each_generation_is_resumable_and_fresh_run_resets_records(tmp_path):
    sim=make_simulation(tmp_path)
    first=sim.solve(); old_entry=next(tmp_path.glob('step_*.json'))
    repeated=sim.solve()
    assert len(repeated.metadata['records'])==3
    assert len(first.metadata['records'])==3
    assert len(list(tmp_path.glob('step_*.json')))==2
    recovered=make_simulation(tmp_path,.02).solve(resume=old_entry)
    whole=make_simulation(tmp_path/'whole',.02).solve()
    assert np.array_equal(recovered.concentration,whole.concentration)
    assert np.array_equal(recovered.neural(recovered.mesh.vertices),whole.neural(whole.mesh.vertices))


def test_sparse_snapshots_keep_final_state(tmp_path):
    sim=make_simulation(tmp_path,.03); sim.config.output_every=100
    result=sim.solve()
    assert sorted(result.snapshots)==[0.,.03]
    assert len(result.history)==3
