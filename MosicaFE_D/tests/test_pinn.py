import numpy as np
import pytest
torch=pytest.importorskip('torch')
from MosicaFE_D import MeshFactory,MiscibleModel
from MosicaFE_D.solvers.pinn import PINNConfig,PINNSolver
from MosicaFE_D.benchmarks.pinn_adapter import pinn_data


@pytest.mark.parametrize('name',['example32','test2','test3'])
def test_pinn_baseline_executes_separate_pde_residual(name):
    torch.set_num_threads(1); mesh=MeshFactory.quadrilateral(2)
    model=MiscibleModel.from_benchmark(name,mesh=mesh)
    cfg=PINNConfig(width=8,depth=2,epochs=2,collocation_points=8,boundary_points=8,initial_points=8)
    solver=PINNSolver(pinn_data(mesh,model,.02,cfg),cfg).solve()
    assert np.isfinite(solver.evaluate(mesh.vertices,.02)).all()
    assert solver.info['epochs']==2


@pytest.mark.parametrize('settings',[{'epochs':0},{'depth':0},{'lr':float('nan')},
                                    {'collocation_points':0},{'max_seconds':-1}])
def test_pinn_rejects_invalid_training_settings(settings):
    with pytest.raises(ValueError): PINNConfig(**settings)


def test_pinn_one_step_updates_returned_weights():
    mesh=MeshFactory.quadrilateral(2); model=MiscibleModel.from_benchmark('example32')
    cfg=PINNConfig(width=8,depth=1,epochs=1,lr=1e-5,collocation_points=8,boundary_points=8,initial_points=8)
    solver=PINNSolver(pinn_data(mesh,model,.02,cfg),cfg)
    before=solver.evaluate(mesh.vertices,.01).copy(); solver.solve()
    assert solver.info['epochs']==1
    assert solver.info['best_loss']<solver.info['history'][0]['loss']
    assert not np.array_equal(before,solver.evaluate(mesh.vertices,.01))
