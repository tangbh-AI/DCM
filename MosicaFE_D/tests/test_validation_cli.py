import importlib.util
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np
import pytest


@pytest.fixture
def validation(monkeypatch):
    directory=Path(__file__).resolve().parents[2]/'dcm_pro'
    monkeypatch.syspath_prepend(str(directory))
    spec=importlib.util.spec_from_file_location('dcm_validation_under_test',directory/'validate_dcm.py')
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def zero_result():
    return SimpleNamespace(concentration=np.array([0.,.5]),history=[],time=0.,
        config={'final_time':0.,'c_min':0.,'c_max':1.},
        metadata={'records':[{'phase':'initial_sync','loss':0.,'initial_loss':0.,
                              'effective_target_mse':1e-8,'target_met':True,'epochs':0}]})


def test_zero_duration_validation(validation):
    report=validation.inspect(zero_result())
    assert report['status']=='passed' and report['steps']==0 and report['fully_trained']


@pytest.mark.parametrize('damage',['nan','bounds','time','training','phases'])
def test_validation_rejects_invalid_results(validation,damage):
    result=zero_result()
    if damage=='nan': result.concentration[0]=np.nan
    elif damage=='bounds': result.concentration[0]=-1.
    elif damage=='time': result.config['final_time']=1.
    elif damage=='training': result.metadata['records'][0]['target_met']=False
    elif damage=='phases': result.metadata['records']=[]
    with pytest.raises(ValueError): validation.inspect(result)


def test_optional_cuda_is_reported_as_skipped(validation,tmp_path,monkeypatch):
    torch=pytest.importorskip('torch')
    monkeypatch.setattr(torch.cuda,'is_available',lambda:False)
    assert validation.main(['--cases','example32_cuda','--output',str(tmp_path)])==0
    report=json.loads((tmp_path/'summary.json').read_text())
    assert report['counts']=={'passed':0,'failed':0,'skipped':1}


def test_reused_output_discards_old_history(tmp_path):
    from test_checkpoint_integrity import make_simulation
    from MosicaFE_D import PostProcess
    PostProcess.save(make_simulation(tmp_path/'checkpoints').solve(),tmp_path,figures=False)
    assert len((tmp_path/'history.csv').read_text(encoding='utf-8-sig').splitlines())==2
    PostProcess.save(make_simulation(tmp_path/'checkpoints',0.).solve(),tmp_path,figures=False)
    assert (tmp_path/'history.csv').read_text(encoding='utf-8-sig').splitlines()==['step,time,dt']


def test_saved_validation_detects_modified_fields(validation,tmp_path):
    from test_checkpoint_integrity import make_simulation
    from MosicaFE_D import PostProcess
    PostProcess.save(make_simulation(tmp_path/'checkpoints').solve(),tmp_path,figures=False)
    report=validation.inspect_saved(tmp_path)
    report['artifacts']=validation.artifact_hashes(tmp_path)
    validation.verify_saved(tmp_path,report)
    with (tmp_path/'fields.npz').open('ab') as stream: stream.write(b'changed')
    with pytest.raises(ValueError,match='artifacts changed'):
        validation.verify_saved(tmp_path,report)


@pytest.mark.parametrize('damage',['snapshot','history','error'])
def test_saved_validation_rejects_inconsistent_artifacts(validation,tmp_path,damage):
    from test_checkpoint_integrity import make_simulation
    from MosicaFE_D import PostProcess
    PostProcess.save(make_simulation(tmp_path/'checkpoints').solve(),tmp_path,figures=False)
    if damage=='snapshot':
        with np.load(tmp_path/'fields.npz',allow_pickle=False) as saved:
            fields={key:saved[key] for key in saved.files}
        fields['snapshots'][-1,0]+=.1
        np.savez_compressed(tmp_path/'fields.npz',**fields)
    elif damage=='history':
        import csv
        path=tmp_path/'history.csv'
        with path.open(encoding='utf-8-sig',newline='') as stream:
            rows=list(csv.DictReader(stream))
        rows[-1]['c_max']='0.9'
        with path.open('w',encoding='utf-8-sig',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    else:
        path=tmp_path/'result.json'; data=json.loads(path.read_text(encoding='utf-8'))
        data['errors']={'concentration_l2':-1.}
        path.write_text(json.dumps(data),encoding='utf-8')
    with pytest.raises(ValueError): validation.inspect_saved(tmp_path)


def test_acceptance_requires_darcy_orders_without_concentration_table(validation,tmp_path,monkeypatch):
    import verify_validation as acceptance
    monkeypatch.setattr(acceptance,'CASES',[])
    monkeypatch.setattr(acceptance,'check_table',lambda path,metrics,n:
        [{'metrics':list(metrics),'minimum_n':n}])
    tests=tmp_path/'tests.xml'; tests.write_text('<testsuites><testsuite tests="1"/></testsuites>')
    output=tmp_path/'summary.json'
    assert acceptance.main(['--tests',str(tests),'--output',str(output)])==0
    report=json.loads(output.read_text())
    assert report['concentration_order_required'] is False
    assert report['flow'][0]['metrics']==['velocity_l2','pressure_l2']


@pytest.mark.parametrize('sizes',[[.25,.25,.25],[.25,.125,float('nan')],[.25,.125,-.01]])
def test_flow_validation_rejects_invalid_refinement(validation,tmp_path,monkeypatch,sizes):
    import csv
    import verify_validation as acceptance
    monkeypatch.setattr(acceptance,'FAMILIES',('quadrilateral',))
    path=tmp_path/'flow.csv'
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['mesh','element','n','flow_time','balance_l2','h'])
        writer.writeheader()
        for n,h in zip((8,16,32),sizes):
            writer.writerow(dict(mesh='quadrilateral',element='enhanced',n=n,flow_time=1,balance_l2=0,h=h))
    with pytest.raises(ValueError,match='mesh sizes'):
        acceptance.check_table(path,('velocity_l2','pressure_l2'),32)
