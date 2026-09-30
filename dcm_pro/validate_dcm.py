"""Validate DCM execution independently of neural training convergence.

The standard suite covers seeds, CPU/CUDA, five meshes and Tests 1-5.
Use --suite extended to include T=1 and a longer random-channel run.
"""
import argparse
import contextlib
import csv
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from run_simulation import main as run, ROOT

CASES=['example32_seed0','example32_seed1','example32_seed2','test1','test2','test3',
       'test4','test5','example32_cuda','example32_default','resume_test5',
       'example32_triangular','example32_pentagonal','example32_hexagonal']
LONG_CASES=['example32_long','test5_long']


def arguments(case,output):
    benchmark=case.split('_')[0] if case.startswith('test') else ('test5' if case=='resume_test5' else 'example32')
    physical=benchmark!='example32'
    seed=int(case[-1]) if case.startswith('example32_seed') else 0
    family=case.removeprefix('example32_')
    mesh=family if family in ('triangular','pentagonal','hexagonal') else ('quadrilateral' if physical else 'nonconvex_t4')
    args=['--mode','dcm','--benchmark',benchmark,'--mesh',mesh,
          '-n','4','--seed',str(seed),'--dt','0.001' if physical else '0.01',
          '--final-time','0.02' if physical or case=='example32_default' else '0.05',
          '--no-figures','--checkpoint-every','10' if physical else '5','--output',str(output)]
    if case!='example32_default':
        args+=['--optimizer','lbfgs','--lr','0.5','--epochs','100','--training-points','256','--target-mse','1e-7']
    if case=='example32_cuda': args+=['--device','cuda']
    if case in LONG_CASES:
        args[args.index('--final-time')+1]='1' if case=='example32_long' else '0.1'
        args+=['--output-every','10']
    return args


def require(condition,message):
    # Unlike assert, this remains active under python -O.
    if not condition: raise ValueError(message)


def inspect(result):
    c=result.concentration; rows=result.history; cfg=result.config; records=result.metadata['records']
    require(np.isfinite(c).all(),'Nonfinite concentration')
    require(math.isclose(result.time,cfg['final_time'],rel_tol=1e-12,abs_tol=1e-14),'Final time not reached')
    require(c.min()>=cfg['c_min']-1e-12 and c.max()<=cfg['c_max']+1e-12,'Final concentration outside bounds')
    previous=0.
    for step,row in enumerate(rows,1):
        require(row['step']==step and row['time']>previous and row['dt']>0,'Invalid time history')
        require(math.isclose(row['time']-previous,row['dt'],rel_tol=1e-10,abs_tol=1e-14),'Inconsistent time step')
        require(all(value is None or not isinstance(value,(int,float)) or math.isfinite(value)
                    for value in row.values()),'Nonfinite history diagnostic')
        require(row['c_min']>=cfg['c_min']-1e-12 and row['c_max']<=cfg['c_max']+1e-12,'History outside bounds')
        previous=row['time']
    require(math.isclose(previous,result.time,rel_tol=1e-12,abs_tol=1e-14),'History does not reach final time')
    balance=max((r['darcy_balance_l2'] for r in rows),default=0.)
    correction=max((abs(r['correction_mass_change']) for r in rows),default=0.)
    storage=max((abs(r['storage_mass_residual']) for r in rows),default=0.)
    require(balance<1e-9,'Darcy balance exceeded tolerance')
    require(correction<1e-11,'Bound correction changed mass')
    # Dirichlet reactions contribute to storage balance; record, do not assume no flux.
    require([r['phase'] for r in records]==['initial_sync']+['advection_fit','synchronization']*len(rows),
            'Missing or duplicated neural training phases')
    for record in records:
        require(all(not isinstance(value,(int,float)) or math.isfinite(value) for value in record.values()),
                'Nonfinite training diagnostic')
        require(record['loss']>=0 and record['initial_loss']>=0,'Negative training loss')
        require(record['target_met']==(record['loss']<=record['effective_target_mse']),'Incorrect training target status')
        require(record['epochs']>0 or record['initial_loss']<=record['effective_target_mse'],
                'Training skipped an unmet target')
    met=sum(r['target_met'] for r in records)
    return {'status':'passed','time':result.time,'steps':len(rows),'range':[float(c.min()),float(c.max())],
        'max_balance_l2':balance,'max_correction_mass_change':correction,'max_storage_mass_residual':storage,
        'training_targets_met':met,'training_stages':len(records),'fully_trained':met==len(records),
        'max_off_node_rmse':max(r.get('off_node_rmse',0.) for r in records),
        'advection_updates':sum(r['phase']=='advection_fit' and r['epochs']>0 for r in records),
        'note':'Execution stability is distinct from fully converged neural training.'}


def inspect_saved(folder):
    data=json.loads((folder/'result.json').read_text(encoding='utf-8'))
    rows=[]
    history=folder/'history.csv'
    if history.exists():
        with history.open(encoding='utf-8-sig',newline='') as stream:
            for row in csv.DictReader(stream):
                converted={}
                for key,value in row.items():
                    if value=='': converted[key]=None
                    elif value in ('True','False'): converted[key]=value=='True'
                    elif key=='trajectory_id': converted[key]=value
                    else: converted[key]=float(value)
                rows.append(converted)
    with np.load(folder/'fields.npz',allow_pickle=False) as fields:
        for name in ('concentration','pressure','velocity_dofs','velocity_coefficients','snapshots'):
            require(np.isfinite(fields[name]).all(),f'Nonfinite saved {name}')
        c=fields['concentration']; times=fields['times']; snapshots=fields['snapshots']
        require(c.shape==(len(fields['vertices']),),'Invalid saved concentration shape')
        require(times.ndim==1 and len(times)>0 and np.isfinite(times).all()
                and np.all(np.diff(times)>0),'Invalid snapshot times')
        require(snapshots.shape==(len(times),len(c)),'Invalid snapshot shape')
        require(math.isclose(float(times[-1]),data['final_time'],rel_tol=1e-12,abs_tol=1e-14)
                and np.array_equal(snapshots[-1],c),'Final snapshot differs from final concentration')
        require(np.all(times>=0) and np.all(times<=data['final_time']),'Snapshot outside time interval')
        if data['config']['enforce_bounds']:
            require(snapshots.min()>=data['config']['c_min']-1e-12
                    and snapshots.max()<=data['config']['c_max']+1e-12,'Snapshot outside bounds')
        if rows:
            require(math.isclose(rows[-1]['c_min'],float(c.min()),abs_tol=1e-12)
                    and math.isclose(rows[-1]['c_max'],float(c.max()),abs_tol=1e-12),
                    'Final history differs from saved concentration')
        for value in data.get('errors',{}).values():
            require(value is None or (math.isfinite(value) and value>=0),'Invalid saved error')
        # Recompute concentration diagnostics from the actual mesh/field. No rate threshold.
        benchmark=data['metadata'].get('benchmark')
        if benchmark in ('example32','manufactured_contrast'):
            from MosicaFE_D import PolygonMesh, MiscibleModel
            from MosicaFE_D.postprocess.errors import compute_concentration_errors
            cells=[fields['cells'][a:b] for a,b in zip(fields['offsets'][:-1],fields['offsets'][1:])]
            mesh=PolygonMesh(fields['vertices'],cells)
            exact=MiscibleModel.from_benchmark('test2' if benchmark=='manufactured_contrast' else benchmark).exact
            measured=compute_concentration_errors(mesh,c,exact,data['final_time'])
            for key,value in measured.items():
                saved=data.get('errors',{}).get(key)
                require(saved is not None and math.isclose(saved,value,rel_tol=1e-10,abs_tol=1e-12),
                        f'Saved concentration error differs: {key}')
        from MosicaFE_D import DCMField
        net=DCMField.load(folder/'network.pt')
        require(np.isfinite(net(fields['vertices'])).all(),'Nonfinite saved network')
        return inspect(SimpleNamespace(concentration=fields['concentration'],history=rows,
                       config=data['config'],metadata=data['metadata'],time=data['final_time']))


def artifact_hashes(folder):
    names=['result.json','fields.npz','network.pt']
    if (folder/'history.csv').exists(): names.append('history.csv')
    return {name:hashlib.sha256((folder/name).read_bytes()).hexdigest() for name in names}


def verify_saved(folder,report):
    require(report.get('artifacts')==artifact_hashes(folder),'Validation artifacts changed or hashes missing; rerun validation')
    measured=inspect_saved(folder)
    for key,value in measured.items():
        require(report.get(key)==value,f'Saved validation differs: {key}')
    if 'resume_max_difference' in report:
        reference=folder/'uninterrupted'
        with np.load(folder/'fields.npz',allow_pickle=False) as resumed, np.load(reference/'fields.npz',allow_pickle=False) as whole:
            require(np.array_equal(resumed['vertices'],whole['vertices']),'Resume reference mesh differs')
            difference=float(np.max(abs(resumed['concentration']-whole['concentration'])))
            from MosicaFE_D import DCMField
            network_difference=float(np.max(abs(DCMField.load(folder/'network.pt')(resumed['vertices'])
                -DCMField.load(reference/'network.pt')(whole['vertices']))))
        require(difference<1e-12 and network_difference<1e-11,'Resumed solution differs from saved reference')
        require(report['resume_max_difference']==difference and report['network_max_difference']==network_difference,
                'Saved resume diagnostic differs')
    return measured


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+',choices=CASES+LONG_CASES)
    parser.add_argument('--suite',choices=['standard','extended'],default='standard')
    parser.add_argument('--verify-only',action='store_true',help='Recheck existing artifacts and hashes without retraining')
    parser.add_argument('--output',type=Path,default=ROOT/'dcm_pro/outputs/dcm_release_validation')
    args=parser.parse_args(argv); args.output.mkdir(parents=True,exist_ok=True)
    cases=args.cases or CASES+(LONG_CASES if args.suite=='extended' else [])
    reports={}
    summary={'status':'running','cases':reports}
    summary_path=args.output/('verification.json' if args.verify_only else 'summary.json')
    summary_path.write_text(json.dumps(summary,indent=2),encoding='utf-8')
    for case in dict.fromkeys(cases):
        folder=args.output/case; folder.mkdir(parents=True,exist_ok=True)
        command=arguments(case,folder)
        if not args.verify_only:
            (folder/'validation.json').write_text(json.dumps({'status':'running','arguments':command},indent=2),encoding='utf-8')
        try:
            import torch
            if args.verify_only:
                report=json.loads((folder/'validation.json').read_text(encoding='utf-8'))
                if report.get('status')=='skipped':
                    require(case=='example32_cuda' and report.get('reason')=='CUDA unavailable'
                            and not torch.cuda.is_available(),'Invalid or stale skipped validation')
                else:
                    require(report.get('status')=='passed','Saved validation did not pass')
                    verify_saved(folder,report)
            elif case=='example32_cuda' and not torch.cuda.is_available():
                report={'status':'skipped','reason':'CUDA unavailable'}
            else:
                with (folder/'run.log').open('w',encoding='utf-8') as log,contextlib.redirect_stdout(log),contextlib.redirect_stderr(log):
                    if case=='resume_test5':
                        # Selected-case execution needs no preexisting reference artifacts.
                        whole=run(arguments('test5',folder/'uninterrupted'))
                        first=list(command); first[first.index('--final-time')+1]='0.01'
                        run(first)
                        result=run(command+['--resume',str(folder/'checkpoints/latest.json')])
                        difference=float(np.max(abs(result.concentration-whole.concentration)))
                        network_difference=float(np.max(abs(whole.neural(whole.mesh.vertices)-result.neural(result.mesh.vertices))))
                        require(difference<1e-12 and network_difference<1e-11,'Resumed solution differs from uninterrupted run')
                        report=inspect_saved(folder)
                        report.update(resume_max_difference=difference,network_max_difference=network_difference)
                    else:
                        run(command); report=inspect_saved(folder)
                    report['artifacts']=artifact_hashes(folder)
            if not args.verify_only: report['arguments']=command
        except Exception as exc:
            report={'status':'failed','error':f'{type(exc).__name__}: {exc}','arguments':command}
        if not args.verify_only:
            (folder/'validation.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
        reports[case]=report
        summary_path.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
        print(case,json.dumps(report),flush=True)
    summary['status']='failed' if any(r['status']=='failed' for r in reports.values()) else 'passed'
    summary['counts']={status:sum(r['status']==status for r in reports.values()) for status in ('passed','failed','skipped')}
    summary_path.write_text(json.dumps(summary,indent=2,allow_nan=False),encoding='utf-8')
    return int(summary['status']=='failed')


if __name__=='__main__': raise SystemExit(main())
