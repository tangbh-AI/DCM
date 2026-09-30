"""Same physics/mesh quadrature, DCM+VEM primary field versus ordinary PINN."""
import argparse
from pathlib import Path
import json
import numpy as np
import torch
from run_simulation import ROOT, main as run_dcm
from MosicaFE_D import MiscibleModel, Sampling
from MosicaFE_D.solvers.pinn import PINNConfig, PINNSolver
from MosicaFE_D.benchmarks.pinn_adapter import pinn_data
from MosicaFE_D.elements.scalar_vem_k1 import ConformingVEMElement,linear_basis


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--benchmark',default='example32',choices=['example32','test2','test3','test4','test5'])
    p.add_argument('--mesh',default='quadrilateral'); p.add_argument('-n',type=int,default=4)
    p.add_argument('--final-time',type=float,default=.02); p.add_argument('--dt',type=float,default=.01)
    p.add_argument('--epochs',type=int,default=500); p.add_argument('--dcm-epochs',type=int,default=500)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]); p.add_argument('--device',default='cpu')
    p.add_argument('--points',type=int,default=256)
    p.add_argument('--matched-budget',action='store_true',help='Give PINN the measured DCM solve wall time; epochs remain a hard cap')
    p.add_argument('--dcm-optimizer',choices=['adam','adamw','lbfgs','sgd'],default='adam')
    p.add_argument('--dcm-lr',type=float,default=1e-3)
    p.add_argument('--permeability-seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=ROOT/'dcm_pro'/'outputs'/'pinn_comparison')
    a=p.parse_args(); a.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1); reports=[]
    for seed in a.seeds:
        result=run_dcm(['--benchmark',a.benchmark,'--mesh',a.mesh,'-n',str(a.n),'--mode','dcm',
            '--final-time',str(a.final_time),'--dt',str(a.dt),'--seed',str(seed),'--device',a.device,
            '--epochs',str(a.dcm_epochs),'--optimizer',a.dcm_optimizer,'--lr',str(a.dcm_lr),
            '--permeability-seed',str(a.permeability_seed),'--no-figures','--no-bounds','--output',str(a.output/f'seed{seed}'/'dcm')])
        mesh=result.mesh
        model_kwargs={}
        if 'parameters' in result.metadata:
            from MosicaFE_D.benchmarks import WellConfig
            model_kwargs['config']=WellConfig(**result.metadata['parameters'])
        model=MiscibleModel.from_benchmark(a.benchmark,mesh=mesh,**model_kwargs)
        cfg=PINNConfig(epochs=a.epochs,seed=seed,device=a.device,collocation_points=a.points,
            max_seconds=result.metadata['elapsed_seconds'] if a.matched_budget else None)
        data=pinn_data(mesh,model,a.final_time,cfg); pinn=PINNSolver(data,cfg).solve()
        sampling=Sampling.from_mesh(mesh,cell_order=7); x,w=sampling.points,sampling.weights
        predicted=pinn.evaluate(x,a.final_time)[:,3]
        primary=np.empty(len(x)); element=ConformingVEMElement()
        for k,sl in enumerate(sampling.slices):
            projection=element.build_local(mesh,k).Pi@result.concentration[mesh.cells[k]]
            primary[sl]=linear_basis(x[sl],mesh.centroids[k],mesh.diameters[k])@projection
        report={'seed':seed,'benchmark':a.benchmark,'final_time':a.final_time,
                'dcm_pinn_gap_l2':float(np.sqrt(w@((primary-predicted)**2))),
                'dcm_seconds':result.metadata['elapsed_seconds'],'pinn_training_seconds':pinn.info['seconds'],
                'dcm_mass':float(w@primary),'pinn_mass':float(w@predicted),
                'pinn_min':float(predicted.min()),'pinn_max':float(predicted.max()),
                'pinn_target_met':pinn.info['target_met'],
                'budget_protocol':'PINN training capped by measured DCM solve time; initialization/evaluation/output excluded; one epoch overshoot possible' if a.matched_budget else 'epoch caps',
                'pinn_budget_seconds':cfg.max_seconds,'pinn_stop_reason':pinn.info['stop_reason'],
                'dcm_all_targets_met':all(r['target_met'] for r in result.metadata['records']),
                'pinn_info':pinn.info,'comparison_note':'Finite-budget baseline; inspect achieved targets and timing protocol before drawing accuracy conclusions.'}
        if model.exact and model.exact.concentration:
            exact=model.exact.concentration(x,a.final_time)
            report.update(dcm_concentration_l2=float(np.sqrt(w@((primary-exact)**2))),
                          pinn_concentration_l2=float(np.sqrt(w@((predicted-exact)**2))))
        else:
            report['error_reference']='No exact physical solution; gap is not an accuracy error.'
        pinn.save(a.output/f'seed{seed}'/'pinn.pt')
        np.savez_compressed(a.output/f'seed{seed}'/'comparison.npz',points=x,weights=w,dcm=primary,pinn=predicted)
        reports.append(report)
        (a.output/'comparison.json').write_text(json.dumps(reports,ensure_ascii=False,indent=2),encoding='utf-8')
        print({k:v for k,v in report.items() if k!='pinn_info'},flush=True)
    metrics=['dcm_pinn_gap_l2','dcm_seconds','pinn_training_seconds','dcm_concentration_l2','pinn_concentration_l2']
    summary={key:{'mean':float(np.mean([r[key] for r in reports])),
                  'std':float(np.std([r[key] for r in reports]))} for key in metrics if key in reports[0]}
    (a.output/'statistics.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__': main()
