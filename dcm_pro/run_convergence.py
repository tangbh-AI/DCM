"""Measured convergence only: do not relabel observed rates as expected theory."""
import argparse
import csv
from pathlib import Path
import sys
import time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from MosicaFE_D import *
from MosicaFE_D.postprocess.errors import compute_errors


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--meshes',nargs='+',default=['quadrilateral','nonconvex_t4'])
    p.add_argument('--levels',nargs='+',type=int,default=[4,8,16])
    p.add_argument('--final-time',type=float,default=.1)
    p.add_argument('--dt-factor',type=float,default=.05)
    p.add_argument('--flow-only',action='store_true')
    p.add_argument('--mode',choices=['cm','dcm'],default='cm')
    p.add_argument('--device',default='cpu')
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--training-points',type=int,default=256)
    p.add_argument('--target-mse',type=float,default=1e-7)
    p.add_argument('--element',choices=['enhanced','five-mode'],default='enhanced')
    p.add_argument('--trace-atol',type=float,default=1e-6)
    p.add_argument('--trace-rtol',type=float,default=1e-4)
    p.add_argument('--output',type=Path,default=ROOT/'dcm_pro'/'outputs'/'convergence')
    args=p.parse_args(); args.output.mkdir(parents=True,exist_ok=True); rows=[]
    for family in args.meshes:
        previous=None
        for n in args.levels:
            start=time.perf_counter(); mesh=MeshFactory.create(family,n)
            model=MiscibleModel.from_benchmark('example32')
            element=EnhancedMixedVEMElement() if args.element=='enhanced' else MixedVEMElement()
            flow=MVEMSolver(mesh,model=model.darcy,element=element)
            dt=args.dt_factor*mesh.h_max**2
            if args.flow_only:
                sol=flow.solve(t=1.,concentration=model.c0(mesh.vertices))
                error=compute_errors(mesh,sol,None,model.exact,1.)
            else:
                cfg=SimulationConfig(dt=dt,final_time=args.final_time,c_max=2.,output_every=1000000,
                                     char_atol=args.trace_atol,char_rtol=args.trace_rtol,concentration_mode=args.mode)
                method=ClassicalCharacteristic()
                if args.mode=='dcm':
                    import torch
                    torch.set_num_threads(1)
                    net=DCMField.mlp(output='linear',device=args.device,seed=args.seed)
                    method=DeepCharacteristic(net,training=DCMTrainingConfig(optimizer='lbfgs',lr=.5,
                        max_epochs=args.epochs,target_mse=args.target_mse,quadrature_samples=args.training_points,seed=args.seed))
                sim=Simulation(flow,method,VEMSolver(mesh,model=model.transport),cfg,model=model)
                result=sim.solve(callback=lambda r: print(f'{family} n={n} step={r["step"]} t={r["time"]:.6g}',flush=True) if r['step']%100==0 else None)
                # Compare Darcy errors at a COMMON physical time on every mesh.
                sol=flow.solve(args.final_time,result.concentration)
                error=compute_errors(mesh,sol,result.concentration,model.exact,args.final_time)
                PostProcess.save(result,args.output/f'{family}_n{n}',exact=model.exact,figures=False)
            row=dict(element=args.element,concentration_mode=args.mode if not args.flow_only else None,mesh=family,n=n,h=mesh.h_max,cells=mesh.n_cells,dt=dt,flow_time=sol.time,**error.to_dict(),
                     balance_l2=float(np.linalg.norm(sol.local_balance_residual)),seconds=time.perf_counter()-start)
            for key in ('pressure_l2','velocity_l2','concentration_l2','concentration_h1_semi'):
                row[key+'_rate']=float(np.log(previous[key]/row[key])/np.log(previous['h']/row['h'])) if previous and row[key] and previous[key] else None
            rows.append(row); previous=row
            print(row,flush=True)
            with (args.output/'convergence.csv').open('w',newline='',encoding='utf-8-sig') as f:
                writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


if __name__=='__main__': main()
