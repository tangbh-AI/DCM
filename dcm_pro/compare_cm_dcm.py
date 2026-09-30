"""Controlled representation diagnostic: one CM-driven Darcy solve and ONE trace per step."""
import argparse
from pathlib import Path
import json
import time
import numpy as np
import torch
from run_simulation import ROOT
from MosicaFE_D import *


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--benchmark',default='example32'); p.add_argument('--mesh',default='nonconvex_t4')
    p.add_argument('-n',type=int,default=4); p.add_argument('--dt',type=float,default=.01)
    p.add_argument('--final-time',type=float,default=.02); p.add_argument('--epochs',type=int,default=500)
    p.add_argument('--optimizer',choices=['adam','adamw','sgd','lbfgs'],default='lbfgs')
    p.add_argument('--lr',type=float,default=.5)
    p.add_argument('--seeds',nargs='+',type=int,default=[0,1,2]); p.add_argument('--device',default='cpu')
    p.add_argument('--output',type=Path,default=ROOT/'dcm_pro'/'outputs'/'cm_dcm_shared')
    a=p.parse_args(); SimulationConfig(dt=a.dt,final_time=a.final_time)
    a.output.mkdir(parents=True,exist_ok=True); torch.set_num_threads(1)
    mesh=MeshFactory.create(a.mesh,a.n); model=MiscibleModel.from_benchmark(a.benchmark,mesh=mesh)
    flow=MVEMSolver(mesh,model=model.darcy); vem=VEMSolver(mesh,model=model.transport)
    cm=ClassicalCharacteristic(CharacteristicTracer(mesh=mesh,boundary=model.boundary)); cm.prepare(mesh,vem)
    networks=[]
    for seed in a.seeds:
        net=DCMField.mlp(width=40,depth=2,seed=seed,device=a.device,
                        output='linear')
        dcm=DeepCharacteristic(net,CharacteristicTracer(mesh=mesh,boundary=model.boundary),
                              DCMTrainingConfig(seed=seed,max_epochs=a.epochs,optimizer=a.optimizer,lr=a.lr))
        dcm.prepare(mesh,vem); networks.append(dcm)
    initial=model.c0(mesh.vertices); fields=[initial.copy() for _ in range(len(networks)+1)]
    for dcm in networks: dcm.sync(mesh.vertices,initial,phase='initial_sync')
    bounds=model.metadata.get('recommended_bounds',[0,1])
    fixed=np.unique(mesh.edges[mesh.boundary_edges]) if model.transport.dirichlet is not None else None
    corrector=BoundCorrector(vem.M,*bounds,fixed_dofs=fixed)
    query=np.vstack((mesh.vertices,vem.sampling.points)); history=[]; t=0.; step=0; sol=None
    interval=model.metadata.get('darcy_update_interval',1)
    while t<a.final_time-1e-14:
        dt=min(a.dt,a.final_time-t)
        if sol is None or step%interval==0: sol=flow.solve(t,fields[0])
        # Exactly the same immutable trajectory object is consumed by CM and all DCM seeds.
        trace=cm.tracer.backward(query,dt,sol.velocity,model.transport.phi,t)
        bundle=TrajectoryBundle(trace,mesh.n_vertices,mesh.vertices,vem.sampling.points,t,dt)
        for i,method in enumerate([cm]+networks):
            adv=method.advect(fields[i],bundle)
            assert adv.trajectory_id==bundle.trajectory_id
            raw=vem.solve_step(adv.nodal_values,adv.quadrature_values,sol.velocity,t+dt,dt,
                previous_nodes=fields[i],reference_quadrature=adv.reference_quadrature)
            fields[i],_=corrector.apply(raw); method.sync(mesh.vertices,fields[i])
        gaps=[float(np.sqrt(max(0.,(c-fields[0])@(vem.M@(c-fields[0]))))) for c in fields[1:]]
        t+=dt; step+=1
        history.append({'time':t,'trajectory_id':bundle.trajectory_id,'cm_dcm_mass_norm_gaps':gaps})
        print(history[-1],flush=True)
    metadata={'benchmark':model.metadata,'mesh':mesh.metadata,'dt':a.dt,'final_time':a.final_time,'seeds':a.seeds,
        'protocol':'CM concentration drives shared mobility; representation diagnostic, not independently coupled physical solutions',
        'history':history,'networks':[dcm.metadata() for dcm in networks]}
    arrays={k:v for k,v in model.metadata.items() if isinstance(v,np.ndarray)}
    metadata['benchmark']={k:({'npz_key':k} if k in arrays else v) for k,v in model.metadata.items()}
    (a.output/'comparison.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    np.savez_compressed(a.output/'fields.npz',vertices=mesh.vertices,cm=fields[0],dcm=np.array(fields[1:]),**arrays)
    for seed,dcm in zip(a.seeds,networks): dcm.net.save(a.output/f'network_seed{seed}.pt')


if __name__=='__main__': main()
