"""Run with conda run -n AI4Sci python dcm_pro/run_simulation.py --help."""
import argparse
from pathlib import Path
import json
import sys

# Also runs from a checkout before editable installation.
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from MosicaFE_D import (
    MeshFactory, Sampling, MiscibleModel, DCMField, DCMTrainingConfig, DeepCharacteristic,
    CharacteristicTracer, ClassicalCharacteristic, MVEMSolver, VEMSolver,
    Simulation, SimulationConfig, PostProcess, MixedVEMElement, EnhancedMixedVEMElement,
)


def parser():
    p=argparse.ArgumentParser(description='MosicaFE_D Darcy miscible displacement')
    p.add_argument('--benchmark',default='example32',choices=['example32','test1','test2','test3','test4','test5','double_well','deterministic_channel','random_channel'])
    p.add_argument('--mesh',default='nonconvex_t4',choices=['quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4','voronoi'])
    p.add_argument('-n',type=int,default=4)
    p.add_argument('--mode',choices=['cm','dcm'],default='cm')
    p.add_argument('--element',choices=['enhanced','five-mode'],default='enhanced')
    p.add_argument('--dt',type=float,default=.01)
    p.add_argument('--final-time',type=float,default=.05)
    p.add_argument('--darcy-interval',type=int)
    p.add_argument('--method',default='adaptive_rk4',choices=['adaptive_rk4','rk4','midpoint','euler'])
    p.add_argument('--trace-atol',type=float,default=1e-6)
    p.add_argument('--trace-rtol',type=float,default=1e-4)
    p.add_argument('--device',default='cpu')
    p.add_argument('--dtype',default='float64',choices=['float64','float32'])
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--permeability-seed',type=int,default=42)
    p.add_argument('--width',type=int,default=80)
    p.add_argument('--depth',type=int,default=3)
    p.add_argument('--optimizer',default='adam',choices=['adam','adamw','lbfgs','sgd'])
    p.add_argument('--lr',type=float,default=1e-3)
    p.add_argument('--epochs',type=int,default=2000)
    p.add_argument('--target-mse',type=float,default=1e-10)
    p.add_argument('--strict-training',action='store_true')
    p.add_argument('--network-output',choices=['linear','sigmoid'],default='linear')
    p.add_argument('--training-points',type=int,default=2048)
    p.add_argument('--lambda-mass',type=float,default=0.)
    p.add_argument('--no-bounds',action='store_true')
    p.add_argument('--no-figures',action='store_true')
    p.add_argument('--threads',type=int,default=1)
    p.add_argument('--output',type=Path)
    p.add_argument('--resume',type=Path)
    p.add_argument('--checkpoint-every',type=int,default=1)
    p.add_argument('--output-every',type=int,default=1,help='Keep a concentration snapshot every N steps (also keeps the final state)')
    return p


def main(argv=None):
    args=parser().parse_args(argv)
    if args.mode=='dcm':
        import torch
        torch.set_num_threads(args.threads)
    box=(0,2,0,2) if args.benchmark=='test1' else (0,1,0,1)
    mesh=MeshFactory.create(args.mesh,args.n,box=box)
    kwargs={}
    if args.benchmark in ('test3','test4','test5','double_well','deterministic_channel','random_channel'):
        from MosicaFE_D.benchmarks import WellConfig
        cfg=WellConfig() if args.benchmark in ('test3','double_well') else WellConfig(strength=.05,injector=(0,.5),producer=(1,.5),mu_resident=.6,mu_injected=1.2)
        cfg.seed=args.permeability_seed; kwargs={'mesh':mesh,'config':cfg}
    model=MiscibleModel.from_benchmark(args.benchmark,**kwargs)
    output=args.output or ROOT/'dcm_pro'/'outputs'/f'{args.benchmark}_{args.mesh}_{args.mode}_n{args.n}_s{args.seed}'
    output.mkdir(parents=True,exist_ok=True)
    tracer=CharacteristicTracer(method=args.method,mesh=mesh,boundary=model.boundary)
    characteristic=ClassicalCharacteristic(tracer=tracer)
    if args.mode=='dcm':
        # The VEM corrector enforces physical bounds; a linear head avoids saturation at zero initial data.
        output_activation=args.network_output
        if output_activation=='sigmoid' and args.benchmark in ('example32','test1'):
            raise ValueError('This benchmark requires concentrations outside sigmoid range; use --network-output linear')
        net=DCMField.mlp(args.width,args.depth,output=output_activation,device=args.device,dtype=args.dtype,seed=args.seed)
        training=DCMTrainingConfig(optimizer=args.optimizer,lr=args.lr,max_epochs=args.epochs,
            target_mse=args.target_mse,seed=args.seed,quadrature_samples=args.training_points,lambda_mass=args.lambda_mass,strict=args.strict_training)
        characteristic=DeepCharacteristic(net,tracer,training)
    element=EnhancedMixedVEMElement() if args.element=='enhanced' else MixedVEMElement()
    flow=MVEMSolver(mesh=mesh,model=model.darcy,element=element)
    transport=VEMSolver(mesh=mesh,model=model.transport)
    bounds=model.metadata.get('recommended_bounds',[0.,1.])
    config=SimulationConfig(dt=args.dt,final_time=args.final_time,
        darcy_update_interval=model.metadata.get('darcy_update_interval',1) if args.darcy_interval is None else args.darcy_interval,
        characteristic_method=args.method,char_atol=args.trace_atol,char_rtol=args.trace_rtol,
        concentration_mode=args.mode,enforce_bounds=not args.no_bounds,
        c_min=bounds[0],c_max=bounds[1],checkpoint_dir=str(output/'checkpoints'),checkpoint_every=args.checkpoint_every,
        output_every=args.output_every)
    if model.metadata.get('darcy_only'):
        config.final_time=0.
    sim=Simulation(flow,characteristic,transport,config=config,model=model)
    print(f'{args.mode.upper()} | {args.mesh} | cells={mesh.n_cells} | output={output}',flush=True)
    def log(row):
        print(f"step={row['step']:4d} t={row['time']:.6g} c=[{row['c_min']:.4g},{row['c_max']:.4g}] balance={row['darcy_balance_l2']:.2e}",flush=True)
    result=sim.solve(resume=args.resume,callback=log)
    PostProcess.save(result,output,exact=model.exact,figures=not args.no_figures)
    PostProcess.summary(result)
    if args.mode=='dcm':
        records=result.metadata['records']
        print(f'DCM targets met: {sum(r["target_met"] for r in records)}/{len(records)}; '
              f'max off-node RMSE={max((r.get("off_node_rmse",0.) for r in records),default=0.):.3e}',flush=True)
    if model.exact: print(json.dumps(PostProcess.errors(result,model.exact).to_dict(),indent=2))
    return result


if __name__=='__main__':
    main()
