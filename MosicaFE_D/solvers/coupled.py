from dataclasses import dataclass, field, asdict
from pathlib import Path
import json
import hashlib
import os
import time
import uuid
import numpy as np
from ..transport.cm import TrajectoryBundle, ClassicalCharacteristic
from ..transport.correction import BoundCorrector


@dataclass
class SimulationConfig:
    dt: float = .01
    final_time: float = 1.
    darcy_update_interval: int = 1
    characteristic_method: str = "adaptive_rk4"
    char_cfl: float = .45
    char_atol: float = 1e-6
    char_rtol: float = 1e-4
    concentration_mode: str = "cm"
    enforce_bounds: bool = True
    c_min: float = 0.
    c_max: float = 1.
    output_every: int = 1
    checkpoint_every: int = 1
    checkpoint_dir: str | None = None

    def __post_init__(self):
        scalars=(self.dt,self.final_time,self.char_cfl,self.char_atol,self.char_rtol,self.c_min,self.c_max)
        counts=(self.darcy_update_interval,self.output_every,self.checkpoint_every)
        if (not np.isfinite(scalars).all() or self.dt<=0 or self.final_time<0
            or self.char_cfl<=0 or self.char_atol<=0 or self.char_rtol<0 or self.c_min>=self.c_max
            or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<1 for v in counts)
            or self.concentration_mode not in ('cm','dcm')
            or self.characteristic_method not in ('adaptive_rk4','rk4','midpoint','euler')):
            raise ValueError("Invalid time/update/output configuration")


@dataclass
class SimulationResult:
    mesh: object
    concentration: np.ndarray
    darcy: object
    time: float
    history: list
    config: dict
    metadata: dict
    snapshots: dict = field(default_factory=dict)
    neural: object = None


class Simulation:
    def __init__(self,flow,characteristic,transport,config=None,dt=None,final_time=None,model=None):
        self.flow,self.characteristic,self.transport = flow,characteristic,transport
        self.mesh=flow.mesh; self.model=model
        if transport.mesh is not self.mesh: raise ValueError("Flow and transport must share the same mesh object")
        if config is None:
            config=SimulationConfig(dt=.01 if dt is None else dt,final_time=1. if final_time is None else final_time,
                concentration_mode=characteristic.mode,characteristic_method=characteristic.tracer.method,
                char_cfl=characteristic.tracer.cfl,char_atol=characteristic.tracer.atol,char_rtol=characteristic.tracer.rtol)
        if config.concentration_mode!=characteristic.mode: raise ValueError("Config mode must match characteristic object")
        self.config=config
        characteristic.tracer.method=config.characteristic_method
        characteristic.tracer.cfl=config.char_cfl
        characteristic.tracer.atol=config.char_atol
        characteristic.tracer.rtol=config.char_rtol
        if model is not None and model.boundary is not None: characteristic.tracer.boundary=model.boundary
        characteristic.prepare(self.mesh,transport)
        fixed=np.unique(self.mesh.edges[self.mesh.boundary_edges]) if transport.model.dirichlet is not None else None
        self.corrector=BoundCorrector(transport.M,config.c_min,config.c_max,fixed_dofs=fixed) if config.enforce_bounds else None

    def _physics_signature(self):
        """Detect accidental changes to callbacks/parameters when restoring a run."""
        digest=hashlib.sha256()
        x=self.mesh.kernel_points
        for t in (0.,.137):
            for level in (.2,.7):
                c=np.full(len(x),level)
                for fun in (self.flow.model.permeability,self.flow.model.body_force,self.flow.model.divergence_source,self.transport.model.source):
                    digest.update(np.asarray(fun(x,t,c),dtype=float).tobytes())
                digest.update(np.asarray(self.transport.model.diffusion(x,t,np.ones_like(x),c),dtype=float).tobytes())
        digest.update(self.transport.model.phi(x).tobytes())
        digest.update(str(self.characteristic.tracer.boundary.kind).encode())
        for edge,normal in zip(self.mesh.boundary_edges,self.mesh.boundary_normals):
            p=self.mesh.edge_midpoints[edge:edge+1]
            for t in (0.,.137):
                for fun in (self.flow.model.normal_flux,self.transport.model.diffusive_flux):
                    digest.update(np.asarray(fun(p,normal,t,np.array([.2])),dtype=float).tobytes())
                if self.transport.model.dirichlet is not None:
                    digest.update(np.asarray(self.transport.model.dirichlet(p,t),dtype=float).tobytes())
        if self.characteristic.mode=='dcm':
            digest.update(json.dumps(asdict(self.characteristic.training),sort_keys=True).encode())
            digest.update(json.dumps(self.characteristic.net.metadata,sort_keys=True).encode())
        return digest.hexdigest()

    def _checkpoint(self,c,t,step,held_c,held_time,history):
        cfg=self.config
        if not cfg.checkpoint_dir: return
        root=Path(cfg.checkpoint_dir); root.mkdir(parents=True,exist_ok=True)
        # Each checkpoint has a generation ID; latest.json is committed last.
        # A repeated run can reach the same step in the same directory. Never
        # overwrite files referenced by the last committed manifest.
        tag=f"step_{step:07d}_{uuid.uuid4().hex}"
        state=root/(tag+".npz"); tmp=root/(tag+".tmp.npz")
        cells=np.concatenate(self.mesh.cells); offsets=np.r_[0,np.cumsum([len(v) for v in self.mesh.cells])]
        np.savez_compressed(tmp,concentration=c,time=t,step=step,held_concentration=held_c,held_time=held_time,
                            vertices=self.mesh.vertices,cells=cells,offsets=offsets)
        os.replace(tmp,state)
        network=None
        if self.characteristic.mode=="dcm":
            network=tag+".pt"
            network_tmp=root/(tag+".tmp.pt")
            self.characteristic.net.save(network_tmp)
            os.replace(network_tmp,root/network)
        files=[state.name]+([network] if network else [])
        payload={"checkpoint_version":1,"state":state.name,"network":network,"config":asdict(cfg),"history":history,
                 "sha256":{name:hashlib.sha256((root/name).read_bytes()).hexdigest() for name in files},
                 "physics_signature":self._physics_signature(),
                 "discretization_signature":self._discretization_signature(),
                 "network_records":getattr(self.characteristic,"records",[])}
        encoded=json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False)
        # Keep an entry point for every completed generation, not only the latest.
        generation_tmp=root/(tag+".tmp.json")
        generation_tmp.write_text(encoded,encoding="utf-8")
        os.replace(generation_tmp,root/(tag+".json"))
        temp=root/"latest.tmp.json"; temp.write_text(encoded,encoding="utf-8")
        os.replace(temp,root/"latest.json")

    @staticmethod
    def _verify_checkpoint_files(path,manifest):
        version=manifest.get('checkpoint_version')
        if version is None: return  # Existing 0.2 checkpoints retain signature checks.
        if version!=1: raise ValueError('Unsupported checkpoint version')
        names=[manifest['state']]
        if manifest.get('network'): names.append(manifest['network'])
        for name in names:
            if not isinstance(name,str) or Path(name).name!=name:
                raise ValueError('Invalid checkpoint filename')
            expected=manifest.get('sha256',{}).get(name)
            if not expected or hashlib.sha256((path.parent/name).read_bytes()).hexdigest()!=expected:
                raise ValueError(f'Checkpoint integrity mismatch: {name}')

    def _discretization_signature(self):
        """Supplement the legacy physics probe with boundary and discretization data."""
        digest=hashlib.sha256()
        digest.update(repr(('quadrature_increment_v2_grid_time',type(self.flow.element).__name__,self.flow.permeability_sampling,self.flow.element.scale,
                           self.transport.element.mass_scale,self.transport.element.stiffness_scale,
                           self.characteristic.tracer.atol_boundary,self.characteristic.tracer.max_substeps)).encode())
        boundary=self.characteristic.tracer.boundary
        points=self.mesh.edge_midpoints[self.mesh.boundary_edges]
        for name in ('concentration','velocity'):
            callback=getattr(boundary,name,None)
            digest.update(name.encode()+str(callback is not None).encode())
            if callback is not None:
                for t in (0.,.137):
                    digest.update(np.asarray(callback(points,t),dtype=float).tobytes())
        return digest.hexdigest()

    def solve(self,c0=None,resume=None,callback=None):
        cfg=self.config; m=self.mesh; start=time.perf_counter(); history=[]; snapshots={}
        flow_sol=None; step=0; t=0.
        if resume:
            path=Path(resume); manifest=json.loads(path.read_text(encoding="utf-8")); old=manifest["config"]
            self._verify_checkpoint_files(path,manifest)
            if manifest.get('physics_signature')!=self._physics_signature():
                raise ValueError("Resume physics or neural training configuration mismatch")
            if manifest.get('discretization_signature')!=self._discretization_signature():
                raise ValueError("Resume boundary/discretization signature missing or mismatched; restart with current checkpoints")
            for key in ("dt","darcy_update_interval","concentration_mode","characteristic_method","char_cfl","char_atol","char_rtol","enforce_bounds","c_min","c_max"):
                if old[key]!=getattr(cfg,key): raise ValueError(f"Resume configuration differs: {key}")
            with np.load(path.parent/manifest["state"],allow_pickle=False) as state:
                offsets=np.r_[0,np.cumsum([len(v) for v in m.cells])]
                if (not np.array_equal(state['vertices'],m.vertices)
                    or not np.array_equal(state['cells'],np.concatenate(m.cells))
                    or not np.array_equal(state['offsets'],offsets)):
                    raise ValueError("Resume mesh mismatch")
                c=state['concentration'].copy(); t=float(state['time']); step=int(state['step'])
                held_c=state['held_concentration'].copy(); held_time=float(state['held_time'])
            if (c.shape!=(m.n_vertices,) or held_c.shape!=c.shape
                or not np.isfinite(c).all() or not np.isfinite(held_c).all()
                or not np.isfinite([t,held_time]).all() or not 0<=held_time<=t or step<0):
                raise ValueError("Invalid checkpoint state")
            if cfg.final_time<t: raise ValueError("final_time precedes checkpoint")
            flow_sol=self.flow.solve(held_time,held_c); history=manifest['history']
            if self.characteristic.mode=="dcm":
                from ..models.dcm_mlp import DCMField
                self.characteristic.net=DCMField.load(path.parent/manifest['network'],str(self.characteristic.net.device))
                self.characteristic.records=manifest.get('network_records',[])
        else:
            if self.characteristic.mode=='dcm': self.characteristic.records=[]
            if c0 is None:
                if self.model is None: raise ValueError("Provide model=MiscibleModel or c0 to solve()")
                c0=self.model.c0
            c=self.transport.interpolate_initial(c0) if callable(c0) else np.asarray(c0,dtype=float).copy()
            if c.shape!=(m.n_vertices,) or not np.isfinite(c).all(): raise ValueError("Invalid initial concentration")
            self.characteristic.sync(m.vertices,c,phase="initial_sync")
            held_c=c.copy(); held_time=t
        snapshots[t]=c.copy()
        query=np.vstack((m.vertices,self.transport.sampling.points))
        while t<cfg.final_time-1e-14*max(1,cfg.final_time):
            # Use identical endpoints in a whole run and an aligned restart.
            # Repeated t += dt can perturb an LBFGS target enough to change its path.
            grid_time=step*cfg.dt
            aligned=abs(t-grid_time)<=8*np.finfo(float).eps*max(1.,abs(t),abs(grid_time))
            next_time=min((step+1)*cfg.dt if aligned else t+cfg.dt,cfg.final_time)
            dt=next_time-t
            if dt<=0: raise ValueError('Time step is below floating-point resolution')
            tick=time.perf_counter()
            updated=flow_sol is None or step%cfg.darcy_update_interval==0
            if updated:
                held_c=c.copy(); held_time=t; flow_sol=self.flow.solve(t,c)
            flow_seconds=time.perf_counter()-tick; tick=time.perf_counter()
            trace=self.characteristic.tracer.backward(query,dt,flow_sol.velocity,self.transport.model.phi,t)
            bundle=TrajectoryBundle(trace,m.n_vertices,m.vertices,self.transport.sampling.points,t,dt)
            trace_seconds=time.perf_counter()-tick; tick=time.perf_counter()
            adv=self.characteristic.advect(c,bundle)
            advection_seconds=time.perf_counter()-tick; tick=time.perf_counter()
            raw=self.transport.solve_step(adv.nodal_values,adv.quadrature_values,flow_sol.velocity,t+dt,dt,
                previous_nodes=c,reference_quadrature=adv.reference_quadrature)
            vem_seconds=time.perf_counter()-tick
            if self.corrector:
                c,correction=self.corrector.apply(raw); corr=correction.to_dict()
            else:
                c=raw; corr={"n_modified":0,"mass_change":0.}
            sync=self.characteristic.sync(m.vertices,c)
            step+=1; t=float(next_time)
            row={"step":step,"time":t,"dt":dt,"darcy_updated":updated,"darcy_time":flow_sol.time,
                "c_min":float(c.min()),"c_max":float(c.max()),"mass":float(np.ones(m.n_vertices)@(self.transport.M@c)),
                "correction_modified":corr['n_modified'],"correction_mass_change":corr['mass_change'],
                "darcy_balance_l2":float(np.linalg.norm(flow_sol.local_balance_residual)),
                "darcy_balance_max":float(np.max(abs(flow_sol.local_balance_residual))),"pressure_mean":flow_sol.pressure_mean,
                "trajectory_id":trace.trajectory_id,"trace_rejected":trace.rejected_steps,"trace_roundoff":trace.clipped_roundoff,
                "trace_max_substeps":int(trace.substeps.max(initial=0)),"trace_exited":int(trace.exited_domain.sum()),
                "darcy_seconds":flow_seconds,"trace_seconds":trace_seconds,"advection_seconds":advection_seconds,
                "vem_seconds":vem_seconds,"sync_seconds":sync.get('seconds',0.),
                "advection_loss":adv.diagnostics.get('loss'),"sync_loss":sync.get('loss'),
                "advection_epochs":adv.diagnostics.get('epochs'),"sync_epochs":sync.get('epochs'),
                "off_node_rmse":sync.get('off_node_rmse'),"storage_mass_residual":self.transport.last_info['storage_mass_residual']}
            row.update(transport_mass_increment=self.transport.last_info['transport_mass_increment'],
                       source_integral=self.transport.last_info['source_integral'],
                       storage_mass=float(np.sum(self.transport.storage@c)),
                       storage_correction_mass_change=float(np.sum(self.transport.storage@(c-raw))))
            history.append(row)
            if step%cfg.output_every==0 or t>=cfg.final_time: snapshots[t]=c.copy()
            if step%cfg.checkpoint_every==0 or t>=cfg.final_time: self._checkpoint(c,t,step,held_c,held_time,history)
            if callback: callback(row)
        if flow_sol is None: flow_sol=self.flow.solve(t,c)
        metadata=dict(self.model.metadata if self.model else {})
        metadata.update(elapsed_seconds=time.perf_counter()-start,
             flow_output_time=flow_sol.time,pressure_convention="physical sign; area-weighted zero mean",
             characteristic_velocity=self.flow.element.projection_name,
             mass_correction="lumped M mass" if self.corrector else "disabled",
             porosity_discretization="cell quadrature average in storage; pointwise in trajectory")
        metadata['transport_discretization']='stabilized storage plus quadrature transport increment'
        if self.characteristic.mode=="dcm": metadata.update(self.characteristic.metadata())
        return SimulationResult(m,c,flow_sol,t,history,asdict(cfg),metadata,snapshots,
                                getattr(self.characteristic,"net",None))
