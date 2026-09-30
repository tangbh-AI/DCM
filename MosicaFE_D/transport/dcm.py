from dataclasses import dataclass, asdict
from copy import deepcopy
import time
import numpy as np
from .cm import AdvectedField, evaluate_departure
from .tracer import CharacteristicTracer
from .reconstruction import VEMContinuousReconstruction
from ..core.sampling import Sampling


@dataclass
class DCMTrainingConfig:
    optimizer: str = "adam"
    lr: float = 1e-3
    max_epochs: int = 2000
    target_mse: float = 1e-10
    patience: int = 100
    min_delta: float = 1e-12
    seed: int = 0
    lambda_q: float = 1.
    lambda_mass: float = 0.
    quadrature_samples: int = 2048
    scheduler_step: int = 0
    scheduler_gamma: float = .5
    strict: bool = False
    sync_quadrature: bool = True
    advection_relative_tolerance: float = .1

    def __post_init__(self):
        counts=(self.max_epochs,self.patience,self.quadrature_samples)
        if (any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<1 for v in counts)
            or not isinstance(self.scheduler_step,(int,np.integer)) or self.scheduler_step<0
            or not np.isfinite([self.lr,self.target_mse,self.min_delta,self.lambda_q,self.lambda_mass,self.scheduler_gamma]).all()
            or self.lr<=0 or min(self.target_mse,self.min_delta,self.lambda_q,self.lambda_mass)<0
            or self.scheduler_gamma<=0 or self.optimizer.lower() not in ('adam','adamw','sgd','lbfgs')):
            raise ValueError('Invalid DCM training configuration')
        if not np.isfinite(self.advection_relative_tolerance) or not 0<self.advection_relative_tolerance<1:
            raise ValueError('Advection relative tolerance must lie between zero and one')


class DeepCharacteristic:
    mode="dcm"
    def __init__(self,net,tracer=None,training=None):
        self.net=net; self.tracer=tracer or CharacteristicTracer()
        self.training=training or DCMTrainingConfig(seed=net.metadata['seed'])
        self.records=[]
        if self.training.max_epochs<1 or self.training.patience<1 or self.training.lr<=0:
            raise ValueError("Positive DCM training limits and learning rate required")

    def prepare(self,mesh,transport):
        self.mesh=mesh; self.tracer.mesh=mesh; self.transport=transport
        self.locator=transport.reconstruction.locator
        # Different integration order provides independent off-node diagnostic locations.
        diagnostic=Sampling.from_mesh(mesh,cell_order=3)
        self.diagnostic_points=diagnostic.points
        self.reconstruction=VEMContinuousReconstruction(mesh,locals=transport.locals)

    def _fit(self,nodes,target,phase,qpoints=None,qtarget=None,mass_weights=None):
        import torch
        cfg=self.training; start=time.perf_counter()
        opts={"adam":torch.optim.Adam,"adamw":torch.optim.AdamW,"sgd":torch.optim.SGD,"lbfgs":torch.optim.LBFGS}
        if cfg.optimizer.lower() not in opts: raise ValueError("Optimizer must be Adam, AdamW, SGD or LBFGS")
        kw={"lr":cfg.lr}
        if cfg.optimizer.lower()=="lbfgs":
            eps=torch.finfo(self.net.dtype).eps
            kw.update(max_iter=10,line_search_fn="strong_wolfe",
                      tolerance_grad=max(1e-12,eps),tolerance_change=max(1e-15,eps))
        optimizer=opts[cfg.optimizer.lower()](self.net.module.parameters(),**kw)
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,cfg.scheduler_step,cfg.scheduler_gamma) if cfg.scheduler_step else None
        x,y=self.net.tensor(nodes),self.net.tensor(target)
        if qpoints is not None:
            rng=np.random.default_rng(cfg.seed)
            pick=rng.choice(len(qpoints),min(len(qpoints),cfg.quadrature_samples),replace=False)
            qx,qy=self.net.tensor(qpoints[pick]),self.net.tensor(qtarget[pick])
        else: qx=qy=None
        w=self.net.tensor(mass_weights) if mass_weights is not None else None
        def loss():
            pred=self.net.module(x).squeeze(-1)
            value=torch.mean((pred-y)**2)
            if qx is not None: value=value+cfg.lambda_q*torch.mean((self.net.module(qx).squeeze(-1)-qy)**2)
            if w is not None and cfg.lambda_mass: value=value+cfg.lambda_mass*torch.abs(torch.dot(w,pred-y))
            return value
        with torch.no_grad(): best=float(loss().cpu())
        if not np.isfinite(best): raise FloatingPointError('Nonfinite initial DCM loss')
        initial_loss=best; effective_target=cfg.target_mse
        if phase=='advection_fit' and best>0:
            # Absolute MSE alone can accept the unchanged network for a small dt,
            # silently deleting the entire transport increment.
            roundoff=torch.finfo(self.net.dtype).eps**2*max(1.,float(torch.mean(y*y).cpu()))
            effective_target=max(roundoff,min(effective_target,best*cfg.advection_relative_tolerance**2))
        stale=0; state=deepcopy(self.net.module.state_dict()); reason="max_epochs"; epoch=0
        epochs=range(1,cfg.max_epochs+1) if best>effective_target else ()
        if not epochs: reason='target_mse'
        for epoch in epochs:
            def closure():
                optimizer.zero_grad(); value=loss(); value.backward(); return value
            if cfg.optimizer.lower()=="lbfgs": optimizer.step(closure)
            else: closure(); optimizer.step()
            with torch.no_grad(): current=float(loss().cpu())
            if not np.isfinite(current): raise FloatingPointError("Nonfinite DCM loss")
            improvement=best-current
            stale=0 if improvement>cfg.min_delta else stale+1
            # min_delta controls patience, never whether the best weights are saved.
            if current<best:
                best=current; state=deepcopy(self.net.module.state_dict())
            if current<=effective_target: reason="target_mse"; break
            if stale>=cfg.patience: reason="patience"; break
            if scheduler: scheduler.step()
        self.net.module.load_state_dict(state)
        mse=float(np.mean((self.net(nodes)-target)**2))
        record={"phase":phase,"loss":best,"node_mse":mse,"epochs":epoch,
                "seconds":time.perf_counter()-start,"stop_reason":reason,"target_met":best<=effective_target,
                "initial_loss":initial_loss,"effective_target_mse":effective_target,
                "seed":cfg.seed}
        self.records.append(record)
        if cfg.strict and not record["target_met"]: raise RuntimeError(f"DCM target not reached: {record}")
        return record

    def sync(self,nodes,values,phase="synchronization",**kwargs):
        # An exact constant linear output avoids sigmoid saturation at c0=0.
        # This is initialization only; all subsequent fits retain parameter objects.
        if phase=='initial_sync' and self.net.metadata['output']=='linear' and np.ptp(values)==0:
            import torch
            with torch.no_grad():
                head=self.net.module[-1]; head.weight.zero_(); head.bias.fill_(float(values[0]))
        weights=np.asarray(self.transport.M@np.ones(len(nodes))) if hasattr(self,"transport") else None
        qpoints=qtarget=None
        if hasattr(self,'reconstruction') and self.training.sync_quadrature:
            self.reconstruction.values=values
            qpoints=self.transport.sampling.points; qtarget=self.reconstruction(qpoints)
        record=self._fit(nodes,values,phase,qpoints,qtarget,mass_weights=weights)
        if hasattr(self,"reconstruction"):
            self.reconstruction.values=values
            record["off_node_rmse"]=float(np.sqrt(np.mean((self.net(self.diagnostic_points)-self.reconstruction(self.diagnostic_points))**2)))
        return record

    def advect(self,values,bundle):
        old=deepcopy(self.net); old.module.eval()
        for p in old.module.parameters(): p.requires_grad_(False)
        old.locator=self.locator
        target=evaluate_departure(old,bundle,self.tracer.boundary)
        n=bundle.n_nodes
        record=self._fit(bundle.nodes,target[:n],"advection_fit",bundle.quadrature,target[n:])
        qvalues=self.net(bundle.quadrature)
        record["off_node_departure_rmse"]=float(np.sqrt(np.mean((qvalues-target[n:])**2)))
        return AdvectedField(self.net(bundle.nodes),qvalues,bundle.trajectory_id,record,old(bundle.quadrature))

    def metadata(self):
        return {"network":self.net.metadata,"training":asdict(self.training),"records":self.records}
