"""Ordinary space-time PINN baseline. This solver is separate from DCM."""
from dataclasses import dataclass, asdict
import time
import numpy as np


@dataclass
class PINNConfig:
    width: int = 64
    depth: int = 3
    epochs: int = 2000
    lr: float = 1e-3
    seed: int = 0
    device: str = 'cpu'
    dtype: str = 'float64'
    collocation_points: int = 512
    boundary_points: int = 128
    initial_points: int = 128
    boundary_weight: float = 10.
    initial_weight: float = 10.
    target_loss: float = 1e-8
    patience: int = 300
    max_seconds: float | None = None

    def __post_init__(self):
        counts=(self.width,self.depth,self.epochs,self.collocation_points,self.boundary_points,self.initial_points,self.patience)
        if (any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or v<1 for v in counts)
            or self.dtype not in ('float32','float64')
            or not np.isfinite([self.lr,self.boundary_weight,self.initial_weight,self.target_loss]).all()
            or self.lr<=0 or min(self.boundary_weight,self.initial_weight,self.target_loss)<0
            or (self.max_seconds is not None and (not np.isfinite(self.max_seconds) or self.max_seconds<=0))):
            raise ValueError('Invalid PINN configuration')


class PINNSolver:
    """First-order Darcy + second-order concentration residual, output (p,ux,uy,c)."""
    def __init__(self,data,config=None):
        import torch
        from torch import nn
        self.config=config or PINNConfig(); cfg=self.config
        torch.manual_seed(cfg.seed)
        self.device=torch.device(cfg.device); self.dtype=getattr(torch,cfg.dtype)
        self.data=data; layers=[]; inputs=3
        for _ in range(cfg.depth): layers.extend([nn.Linear(inputs,cfg.width),nn.Tanh()]); inputs=cfg.width
        layers.append(nn.Linear(inputs,4))
        self.net=nn.Sequential(*layers).to(device=self.device,dtype=self.dtype)
        self.history=[]

    def tensor(self,a,grad=False):
        import torch
        return torch.tensor(a,device=self.device,dtype=self.dtype,requires_grad=grad)

    @staticmethod
    def gradient(value,x):
        import torch
        return torch.autograd.grad(value,x,torch.ones_like(value),create_graph=True,retain_graph=True)[0]

    def solve(self):
        import torch
        from copy import deepcopy
        cfg=self.config; d=self.data; start=time.perf_counter()
        x=self.tensor(d['interior'],True); xb=self.tensor(d['boundary'],True); xi=self.tensor(d['initial'])
        g=self.tensor(d['body_force']); f=self.tensor(d['divergence']); s0=self.tensor(d['source0']); s1=self.tensor(d['source1'])
        Kinv=self.tensor(d['inverse_permeability']); normal=self.tensor(d['normals'])
        un=self.tensor(d['normal_flux']); c0=self.tensor(d['c0']); cb=self.tensor(d['concentration_boundary'])
        gauge=self.tensor(d['gauge']); gauge_weights=self.tensor(d['gauge_weights'])
        optimizer=torch.optim.Adam(self.net.parameters(),lr=cfg.lr)
        best=float('inf'); best_state=deepcopy(self.net.state_dict()); stale=0
        reason='epochs'
        # Evaluate the initial state and every updated state, including the last step.
        for epoch in range(cfg.epochs+1):
            optimizer.zero_grad(); x.grad=None; xb.grad=None
            out=self.net(x); p,u,c=out[:,0],out[:,1:3],out[:,3]
            gp=self.gradient(p,x); gu0=self.gradient(u[:,0],x); gu1=self.gradient(u[:,1],x)
            gc=self.gradient(c,x)
            lap=self.gradient(gc[:,0],x)[:,0]+self.gradient(gc[:,1],x)[:,1]
            mobility=Kinv
            if d['viscosities'] is not None:
                mu0,mu1=d['viscosities']
                # Same quarter-power law as the sequential numerical benchmark.
                mixing=(1-c)*mu0**(-.25)+c*mu1**(-.25)
                mu=mixing.pow(-4)
                mobility=Kinv*mu[:,None,None]
            darcy=torch.einsum('qij,qj->qi',mobility,u)+gp[:,:2]-g
            divergence=gu0[:,0]+gu1[:,1]-f
            transport=d['porosity']*gc[:,2]+torch.sum(u*gc[:,:2],dim=1)-d['diffusion']*lap-(s0+(s1-s0)*c)
            interior_loss=torch.mean(darcy**2)+torch.mean(divergence**2)+torch.mean(transport**2)
            ob=self.net(xb); gbc=self.gradient(ob[:,3],xb)
            bflow=torch.sum(ob[:,1:3]*normal,dim=1)-un
            bcon=ob[:,3]-cb if d['dirichlet'] else d['diffusion']*torch.sum(gbc[:,:2]*normal,dim=1)-cb
            boundary_loss=torch.mean(bflow**2)+torch.mean(bcon**2)
            initial_loss=torch.mean((self.net(xi)[:,3]-c0)**2)
            pg=self.net(gauge.reshape(-1,3))[:,0].reshape(gauge.shape[:2])
            gauge_loss=torch.mean(torch.sum(pg*gauge_weights[None,:],dim=1)**2)
            loss=interior_loss+cfg.boundary_weight*boundary_loss+cfg.initial_weight*initial_loss+gauge_loss
            value=float(loss.detach().cpu())
            if not np.isfinite(value): raise FloatingPointError('PINN loss is not finite')
            improvement=best-value; stale=0 if improvement>1e-12 else stale+1
            if value<best: best=value; best_state=deepcopy(self.net.state_dict())
            if epoch%10==0 or epoch==cfg.epochs:
                self.history.append({'epoch':epoch,'loss':value,'pde_loss':float(interior_loss.detach().cpu()),
                    'boundary_loss':float(boundary_loss.detach().cpu()),'initial_loss':float(initial_loss.detach().cpu())})
            if value<=cfg.target_loss: reason='target_loss'; break
            if stale>=cfg.patience: reason='patience'; break
            if cfg.max_seconds is not None and epoch>0 and time.perf_counter()-start>=cfg.max_seconds:
                reason='time_budget'; break
            if epoch==cfg.epochs: break
            loss.backward(); optimizer.step()
        self.net.load_state_dict(best_state)
        self.info={'config':asdict(cfg),'seconds':time.perf_counter()-start,'best_loss':best,'epochs':epoch,
                   'target_met':best<=cfg.target_loss,'history':self.history,'stop_reason':reason,
                   'method':'ordinary space-time PINN; independent from DCM; soft boundary/initial conditions'}
        return self

    def evaluate(self,points,t):
        import torch
        x=np.column_stack((points,np.broadcast_to(t,(len(points),))))
        with torch.no_grad(): return self.net(self.tensor(x)).cpu().numpy()

    def save(self,path):
        import torch
        torch.save({'config':asdict(self.config),'state_dict':self.net.state_dict(),'info':self.info},path)
