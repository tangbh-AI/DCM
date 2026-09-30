from dataclasses import dataclass
import hashlib
import numpy as np
from ..core.locator import PointLocator
from ..core.geometry import cross


@dataclass
class TraceResult:
    departure: np.ndarray
    substeps: np.ndarray
    rejected_steps: int
    clipped_roundoff: int
    exited_domain: np.ndarray
    boundary_time: np.ndarray
    trajectory_id: str


class NoFlowBoundary:
    """Tangential motion is retained; boundary-normal motion is removed."""
    kind = "no_flow"


@dataclass
class InflowBoundary:
    concentration: object
    kind: str = "inflow"


@dataclass
class BenchmarkExtension:
    concentration: object
    velocity: object = None
    kind: str = "benchmark_extension"


class CharacteristicTracer:
    def __init__(self,method="adaptive_rk4",cfl=.45,atol_boundary=1e-12,
                 rtol=1e-4,atol=1e-6,mesh=None,boundary=None,max_substeps=100000):
        if (method not in ("adaptive_rk4","rk4","midpoint","euler")
            or not np.isfinite([cfl,atol_boundary,rtol,atol]).all()
            or cfl<=0 or atol_boundary<=0 or rtol<0 or atol<=0
            or not isinstance(max_substeps,(int,np.integer)) or max_substeps<1):
            raise ValueError("Invalid characteristic method or CFL")
        self.method,self.cfl,self.atol_boundary = method,cfl,atol_boundary
        self.rtol,self.atol,self.mesh = rtol,atol,mesh
        self.boundary = boundary or NoFlowBoundary()
        self.max_substeps = max_substeps
        self._locator = None

    def bind_velocity(self,velocity):
        self.velocity = velocity
        return self

    def _nearest(self,x):
        m=self.mesh; a=m.vertices[m.edges[m.boundary_edges,0]]; b=m.vertices[m.edges[m.boundary_edges,1]]
        e=b-a
        param=np.einsum('pei,ei->pe',x[:,None,:]-a,e)/np.sum(e*e,axis=1)
        param=np.minimum(1,np.maximum(0,param))  # nearest point ON segments, never box-clipping trajectories
        projected=a[None,:,:]+param[:,:,None]*e
        distance=np.linalg.norm(projected-x[:,None,:],axis=2)
        idx=distance.argmin(axis=1)
        return projected[np.arange(len(x)),idx],distance[np.arange(len(x)),idx],idx

    def _rhs(self,x,velocity,porosity,physical_time):
        if self.mesh is None:
            u=np.asarray(velocity(x),dtype=float).copy()
        else:
            loc=self._locator.locate(x); outside=~loc.inside_mask
            y=x.copy()
            if outside.any():
                near,dist,edge=self._nearest(x[outside])
                if self.boundary.kind == "no_flow" and np.any(dist>self.atol_boundary):
                    if hasattr(self,'_stage_bad'):
                        self._stage_bad[np.flatnonzero(outside)[dist>self.atol_boundary]]=True
                    else:
                        raise _OutsideStage()
                y[outside]=near
            u=np.asarray(velocity.in_cells(y,loc.cell_ids) if hasattr(velocity,'in_cells') and not outside.any()
                         else velocity(y),dtype=float).copy()
            if outside.any() and self.boundary.kind == "benchmark_extension" and self.boundary.velocity is not None:
                times=np.broadcast_to(physical_time,(len(x),))[outside]
                u[outside]=np.vstack([self.boundary.velocity(p[None,:],float(ti)) for p,ti in zip(x[outside],times)])
            if self.boundary.kind == "no_flow":
                # Apply all incident normals at corners, without suppressing edge tangents.
                for e,n in zip(self.mesh.boundary_edges,self.mesh.boundary_normals):
                    a,b=self.mesh.vertices[self.mesh.edges[e]]; tangent=(b-a)/np.linalg.norm(b-a)
                    normal_distance=np.abs((y-a)@n); arclength=(y-a)@tangent
                    mask=(normal_distance<=self.atol_boundary)&(arclength>=-self.atol_boundary)&(arclength<=np.linalg.norm(b-a)+self.atol_boundary)
                    u[mask]-=(u[mask]@n)[:,None]*n
        phi=np.asarray(porosity(x) if callable(porosity) else porosity)
        if not np.isfinite(u).all() or u.shape!=x.shape:
            raise ValueError("Velocity must be finite with shape (N, 2)")
        if not np.isfinite(phi).all() or np.any(phi<=0):
            raise ValueError("Porosity must be positive")
        return -u/phi if phi.ndim==0 else -u/phi[:,None]

    def backward(self,points,dt,velocity=None,porosity=1.,t=0.):
        if not np.isfinite([dt,t]).all() or dt<0:
            raise ValueError("Nonnegative trace interval required")
        velocity=velocity or getattr(self,"velocity",None)
        if velocity is None:
            raise ValueError("Velocity required")
        self.mesh=self.mesh or getattr(velocity,"mesh",None)
        if self.mesh is not None and self._locator is None:
            self._locator=PointLocator(self.mesh,tolerance=1e-12)
        x=np.asarray(points,dtype=float).copy(); tau=np.zeros(len(x)); rejected=0; clipped=0
        if x.ndim!=2 or x.shape[1]!=2 or not np.isfinite(x).all():
            raise ValueError("Trace points must be finite with shape (N, 2)")
        exited=np.zeros(len(x),bool); counts=np.zeros(len(x),int); hit_time=np.full(len(x),np.nan)
        h_min=min(self.mesh.diameters) if self.mesh is not None else np.inf
        step=np.full(len(x),dt); attempts=0
        def rk(p,h,elapsed):
            def f(y,offset):
                out=self._rhs(y,velocity,porosity,t+dt-elapsed-offset)
                return out
            a=f(p,0)
            if self.method=="euler": return p+h[:,None]*a
            b=f(p+h[:,None]*a/2,h/2)
            if self.method=="midpoint": return p+h[:,None]*b
            c=f(p+h[:,None]*b/2,h/2); d=f(p+h[:,None]*c,h)
            return p+h[:,None]*(a+2*b+2*c+d)/6
        while True:
            active=np.flatnonzero((tau < dt-1e-14*max(1,dt)) & ~exited)
            if len(active)==0: break
            attempts+=1
            if attempts>self.max_substeps:
                raise RuntimeError("Characteristic exceeded max_substeps; refine step or inspect boundary policy")
            p=x[active]; elapsed=tau[active]
            self._stage_bad=np.zeros(len(active),bool)
            speed=np.linalg.norm(self._rhs(p,velocity,porosity,t+dt-elapsed),axis=1)
            cap=self.cfl*h_min/np.maximum(speed,1e-30)
            h=np.minimum(np.minimum(step[active],dt-elapsed),cap)
            whole=rk(p,h,elapsed)
            if self.method=="adaptive_rk4":
                half=rk(p,h/2,elapsed); candidate=rk(half,h/2,elapsed+h/2)
                err=np.linalg.norm(candidate-whole,axis=1)/15
                scale=self.atol+self.rtol*np.linalg.norm(candidate-p,axis=1)
                accepted=(err<=scale)&~self._stage_bad
                factor=np.minimum(1.8,np.maximum(.2,.8*(scale/np.maximum(err,1e-30))**.2))
            else:
                candidate=whole; accepted=~self._stage_bad; factor=np.full(len(active),1.8)
            new_exits=[]
            if self.mesh is not None and self.boundary.kind!="benchmark_extension":
                out=~self._locator.locate(candidate).inside_mask
                if out.any():
                    near,dist,edge=self._nearest(candidate[out])
                    if self.boundary.kind=="no_flow":
                        outside_idx=np.flatnonzero(out)
                        bad=outside_idx[dist>self.atol_boundary]
                        accepted[bad]=False; self._stage_bad[bad]=True
                        roundoff=outside_idx[dist<=self.atol_boundary]
                        candidate[roundoff]=near[dist<=self.atol_boundary]; clipped+=len(roundoff)
                    else:
                            for idx in np.flatnonzero(out & accepted):
                                delta=candidate[idx]-p[idx]; best=2.; point=None
                                for e in self.mesh.boundary_edges:
                                    a,b=self.mesh.vertices[self.mesh.edges[e]]; seg=b-a
                                    den=cross(delta,seg)
                                    if abs(den)<1e-25: continue
                                    lam=cross(a-p[idx],seg)/den; mu=cross(a-p[idx],delta)/den
                                    if -1e-10<=lam<=1+1e-10 and -1e-10<=mu<=1+1e-10 and lam<best:
                                        best=max(0.,lam); point=p[idx]+best*delta
                                if point is None: raise RuntimeError("Cannot find inflow boundary intersection")
                                candidate[idx]=point; exited[active[idx]]=True
                                hit_time[active[idx]]=t+dt-elapsed[idx]-best*h[idx]
            factor[self._stage_bad]=.5
            step[active]=h*factor
            rejected+=int((~accepted).sum())
            counts[active[accepted]]+=1; x[active[accepted]]=candidate[accepted]; tau[active[accepted]]+=h[accepted]
            if np.any(step[active[~accepted]] < 1e-13*max(1,dt)):
                raise RuntimeError("No-flow trajectory cannot remain inside: projected velocity violates boundary behavior")
        if hasattr(self,'_stage_bad'): del self._stage_bad
        if self.mesh is not None and self.boundary.kind=='benchmark_extension':
            exited=~self._locator.locate(x).inside_mask
            hit_time[exited]=t
        digest=hashlib.sha256(np.ascontiguousarray(x).tobytes()+np.asarray([t,dt]).tobytes()+exited.tobytes()).hexdigest()
        return TraceResult(x,counts,rejected,clipped,exited,hit_time,digest)


class _OutsideStage(Exception):
    pass


RK4CharacteristicTracer = CharacteristicTracer
