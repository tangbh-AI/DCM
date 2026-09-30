from dataclasses import dataclass, asdict
import numpy as np


class InfeasibleMassCorrection(ValueError):
    pass


@dataclass
class CorrectionInfo:
    n_modified: int
    raw_min: float
    raw_max: float
    corrected_min: float
    corrected_max: float
    mass_before: float
    mass_after: float
    mass_change: float

    def to_dict(self):
        return asdict(self)


class BoundCorrector:
    def __init__(self,mass_matrix,c_min=0.,c_max=1.,tol_mass=1e-12,fixed_dofs=None):
        self.weights=np.asarray(mass_matrix@np.ones(mass_matrix.shape[0])).ravel()
        if np.any(self.weights<=0):
            raise ValueError("Mass correction requires positive lumped weights; this polygon/projector has nonpositive weights")
        if c_min>=c_max:
            raise ValueError("Ordered concentration bounds required")
        self.lo,self.hi,self.tol=c_min,c_max,tol_mass
        self.fixed=np.array([] if fixed_dofs is None else fixed_dofs,dtype=int)

    def apply(self,raw):
        raw=np.asarray(raw,dtype=float); w=self.weights
        if not np.isfinite(raw).all(): raise ValueError("Nonfinite concentration")
        target=float(w@raw); total=w.sum()
        if target<self.lo*total-self.tol or target>self.hi*total+self.tol:
            raise InfeasibleMassCorrection(f"Raw mass {target} is outside [{self.lo*total},{self.hi*total}]")
        c=np.clip(raw,self.lo,self.hi)
        if np.any(abs(c[self.fixed]-raw[self.fixed])>self.tol):
            raise InfeasibleMassCorrection("Dirichlet values violate concentration bounds")
        c[self.fixed]=raw[self.fixed]
        for _ in range(8):
            delta=target-w@c
            if abs(delta)<=self.tol: break
            capacity=(self.hi-c) if delta>0 else (c-self.lo)
            capacity[self.fixed]=0
            available=float(w@capacity)
            if available<=0: raise InfeasibleMassCorrection("No remaining mass capacity")
            c+=np.sign(delta)*min(1.,abs(delta)/available)*capacity
        delta=target-w@c
        capacity=w*((self.hi-c) if delta>0 else (c-self.lo))
        capacity[self.fixed]=0
        j=int(np.argmax(capacity))
        if abs(delta)<=capacity[j]: c[j]+=delta/w[j]
        after=float(w@c)
        if abs(after-target)>self.tol: raise InfeasibleMassCorrection("Mass redistribution failed")
        info=CorrectionInfo(int(np.count_nonzero(abs(c-raw)>1e-14)),float(raw.min()),float(raw.max()),
                            float(c.min()),float(c.max()),target,after,after-target)
        return c,info
