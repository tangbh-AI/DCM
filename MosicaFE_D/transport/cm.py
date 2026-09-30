from dataclasses import dataclass, field
import numpy as np
from .tracer import CharacteristicTracer
from .reconstruction import VEMContinuousReconstruction


@dataclass
class TrajectoryBundle:
    trace: object
    n_nodes: int
    nodes: np.ndarray
    quadrature: np.ndarray
    time: float
    dt: float

    @property
    def trajectory_id(self):
        return self.trace.trajectory_id


@dataclass
class AdvectedField:
    nodal_values: np.ndarray
    quadrature_values: np.ndarray
    trajectory_id: str
    diagnostics: dict = field(default_factory=dict)
    reference_quadrature: np.ndarray | None = None


def evaluate_departure(evaluator,bundle,boundary):
    trace=bundle.trace; x=trace.departure; values=np.empty(len(x))
    if boundary.kind=="benchmark_extension":
        # Only exterior points use benchmark extension; interior uses the numerical field.
        locator=getattr(evaluator,"locator",None)
        exterior=~locator.locate(x).inside_mask if locator is not None else trace.exited_domain
    else:
        exterior=trace.exited_domain
    values[~exterior]=evaluator(x[~exterior])
    if exterior.any():
        times=trace.boundary_time[exterior] if boundary.kind=="inflow" else bundle.time
        if np.ndim(times)==0:
            values[exterior]=boundary.concentration(x[exterior],times)
        else:
            values[exterior]=np.array([np.asarray(boundary.concentration(p[None,:],float(ti))).reshape(-1)[0]
                                      for p,ti in zip(x[exterior],times)])
    return values


class ClassicalCharacteristic:
    mode="cm"
    def __init__(self,tracer=None,reconstruction=None):
        self.tracer=tracer or CharacteristicTracer()
        self.reconstruction=reconstruction

    def prepare(self,mesh,transport):
        self.reconstruction=self.reconstruction or VEMContinuousReconstruction(mesh,locals=transport.locals)
        self.tracer.mesh=mesh

    def advect(self,values,bundle):
        self.reconstruction.values=values
        adv=evaluate_departure(self.reconstruction,bundle,self.tracer.boundary)
        return AdvectedField(adv[:bundle.n_nodes],adv[bundle.n_nodes:],bundle.trajectory_id,
                             reference_quadrature=self.reconstruction(bundle.quadrature))

    def sync(self,nodes,values,**kwargs):
        return {}


class CharacteristicTransport:
    @staticmethod
    def deep(model,rk="adaptive_rk4",cfl=.45,training=None,boundary=None):
        from .dcm import DeepCharacteristic
        return DeepCharacteristic(model,CharacteristicTracer(method=rk,cfl=cfl,boundary=boundary),training)
