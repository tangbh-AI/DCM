from dataclasses import dataclass, asdict
import numpy as np
from ..core.quadrature import PolygonQuadrature
from ..elements.scalar_vem_k1 import ConformingVEMElement, linear_basis


@dataclass
class ErrorReport:
    pressure_l2: float | None = None
    velocity_l2: float | None = None
    velocity_relative_l2: float | None = None
    concentration_l2: float | None = None
    concentration_relative_l2: float | None = None
    concentration_h1_semi: float | None = None
    concentration_linf_nodes: float | None = None

    def to_dict(self): return asdict(self)


def compute_errors(mesh,darcy,concentration,exact,t,flow_time=None):
    ft=darcy.time if flow_time is None else flow_time
    sums=np.zeros(3); quad=PolygonQuadrature(mesh,7)
    for k,ids in enumerate(mesh.cells):
        x,w=quad.cell(k)
        ue=exact.velocity(x,ft); uh=darcy.velocity.in_cells(x,np.full(len(x),k))
        sums[0]+=w@((darcy.pressure[k]-exact.pressure(x,ft))**2)
        sums[1]+=w@np.sum((uh-ue)**2,axis=1); sums[2]+=w@np.sum(ue**2,axis=1)
    error=ErrorReport(float(np.sqrt(sums[0])),float(np.sqrt(sums[1])),float(np.sqrt(sums[1]/max(sums[2],1e-30))))
    if exact.concentration is not None and concentration is not None:
        for key,value in compute_concentration_errors(mesh,concentration,exact,t).items():
            setattr(error,key,value)
    return error


def compute_concentration_errors(mesh,concentration,exact,t):
    """Measure the VEM polynomial projection at concentration time, without a flow solve."""
    concentration=np.asarray(concentration,dtype=float)
    if concentration.shape!=(mesh.n_vertices,) or not np.isfinite(concentration).all() or not np.isfinite(t):
        raise ValueError('Invalid concentration error input')
    if exact.concentration is None:
        raise ValueError('Exact concentration required')
    sums=np.zeros(3); quad=PolygonQuadrature(mesh,7); element=ConformingVEMElement()
    for k,ids in enumerate(mesh.cells):
        x,w=quad.cell(k); local=element.build_local(mesh,k); coef=local.Pi@concentration[ids]
        ch=linear_basis(x,mesh.centroids[k],mesh.diameters[k])@coef; ce=exact.concentration(x,t)
        sums[0]+=w@((ch-ce)**2); sums[1]+=w@(ce**2)
        if exact.concentration_gradient is not None:
            gh=coef[1:]/mesh.diameters[k]
            sums[2]+=w@np.sum((gh-exact.concentration_gradient(x,t))**2,axis=1)
    report=dict(concentration_l2=float(np.sqrt(sums[0])),
        concentration_relative_l2=float(np.sqrt(sums[0]/max(sums[1],1e-30))),
        concentration_h1_semi=float(np.sqrt(sums[2])) if exact.concentration_gradient is not None else None,
        concentration_linf_nodes=float(np.max(abs(concentration-exact.concentration(mesh.vertices,t)))))
    if any(v is not None and not np.isfinite(v) for v in report.values()):
        raise ValueError('Nonfinite concentration error')
    return report
