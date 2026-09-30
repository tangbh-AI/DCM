from dataclasses import dataclass
import numpy as np
from ..physics.darcy import DarcyModel
from ..physics.transport import TransportModel
from ..physics.miscible import MiscibleModel
from ..transport.tracer import NoFlowBoundary


@dataclass
class ExactFields:
    pressure: object
    velocity: object
    concentration: object = None
    concentration_gradient: object = None


def example32():
    pi=np.pi; dm=1e-5
    def u(x,t):
        a,b=x.T
        return t*np.column_stack((np.sin(pi*a)*np.cos(pi*b),-np.cos(pi*a)*np.sin(pi*b)))
    def p(x,t): return t*np.cos(pi*x[:,0])*np.cos(pi*x[:,1])
    def gp(x,t):
        a,b=x.T
        return -pi*t*np.column_stack((np.sin(pi*a)*np.cos(pi*b),np.cos(pi*a)*np.sin(pi*b)))
    def c(x,t): return np.exp(-t)*(np.sin(x[:,0]**2)+np.cos(x[:,1]**2))
    def gc(x,t):
        a,b=x.T
        return np.exp(-t)*np.column_stack((2*a*np.cos(a*a),-2*b*np.sin(b*b)))
    def lap(x,t):
        a,b=x.T
        return np.exp(-t)*(2*np.cos(a*a)-4*a*a*np.sin(a*a)-2*np.sin(b*b)-4*b*b*np.cos(b*b))
    darcy=DarcyModel(lambda x,t,c:2.,lambda x,t,c:u(x,t)/2+gp(x,t),
                     normal_flux=lambda x,n,t,c:u(x,t)@n)
    transport=TransportModel(1.,lambda x,t,u,c:dm,
        lambda x,t,v:-c(x,t)+np.sum(u(x,t)*gc(x,t),axis=1)-dm*lap(x,t),
        lambda x,n,t,v:dm*gc(x,t)@n)
    return MiscibleModel(darcy,transport,lambda x:c(x,0),ExactFields(p,u,c,gc),
            {"benchmark":"example32","box":[0,1,0,1],"recommended_bounds":[0.,2.],
             "darcy_update_interval":1,"diffusion":dm},NoFlowBoundary())
