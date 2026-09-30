import numpy as np
from .example32 import ExactFields
from ..physics.darcy import DarcyModel
from ..physics.transport import TransportModel
from ..physics.miscible import MiscibleModel
from ..transport.tracer import InflowBoundary, NoFlowBoundary


def manufactured_darcy():
    pi=np.pi
    def u(x,t): return np.column_stack((np.sin(pi*x[:,0])*np.cos(pi*x[:,1]),-np.cos(pi*x[:,0])*np.sin(pi*x[:,1])))
    def p(x,t): return np.sin(pi*x[:,0])*np.sin(pi*x[:,1])
    def gp(x): return pi*np.column_stack((np.cos(pi*x[:,0])*np.sin(pi*x[:,1]),np.sin(pi*x[:,0])*np.cos(pi*x[:,1])))
    model=DarcyModel(lambda x,t,c:1.,lambda x,t,c:u(x,t)+gp(x),normal_flux=lambda x,n,t,c:u(x,t)@n)
    return MiscibleModel(model,TransportModel(),lambda x:np.zeros(len(x)),ExactFields(p,u),
        {"benchmark":"manufactured_darcy","box":[0,2,0,2],"darcy_only":True,
         "paper_conflict":"Test1 undefined psi replaced by analytic div(u)=0"},NoFlowBoundary())


def manufactured_contrast():
    pi=np.pi; phi=.25; dm=.01; K=np.diag([1.,1000.])
    def p(x,t): return x[:,0]**2-x[:,1]**2
    def u(x,t): return pi*np.cos(pi*x)
    def c(x,t):
        a,b=x.T
        return 16*np.exp(-t)*a*(1-a)*b*(1-b)
    def gc(x,t):
        a,b=x.T
        return 16*np.exp(-t)*np.column_stack(((1-2*a)*b*(1-b),a*(1-a)*(1-2*b)))
    def lap(x,t):
        a,b=x.T
        return -32*np.exp(-t)*(a*(1-a)+b*(1-b))
    darcy=DarcyModel(lambda x,t,c:K,lambda x,t,c:u(x,t)@np.linalg.inv(K)+x*[2,-2],
        lambda x,t,c:-pi*pi*np.sin(pi*x).sum(axis=1),lambda x,n,t,c:u(x,t)@n)
    transport=TransportModel(phi,lambda x,t,u,c:dm,
        lambda x,t,v:-phi*c(x,t)+np.sum(u(x,t)*gc(x,t),axis=1)-dm*lap(x,t),
        dirichlet=lambda x,t:c(x,t))
    return MiscibleModel(darcy,transport,lambda x:c(x,0),ExactFields(p,u,c,gc),
        {"benchmark":"manufactured_contrast","box":[0,1,0,1],"darcy_update_interval":1000000000,
         "recommended_bounds":[0.,1.],"permeability_tensor":K.tolist()},InflowBoundary(c))
