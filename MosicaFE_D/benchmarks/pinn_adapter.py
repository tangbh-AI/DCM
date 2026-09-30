"""Benchmark data preparation for ordinary PINN; no exact fields used as labels."""
import numpy as np
from ..core.sampling import Sampling
from ..physics.darcy import as_tensor


def pinn_data(mesh,model,final_time,config):
    if callable(model.transport.porosity): raise ValueError('PINN adapter currently needs constant porosity')
    sampling=Sampling.from_mesh(mesh,cell_order=4); rng=np.random.default_rng(config.seed)
    # Area-weighted sampling avoids overrepresenting small fan triangles.
    pick=rng.choice(len(sampling.points),config.collocation_points,p=sampling.weights/sampling.weights.sum())
    x=sampling.points[pick]; t=rng.uniform(0,final_time,len(x))
    def evaluate(callback,points,times,*extra):
        return np.array([np.asarray(callback(p[None,:],float(ti),*extra)).reshape(-1)
                         for p,ti in zip(points,times)])
    g=evaluate(model.darcy.body_force,x,t,np.array([0.])).reshape(-1,2)
    f=evaluate(model.darcy.divergence_source,x,t,np.array([0.])).ravel()
    s0=evaluate(model.transport.source,x,t,np.array([0.])).ravel()
    s1=evaluate(model.transport.source,x,t,np.array([1.])).ravel()
    sm=evaluate(model.transport.source,x,t,np.array([.5])).ravel()
    if not np.allclose(sm,(s0+s1)/2): raise ValueError('PINN adapter only supports affine-in-c source terms')
    K=np.array([as_tensor(model.darcy.permeability(p[None,:],float(ti),np.array([0.])),1)[0] for p,ti in zip(x,t)])
    params=model.metadata.get('parameters'); viscosities=None
    if params:
        viscosities=[params['mu_resident'],params['mu_injected']]
        K=K*viscosities[0]  # convert mobility at c=0 back to absolute permeability
    else:
        K1=np.array([as_tensor(model.darcy.permeability(p[None,:],float(ti),np.array([1.])),1)[0] for p,ti in zip(x,t)])
        if not np.allclose(K,K1):
            raise ValueError('PINN adapter needs fixed mobility or the benchmark quarter-power viscosity law')
    D=as_tensor(model.transport.diffusion(x,0.,np.zeros_like(x),np.zeros(len(x))),len(x))
    diffusion=float(D[0,0,0])
    if not np.allclose(D,diffusion*np.eye(2)): raise ValueError('PINN baseline currently supports constant isotropic diffusion')
    D1=as_tensor(model.transport.diffusion(x,final_time,np.ones_like(x),np.ones(len(x))),len(x))
    if not np.allclose(D1,D): raise ValueError('PINN adapter does not support time/velocity/concentration-dependent diffusion')
    edges=rng.choice(mesh.boundary_edges,config.boundary_points,p=mesh.edge_lengths[mesh.boundary_edges]/mesh.edge_lengths[mesh.boundary_edges].sum())
    fraction=rng.random(len(edges)); vertices=mesh.vertices[mesh.edges[edges]]
    xb=vertices[:,0]*(1-fraction[:,None])+vertices[:,1]*fraction[:,None]
    tb=rng.uniform(0,final_time,len(xb))
    normal_map={e:n for e,n in zip(mesh.boundary_edges,mesh.boundary_normals)}
    normals=np.array([normal_map[e] for e in edges]); un=[]; cb=[]
    for p,n,ti in zip(xb,normals,tb):
        un.append(float(np.asarray(model.darcy.normal_flux(p[None,:],n,ti,np.array([0.]))).ravel()[0]))
        if model.transport.dirichlet: value=model.transport.dirichlet(p[None,:],ti)
        else: value=model.transport.diffusive_flux(p[None,:],n,ti,np.array([0.]))
        cb.append(float(np.asarray(value).ravel()[0]))
    initial=sampling.points[rng.choice(len(sampling.points),config.initial_points,p=sampling.weights/sampling.weights.sum())]
    gauge=np.array([np.column_stack((mesh.kernel_points,np.full(mesh.n_cells,ti))) for ti in (0.,final_time/2,final_time)])
    return {'interior':np.column_stack((x,t)),'body_force':g,'divergence':f,'source0':s0,'source1':s1,
            'inverse_permeability':np.linalg.inv(K),'viscosities':viscosities,
            'porosity':float(model.transport.porosity),'diffusion':diffusion,
            'boundary':np.column_stack((xb,tb)),'normals':normals,'normal_flux':un,
            'concentration_boundary':cb,'dirichlet':model.transport.dirichlet is not None,
            'initial':np.column_stack((initial,np.zeros(len(initial)))),'c0':model.c0(initial),
            'gauge':gauge,'gauge_weights':mesh.areas/mesh.areas.sum()}
