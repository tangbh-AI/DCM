from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from scipy.sparse import bmat, coo_matrix, csr_matrix
from scipy.sparse.linalg import splu
from .mesh import PolygonMesh, make_mesh
from .problem import Example32


@dataclass(frozen=True)
class Config:
    stabilization_scale: float = 1.0
    scalar_stabilization: float = 1.0
    quadrature_order: int = 5
    boundary_quadrature_order: int = 8
    error_quadrature_order: int = 7
    midpoint_backtracking: bool = False
    characteristic_reconstruction: str = "continuous"


def _gauss01(order):
    x,w=np.polynomial.legendre.leggauss(order)
    return .5*(x+1),.5*w


def polygon_quadrature(vertices, center, order):
    """Tensor Gauss rule on a centroid fan using a Duffy transform."""
    z,w=_gauss01(order); points=[]; weights=[]
    for a,b in zip(vertices,np.roll(vertices,-1,axis=0)):
        jac=float((a-center)[0]*(b-center)[1]-(a-center)[1]*(b-center)[0])
        if jac <= 0: raise ValueError("Invalid centroid fan")
        for u,wu in zip(z,w):
            for v,wv in zip(z,w):
                points.append(center+u*(a-center)+u*v*(b-a))
                weights.append(wu*wv*u*jac)
    return np.asarray(points),np.asarray(weights)


def _m(x,y,c,h):
    X=(x-c[0])/h; Y=(y-c[1])/h
    return np.array([X,Y,X*X,X*Y,Y*Y])


def _grad(x,y,c,h):
    X=(x-c[0])/h; Y=(y-c[1])/h
    return np.array([[1,0,2*X,Y,0],[0,1,0,X,2*Y]],float)


def _rot(x,y,c,h):
    return np.array([(y-c[1])/h,-(x-c[0])/h])


class MixedDarcyVEM:
    def __init__(self, problem, mesh: PolygonMesh, cfg: Config):
        self.problem=problem; self.mesh=mesh; self.cfg=cfg
        self.K=np.asarray(problem.permeability,float); self.Ki=np.linalg.inv(self.K)
        self.E=len(mesh.edges); self.N=mesh.num_cells; self.ndof=2*self.E+self.N
        self.locals=[self._local(k) for k in range(self.N)]
        self._assemble()

    def basis(self, p, k):
        c=self.mesh.centers[k]; h=self.mesh.diameters[k]
        return np.column_stack((self.K@_grad(p[0],p[1],c,h),self.K@_rot(p[0],p[1],c,h)))

    def _local(self,k):
        ids=self.mesh.cells[k]; v=self.mesh.vertices[ids]; nv=len(ids)
        c=self.mesh.centers[k]; h=self.mesh.diameters[k]; area=self.mesh.areas[k]
        nd=2*nv+1; D=np.zeros((nd,6)); mids=.5*(v+np.roll(v,-1,axis=0))
        ns=np.column_stack((np.roll(v[:,1],-1)-v[:,1],v[:,0]-np.roll(v[:,0],-1)))
        for e in range(nv):
            qa=self.basis(v[e],k); qb=self.basis(v[(e+1)%nv],k)
            D[e]=.5*ns[e]@(qa+qb); D[nv+e]=ns[e]@(qb-qa)/12
        qp,qw=polygon_quadrature(v,c,self.cfg.quadrature_order)
        im=np.zeros(5)
        for p,w in zip(qp,qw):
            im += w*_m(*p,c,h); D[-1] += w/h*(self.basis(p,k).T@_rot(*p,c,h))
        div=np.zeros(nd); div[:nv]=1/area
        B=np.zeros((6,nd)); B[:5]=-h*np.outer(im,div)
        rij=np.zeros((nd,nv)); sij=np.zeros((nd,nv)); rij[:nv]=np.eye(nv); sij[nv:2*nv]=np.eye(nv)
        for e in range(nv):
            ma=_m(*v[e],c,h); mm=_m(*mids[e],c,h); mb=_m(*v[(e+1)%nv],c,h)
            B[:5] += h*(np.outer(ma,rij[:,e]-6*sij[:,e])+4*np.outer(mm,rij[:,e])+np.outer(mb,rij[:,e]+6*sij[:,e]))/6
        B[5,-1]=h; G=B@D; G=.5*(G+G.T)
        P=np.linalg.solve(G,B); ker=np.eye(nd)-D@P
        A=P.T@G@P+self.cfg.stabilization_scale*np.linalg.norm(self.Ki,'fro')*(ker.T@ker)
        return {"P":P,"A":.5*(A+A.T),"div":np.r_[np.ones(nv),np.zeros(nv+1)],"q":(qp,qw)}

    def dofmap(self,k):
        e=self.mesh.cell_edges[k]; nv=len(e)
        return np.r_[e,self.E+e,2*self.E+k],np.r_[self.mesh.cell_edge_signs[k],np.ones(nv+1)]

    def _assemble(self):
        ar=[]; ac=[]; av=[]; cr=[]; cc=[]; cv=[]
        for k,L in enumerate(self.locals):
            g,s=self.dofmap(k); n=len(g); a=s[:,None]*L['A']*s[None,:]; d=s*L['div']
            ar.extend(np.repeat(g,n)); ac.extend(np.tile(g,n)); av.extend(a.ravel())
            cr.extend([k]*n); cc.extend(g); cv.extend(d)
        self.A=coo_matrix((av,(ar,ac)),shape=(self.ndof,self.ndof)).tocsr()
        self.C=coo_matrix((cv,(cr,cc)),shape=(self.N,self.ndof)).tocsr()
        bd=np.r_[self.mesh.boundary_edges,self.E+self.mesh.boundary_edges]
        mask=np.zeros(self.ndof,bool); mask[bd]=1; self.bd=bd; self.free=np.flatnonzero(~mask)
        Af=self.A[self.free][:,self.free]; Cf=self.C[:,self.free]
        mean=csr_matrix(self.mesh.areas[:,None]); Z=csr_matrix((self.N,self.N))
        self.factor=splu(bmat([[Af,Cf.T,None],[Cf,Z,mean],[None,mean.T,csr_matrix((1,1))]],format='csc'))
        self.Afb=self.A[self.free][:,bd]; self.Cb=self.C[:,bd]

    def _boundary(self,t):
        val=np.zeros(self.ndof); z,w=np.polynomial.legendre.leggauss(self.cfg.boundary_quadrature_order)
        for e in self.mesh.boundary_edges:
            a,b=self.mesh.vertices[self.mesh.edges[e]]; tang=b-a; ns=np.array([tang[1],-tang[0]])
            for q,ww in zip(z,w):
                p=.5*((1-q)*a+(1+q)*b); un=self.problem.exact_velocity(*p,t)@ns
                val[e]+=.5*ww*un; val[self.E+e]+=.25*ww*q*un
        return val

    def solve(self,t):
        fu=np.zeros(self.ndof); fq=np.zeros(self.N)
        for k,L in enumerate(self.locals):
            moments=np.zeros(6); div=0
            for p,w in zip(*L['q']):
                moments += w*(self.basis(p,k).T@self.problem.momentum_source(*p,t))
                div += w*self.problem.divergence_source(*p,t)
            g,s=self.dofmap(k); np.add.at(fu,g,s*(L['P'].T@moments)); fq[k]=div
        bv=self._boundary(t); rhs=np.r_[fu[self.free]-self.Afb@bv[self.bd],fq-self.Cb@bv[self.bd],0.]
        x=self.factor.solve(rhs); nf=len(self.free); u=bv.copy(); u[self.free]=x[:nf]
        p=-x[nf:nf+self.N]; p-=np.sum(p*self.mesh.areas)/np.sum(self.mesh.areas)
        return {"velocity_dofs":u,"pressure":p,"projected_velocity_coefficients":self.project(u),
                "mass_residual_l2":float(np.linalg.norm(self.C@u-fq)),"time":float(t)}

    def project(self,u):
        out=[]
        for k,L in enumerate(self.locals):
            g,s=self.dofmap(k); out.append(L['P']@(s*u[g]))
        return np.asarray(out)

    def errors(self,sol,t):
        eu=ep=u2=p2=0.; u=sol['velocity_dofs']; ph=sol['pressure']
        for k,L in enumerate(self.locals):
            g,s=self.dofmap(k); co=L['P']@(s*u[g])
            v=self.mesh.vertices[self.mesh.cells[k]]; qp,qw=polygon_quadrature(v,self.mesh.centers[k],self.cfg.error_quadrature_order)
            for x,w in zip(qp,qw):
                uh=self.basis(x,k)@co; ue=self.problem.exact_velocity(*x,t); pe=self.problem.exact_pressure(*x,t)
                eu+=w*np.dot(uh-ue,uh-ue); ep+=w*(ph[k]-pe)**2; u2+=w*np.dot(ue,ue); p2+=w*pe**2
        return {"velocity_l2":np.sqrt(eu),"pressure_l2":np.sqrt(ep),
                "velocity_relative":np.sqrt(eu/u2),"pressure_relative":np.sqrt(ep/p2)}


class ScalarVEM:
    def __init__(self,darcy,cfg):
        self.darcy=darcy; self.mesh=darcy.mesh; self.problem=darcy.problem; self.cfg=cfg
        self.V=len(self.mesh.vertices); self.locals=[self._local(k) for k in range(self.mesh.num_cells)]
        self._assemble()

    def basis(self,p,k):
        c=self.mesh.centers[k]; h=self.mesh.diameters[k]
        return np.array([1,(p[0]-c[0])/h,(p[1]-c[1])/h])

    def _local(self,k):
        ids=self.mesh.cells[k]; v=self.mesh.vertices[ids]; nv=len(ids); c=self.mesh.centers[k]
        h=self.mesh.diameters[k]; area=self.mesh.areas[k]
        D=np.vstack([self.basis(p,k) for p in v]); G=np.zeros((3,3)); G[0]=np.mean(D,axis=0); G[1,1]=G[2,2]=area/h**2
        B=np.zeros((3,nv)); B[0]=1/nv
        for e,(a,b) in enumerate(zip(v,np.roll(v,-1,axis=0))):
            ns=np.array([b[1]-a[1],a[0]-b[0]])
            B[1,e]+=ns[0]/(2*h); B[1,(e+1)%nv]+=ns[0]/(2*h)
            B[2,e]+=ns[1]/(2*h); B[2,(e+1)%nv]+=ns[1]/(2*h)
        P=np.linalg.solve(G,B); ker=np.eye(nv)-D@P
        S=P.T@np.diag([0,area/h**2,area/h**2])@P
        S+=self.cfg.scalar_stabilization*max(np.trace(S)/2,1e-12)*(ker.T@ker)
        qp,qw=polygon_quadrature(v,c,self.cfg.quadrature_order); gram=np.zeros((3,3))
        for p,w in zip(qp,qw):
            m=self.basis(p,k); gram+=w*np.outer(m,m)
        M=P.T@gram@P+self.cfg.scalar_stabilization*area/nv*(ker.T@ker)
        test=np.vstack([self.basis(p,k)@P for p in qp])
        vb=np.stack([self.darcy.basis(p,k) for p in qp])
        return {"P":P,"M":.5*(M+M.T),"S":.5*(S+S.T),"q":(qp,qw),"test":test,"vb":vb}

    def _assemble(self):
        rr=[];cc=[];mv=[];sv=[]
        for k,L in enumerate(self.locals):
            ids=self.mesh.cells[k]; n=len(ids); rr.extend(np.repeat(ids,n)); cc.extend(np.tile(ids,n)); mv.extend(L['M'].ravel()); sv.extend(L['S'].ravel())
        self.M=coo_matrix((mv,(rr,cc)),shape=(self.V,self.V)).tocsr(); self.S=coo_matrix((sv,(rr,cc)),shape=(self.V,self.V)).tocsr()
        self.qpoints=np.concatenate([L['q'][0] for L in self.locals])
        self.qcells=np.concatenate([np.full(len(L['q'][0]),k,int) for k,L in enumerate(self.locals)])
        self.qvb=np.concatenate([L['vb'] for L in self.locals])
        rr=[]; cc=[]; vv=[]; pr=[]; pc=[]; pv=[]; offset=0
        for k,L in enumerate(self.locals):
            ids=self.mesh.cells[k]; nq=len(L['q'][0]); nv=len(ids)
            rr.extend(np.tile(ids,nq)); cc.extend(np.repeat(np.arange(offset,offset+nq),nv))
            vv.extend((L['q'][1][:,None]*L['test']).ravel()); offset+=nq
            pr.extend(np.repeat(np.arange(3*k,3*k+3),nv)); pc.extend(np.tile(ids,3)); pv.extend(L['P'].ravel())
        self.integrate=coo_matrix((vv,(rr,cc)),shape=(self.V,len(self.qpoints))).tocsr()
        self.projector=coo_matrix((pv,(pr,pc)),shape=(3*self.mesh.num_cells,self.V)).tocsr()


    def coefficients(self,c):
        return [L['P']@c[self.mesh.cells[k]] for k,L in enumerate(self.locals)]

    def source(self,t):
        q=self.qpoints
        return self.integrate@self.problem.concentration_source(q[:,0],q[:,1],t)

    def boundary_flux(self,t):
        out=np.zeros(self.V); z,w=np.polynomial.legendre.leggauss(self.cfg.boundary_quadrature_order)
        for e in self.mesh.boundary_edges:
            ia,ib=self.mesh.edges[e]; a,b=self.mesh.vertices[[ia,ib]]; tang=b-a; length=np.linalg.norm(tang)
            mid=.5*(a+b); normal=np.array([0.,0.])
            if abs(mid[0])<1e-9: normal[0]=-1
            elif abs(mid[0]-1)<1e-9: normal[0]=1
            elif abs(mid[1])<1e-9: normal[1]=-1
            else: normal[1]=1
            for q,ww in zip(z,w):
                p=.5*((1-q)*a+(1+q)*b); flux=self.problem.diffusion*(self.problem.exact_concentration_gradient(*p,t)@normal)
                out[ia]+=.25*length*ww*(1-q)*flux; out[ib]+=.25*length*ww*(1+q)*flux
        return out

    def characteristic_rhs(self,previous_nodal,t,dt,ucoef,midcoef=None):
        phi=self.problem.porosity
        co=(self.projector@previous_nodal).reshape(-1,3)
        qp=self.qpoints
        vel=np.einsum('qij,qj->qi',self.qvb,ucoef[self.qcells])
        dep=qp-dt*vel/phi
        if self.cfg.midpoint_backtracking:
            mid=qp-.5*dt*vel/phi; mi=self.mesh.locate(mid); valid=mi>=0
            for q in np.flatnonzero(valid):
                cid=mi[q]
                mv=self.darcy.basis(mid[q],cid)@(ucoef if midcoef is None else midcoef)[cid]
                dep[q]=qp[q]-dt*mv/phi
        loc=self.mesh.locate(dep); valid=loc>=0; cid=loc[valid]
        vals=np.empty(len(dep))
        scaled=(dep[valid]-self.mesh.centers[cid])/self.mesh.diameters[cid,None]
        vals[valid]=co[cid,0]+np.sum(scaled*co[cid,1:],axis=1)
        vals[~valid]=self.problem.exact_concentration(dep[~valid,0],dep[~valid,1],t)
        if self.cfg.characteristic_reconstruction == "projected":
            return self.integrate@vals
        if self.cfg.characteristic_reconstruction != "continuous":
            raise ValueError("Unknown characteristic reconstruction")
        # Continuous fan reconstruction: original edge traces and projected centroid.
        # Use a transport increment so zero displacement gives exactly M*c,
        # including the VEM mass stabilization (missing in the original RHS).
        nodal=np.r_[previous_nodal,co[:,0]]
        vals[valid]=self._reconstruct(dep[valid],nodal)
        base=self._reconstruct(qp,nodal,at_quadrature=True)
        return self.M@previous_nodal+self.integrate@(vals-base)

    def _reconstruct(self,points,nodal,at_quadrature=False):
        if at_quadrature and hasattr(self,"_q_bary"):
            ids,w=self._q_bary
        else:
            ti=self.mesh._finder(points[:,0],points[:,1])
            if np.any(ti<0): raise RuntimeError("Reconstruction point outside mesh")
            ids=self.mesh.triangulation.triangles[ti]
            xy=np.vstack((self.mesh.vertices,self.mesh.centers))[ids]
            a=xy[:,1]-xy[:,0]; b=xy[:,2]-xy[:,0]; d=points-xy[:,0]
            det=a[:,0]*b[:,1]-a[:,1]*b[:,0]
            r=(d[:,0]*b[:,1]-d[:,1]*b[:,0])/det
            t=(a[:,0]*d[:,1]-a[:,1]*d[:,0])/det
            w=np.column_stack((1-r-t,r,t))
            if at_quadrature: self._q_bary=(ids,w)
        return np.sum(w*nodal[ids],axis=1)

    def errors(self,c,t):
        co=self.coefficients(c); e0=e1=n0=n1=0.; sampled=0.
        for k,L in enumerate(self.locals):
            v=self.mesh.vertices[self.mesh.cells[k]]; qp,qw=polygon_quadrature(v,self.mesh.centers[k],self.cfg.error_quadrature_order)
            uh=np.array([self.basis(p,k)@co[k] for p in qp]); ex=self.problem.exact_concentration(qp[:,0],qp[:,1],t)
            gh=co[k][1:]/self.mesh.diameters[k]; ge=self.problem.exact_concentration_gradient(qp[:,0],qp[:,1],t)
            e0+=np.sum(qw*(uh-ex)**2); n0+=np.sum(qw*ex**2); e1+=np.sum(qw*np.sum((ge-gh)**2,axis=1)); n1+=np.sum(qw*np.sum(ge**2,axis=1)); sampled=max(sampled,float(np.max(abs(uh-ex))))
        exn=self.problem.exact_concentration(self.mesh.vertices[:,0],self.mesh.vertices[:,1],t)
        return {"concentration_l2":np.sqrt(e0),"concentration_relative":np.sqrt(e0/n0),
                "concentration_h1_semi":np.sqrt(e1),"concentration_h1_relative":np.sqrt(e1/n1),
                "concentration_linf_nodal":float(np.max(abs(c-exn))),"concentration_linf_sampled":sampled}


class CoupledSolver:
    def __init__(self,problem,mesh,steps,cfg):
        self.problem=problem; self.mesh=mesh; self.steps=int(steps); self.dt=problem.final_time/self.steps; self.cfg=cfg
        self.darcy=MixedDarcyVEM(problem,mesh,cfg); self.scalar=ScalarVEM(self.darcy,cfg)
        ts=np.linspace(0,problem.final_time,problem.darcy_time_degree+1); self.samples=[self.darcy.solve(t) for t in ts]; self.ts=ts

    def velocity(self,t):
        if len(self.ts)==2: w=np.array([(self.ts[1]-t)/(self.ts[1]-self.ts[0]),(t-self.ts[0])/(self.ts[1]-self.ts[0])])
        else: w=np.array([1.])
        return np.tensordot(w,np.stack([s['projected_velocity_coefficients'] for s in self.samples]),axes=1)

    def run(self,progress=False):
        tic=time.perf_counter(); p=self.problem; phi=p.porosity
        A=((phi/self.dt)*self.scalar.M+p.diffusion*self.scalar.S).tocsc(); fac=splu(A)
        c=p.exact_concentration(self.mesh.vertices[:,0],self.mesh.vertices[:,1],0.)
        for n in range(1,self.steps+1):
            old=(n-1)*self.dt; now=n*self.dt; u=self.velocity(old)
            mid=self.velocity(old+.5*self.dt) if self.cfg.midpoint_backtracking else None
            rhs=(phi/self.dt)*self.scalar.characteristic_rhs(c,old,self.dt,u,mid)+self.scalar.source(now)+self.scalar.boundary_flux(now)
            c=fac.solve(rhs)
            if progress and (n==1 or n==self.steps or n%max(1,self.steps//5)==0): print(f"step {n}/{self.steps}")
        ds=self.samples[-1]; de=self.darcy.errors(ds,p.final_time); ce=self.scalar.errors(c,p.final_time)
        return {"mesh":self.mesh,"concentration":c,"darcy_solution":ds,"darcy_errors":de,
                "errors":ce,"dt":self.dt,"steps":self.steps,"elapsed_seconds":time.perf_counter()-tic,
                "method":"mVEM+CM+VEM"}


def solve(mesh="quadrilateral", resolution=8, time_steps=None, problem=None, config=None, progress=False):
    """Solve Example 3.2 in one call; ``mesh`` may also be a PolygonMesh."""
    problem=Example32() if problem is None else problem; config=Config() if config is None else config
    grid=make_mesh(mesh,resolution) if isinstance(mesh,str) else mesh
    if time_steps is None: time_steps=max(1,int(np.ceil(problem.final_time/(.25*grid.h_max**2))))
    return CoupledSolver(problem,grid,time_steps,config).run(progress)
