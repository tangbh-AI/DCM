"""Full affine mVEM using the rotational vector moment in vem_tang_hexagon_T3.

The internal DOF is integral(v dot (Y,-X)/h), NOT integral(curl(v)).
The last energy moment is therefore directly computable. Edge moments retain
MosicaFE_D's global normal/global xi convention.
"""
import numpy as np
from .mixed_vem_k1 import MixedVEMElement, MixedLocalData, grad_basis, q_basis
from ..core.quadrature import PolygonQuadrature, edge_rule


def affine_basis(x, center, h):
    scaled=(x-center)/h
    rotation=np.column_stack((scaled[:,1],-scaled[:,0]))/h
    return np.concatenate((grad_basis(x,center,h),rotation[:,None,:]),axis=1)


class EnhancedMixedVEMElement(MixedVEMElement):
    """Six-mode P1^2 energy projector; reference stabilization is Frobenius norm."""
    projection_name='full affine P1^2 (six modes)'
    internal_dof='integral(v dot (Y,-X)/h)'
    basis=staticmethod(affine_basis)

    def _build(self,mesh,k,K):
        edges,signs=mesh.cell_edges[k],mesh.cell_edge_signs[k]
        nd=2*len(edges)+1
        center,h,area=mesh.centroids[k],mesh.diameters[k],mesh.areas[k]
        x,w=PolygonQuadrature(mesh,5).cell(k)
        basis=affine_basis(x,center,h)
        vectors=basis@K.T
        # Independent energy integral, never define G by B @ D.
        G=np.einsum('q,qai,ij,qbj->ab',w,basis,K,basis)
        C=np.zeros(nd); C[:-1:2]=signs
        B=np.zeros((6,nd)); B[:5]=-np.outer(w@q_basis(x,center,h)/area,C)
        B[5,-1]=1.
        D=np.zeros((nd,6))
        for i,(edge,sign) in enumerate(zip(edges,signs)):
            xe,we,xi=edge_rule(mesh,edge)
            q=q_basis(xe,center,h); length=mesh.edge_lengths[edge]
            B[:5,2*i]+=sign*(we@q)/length
            B[:5,2*i+1]+=sign*((we*xi)@q)*12/length
            flux=(affine_basis(xe,center,h)@K.T)@mesh.edge_normals[edge]
            D[2*i]=we@flux; D[2*i+1]=(we*xi)@flux
        D[-1]=np.einsum('q,qai,qi->a',w,vectors,basis[:,5])
        error=float(np.linalg.norm(B@D-G)/np.linalg.norm(G))
        if self.debug and error>1e-11:
            raise ArithmeticError(f'Enhanced B D != G in cell {k}: {error:.3e}')
        Pi=np.linalg.solve(G,B); R=np.eye(nd)-D@Pi
        A=B.T@Pi+self.scale*np.linalg.norm(np.linalg.inv(K),'fro')*(R.T@R)
        return MixedLocalData((A+A.T)/2,B,G,D,Pi,C,K.copy(),error)
