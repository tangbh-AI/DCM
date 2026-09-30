from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.tri import Triangulation


def plot_mesh(mesh, filename, show_numbers=False, reference_style=False):
    p=Path(filename); p.parent.mkdir(parents=True,exist_ok=True)
    polys=[mesh.vertices[c] for c in mesh.cells]; fig,ax=plt.subplots(figsize=(6,6))
    ax.add_collection(PolyCollection(polys,
        facecolors='#80df70' if reference_style else '#dcecff',
        edgecolors='black' if reference_style else '#184e77',linewidths=.65))
    if show_numbers:
        for k,c in enumerate(mesh.centers): ax.text(*c,str(k),ha='center',va='center',fontsize=6)
    ax.set(xlim=(-.02,1.02),ylim=(-.02,1.02),xlabel='x',ylabel='y',title=f'{mesh.kind}: N={mesh.num_cells}, h_max={mesh.h_max:.4e}')
    ax.set_aspect('equal')
    if reference_style:
        ax.set(xlim=(-.002,1.002),ylim=(-.002,1.002),title='',xlabel='',ylabel='')
        ax.axis('off'); fig.subplots_adjust(left=.025,right=.975,bottom=.025,top=.975)
    else:
        fig.tight_layout()
    fig.savefig(p,dpi=180); plt.close(fig); return p


def plot_solution(result, filename):
    mesh=result['mesh']; z=np.asarray(result['concentration'])
    # Display centroid values from the same linear scalar projection.
    cz=[]
    for ids,c in zip(mesh.cells,mesh.centers):
        v=mesh.vertices[ids]; mean=v.mean(axis=0); area=0.; grad=np.zeros(2)
        for i in range(len(ids)):
            a,b=v[i],v[(i+1)%len(ids)]; ns=np.array([b[1]-a[1],a[0]-b[0]])
            grad+=ns*(z[ids[i]]+z[ids[(i+1)%len(ids)]])/2
            area+=a[0]*b[1]-a[1]*b[0]
        grad/=area/2; cz.append(z[ids].mean()+grad@(c-mean))
    z=np.r_[z,cz]
    fig,ax=plt.subplots(figsize=(6.5,5.2)); t=mesh.triangulation
    im=ax.tripcolor(t,z,shading='gouraud',cmap='viridis'); fig.colorbar(im,ax=ax,label='concentration')
    ax.set(xlabel='x',ylabel='y',title=f"{mesh.kind} mVEM+CM+VEM"); ax.set_aspect('equal'); fig.tight_layout()
    p=Path(filename); p.parent.mkdir(parents=True,exist_ok=True); fig.savefig(p,dpi=180); plt.close(fig); return p
