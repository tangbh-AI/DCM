from pathlib import Path
import numpy as np


def plot_mesh(mesh,path=None):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    fig,ax=plt.subplots(figsize=(6,6))
    ax.add_collection(PolyCollection([mesh.vertices[c] for c in mesh.cells],facecolors='none',edgecolors='black',linewidths=.5))
    ax.autoscale(); ax.set_aspect('equal'); ax.set_title(mesh.metadata.get('family','polygon'))
    if path: fig.savefig(path,dpi=150,bbox_inches='tight'); plt.close(fig)
    return fig


def plot_result(result,directory):
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection
    from matplotlib.tri import Triangulation
    from ..transport.reconstruction import VEMContinuousReconstruction
    path=Path(directory); path.mkdir(parents=True,exist_ok=True)
    m=result.mesh; rec=VEMContinuousReconstruction(m,result.concentration)
    vertices=np.vstack((m.vertices,m.kernel_points)); values=np.r_[result.concentration,rec(m.kernel_points)]
    triangles=[]
    for k,ids in enumerate(m.cells):
        triangles.extend([[m.n_vertices+k,a,b] for a,b in zip(ids,np.roll(ids,-1))])
    tri=Triangulation(vertices[:,0],vertices[:,1],triangles)
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    im=axes[0].tripcolor(tri,values,shading='gouraud'); fig.colorbar(im,ax=axes[0]); axes[0].set_title(f'Concentration t={result.time:g}')
    for ax,data,title in zip(axes[1:],[result.darcy.pressure,np.linalg.norm(result.darcy.velocity(m.kernel_points),axis=1)],['Pressure','Projected speed']):
        collection=PolyCollection([m.vertices[ids] for ids in m.cells],array=data,cmap='viridis')
        ax.add_collection(collection); ax.autoscale(); fig.colorbar(collection,ax=ax); ax.set_title(f'{title} t={result.darcy.time:g}')
    for ax in axes: ax.set_aspect('equal')
    fig.tight_layout(); fig.savefig(path/'solution.png',dpi=160); plt.close(fig)
    plot_mesh(m,path/'mesh.png')
    return path/'solution.png'
