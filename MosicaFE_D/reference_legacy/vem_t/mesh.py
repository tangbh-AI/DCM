from __future__ import annotations
from dataclasses import dataclass
import numpy as np


def _geometry(p):
    x, y = p[:, 0], p[:, 1]
    cr = x*np.roll(y, -1)-np.roll(x, -1)*y
    a = .5*np.sum(cr)
    if a < 0:
        p = p[::-1].copy(); x, y = p[:, 0], p[:, 1]
        cr = x*np.roll(y, -1)-np.roll(x, -1)*y; a = .5*np.sum(cr)
    c = np.array([np.sum((x+np.roll(x,-1))*cr),
                  np.sum((y+np.roll(y,-1))*cr)])/(6*a)
    h = max(np.linalg.norm(p[i]-p[j]) for i in range(len(p)) for j in range(i))
    return p, float(a), c, float(h)


@dataclass
class PolygonMesh:
    vertices: np.ndarray
    cells: list[np.ndarray]
    kind: str
    resolution: int
    seeds: np.ndarray | None = None

    def __post_init__(self):
        clean=[]; areas=[]; centers=[]; diam=[]
        for ids in self.cells:
            p,a,c,h=_geometry(self.vertices[np.asarray(ids, int)])
            # Re-identify after possible orientation reversal.
            ids=np.asarray(ids,int)
            xy=self.vertices[ids]
            if np.sum(xy[:,0]*np.roll(xy[:,1],-1)-xy[:,1]*np.roll(xy[:,0],-1)) < 0: ids=ids[::-1]
            clean.append(ids); areas.append(a); centers.append(c); diam.append(h)
        self.cells=clean; self.areas=np.asarray(areas); self.centers=np.asarray(centers)
        self.diameters=np.asarray(diam); self.h_max=float(max(diam)); self.num_cells=len(clean)
        self._edges()
        # A centroid fan is valid only if the centroid lies strictly in the kernel.
        triangles=[]; owners=[]
        for k,ids in enumerate(self.cells):
            v=self.vertices[ids]; a=v-self.centers[k]; b=np.roll(v,-1,axis=0)-self.centers[k]
            if np.any(a[:,0]*b[:,1]-a[:,1]*b[:,0] <= 1e-15):
                raise ValueError("Cell centroid is outside its strict visibility kernel")
            for i,j in zip(ids,np.roll(ids,-1)):
                triangles.append([len(self.vertices)+k,i,j]); owners.append(k)
        from matplotlib.tri import Triangulation
        xy=np.vstack((self.vertices,self.centers))
        self.triangulation=Triangulation(xy[:,0],xy[:,1],np.asarray(triangles))
        self._finder=self.triangulation.get_trifinder()
        self._triangle_owners=np.asarray(owners)


    def _edges(self):
        table={}; ce=[]; cs=[]
        for ids in self.cells:
            ee=[]; ss=[]
            for a,b in zip(ids,np.roll(ids,-1)):
                key=(min(int(a),int(b)),max(int(a),int(b)))
                if key not in table: table[key]=len(table)
                ee.append(table[key]); ss.append(1. if (a,b)==key else -1.)
            ce.append(np.asarray(ee)); cs.append(np.asarray(ss))
        self.edges=np.asarray(list(table.keys()),int); self.cell_edges=ce; self.cell_edge_signs=cs
        count=np.zeros(len(self.edges),int)
        for e in ce: count[e]+=1
        self.boundary_edges=np.flatnonzero(count==1)
        self.boundary_vertices=np.unique(self.edges[self.boundary_edges])

    def locate(self, points):
        p=np.asarray(points); out=np.full(p.shape[:-1],-1,int); flat=p.reshape(-1,2); fo=out.ravel()
        inside=(flat[:,0]>=-1e-12)&(flat[:,0]<=1+1e-12)&(flat[:,1]>=-1e-12)&(flat[:,1]<=1+1e-12)
        q=np.clip(flat[inside],0,1)
        if self.kind=="quadrilateral":
            i=np.minimum((q[:,0]*self.resolution).astype(int),self.resolution-1)
            j=np.minimum((q[:,1]*self.resolution).astype(int),self.resolution-1)
            fo[inside]=i*self.resolution+j
        elif self.kind=="triangle":
            n=self.resolution; sx=q[:,0]*n; sy=q[:,1]*n
            i=np.minimum(sx.astype(int),n-1); j=np.minimum(sy.astype(int),n-1)
            # cell ordering: each square has lower-right then upper-left triangle.
            fo[inside]=2*(i*n+j)+(sy-j > sx-i).astype(int)
        elif self.kind=="pentagon":
            n=self.resolution
            if n%2: raise ValueError("pentagon locator requires an even resolution")
            j=np.minimum((q[:,1]*n).astype(int),n-1)
            pair=np.minimum((q[:,0]*n/2).astype(int),n//2-1)
            local_y=q[:,1]*n-j
            displacement=.12/n*np.where(j%2==0,1.,-1.)
            xb=(2*pair+1)/n + np.where(local_y<=.5,2*local_y,2*(1-local_y))*displacement
            i=2*pair+(q[:,0]>xb)
            fo[inside]=i*n+j
        else:
            ti=self._finder(q[:,0],q[:,1])
            if np.any(ti<0): raise RuntimeError("Interior characteristic point could not be located")
            fo[inside]=self._triangle_owners[ti]
        return out


def _grid_vertices(n):
    return np.array([(i/n,j/n) for i in range(n+1) for j in range(n+1)],float)


def quadrilateral_mesh(n):
    v=_grid_vertices(n); vid=lambda i,j:i*(n+1)+j
    c=[np.array([vid(i,j),vid(i+1,j),vid(i+1,j+1),vid(i,j+1)])
       for i in range(n) for j in range(n)]
    return PolygonMesh(v,c,"quadrilateral",n)


def triangular_mesh(n):
    v=_grid_vertices(n); vid=lambda i,j:i*(n+1)+j; c=[]
    for i in range(n):
        for j in range(n):
            c += [np.array([vid(i,j),vid(i+1,j),vid(i+1,j+1)]),
                  np.array([vid(i,j),vid(i+1,j+1),vid(i,j+1)])]
    return PolygonMesh(v,c,"triangle",n)


def pentagonal_mesh(n):
    """Conforming five-edge mesh made by paired zig-zag square interfaces.

    Every cell has exactly five non-collinear vertices. Since regular pentagons
    cannot tile, one member of each pair is mildly concave; all cells remain
    uniformly star-shaped with respect to their centroids.
    """
    n=int(n)
    if n<2 or n%2: raise ValueError("pentagon resolution must be an even integer >= 2")
    verts=_grid_vertices(n).tolist(); vid=lambda i,j:i*(n+1)+j
    kink={}
    for i in range(1,n,2):
        for j in range(n):
            x=i/n + (.12/n if j%2==0 else -.12/n)
            kink[i,j]=len(verts); verts.append([x,(j+.5)/n])
    cells=[None]*(n*n)
    for i in range(0,n,2):
        for j in range(n):
            k=kink[i+1,j]
            cells[i*n+j]=np.array([vid(i,j),vid(i+1,j),k,vid(i+1,j+1),vid(i,j+1)])
            cells[(i+1)*n+j]=np.array([vid(i+1,j),vid(i+2,j),vid(i+2,j+1),vid(i+1,j+1),k])
    return PolygonMesh(np.asarray(verts,float),cells,"pentagon",n)


def make_mesh(kind, resolution):
    aliases={"quad":"quadrilateral","quadrilateral":"quadrilateral",
             "tri":"triangle","triangle":"triangle",
             "pentagon":"pentagon","pentagonal":"pentagon"}
    kind=aliases.get(kind,kind)
    if kind in ("hexagon", "hexagonal"): return hexagonal_mesh(int(resolution))
    if kind in ("nonconvex", "concave"): return nonconvex_mesh(int(resolution))
    if kind=="quadrilateral": return quadrilateral_mesh(int(resolution))
    if kind=="triangle": return triangular_mesh(int(resolution))
    if kind=="pentagon": return pentagonal_mesh(int(resolution))
    raise ValueError(f"unknown mesh kind: {kind}")


def _from_polygons(polygons, kind, n):
    vertices=[]; cells=[]; index={}
    for polygon in polygons:
        ids=[]
        for p in polygon:
            key=tuple(np.round(p,12))
            if key not in index:
                index[key]=len(vertices); vertices.append(key)
            if not ids or ids[-1]!=index[key]: ids.append(index[key])
        if ids[0]==ids[-1]: ids.pop()
        if len(ids)>=3: cells.append(np.asarray(ids))
    return PolygonMesh(np.asarray(vertices),cells,kind,n)


def _clip_square(poly):
    for axis,bound,sign in ((0,0,1),(0,1,-1),(1,0,1),(1,1,-1)):
        out=[]
        for a,b in zip(poly,np.roll(poly,-1,axis=0)):
            da=sign*(a[axis]-bound); db=sign*(b[axis]-bound)
            if da>=-1e-13: out.append(a)
            if (da>1e-13 and db< -1e-13) or (da< -1e-13 and db>1e-13):
                out.append(a+da/(da-db)*(b-a))
        poly=np.asarray(out)
        if len(poly)<3: return []
    return poly


def hexagonal_mesh(n):
    """Affine honeycomb, clipped exactly to the original unit square.

    Interior cells have six edges; clipped boundary cells may have fewer.
    """
    if n<2: raise ValueError("resolution must be >= 2")
    shape=np.array([[0,-2/3],[.5,-1/3],[.5,1/3],[0,2/3],[-.5,1/3],[-.5,-1/3]])
    polygons=[]
    for j in range(-1,n+2):
        for i in range(-1,n+2):
            c=np.array([i+.5*(j%2),j])
            poly=_clip_square((shape+c)/n)
            if len(poly)>=3 and abs(np.sum(poly[:,0]*np.roll(poly[:,1],-1)-poly[:,1]*np.roll(poly[:,0],-1)))>1e-14:
                polygons.append(poly)
    return _from_polygons(polygons,"hexagon",n)


def nonconvex_mesh(n):
    """Reference T^4 mesh: quarter-cell kinks in BOTH grid directions.

    For h=1/n the shared lattice vertices are A(i,j)=h*(i,j).
    The horizontal interface A(i,j)--A(i+1,j) passes through
    H(i,j)=h*(i+3/4,j+1/4), except on y=0,1.  The vertical
    interface A(i,j)--A(i,j+1) passes through
    V(i,j)=h*(i+1/4,j+3/4), except on x=0,1.

    This reproduces the right-hand reference image's repeated pattern,
    orientation, boundary closure and eight-by-eight layout when n=8.
    Interior cells have eight boundary nodes (one collinear junction must
    be retained for conformity) and two reflex corners.  All cells except
    the bottom-left boundary closure are concave.  All are star-shaped
    about their area centroids; no artificial interior edges are added.
    """
    if n<2: raise ValueError("resolution must be >= 2")
    polygons=[]
    for i in range(n):
        for j in range(n):
            p=[[i,j]]
            if j>0: p.append([i+.75,j+.25])
            p.append([i+1,j])
            if i<n-1: p.append([i+1+.25,j+.75])
            p.append([i+1,j+1])
            if j<n-1: p.append([i+.75,j+1+.25])
            p.append([i,j+1])
            if i>0: p.append([i+.25,j+.75])
            polygons.append(np.asarray(p)/n)
    return _from_polygons(polygons,"nonconvex",n)
