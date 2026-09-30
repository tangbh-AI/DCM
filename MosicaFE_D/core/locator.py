from dataclasses import dataclass
import numpy as np


@dataclass
class Location:
    cell_ids: np.ndarray
    inside_mask: np.ndarray
    triangle_ids: np.ndarray
    barycentric: np.ndarray


class PointLocator:
    def __init__(self, mesh, tolerance=1e-10, use_fast=True):
        self.mesh, self.tolerance = mesh, tolerance
        self.origin = mesh.vertices.min(axis=0)
        self.step = max(np.sqrt(mesh.areas.mean()), np.finfo(float).eps)
        self.buckets, self.fans = {}, []
        for k, ids in enumerate(mesh.cells):
            p, center = mesh.vertices[ids], mesh.kernel_points[k]
            mats = np.stack((p-center, np.roll(p,-1,axis=0)-center),axis=2)
            self.fans.append(np.linalg.inv(mats))
            lo = np.floor((p.min(axis=0)-self.origin)/self.step-1e-9).astype(int)
            hi = np.floor((p.max(axis=0)-self.origin)/self.step+1e-9).astype(int)
            for i in range(lo[0],hi[0]+1):
                for j in range(lo[1],hi[1]+1):
                    self.buckets.setdefault((i,j), []).append(k)
        # A constrained fan triangulation is only a search index, not a FEM space.
        # Preserve the generic path for boundary ties and unsupported triangulations.
        self._finder=None
        if use_fast:
            from matplotlib.tri import Triangulation
            vertices=np.vstack((mesh.vertices,mesh.kernel_points)); triangles=[]; owners=[]; local=[]
            for k,ids in enumerate(mesh.cells):
                for j,a in enumerate(ids):
                    triangles.append((mesh.n_vertices+k,a,ids[(j+1)%len(ids)]))
                    owners.append(k); local.append(j)
            self._owners=np.asarray(owners); self._local=np.asarray(local)
            self._fan_matrices=np.concatenate(self.fans)
            try:
                self._triangulation=Triangulation(vertices[:,0],vertices[:,1],triangles)
                self._finder=self._triangulation.get_trifinder()
            except RuntimeError:
                self._finder=None

    def locate(self, points):
        points = np.atleast_2d(np.asarray(points, dtype=float))
        ids = np.full(len(points), -1, dtype=int)
        triangles = ids.copy(); bary = np.zeros((len(points),3))
        if points.shape[1]!=2 or not np.isfinite(points).all():
            raise ValueError('Locator points must be finite with shape (N, 2)')
        if self._finder is not None and len(points):
            found=self._finder(points[:,0],points[:,1]); valid=np.flatnonzero(found>=0)
            fan=found[valid]; cells=self._owners[fan]
            uv=np.einsum('qij,qj->qi',self._fan_matrices[fan],points[valid]-self.mesh.kernel_points[cells])
            bc=np.column_stack((1-uv.sum(axis=1),uv)); interior=(bc>self.tolerance).all(axis=1)
            accepted=valid[interior]
            ids[accepted]=cells[interior]; triangles[accepted]=self._local[fan[interior]]; bary[accepted]=bc[interior]
        pending=np.flatnonzero(ids<0)
        keys = np.floor((points[pending]-self.origin)/self.step).astype(int)
        # Vectorized points per spatial bucket and candidate cell.
        unique, inverse = np.unique(keys, axis=0, return_inverse=True)
        order=np.argsort(inverse,kind='stable')
        groups=np.split(pending[order],np.flatnonzero(np.diff(inverse[order]))+1)
        for key,idx in zip(unique,groups):
            for k in self.buckets.get(tuple(key), []):
                left = idx[ids[idx] < 0]
                if len(left) == 0:
                    break
                uv = np.einsum('tij,pj->pti', self.fans[k], points[left]-self.mesh.kernel_points[k])
                bc = np.concatenate((1-uv.sum(axis=2,keepdims=True),uv),axis=2)
                ok = (bc >= -self.tolerance).all(axis=2)
                good = ok.any(axis=1)
                tri = ok[good].argmax(axis=1)
                target = left[good]
                ids[target], triangles[target] = k, tri
                bary[target] = bc[good,tri]
        return Location(ids, ids>=0, triangles, bary)
