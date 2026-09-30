from dataclasses import dataclass, field
import numpy as np
from scipy.spatial import cKDTree, distance
from .geometry import moments, kernel_point, assert_simple, clip_halfplane


@dataclass
class PolygonMesh:
    vertices: np.ndarray
    cells: list
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        self.vertices = np.asarray(self.vertices, dtype=float)
        if self.vertices.ndim != 2 or self.vertices.shape[1] != 2 or not np.isfinite(self.vertices).all():
            raise ValueError("vertices must be finite (Nv,2)")
        edges, lookup, owners = [], {}, []
        self.cell_edges, self.cell_edge_signs = [], []
        areas, centers, kernels, diameters, cleaned = [], [], [], [], []
        for k, ids in enumerate(self.cells):
            ids = np.asarray(ids, dtype=int)
            ids = ids[np.r_[True, ids[1:] != ids[:-1]]]
            if len(ids) > 1 and ids[0] == ids[-1]:
                ids = ids[:-1]
            if len(ids) < 3 or len(set(ids)) != len(ids):
                raise ValueError("Cell needs at least three distinct vertices")
            p = self.vertices[ids]
            assert_simple(p)
            a, c = moments(p)
            if a < 0:
                ids, p = ids[::-1], p[::-1]
                a, c = moments(p)
            if not np.isfinite(a) or a <= 0:
                raise ValueError("Nonpositive cell area")
            ce, signs = [], []
            for va, vb in zip(ids, np.roll(ids, -1)):
                key = tuple(sorted((int(va), int(vb))))
                if key not in lookup:
                    lookup[key] = len(edges)
                    edges.append(key)
                    owners.append([])
                e = lookup[key]
                owners[e].append(k)
                ce.append(e)
                signs.append(1 if va == key[0] else -1)
            cleaned.append(ids)
            self.cell_edges.append(np.asarray(ce))
            self.cell_edge_signs.append(np.asarray(signs))
            areas.append(a); centers.append(c); kernels.append(kernel_point(p, c))
            diameters.append(distance.pdist(p).max())
        self.cells = cleaned
        self.edges = np.asarray(edges, dtype=int)
        self.edge_cells = owners
        if any(len(o) > 2 for o in owners):
            raise ValueError("Non-manifold edge")
        for e, own in enumerate(owners):
            if len(own) == 2:
                s = [self.cell_edge_signs[k][np.flatnonzero(self.cell_edges[k] == e)[0]] for k in own]
                if sum(s) != 0:
                    raise ValueError("Overlapping cells / inconsistent orientation")
        self.boundary_edges = np.array([e for e, o in enumerate(owners) if len(o) == 1], dtype=int)
        self.boundary_tags = {"boundary": self.boundary_edges}
        self.areas, self.centroids = np.asarray(areas), np.asarray(centers)
        self.kernel_points, self.diameters = np.asarray(kernels), np.asarray(diameters)
        self.h_max = float(max(diameters))
        ev = self.vertices[self.edges]
        vec = ev[:, 1] - ev[:, 0]
        self.edge_lengths = np.linalg.norm(vec, axis=1)
        if np.any(self.edge_lengths <= 0):
            raise ValueError("Zero length edge")
        self.edge_tangents = vec / self.edge_lengths[:, None]
        self.edge_normals = self.edge_tangents[:, [1, 0]] * [1, -1]
        self.edge_midpoints = ev.mean(axis=1)
        self.boundary_normals = np.array([
            self.edge_normals[e] * self.cell_edge_signs[owners[e][0]][
                np.flatnonzero(self.cell_edges[owners[e][0]] == e)[0]] for e in self.boundary_edges])

    @property
    def n_cells(self):
        return len(self.cells)

    @property
    def n_vertices(self):
        return len(self.vertices)

    @property
    def n_edges(self):
        return len(self.edges)

    @classmethod
    def from_polygons(cls, polygons, metadata=None):
        vertices, cells, table = [], [], {}
        for polygon in polygons:
            ids = []
            for p in polygon:
                key = tuple(np.round(p, 12))
                if key not in table:
                    table[key] = len(vertices)
                    vertices.append(p)
                ids.append(table[key])
            cells.append(ids)
        return cls(vertices, cells, metadata or {})


class MeshFactory:
    @staticmethod
    def quadrilateral(nx, ny=None, box=(0, 1, 0, 1)):
        ny = nx if ny is None else ny
        if nx < 1 or ny < 1 or box[1] <= box[0] or box[3] <= box[2]:
            raise ValueError("Positive resolution and ordered box required")
        x, y = np.meshgrid(np.linspace(*box[:2], nx+1), np.linspace(*box[2:], ny+1))
        cells = [[j*(nx+1)+i, j*(nx+1)+i+1, (j+1)*(nx+1)+i+1, (j+1)*(nx+1)+i]
                 for j in range(ny) for i in range(nx)]
        return PolygonMesh(np.column_stack((x.ravel(), y.ravel())), cells,
                           {"family": "quadrilateral", "nx": nx, "ny": ny, "box": box})

    @staticmethod
    def triangular(nx, ny=None, diagonal="alternating", box=(0, 1, 0, 1)):
        if diagonal not in ("alternating", "forward"):
            raise ValueError("diagonal must be alternating or forward")
        mesh = MeshFactory.quadrilateral(nx, ny, box)
        cells = []
        for k, (a,b,c,d) in enumerate(mesh.cells):
            if diagonal == "alternating" and (k % nx + k // nx) % 2:
                cells.extend(([a,b,d], [b,c,d]))
            else:
                cells.extend(([a,b,c], [a,c,d]))
        return PolygonMesh(mesh.vertices, cells, dict(mesh.metadata, family="triangular"))

    @staticmethod
    def pentagonal(n, box=(0, 1, 0, 1)):
        polygons = []
        base = MeshFactory.quadrilateral(n, box=box)
        for ids in base.cells:
            a,b,c,d = base.vertices[ids]
            bottom, top = (a+b)/2, (c+d)/2
            mid = (a+c)/2 + .12*(b-a)
            polygons.extend(([a,bottom,mid,top,d], [bottom,b,c,top,mid]))
        return PolygonMesh.from_polygons(polygons, {"family": "pentagonal", "n": n, "box": box,
                                        "construction": "paired five-sided polygons"})

    @staticmethod
    def _voronoi(seeds, box, metadata):
        tree = cKDTree(seeds)
        polygons = []
        rectangle = np.array([[box[0],box[2]], [box[1],box[2]], [box[1],box[3]], [box[0],box[3]]])
        for s in seeds:
            p = rectangle.copy()
            # All halfplanes ensure correctness for irregular seeds, not just nearest neighbors.
            _, candidates = tree.query(s, k=len(seeds))
            for j in np.atleast_1d(candidates)[1:]:
                v = seeds[j]-s
                p = clip_halfplane(p, v, (seeds[j]@seeds[j]-s@s)/2)
                if len(p) == 0:
                    break
            if len(p) >= 3 and abs(moments(p)[0]) > 1e-14:
                polygons.append(p)
        return PolygonMesh.from_polygons(polygons, metadata)

    @staticmethod
    def hexagonal(n, box=(0, 1, 0, 1), clip_boundary=True):
        """Legacy affine honeycomb, clipped to the requested rectangular domain."""
        if n < 2 or not clip_boundary:
            raise ValueError("Clipped hexagonal mesh requires n>=2 and clip_boundary=True")
        shape=np.array([[0,-2/3],[.5,-1/3],[.5,1/3],[0,2/3],[-.5,1/3],[-.5,-1/3]])
        polygons=[]
        for j in range(-1,n+2):
            for i in range(-1,n+2):
                poly=(shape+[i+.5*(j%2),j])/n
                for normal,bound in (([-1,0],0),([1,0],1),([0,-1],0),([0,1],1)):
                    poly=clip_halfplane(poly,np.array(normal),bound)
                    if len(poly)<3: break
                if len(poly)>=3 and abs(moments(poly)[0])>1e-14:
                    polygons.append(poly*[box[1]-box[0],box[3]-box[2]]+[box[0],box[2]])
        return PolygonMesh.from_polygons(polygons,{"family":"hexagonal","n":n,"box":box,
                                                 "construction":"legacy clipped affine honeycomb"})

    @staticmethod
    def voronoi(n_points, seed=42, lloyd_steps=2, box=(0, 1, 0, 1)):
        rng = np.random.default_rng(seed)
        seeds = rng.uniform([box[0],box[2]], [box[1],box[3]], (n_points,2))
        for _ in range(lloyd_steps+1):
            mesh = MeshFactory._voronoi(seeds, box, {"family": "voronoi", "seed": seed,
                                                  "lloyd_steps": lloyd_steps, "box": box})
            seeds = mesh.centroids
        return mesh

    @staticmethod
    def nonconvex_t4(n, box=(0, 1, 0, 1)):
        """Original T4 quarter-cell kinks; shared collinear vertices retained."""
        if n < 2:
            raise ValueError("T4 resolution must be >= 2")
        polygons = []
        for i in range(n):
            for j in range(n):
                p = [[i,j]]
                if j > 0: p.append([i+.75,j+.25])
                p.append([i+1,j])
                if i < n-1: p.append([i+1.25,j+.75])
                p.append([i+1,j+1])
                if j < n-1: p.append([i+.75,j+1.25])
                p.append([i,j+1])
                if i > 0: p.append([i+.25,j+.75])
                q = np.asarray(p)/n
                polygons.append(q*[box[1]-box[0],box[3]-box[2]]+[box[0],box[2]])
        return PolygonMesh.from_polygons(polygons, {"family": "nonconvex_t4", "n": n,
                 "box": box, "construction": "legacy T4 quarter-cell kinks"})

    @staticmethod
    def create(kind="quadrilateral", resolution=8, **kwargs):
        aliases = {"quad": "quadrilateral", "triangle": "triangular", "pentagon": "pentagonal",
                   "hexagon": "hexagonal", "t4": "nonconvex_t4"}
        return getattr(MeshFactory, aliases.get(kind, kind))(resolution, **kwargs)
