from dataclasses import dataclass
import numpy as np
from .quadrature import PolygonQuadrature


@dataclass
class Sampling:
    points: np.ndarray
    weights: np.ndarray
    cell_ids: np.ndarray
    slices: list
    cell_order: int
    edge_order: int

    @classmethod
    def from_mesh(cls, mesh, cell_order=5, edge_order=6):
        quad = PolygonQuadrature(mesh, cell_order)
        xs, ws, ids, slices, start = [], [], [], [], 0
        for k in range(mesh.n_cells):
            x,w = quad.cell(k)
            xs.append(x); ws.append(w); ids.extend([k]*len(w))
            slices.append(slice(start,start+len(w))); start += len(w)
        return cls(np.vstack(xs),np.concatenate(ws),np.asarray(ids),slices,cell_order,edge_order)
