"""Render saved numerical fields without rerunning Darcy, transport or training."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from run_simulation import ROOT
from MosicaFE_D import PolygonMesh, PointLocator, PostProcess
from MosicaFE_D.elements.mixed_vem_k1 import grad_basis
from MosicaFE_D.elements.enhanced_mixed_vem_k1 import affine_basis


def main():
    p=argparse.ArgumentParser(); p.add_argument('directory',type=Path); a=p.parse_args()
    meta=json.loads((a.directory/'result.json').read_text(encoding='utf-8'))
    with np.load(a.directory/'fields.npz',allow_pickle=False) as fields:
        cells=[fields['cells'][start:end] for start,end in zip(fields['offsets'][:-1],fields['offsets'][1:])]
        mesh=PolygonMesh(fields['vertices'].copy(),cells,meta['mesh'])
        coefficients=fields['velocity_coefficients'].copy(); tensors=fields['velocity_tensors'].copy()
        vector_basis=affine_basis if coefficients.shape[1]==6 else grad_basis
        locator=PointLocator(mesh)
        def velocity(points):
            location=locator.locate(points)
            if not location.inside_mask.all(): raise ValueError('Outside saved mesh')
            u=np.empty_like(points)
            for k in np.unique(location.cell_ids):
                idx=location.cell_ids==k
                basis=vector_basis(points[idx],mesh.centroids[k],mesh.diameters[k])@tensors[k].T
                u[idx]=np.einsum('qai,a->qi',basis,coefficients[k])
            return u
        darcy=SimpleNamespace(pressure=fields['pressure'].copy(),velocity=velocity,time=meta['metadata']['flow_output_time'])
        result=SimpleNamespace(mesh=mesh,concentration=fields['concentration'].copy(),darcy=darcy,time=meta['final_time'])
    print(PostProcess.plot(result,a.directory/'figures'))


if __name__=='__main__': main()
