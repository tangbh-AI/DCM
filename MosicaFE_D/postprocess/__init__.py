from pathlib import Path
import csv
import json
import platform
import numpy as np
from .errors import ErrorReport, compute_errors
from .visualization import plot_mesh, plot_result


class PostProcess:
    @staticmethod
    def errors(result,exact):
        return compute_errors(result.mesh,result.darcy,result.concentration,exact,result.time)

    @staticmethod
    def summary(result):
        data={"time":result.time,"cells":result.mesh.n_cells,"steps":len(result.history),
              "concentration_range":[float(result.concentration.min()),float(result.concentration.max())],
              "darcy_balance_l2":float(np.linalg.norm(result.darcy.local_balance_residual))}
        print(json.dumps(data,indent=2)); return data

    @staticmethod
    def plot(result,directory="figures"):
        return plot_result(result,directory)

    @staticmethod
    def save(result,directory,exact=None,figures=True):
        import scipy
        path=Path(directory); path.mkdir(parents=True,exist_ok=True)
        mesh=result.mesh; metadata={}; arrays={}
        for key,value in result.metadata.items():
            if isinstance(value,np.ndarray): arrays[key]=value; metadata[key]={"npz_key":key,"shape":list(value.shape)}
            else: metadata[key]=value
        data={"config":result.config,"metadata":metadata,"mesh":dict(mesh.metadata,h_max=mesh.h_max,
              cells=mesh.n_cells,edges=mesh.n_edges,vertices=mesh.n_vertices,velocity_dofs=2*mesh.n_edges+mesh.n_cells),
              "environment":{"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"platform":platform.platform()},
              "final_time":result.time,"factorization":result.darcy.factorization_info}
        if exact: data['errors']=PostProcess.errors(result,exact).to_dict()
        (path/'result.json').write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        # A zero-duration run in a reused directory must not retain old history.
        with (path/'history.csv').open('w',newline='',encoding='utf-8-sig') as f:
            columns=list(result.history[0]) if result.history else ['step','time','dt']
            writer=csv.DictWriter(f,fieldnames=columns); writer.writeheader(); writer.writerows(result.history)
        times=np.array(sorted(result.snapshots))
        np.savez_compressed(path/'fields.npz',vertices=mesh.vertices,cells=np.concatenate(mesh.cells),
            offsets=np.r_[0,np.cumsum([len(v) for v in mesh.cells])],pressure=result.darcy.pressure,
            velocity_dofs=result.darcy.velocity_dofs,velocity_coefficients=result.darcy.velocity.coefficients,
            velocity_tensors=np.array([d.tensor for d in result.darcy.velocity.locals]),
            concentration=result.concentration,times=times,
            snapshots=np.array([result.snapshots[t] for t in times]),**arrays)
        if result.neural: result.neural.save(path/'network.pt')
        if figures: PostProcess.plot(result,path/'figures')
        return path
