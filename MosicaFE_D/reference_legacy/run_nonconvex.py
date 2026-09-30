"""Run the reference T^4 nonconvex-mesh convergence study, unchanged Example 3.2."""
import os
# Set before importing NumPy; users may override these in their environment.
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')

import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np
import scipy
import matplotlib
from vem_t import convergence_study, make_mesh, plot_mesh, Config
from plot_results import plot_convergence
from verify_convergence import verify


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--levels',nargs='+',type=int,default=[4,8,16,32])
    parser.add_argument('--dt-factor',type=float,default=.25,
                        help='time step upper bound is this factor times h_max squared')
    parser.add_argument('--output-dir',type=Path,default=Path('outputs'))
    parser.add_argument('--quiet',action='store_true')
    args=parser.parse_args()
    if any(n < 2 for n in args.levels) or any(b <= a for a,b in zip(args.levels,args.levels[1:])):
        parser.error('levels must be strictly increasing integers >= 2')
    if not np.isfinite(args.dt_factor) or args.dt_factor <= 0:
        parser.error('dt-factor must be finite and positive')
    out=args.output_dir; out.mkdir(parents=True,exist_ok=True)
    plot_mesh(make_mesh('nonconvex',8),out/'nonconvex_mesh.png',reference_style=True)
    plot_mesh(make_mesh('nonconvex',8),out/'nonconvex_mesh_axes.png')
    start=time.perf_counter()
    rows=convergence_study('nonconvex',args.levels,dt_factor=args.dt_factor,
                           output_csv=out/'nonconvex.csv',progress=not args.quiet)
    metadata={'completed_utc':datetime.now(timezone.utc).isoformat(),
              'python':platform.python_version(),'numpy':np.__version__,
              'scipy':scipy.__version__,'matplotlib':matplotlib.__version__,
              'mesh':'reference T^4, quarter-cell kinks in both directions',
              'levels':args.levels,'dt_factor':args.dt_factor,'final_time':1.,
              'config':asdict(Config()),'total_study_seconds':time.perf_counter()-start,
              'problem_sha256':hashlib.sha256((Path(__file__).parent/'vem_t/problem.py').read_bytes()).hexdigest()}
    (out/'nonconvex_run.json').write_text(json.dumps(metadata,indent=2)+'\n',encoding='utf-8')
    plot_convergence(out/'nonconvex.csv',out/'nonconvex_convergence.png')
    if len(rows)>=4:
        verify(out/'nonconvex.csv')
    else:
        print('Short run complete; use four levels to perform the convergence acceptance check.')
