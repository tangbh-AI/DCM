"""Time-step sensitivity on the same T^4 mesh and unchanged Example 3.2."""
import os
for variable in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ.setdefault(variable,'1')
import argparse
import csv
from pathlib import Path
from vem_t import convergence_study


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--level',type=int,default=8)
    parser.add_argument('--output-dir',type=Path,default=Path('outputs'))
    args=parser.parse_args()
    rows=[]
    for factor in (.5,.25,.125):
        row=convergence_study('nonconvex',(args.level,),dt_factor=factor)[0]
        rows.append({'dt_factor':factor,**row})
    args.output_dir.mkdir(parents=True,exist_ok=True)
    with (args.output_dir/'nonconvex_time_sensitivity.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
