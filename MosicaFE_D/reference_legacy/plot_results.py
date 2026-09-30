"""Plot measured projected errors from existing convergence CSV files."""
import argparse
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def plot_convergence(csv_path, filename):
    with Path(csv_path).open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    h = np.array([float(r['h_max']) for r in rows])
    fig, ax = plt.subplots(figsize=(7,5))
    for name,label in [('velocity_l2','velocity L2 (projection)'),
                       ('pressure_l2','pressure L2'),
                       ('concentration_l2','concentration L2 (projection)'),
                       ('concentration_h1_semi','concentration H1 seminorm (projection)')]:
        ax.loglog(h,[float(r[name]) for r in rows],'o-',label=label)
    ax.loglog(h,.3*h,'k--',alpha=.5,label='O(h)')
    ax.loglog(h,.1*h*h,'k:',alpha=.5,label='O(h^2)')
    ax.set(title=f'{Path(csv_path).stem}: mVEM + CM + VEM',xlabel='maximum cell diameter h',ylabel='error at T=1')
    ax.grid(True,which='both',alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); p=Path(filename); p.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(p,dpi=180); plt.close(fig)
    return p


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meshes',nargs='+',default=['nonconvex'])
    parser.add_argument('--output-dir',type=Path,default=Path('outputs'))
    args=parser.parse_args()
    for kind in args.meshes:
        plot_convergence(args.output_dir/f'{kind}.csv',args.output_dir/f'{kind}_convergence.png')
