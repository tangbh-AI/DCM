from pathlib import Path
from vem_t import convergence_study, make_mesh, plot_mesh

if __name__ == '__main__':
    out=Path('outputs')
    for kind in ('hexagon','nonconvex'):
        plot_mesh(make_mesh(kind,8),out/f'{kind}_mesh.png')
        convergence_study(kind,(4,8,16,32),output_csv=out/f'{kind}.csv',progress=True)
