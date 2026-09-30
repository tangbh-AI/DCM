"""Check measured rates for the unchanged Example 3.2 benchmark."""
import argparse
import csv
import math
from pathlib import Path


def verify(path):
    with Path(path).open(encoding='utf-8') as f:
        rows = [{k: float(v) for k,v in r.items()} for r in csv.DictReader(f)]
    if len(rows) < 4:
        raise ValueError('Run at least four refinement levels for this acceptance check')
    errors = ('velocity_l2', 'pressure_l2', 'concentration_l2', 'concentration_h1_semi')
    for name in errors:
        if not all(math.isfinite(r[name]) and r[name] > 0 for r in rows):
            raise AssertionError(f'{name}: nonpositive or nonfinite error')
        if not all(b[name] < a[name] for a,b in zip(rows,rows[1:])):
            raise AssertionError(f'{name}: errors are not decreasing')
    rates = [('velocity_l2','order_velocity',1.7,2.3),
             ('pressure_l2','order_pressure',.85,1.2),
             ('concentration_l2','order_concentration_l2',1.7,2.3),
             ('concentration_h1_semi','order_concentration_h1',.85,1.3)]
    for a,b in zip(rows,rows[1:]):
        if not 0 < b['h_max'] < a['h_max']:
            raise AssertionError('h_max must strictly decrease')
        for error, order, low, high in rates:
            measured = math.log(a[error]/b[error])/math.log(a['h_max']/b['h_max'])
            if not math.isclose(b[order], measured, rel_tol=1e-10, abs_tol=1e-10):
                raise AssertionError(f'{order}: stored rate disagrees with raw errors')
    for _,order,low,high in rates:
        if not low < rows[-1][order] < high:
            raise AssertionError(f'{order}: measured {rows[-1][order]:.6f}, expected {low}..{high}')
    if not all(math.isfinite(r['mass_residual_l2']) and 0 <= r['mass_residual_l2'] < 1e-9 for r in rows):
        raise AssertionError('Darcy mass residual exceeds tolerance')
    print(f'{Path(path).stem} PASS: decreasing errors, recomputed rates, final rates (2,1,2,1), Darcy conservation')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--meshes', nargs='+', default=['nonconvex'])
    parser.add_argument('--output-dir', type=Path, default=Path('outputs'))
    args = parser.parse_args()
    for kind in args.meshes:
        verify(args.output_dir/f'{kind}.csv')
