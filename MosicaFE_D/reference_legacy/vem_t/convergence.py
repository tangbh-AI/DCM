from __future__ import annotations
import csv
from pathlib import Path
import numpy as np
from .solver import solve, Config


def _rate(a,b,ha,hb):
    return float(np.log(a/b)/np.log(ha/hb)) if min(a,b,ha,hb)>0 else float('nan')


def convergence_study(mesh, levels=(4,8,16), dt_factor=.25, problem=None,
                      config=None, output_csv=None, progress=False):
    """Run and print the spatial study, including h_max and element count N."""
    rows=[]; previous=None
    print(f"\n{mesh} mesh: mVEM + CM + VEM convergence")
    print(f"{'level':>7} {'N':>8} {'h_max':>11} {'steps':>7} {'u L2':>12} {'rate':>6} {'p L2':>12} {'rate':>6} {'c L2':>12} {'rate':>6} {'c H1':>12} {'rate':>6}")
    for level in levels:
        # First make the mesh through solve's public entry; its default step rule is dt_factor=.25.
        from .mesh import make_mesh
        g=make_mesh(mesh,int(level)); steps=max(1,int(np.ceil((problem.final_time if problem else 1.)/(dt_factor*g.h_max**2))))
        r=solve(g,level,time_steps=steps,problem=problem,config=config or Config(),progress=progress)
        row={'level':int(level),'N':g.num_cells,'h_max':g.h_max,'steps':steps,'dt':r['dt'],
             'velocity_l2':r['darcy_errors']['velocity_l2'],'order_velocity':float('nan'),
             'pressure_l2':r['darcy_errors']['pressure_l2'],'order_pressure':float('nan'),
             'concentration_l2':r['errors']['concentration_l2'],'order_concentration_l2':float('nan'),
             'concentration_h1_semi':r['errors']['concentration_h1_semi'],'order_concentration_h1':float('nan'),
             'mass_residual_l2':r['darcy_solution']['mass_residual_l2'],'elapsed_seconds':r['elapsed_seconds']}
        if previous:
            for e,o in [('velocity_l2','order_velocity'),('pressure_l2','order_pressure'),
                        ('concentration_l2','order_concentration_l2'),('concentration_h1_semi','order_concentration_h1')]:
                row[o]=_rate(previous[e],row[e],previous['h_max'],row['h_max'])
        f=lambda x:'--' if not np.isfinite(x) else f'{x:.2f}'
        print(f"{level:7d} {g.num_cells:8d} {g.h_max:11.4e} {steps:7d} {row['velocity_l2']:12.4e} {f(row['order_velocity']):>6} {row['pressure_l2']:12.4e} {f(row['order_pressure']):>6} {row['concentration_l2']:12.4e} {f(row['order_concentration_l2']):>6} {row['concentration_h1_semi']:12.4e} {f(row['order_concentration_h1']):>6}")
        rows.append(row); previous=row
    if output_csv:
        p=Path(output_csv); p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('w',newline='',encoding='utf-8') as fh:
            wr=csv.DictWriter(fh,fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)
    return rows
