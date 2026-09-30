"""Original transport comparison and time-step sensitivity, unchanged Example 3.2."""
from pathlib import Path
import csv
from vem_t import convergence_study, Config, solve, make_mesh

if __name__ == '__main__':
    out=Path('outputs'); out.mkdir(exist_ok=True)
    for kind in ('hexagon','nonconvex'):
        convergence_study(kind,(4,8,16),config=Config(characteristic_reconstruction='projected'),
                          output_csv=out/f'{kind}_original_transport.csv')
    rows=[]
    for kind in ('hexagon','nonconvex'):
        for factor in (.5,.25,.125):
            result=convergence_study(kind,(8,),dt_factor=factor)[0]
            result={'mesh':kind,'dt_factor':factor,**result}; rows.append(result)
    with (out/'time_step_sensitivity.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]); writer.writeheader(); writer.writerows(rows)
