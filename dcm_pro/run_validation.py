"""Run the release checks: Darcy orders, concentration logic and DCM stability."""
import argparse
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--suite',choices=['standard','extended'],default='standard')
    parser.add_argument('--verify-existing-dcm',action='store_true',
                        help='Verify saved DCM fields/hashes instead of retraining')
    parser.add_argument('--output',type=Path,default=ROOT/'dcm_pro/outputs')
    args=parser.parse_args(argv); output=args.output.resolve(); output.mkdir(parents=True,exist_ok=True)
    flow=output/'darcy_convergence'; dcm=output/'dcm_release_validation'
    commands=[
        ['-m','pytest','-q',str(ROOT/'MosicaFE_D/tests'),f'--junitxml={output / "tests.xml"}'],
        [str(ROOT/'dcm_pro/run_convergence.py'),'--flow-only','--meshes',
         'quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4',
         '--levels','8','16','32','--output',str(flow)],
        [str(ROOT/'dcm_pro/validate_dcm.py'),'--suite',args.suite,'--output',str(dcm)]
        +(['--verify-only'] if args.verify_existing_dcm else []),
        [str(ROOT/'dcm_pro/verify_validation.py'),'--flow',str(flow/'convergence.csv'),
         '--tests',str(output/'tests.xml'),'--dcm-directory',str(dcm),
         '--output',str(output/'validation_summary.json')]
        +(['--extended'] if args.suite=='extended' else []),
    ]
    # Invalidate an old success before starting: interrupted checks cannot look complete.
    import json
    summary=output/'validation_summary.json'
    summary.write_text(json.dumps({'status':'running','concentration_order_required':False}),encoding='utf-8')
    for command in commands:
        print(subprocess.list2cmdline([sys.executable,*command]),flush=True)
        result=subprocess.run([sys.executable,*command],cwd=ROOT)
        if result.returncode:
            summary.write_text(json.dumps({'status':'failed','command':command,
                'returncode':result.returncode,'concentration_order_required':False},indent=2),encoding='utf-8')
            return result.returncode
    return 0


if __name__=='__main__': raise SystemExit(main())
