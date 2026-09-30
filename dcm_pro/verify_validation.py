"""Recompute acceptance from numerical CSVs and the current JUnit report."""
import argparse
import csv
import json
import math
from pathlib import Path
import xml.etree.ElementTree as ET
from validate_dcm import CASES, LONG_CASES, verify_saved

ROOT=Path(__file__).resolve().parent
FAMILIES=('quadrilateral','triangular','pentagonal','hexagonal','nonconvex_t4')
LIMITS={'velocity_l2':(1.6,2.4),'pressure_l2':(.8,1.3)}


def check_table(path,metrics,minimum_n):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        rows=list(csv.DictReader(stream))
    reports=[]
    for family in FAMILIES:
        levels=sorted((r for r in rows if r['mesh']==family),key=lambda r:int(r['n']))
        if any(r.get('element')!='enhanced' for r in levels):
            raise ValueError(f'{family}: convergence table uses the wrong element')
        if len(levels)<3 or len({r['n'] for r in levels})!=len(levels) or int(levels[-1]['n'])<minimum_n:
            raise ValueError(f'{path}: {family} needs three distinct levels up to {minimum_n}')
        if any(not math.isclose(float(r['flow_time']),1.) for r in levels):
            raise ValueError('All convergence errors must use the common time 1')
        balances=[float(r['balance_l2']) for r in levels]
        if any(not math.isfinite(v) or v>=1e-9 for v in balances):
            raise ValueError(f'{family}: Darcy balance failed')
        sizes=[float(r['h']) for r in levels]
        if any(not math.isfinite(h) or h<=0 for h in sizes) or any(a<=b for a,b in zip(sizes,sizes[1:])):
            raise ValueError(f'{family}: mesh sizes must be finite, positive and decreasing')
        report={'mesh':family,'levels':[int(r['n']) for r in levels],'max_balance_l2':max(balances),'rates':{}}
        for metric in metrics:
            values=[float(r[metric]) for r in levels]
            if any(not math.isfinite(v) or v<=0 for v in values) or any(a<=b for a,b in zip(values,values[1:])):
                raise ValueError(f'{family}: {metric} not finite, positive and decreasing')
            rate=math.log(values[-2]/values[-1])/math.log(float(levels[-2]['h'])/float(levels[-1]['h']))
            lo,hi=LIMITS[metric]
            if not lo<rate<hi: raise ValueError(f'{family}: {metric} rate {rate} outside {lo,hi}')
            report['rates'][metric]=rate
        reports.append(report)
    return reports


def main(argv=None):
    parser=argparse.ArgumentParser()
    parser.add_argument('--flow',type=Path,default=ROOT/'outputs/darcy_convergence/convergence.csv')
    parser.add_argument('--tests',type=Path,default=ROOT/'outputs/tests.xml')
    parser.add_argument('--dcm-directory',type=Path,default=ROOT/'outputs/dcm_release_validation')
    parser.add_argument('--extended',action='store_true',help='Require the long DCM cases as well')
    parser.add_argument('--output',type=Path,default=ROOT/'outputs/validation_summary.json')
    args=parser.parse_args(argv); report={'status':'failed',
        'scope':'Darcy velocity L2 order 2 and pressure L2 order 1; DCM concentration logic and execution stability',
        'concentration_order_required':False}
    try:
        report['flow']=check_table(args.flow,('velocity_l2','pressure_l2'),32)
        suites=list(ET.parse(args.tests).getroot().iter('testsuite'))
        totals={k:sum(int(s.get(k,0)) for s in suites) for k in ('tests','errors','failures','skipped')}
        if totals['tests']==0 or totals['errors'] or totals['failures']:
            raise ValueError('JUnit contains failures/errors or no tests')
        report['tests']=totals
        report['dcm']={}
        for case in CASES+(LONG_CASES if args.extended else []):
            check=json.loads((args.dcm_directory/case/'validation.json').read_text(encoding='utf-8'))
            if case=='example32_cuda' and check.get('status')=='skipped' and check.get('reason')=='CUDA unavailable':
                report['dcm'][case]={'status':'skipped','reason':'CUDA unavailable'}
                continue
            if check.get('status')!='passed': raise ValueError(f'DCM case {case} failed')
            verify_saved(args.dcm_directory/case,check)
            report['dcm'][case]={key:value for key,value in check.items() if key not in ('arguments','artifacts')}
        report['status']='passed'
    except (ValueError,OSError,KeyError,TypeError,ET.ParseError) as error:
        report['error']=str(error)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2))
    return 0 if report['status']=='passed' else 1


if __name__=='__main__': raise SystemExit(main())
