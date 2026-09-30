"""Persist a resumable project index; no source files or existing records are removed."""
from pathlib import Path
from datetime import datetime, timezone
import argparse
import hashlib
import json
import platform
import shutil
import sys
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--directory',type=Path,default=ROOT.parent/'dcm_progress')
    p.add_argument('--note',default='Saved project progress and output index.')
    args=p.parse_args(); folder=args.directory; folder.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc).isoformat(); manifest={}
    for base in (ROOT/'MosicaFE_D',ROOT/'dcm_pro'):
        for file in base.rglob('*'):
            if not file.is_file() or any(part in ('__pycache__','.pytest_cache','outputs','reference_legacy','build','dist') or part.endswith('.egg-info') for part in file.relative_to(base).parts): continue
            if file.suffix in ('.py','.md','.toml','.ps1','.yml'):
                manifest[str(file.relative_to(ROOT))]={'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'bytes':file.stat().st_size}
    for name in ('README.md','pyproject.toml','environment.yml'):
        file=ROOT/'MosicaFE_D'/name
        if file.exists(): manifest[str(file.relative_to(ROOT))]={'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'bytes':file.stat().st_size}
    outputs=ROOT/'dcm_pro'/'outputs'; runs=[]; checkpoints=[]
    for path in sorted(outputs.rglob('result.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        runs.append({'path':str(path),'benchmark':data['metadata'].get('benchmark'),
                     'config':data['config'],'errors':data.get('errors'),'time':data.get('final_time')})
    for path in sorted(outputs.rglob('latest.json')):
        data=json.loads(path.read_text(encoding='utf-8'))
        checkpoints.append({'path':str(path),'state':data['state'],'mode':data['config']['concentration_mode'],
                            'signature_available':'physics_signature' in data and 'discretization_signature' in data})
    tests={}; xml=outputs/'tests.xml'
    if xml.exists():
        tree=ET.parse(xml)
        tests=[suite.attrib for suite in tree.getroot().iter('testsuite')]
        shutil.copy2(xml,folder/'tests.xml')
    versions={}
    for package in ('numpy','scipy','matplotlib','torch','pytest'):
        try:
            module=__import__(package); versions[package]=module.__version__
        except ImportError: versions[package]=None
    state={'saved_utc':now,'workspace':str(ROOT),'python':sys.executable,'python_version':platform.python_version(),
           'versions':versions,'tests':tests,'runs':runs,'checkpoints':checkpoints,
           'definition_of_done':json.loads((outputs/'validation_summary.json').read_text(encoding='utf-8')) if (outputs/'validation_summary.json').exists() else 'Validation not yet recorded',
           'remaining_research':['Large-scale n=64 and 128x128 T=2 studies',
                        'Fully trained multi-budget PINN/DCM statistics; no general superiority claim'],
           'note':args.note}
    for name,data in (('progress.json',state),('source_manifest.json',manifest)):
        temporary=folder/(name+'.tmp'); temporary.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')
        temporary.replace(folder/name)
    with (folder/'journal.jsonl').open('a',encoding='utf-8') as f:
        f.write(json.dumps({'time':now,'note':args.note,'source_files':len(manifest),'runs':len(runs)},ensure_ascii=False)+'\n')
    for name in ('VALIDATION.md','MATHEMATICAL_NOTES.md','HANDOFF.md'):
        file=ROOT/'MosicaFE_D'/'docs'/name
        if file.exists(): shutil.copy2(file,folder/name)
    shutil.copy2(ROOT/'MosicaFE_D/docs/VALIDATION.md',folder/'STATUS.md')
    shutil.copy2(ROOT/'MosicaFE_D/environment-tested.json',folder/'environment-tested.json')
    print(f'Progress saved: {folder} ({len(manifest)} source/document files, {len(runs)} runs)')


if __name__=='__main__': main()
