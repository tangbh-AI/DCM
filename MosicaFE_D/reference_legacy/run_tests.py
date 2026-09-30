"""Dependency-free test runner; tests can also be run with pytest."""
from pathlib import Path
import runpy

if __name__ == '__main__':
    count=0
    for path in sorted((Path(__file__).parent/'tests').glob('test_*.py')):
        for name,fn in runpy.run_path(str(path)).items():
            if name.startswith('test_') and callable(fn):
                fn(); count+=1; print(f'PASS {path.name}::{name}',flush=True)
    print(f'{count} tests passed')
