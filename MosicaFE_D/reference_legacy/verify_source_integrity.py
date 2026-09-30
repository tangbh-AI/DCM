"""Check the three numerical core files against the uploaded archive's bytes."""
import hashlib
from pathlib import Path

BASELINE = {
    'vem_t/problem.py': '701158a4fc1595e82864a1b2f24778758d760895e5ff5f6d956f824488ccba51',
    'vem_t/solver.py': '5141a54668f7c5224441943df18c74e617a7f5c601b47b819631d6353c9f8aea',
    'vem_t/convergence.py': '5b9c75bc430c8ea1f12fe29049c48e97c559b8e241e0c287ed7da58d9fef63c4',
}

if __name__ == '__main__':
    root=Path(__file__).parent
    for name, expected in BASELINE.items():
        actual=hashlib.sha256((root/name).read_bytes()).hexdigest()
        if actual!=expected:
            raise AssertionError(f'{name} differs from the supplied vem_tang_more.zip')
        print(f'PASS {name}: identical to uploaded numerical core')
