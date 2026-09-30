from dataclasses import dataclass, field
import hashlib
import numpy as np
from scipy.sparse.linalg import splu, spsolve, gmres, minres


@dataclass
class LinearSystem:
    A: object
    b: np.ndarray
    dof_info: dict = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    decoder: object = None


class LinearSolver:
    def __init__(self):
        self._factor = None
        self._key = None
        self.factorizations = 0
        self.reused = False

    @staticmethod
    def fingerprint(A):
        a = A.tocsc()
        return hashlib.sha256(a.data.tobytes()+a.indices.tobytes()+a.indptr.tobytes()).hexdigest()

    @staticmethod
    def direct(A,b):
        return spsolve(A,b)

    def splu(self,A,b,reuse_key=None):
        key = (A.shape,self.fingerprint(A),reuse_key)
        self.reused = key == self._key
        if not self.reused:
            self._factor = splu(A.tocsc()); self._key = key
            self.factorizations += 1
        return self._factor.solve(b)

    @staticmethod
    def gmres(A,b,M=None,rtol=1e-10):
        x,info = gmres(A,b,M=M,rtol=rtol)
        if info:
            raise RuntimeError(f"GMRES failed: {info}")
        return x

    @staticmethod
    def minres(A,b,M=None,rtol=1e-10):
        if np.linalg.norm((A-A.T).data) > 1e-12:
            raise ValueError("MINRES requires a symmetric matrix; physical-sign Darcy system is nonsymmetric")
        x,info = minres(A,b,M=M,rtol=rtol)
        if info:
            raise RuntimeError(f"MINRES failed: {info}")
        return x

    def solve(self,system):
        x = self.splu(system.A,system.b)
        return system.decoder(x) if system.decoder else x
