from dataclasses import dataclass
from typing import Callable
from .darcy import zero_scalar


@dataclass
class TransportModel:
    porosity: float | Callable = 1.
    diffusion: Callable = lambda x,t,u,c: 1e-3
    source: Callable = zero_scalar
    diffusive_flux: Callable = zero_scalar
    dirichlet: Callable | None = None

    def phi(self, x):
        import numpy as np
        p = np.broadcast_to(self.porosity(x) if callable(self.porosity) else self.porosity, (len(x),))
        if not np.isfinite(p).all() or np.any(p <= 0):
            raise ValueError("Porosity must be positive")
        return p
