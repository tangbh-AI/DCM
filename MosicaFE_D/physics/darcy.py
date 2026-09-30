from dataclasses import dataclass
from typing import Callable
import numpy as np


def zero_scalar(x, *args):
    return np.zeros(len(x))


def zero_vector(x, *args):
    return np.zeros_like(x)


@dataclass
class DarcyModel:
    permeability: Callable = lambda x,t,c: np.ones(len(x))
    body_force: Callable = zero_vector
    divergence_source: Callable = zero_scalar
    normal_flux: Callable = zero_scalar


def as_tensor(value, n):
    a = np.asarray(value, dtype=float)
    if a.ndim == 0:
        return np.broadcast_to(float(a)*np.eye(2),(n,2,2)).copy()
    if a.shape == (2,2):
        return np.broadcast_to(a,(n,2,2)).copy()
    if a.shape == (n,):
        return a[:,None,None]*np.eye(2)
    if a.shape == (n,2,2):
        return a
    raise ValueError(f"Invalid coefficient shape {a.shape}")
