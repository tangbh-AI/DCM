from dataclasses import dataclass, field
from typing import Callable
from .darcy import DarcyModel
from .transport import TransportModel


@dataclass
class MiscibleModel:
    darcy: DarcyModel
    transport: TransportModel
    c0: Callable
    exact: object = None
    metadata: dict = field(default_factory=dict)
    boundary: object = None

    @classmethod
    def from_benchmark(cls, name, **kwargs):
        from ..benchmarks import make_benchmark
        return make_benchmark(name, **kwargs)
