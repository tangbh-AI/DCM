"""MosicaFE_D: verified polygonal discretizations and neural characteristic fields."""
__version__ = "0.2.1"
from .core.mesh import PolygonMesh, MeshFactory
from .core.quadrature import PolygonQuadrature
from .core.locator import PointLocator
from .core.sampling import Sampling
from .elements.mixed_vem_k1 import MixedVEMElement, MixedVEMElementK1
from .elements.enhanced_mixed_vem_k1 import EnhancedMixedVEMElement
from .elements.scalar_vem_k1 import ConformingVEMElement
from .physics.darcy import DarcyModel
from .physics.transport import TransportModel
from .physics.miscible import MiscibleModel
from .solvers.mvem import MVEMSolver, DarcySolution, CompatibilityError
from .solvers.vem import VEMSolver
from .solvers.coupled import Simulation, SimulationConfig, SimulationResult
from .solvers.linear import LinearSolver, LinearSystem
from .transport.tracer import CharacteristicTracer, RK4CharacteristicTracer, NoFlowBoundary, InflowBoundary, BenchmarkExtension
from .transport.reconstruction import VEMContinuousReconstruction
from .transport.cm import ClassicalCharacteristic, CharacteristicTransport, TrajectoryBundle
from .transport.dcm import DeepCharacteristic, DCMTrainingConfig
from .transport.correction import BoundCorrector, InfeasibleMassCorrection
from .models.dcm_mlp import DCMField
from .postprocess import PostProcess, ErrorReport
