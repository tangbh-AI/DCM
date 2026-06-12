"""
Configuration management for DCM.

This module provides configuration classes for managing simulation parameters.
"""

from typing import Optional, Dict, Any
import dataclasses

try:
    import torch
    _HAS_TORCH = True
except ImportError:
    _HAS_TORCH = False


@dataclasses.dataclass
class Config:
    """
    Configuration class for DCM simulations.

    Contains all parameters for grid, neural networks, and simulation settings.
    """

    # Grid parameters
    L: float = 1.0  # Domain size
    nx: int = 100   # Grid points in x
    ny: int = 100   # Grid points in y

    # Physical parameters
    K: float = 1.5  # Permeability
    D: float = 1e-3  # Diffusion coefficient
    dt: float = 0.01  # Time step
    t_final: float = 0.5  # Final time

    # Neural network parameters
    nsl_hidden: int = 64
    nsl_layers: int = 3
    nsl_epochs: int = 15000
    nsl_lr: float = 0.002
    nsl_samples: int = 50000

    # PINN parameters (if using)
    pinn_hidden: int = 64
    pinn_layers: int = 4
    pinn_epochs: int = 10000
    pinn_lr: float = 2e-4

    # Multi-PINN parameters
    kappa_x: float = 1.0
    kappa_y: float = 10000.0
    mu: float = 1.0

    # Adaptive sampling parameters
    use_adaptive_sampling: bool = True
    adaptive_sigmas: tuple = (0.5, 10.0, 500.0)
    adaptive_samples_per_stage: float = 0.25
    weight_threshold: float = 0.75

    # Device configuration
    device: Optional[str] = None

    def __post_init__(self):
        """Set up device after initialization."""
        if self.device is None:
            if _HAS_TORCH:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                self.device = "cpu"

    @property
    def dx(self) -> float:
        """Grid spacing in x direction."""
        return self.L / (self.nx - 1)

    @property
    def dy(self) -> float:
        """Grid spacing in y direction."""
        return self.L / (self.ny - 1)

    @property
    def num_steps(self) -> int:
        """Number of time steps."""
        return int(self.t_final / self.dt)

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create configuration from dictionary."""
        return cls(**config_dict)

    def save(self, filepath: str):
        """Save configuration to file."""
        import json
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def load(cls, filepath: str) -> 'Config':
        """Load configuration from file."""
        import json
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)

    def update(self, **kwargs):
        """Update configuration parameters."""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise AttributeError(f"Config has no attribute '{key}'")

    def copy(self) -> 'Config':
        """Create a copy of the configuration."""
        return Config.from_dict(self.to_dict())

    def validate(self):
        """Validate configuration parameters."""
        if self.nx <= 0 or self.ny <= 0:
            raise ValueError("Grid dimensions must be positive")
        if self.dt <= 0:
            raise ValueError("Time step must be positive")
        if self.t_final <= 0:
            raise ValueError("Final time must be positive")
        if self.nsl_hidden <= 0 or self.nsl_layers <= 0:
            raise ValueError("Neural network parameters must be positive")
        if self.nsl_lr <= 0:
            raise ValueError("Learning rate must be positive")
        if self.K <= 0:
            raise ValueError("Permeability must be positive")
        if self.D <= 0:
            raise ValueError("Diffusion coefficient must be positive")


class SimulationConfig(Config):
    """
    Extended configuration for specific simulation types.
    """

    def __init__(self, simulation_type: str = "nsl_fem", **kwargs):
        """
        Initialize simulation configuration.

        Args:
            simulation_type: Type of simulation ("nsl_fem", "multi_pinn", etc.)
            **kwargs: Additional configuration parameters
        """
        # Set default values based on simulation type
        defaults = {
            "nsl_fem": {
                "nsl_epochs": 15000,
                "nsl_lr": 0.002,
                "pinn_epochs": 0
            },
            "multi_pinn": {
                "pinn_epochs": 10000,
                "pinn_lr": 2e-4,
                "nsl_epochs": 0
            },
            "adaptive": {
                "use_adaptive_sampling": True,
                "adaptive_sigmas": (0.5, 10.0, 500.0),
                "weight_threshold": 0.75
            }
        }

        # Apply defaults for simulation type
        if simulation_type in defaults:
            for key, value in defaults[simulation_type].items():
                if key not in kwargs:
                    kwargs[key] = value

        super().__init__(**kwargs)
        self.simulation_type = simulation_type


@dataclasses.dataclass
class GridConfig:
    """Configuration for grid generation."""
    L: float = 1.0
    nx: int = 100
    ny: int = 100
    grid_type: str = "uniform"  # "uniform", "nonuniform", "adaptive"

    @property
    def dx(self) -> float:
        return self.L / (self.nx - 1)

    @property
    def dy(self) -> float:
        return self.L / (self.ny - 1)


@dataclasses.dataclass
class NeuralNetworkConfig:
    """Configuration for neural networks."""
    hidden_size: int = 64
    layers: int = 3
    activation: str = "tanh"  # "tanh", "relu", "sigmoid"
    output_activation: str = "softplus"  # "softplus", "sigmoid", "linear"
    learning_rate: float = 0.002
    epochs: int = 10000
    batch_size: int = 128

    def get_activation_function(self):
        """Get activation function."""
        if not _HAS_TORCH:
            raise ImportError("PyTorch is required for activation functions.")
        if self.activation == "tanh":
            return torch.tanh
        elif self.activation == "relu":
            return torch.relu
        elif self.activation == "sigmoid":
            return torch.sigmoid
        else:
            raise ValueError(f"Unknown activation: {self.activation}")


@dataclasses.dataclass
class FEMConfig:
    """Configuration for FEM solver."""
    diffusion_coeff: float = 1.0
    element_type: str = "bilinear"  # "bilinear", "linear"
    time_integration: str = "implicit"  # "implicit", "explicit"

    def validate(self):
        """Validate FEM configuration."""
        if self.diffusion_coeff <= 0:
            raise ValueError("Diffusion coefficient must be positive")
        if self.element_type not in ["bilinear", "linear"]:
            raise ValueError("Unknown element type")
        if self.time_integration not in ["implicit", "explicit"]:
            raise ValueError("Unknown time integration method")