# DCM (Deep Characteristic Method) Library

A modular Python library for solving advection-diffusion and Darcy flow problems using deep characteristic methods. Combines neural networks (PINNs, NCM) with finite element methods (FEM, VEM) through operator splitting.

## Installation

The library requires the following dependencies:

```bash
pip install torch numpy scipy matplotlib
```

For VEM support, additionally install FEALPy:

```bash
pip install fealpy
```

Place the `model/` directory in your project and import directly:

```python
import sys
sys.path.append('/path/to/DCM')
from model import *
```

## Package Structure

```
model/
├── __init__.py              # Main package entry point
├── README.md                # This documentation
├── grid/                    # Grid generation
│   ├── __init__.py
│   └── grid_generator.py    # GridGenerator class
├── neural_network/          # Neural network architectures
│   ├── __init__.py
│   ├── field_net.py         # FieldNet (scalar field approximation)
│   ├── nsl_net.py           # NSLNet, MultiScaleNSLNet
│   ├── pressure_pinn.py     # PressurePINN, ScaledPressurePINN
│   ├── multi_scale_pinn.py  # MultiScalePINN, SubNet, ScalePINNWrapper
│   ├── ncm_net.py           # NCMNet, FourierFeatureEncoder
│   └── transformer_net.py   # Transformer flow/concentration networks
├── fem/                     # Finite element & hybrid solvers
│   ├── __init__.py
│   ├── fem_solver.py        # FEMSolver (diffusion)
│   ├── fem_matrices.py      # FEMMatrixAssembler
│   ├── hybrid_solver.py     # HybridSolver (NCM + FEM)
│   └── darcy_solver.py      # DarcyFDMFlowSolver (FDM)
├── utils/                   # Utilities
│   ├── __init__.py
│   ├── config.py            # Config, SimulationConfig, etc.
│   ├── adaptive_sampler.py  # AdaptiveSampler, MultiScaleSampler
│   └── utils.py             # Error metrics, device helpers
└── visualization/           # Plotting & animation
    ├── __init__.py
    ├── plot_utils.py        # 2D/3D plots, error analysis
    └── animation.py         # Time evolution animations
```

## Quick Start

### 1. Grid Generation

```python
from model.grid import GridGenerator

grid = GridGenerator(L=2.0, nx=128, ny=128)
X, Y = grid.get_meshgrid()
pts = grid.to_torch_coords()  # Tensor on GPU if available

# Get boundary points
boundary = grid.get_boundary_points()

# Refine grid
fine_grid = grid.refine_grid(refinement_factor=2)
```

### 2. Configuration

```python
from model.utils import Config

cfg = Config(
    L=2.0, nx=128, ny=128,
    kappa_x=1.0, kappa_y=10000.0, mu=1.0,
    D=0.005, dt=0.002, t_final=1.0,
    nsl_hidden=128, nsl_layers=4,
    nsl_lr=1e-3, nsl_epochs=2000,
    use_adaptive_sampling=True,
)
cfg.validate()
```

### 3. Neural Networks

**Multi-Scale PINN** (for velocity/pressure fields):

```python
from model.neural_network import MultiScalePINN, ScalePINNWrapper

# Create the network
pinn = MultiScalePINN(
    scales=(1.0, 2.0, 10.0, 20.0),
    sub_hidden=32,
    combiner_hidden=128,
    n_outputs=3,  # u, v, p
)

# Optional: wrap with Scale-PINN sequential correction
wrapper = ScalePINNWrapper(pinn, tau=1.0)
```

**NCM Network** (for concentration fields):

```python
from model.neural_network import NCMNet

net_c = NCMNet(hidden_size=128, depth=4, use_softplus_output=True)
```

**Transformer Networks**:

```python
from model.neural_network import (
    TransformerFlowNet,
    TransformerConcentrationNet,
    create_flow_net,
    create_concentration_net,
)

# Factory functions with automatic architecture selection
flow_net = create_flow_net(use_transformer=False, mlp_scales=(1.0, 2.0, 10.0, 20.0))
conc_net = create_concentration_net(use_transformer=False)
```

### 4. FEM Solvers

**FEM Diffusion Solver**:

```python
from model.fem import FEMSolver
from model.grid import GridGenerator

grid = GridGenerator(L=2.0, nx=128, ny=128)
fem = FEMSolver(grid, diffusion_coeff=0.005)

# Solve one time step
c_new = fem.solve_step(rhs_vector, dt=0.002)

# Get system matrices
M, K = fem.get_matrices()
```

**Darcy Flow Solver (FDM)**:

```python
from model.fem import DarcyFDMFlowSolver

darcy = DarcyFDMFlowSolver(L=2.0, N=128, kappa_x=1.0, kappa_y=10000.0, mu=1.0)
p_grid, u_grid, v_grid = darcy.solve(
    p_exact_fn=lambda x, y: np.sin(np.pi*x) * np.sin(np.pi*y),
    rhs_fn=lambda x, y: source_term(x, y),
    f_u_fn=lambda x, y: f_x(x, y),
    f_v_fn=lambda x, y: f_y(x, y),
)
```

### 5. Hybrid NCM-FEM Solver

```python
from model.fem import HybridSolver
from model.utils import Config
import torch

cfg = Config(L=2.0, nx=128, ny=128, D=0.005, dt=0.002, t_final=1.0)
solver = HybridSolver(config=cfg)

# Set velocity field (from Darcy solver)
velocity = torch.tensor(np.stack([u_grid.ravel(), v_grid.ravel()], axis=1))
solver.set_velocity_field(velocity)

# Pretrain initial condition
solver.pretrain_initial_condition(
    c0_fn=lambda x, y: np.exp(0) * np.cos(np.pi*x/2) * np.cos(np.pi*y/2) + 2.0,
    epochs_init=10000,
)

# Time stepping loop
import numpy as np
c_grid = solver.predict_grid()

for step in range(cfg.num_steps):
    t = (step + 1) * cfg.dt

    # Advection (NCM)
    solver.step_advection_ncm(c_grid, epochs_adv=2000)

    # Diffusion (FEM)
    c_grid = solver.step_diffusion_fem()

    # Synchronize network
    solver.step_sync(c_grid, epochs_sync=100)
```

### 6. Visualization

```python
from model.visualization import (
    plot_results, plot_error_analysis, plot_velocity_field,
    plot_convergence_history, create_animation,
)
import numpy as np

# Compare exact vs predicted
error = np.abs(c_pred - c_exact)
plot_results(X, Y, c_exact, c_pred, error)

# Error analysis
metrics = {'L2_Error': 0.01, 'L_Inf_Error': 0.05, 'Relative_L2_Error': 0.02}
plot_error_analysis(X, Y, c_exact, c_pred, metrics)

# Velocity field
plot_velocity_field(X, Y, u_grid, v_grid, step_size=4)

# Animation of time-dependent solution
time_series = [c0, c1, c2, ..., cN]  # list of solution arrays
anim = create_animation(X, Y, time_series, dt=0.01, save_path='animation.gif')
```

### 7. Adaptive Sampling

```python
from model.utils import AdaptiveSampler

sampler = AdaptiveSampler(
    domain_bounds=[(0.0, 2.0), (0.0, 2.0)],
    sigmas=(0.5, 10.0, 500.0),
    stage_ratio=0.25,
    weight_threshold=0.75,
)

# Weight function (e.g., gradient-based)
def weight_fn(pts):
    x, y = pts[:, 0], pts[:, 1]
    grad_norm = compute_gradient_norm(x, y)
    return 1.0 / (grad_norm + 1e-8)

points = sampler.generate_points(Nc=5000, f=weight_fn)
```

### 8. Error Metrics

```python
from model.utils import compute_error_metrics, save_results, print_error_report

metrics = compute_error_metrics(c_pred, c_exact)
# Returns: {'L2_Error': ..., 'L_Inf_Error': ..., 'Relative_L2_Error': ..., 'MSE': ..., 'MAE': ...}

print_error_report(
    pressure_error=0.001,
    velocity_error=0.005,
    concentration_error=0.02,
)

save_results({'metrics': metrics, 'solution': c_pred}, output_dir='./outputs')
```

## Complete Example

See `deep_characteristic_method_fem/` for complete example scripts that demonstrate:

- `dcm_fem_p_multi_pinn.py` — Multi-scale PINN for Darcy flow + NCM-FEM for transport
- `dcm_fem_p_multi_scale_pinn.py` — Scale-PINN with sequential correction
- `dcm_fem_multi_pinn_adptive.py` — Adaptive sampling for improved training
- `dcm_fem_trans.py` — Transformer-based architectures (switchable MLP/Transformer)
- `dcm_fem_p_fdm.py` — FDM-based Darcy solver + NCM-FEM
- `dcm_fem_vem_for_darcy.py` — VEM-based Darcy solver via coordinate transformation
- `dcm_vem_vem.py` — Full VEM characteristic diffusion solver with RK4 tracing

## Key Concepts

### Deep Characteristic Method (DCM)

The DCM combines operator splitting with neural networks:

1. **Advection step** — Neural Characteristic Method (NCM) traces characteristics backward in time using the velocity field, then trains a neural network to interpolate concentration values at departure points.

2. **Diffusion step** — Implicit FEM/FDM solve for the diffusion operator using sparse linear solvers.

3. **Synchronization** — The FEM solution is projected back into the neural network to maintain consistency.

### Multi-Scale PINN

Uses multiple sub-networks operating at different frequency scales (k = 1, 2, 5, 10, 20) to capture both smooth and oscillatory components of PDE solutions. The Scale-PINN variant adds sequential correction terms for improved convergence.

### Adaptive Sampling

Algorithm 2 from the literature: samples points in three stages with decreasing sigma values, selecting points where the weight function exceeds a threshold. This concentrates training points in regions with high solution gradients.

## Extending the Library

To add new functionality:

1. Create a new module file in the appropriate subpackage
2. Add classes/functions following existing patterns (type hints, docstrings)
3. Export from the subpackage's `__init__.py`
4. Export from `model/__init__.py` if it's a public API

## License

This library is provided for research and educational purposes.
