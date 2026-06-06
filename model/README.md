# DCM (Deep Characteristic Method) Library

A modular Python library for solving advection-diffusion and Darcy flow problems using deep characteristic methods. Combines neural networks (PINNs, NCM) with finite element methods (FEM, VEM) through operator splitting.

## Installation

Core dependencies:

```bash
pip install torch numpy scipy matplotlib
```

For the legacy FEALPy-based VEM solvers (optional), additionally install FEALPy:

```bash
pip install fealpy
```

Pure-Python VEM solvers (`mvem_solver`, `vem_concentration`) require only numpy + scipy — **no FEALPy needed**.

### Conda virtual environment

```bash
conda create -n fealpy python=3.10
conda activate fealpy
pip install torch numpy scipy matplotlib
pip install fealpy    # optional, for legacy VEM solvers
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
├── __init__.py                  # Main package entry point
├── README.md                    # This documentation
├── grid/                        # Grid generation
│   ├── __init__.py
│   └── grid_generator.py        # GridGenerator (quad + triangular)
├── neural_network/              # Neural network architectures
│   ├── __init__.py
│   ├── field_net.py             # FieldNet (scalar field approximation)
│   ├── nsl_net.py               # NSLNet, MultiScaleNSLNet
│   ├── pressure_pinn.py         # PressurePINN, ScaledPressurePINN
│   ├── multi_scale_pinn.py      # MultiScalePINN, SubNet, ScalePINNWrapper
│   ├── ncm_net.py               # NCMNet, FourierFeatureEncoder
│   └── transformer_net.py       # Transformer flow/concentration networks
├── fem/                         # Finite element & hybrid solvers
│   ├── __init__.py
│   ├── fem_solver.py            # FEMSolver (diffusion)
│   ├── fem_matrices.py          # FEMMatrixAssembler
│   ├── hybrid_solver.py         # HybridSolver (NCM + FEM)
│   ├── darcy_solver.py          # DarcyFDMFlowSolver (FDM)
│   ├── vem_core.py              # Core VEM utilities (quadrature, mesh, geometry)
│   ├── mvem_solver.py           # Pure-Python mVEM Darcy solver
│   ├── vem_concentration.py     # Scalar VEM concentration solver
│   └── vem_solver.py            # Legacy FEALPy VEM (optional)
├── utils/                       # Utilities
│   ├── __init__.py
│   ├── config.py                # Config, SimulationConfig, etc.
│   ├── adaptive_sampler.py      # AdaptiveSampler, MultiScaleSampler
│   └── utils.py                 # Error metrics, device helpers
├── visualization/               # Plotting & animation
│   ├── __init__.py
│   ├── plot_utils.py            # 2D/3D plots, error analysis
│   └── animation.py             # Time evolution animations
└── examples/                    # Runnable example scripts
    ├── __init__.py
    ├── example_darcy_mvem.py        # mVEM Darcy demo
    ├── example_transport.py         # Transport demo
    ├── example_convergence.py       # Convergence test
    └── example_triangular_mesh.py   # Triangular mesh demo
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

# Generate triangular mesh (quad → 2 triangles per cell)
tri_nodes, tri_elements = grid.generate_triangle_mesh()
# Numbering rule: left-to-right, top-to-bottom, right triangle first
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

pinn = MultiScalePINN(
    scales=(1.0, 2.0, 10.0, 20.0),
    sub_hidden=32,
    combiner_hidden=128,
    n_outputs=3,  # u, v, p
)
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
    TransformerFlowNet, TransformerConcentrationNet,
    create_flow_net, create_concentration_net,
)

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

c_new = fem.solve_step(rhs_vector, dt=0.002)
M, K = fem.get_matrices()
```

**Darcy Flow Solver (FDM)**:

```python
from model.fem import DarcyFDMFlowSolver

darcy = DarcyFDMFlowSolver(L=2.0, N=128, kappa_x=1.0, kappa_y=10000.0, mu=1.0)
p_grid, u_grid, v_grid = darcy.solve(
    p_exact_fn=lambda x, y: np.sin(np.pi*x) * np.sin(np.pi*y),
    rhs_fn=lambda x, y: source_term(x, y),
)
```

**mVEM Darcy Solver (pure Python, no FEALPy)**:

```python
from model.fem import (
    make_quad_mesh, build_mesh_data,
    ProblemData, solve_darcy_mixed_vem,
    projected_velocity_at_cell_centers,
)

# Build mesh
node, elem = make_quad_mesh(nx=32, ny=32, L=1.0)
mesh = build_mesh_data(node, elem)

# Define problem
pde = ProblemData(
    K_fun=K_fun,
    K_inv_fun=K_inv_fun,
    div_u=div_u_func,
    g_f=g_f_func,
    boundary_flux=boundary_flux_func,
    c_initial=c0_func,
    c_inlet=inlet_func,
    c_source=source_func,
)

# Solve
result = solve_darcy_mixed_vem(mesh, pde)
u_centroid = projected_velocity_at_cell_centers(result)
```

**VEM Concentration Solver (pure Python, no FEALPy)**:

```python
from model.fem import (
    assemble_scalar_vem,
    solve_transport_characteristic_vem,
)

# Assemble VEM matrices
scalar_vem = assemble_scalar_vem(mesh, diffusion=2e-4)

# Solve transport with characteristic tracing
trans = solve_transport_characteristic_vem(
    mesh, pde, darcy_result, T_end=0.8, dt_cfl=0.4,
)
```

### 5. Hybrid NCM-FEM Solver

```python
from model.fem import HybridSolver
from model.utils import Config
import torch

cfg = Config(L=2.0, nx=128, ny=128, D=0.005, dt=0.002, t_final=1.0)
solver = HybridSolver(config=cfg)

velocity = torch.tensor(np.stack([u_grid.ravel(), v_grid.ravel()], axis=1))
solver.set_velocity_field(velocity)

solver.pretrain_initial_condition(
    c0_fn=lambda x, y: np.exp(0) * np.cos(np.pi*x/2) * np.cos(np.pi*y/2) + 2.0,
    epochs_init=10000,
)

c_grid = solver.predict_grid()
for step in range(cfg.num_steps):
    t = (step + 1) * cfg.dt
    solver.step_advection_ncm(c_grid, epochs_adv=2000)
    c_grid = solver.step_diffusion_fem()
    solver.step_sync(c_grid, epochs_sync=100)
```

### 6. Visualization

```python
from model.visualization import (
    plot_results, plot_error_analysis, plot_velocity_field,
    plot_convergence_history, create_animation,
)
import numpy as np

error = np.abs(c_pred - c_exact)
plot_results(X, Y, c_exact, c_pred, error)

metrics = {'L2_Error': 0.01, 'L_Inf_Error': 0.05, 'Relative_L2_Error': 0.02}
plot_error_analysis(X, Y, c_exact, c_pred, metrics)

plot_velocity_field(X, Y, u_grid, v_grid, step_size=4)

time_series = [c0, c1, c2, ..., cN]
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
print_error_report(
    pressure_error=0.001,
    velocity_error=0.005,
    concentration_error=0.02,
)
save_results({'metrics': metrics, 'solution': c_pred}, output_dir='./outputs')
```

## Examples

Runnable example scripts are in `model/examples/`. Run them with:

```bash
python -m model.examples.example_darcy_mvem       # Darcy mVEM demo
python -m model.examples.example_transport         # Transport demo
python -m model.examples.example_convergence       # Convergence test
python -m model.examples.example_triangular_mesh   # Triangular mesh demo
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

### Mixed VEM (mVEM)

The lowest-order mixed Virtual Element Method discretises the Darcy system on arbitrary polygonal meshes. Velocity is approximated with edge-based DOFs (two moments per edge + one cell DOF for the constant mode), and pressure is piecewise constant. The method is inf-sup stable and works with general polygon shapes.

The local assembly uses:
- A transition matrix D that maps the polynomial projection basis to the local VEM DOFs.
- An elliptic projection Π₀ computed via the consistency term G = B @ D.
- A stabilisation term proportional to ‖K⁻¹‖·(I − Π)ᵀ(I − Π).

This implementation is pure NumPy/SciPy — no FEALPy dependency.

### Adaptive Sampling

Algorithm 2 from the literature: samples points in three stages with decreasing sigma values, selecting points where the weight function exceeds a threshold. This concentrates training points in regions with high solution gradients.

### Triangular Mesh

The `GridGenerator` can split a structured quadrilateral mesh into triangles following the rule **"从左到右，从上到下，先右后上"** (left to right, top to bottom, right triangle first, then upper). Each quad cell `(i,j)` produces two triangles:
- Triangle 1 (lower-right): `(i,j) → (i+1,j) → (i+1,j+1)`
- Triangle 2 (upper-left): `(i,j) → (i+1,j+1) → (i,j+1)`

Elements are ordered by iterating `i` left-to-right, `j` top-to-bottom, and within each cell the right triangle comes first.

## Extending the Library

To add new functionality:

1. Create a new module file in the appropriate subpackage
2. Add classes/functions following existing patterns (type hints, docstrings)
3. Export from the subpackage's `__init__.py`
4. Export from `model/__init__.py` if it's a public API

## License

This library is provided for research and educational purposes.
