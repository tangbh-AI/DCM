# DCM (Deep Characteristic Method) Library

A modular Python library for solving **advection-diffusion** and **Darcy flow** problems, with a focus on **miscible displacement in porous media**. Combines neural networks (PINNs, NCM) with finite element methods (FEM, VEM) through operator splitting.

---

## Table of Contents

1. [Installation](#installation)
2. [Package Structure](#package-structure)
3. [Quick Start](#quick-start)
4. [Examples](#examples)
5. [Numerical Methods Guide](#numerical-methods-guide)
   - [5.1 Mixed VEM (mVEM) for Darcy Flow](#51-mixed-vem-mvem-for-darcy-flow)
   - [5.2 Scalar Conforming VEM for Diffusion](#52-scalar-conforming-vem-for-diffusion)
   - [5.3 Characteristic Method (RK4)](#53-characteristic-method-rk4)
   - [5.4 Viscosity Coupling](#54-viscosity-coupling-quarter-power-mixing-rule)
   - [5.5 Perlin-like Random Permeability](#55-perlin-like-random-permeability-field)
   - [5.6 Point Source / Sink Handling](#56-point-source--sink-handling)
6. [Key Concepts (Neural Network Methods)](#key-concepts-neural-network-methods)
7. [Complete API Reference](#complete-api-reference)
8. [Extending the Library](#extending-the-library)
9. [License](#license)

---

## Installation

Core dependencies:

```bash
pip install torch numpy scipy matplotlib
```

For the legacy FEALPy-based VEM solvers (optional), additionally install FEALPy:

```bash
pip install fealpy
```

Pure-Python VEM solvers (`mvem_solver`, `vem_concentration`) require **only numpy + scipy** — no FEALPy needed.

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

Or run example scripts either as modules or directly:

```bash
# As a module (recommended)
python -m model.examples.example_darcy_mvem

# As a script (all examples auto-add the DCM root to sys.path)
python model/examples/example_darcy_mvem.py
```

---

## Package Structure

```
model/
├── __init__.py                       # Main package entry point (v0.3.0)
├── README.md                         # This documentation
├── grid/
│   ├── __init__.py
│   └── grid_generator.py             # GridGenerator (quad + triangular meshes)
├── neural_network/
│   ├── __init__.py
│   ├── field_net.py                  # FieldNet (scalar field approximation)
│   ├── nsl_net.py                    # NSLNet, MultiScaleNSLNet
│   ├── pressure_pinn.py              # PressurePINN, ScaledPressurePINN
│   ├── multi_scale_pinn.py           # MultiScalePINN, SubNet, ScalePINNWrapper
│   ├── ncm_net.py                    # NCMNet, FourierFeatureEncoder
│   └── transformer_net.py            # TransformerFlowNet, TransformerConcentrationNet
├── fem/
│   ├── __init__.py                   # Exports all FEM/VEM symbols
│   ├── fem_solver.py                 # FEMSolver (bilinear Q1 diffusion)
│   ├── fem_matrices.py               # FEMMatrixAssembler (mass/stiffness/advection)
│   ├── hybrid_solver.py              # HybridSolver (NCM + FEM operator splitting)
│   ├── darcy_solver.py               # DarcyFDMFlowSolver (FDM 5-point stencil)
│   ├── vem_core.py                   # VEM core: mesh, geometry, quadrature (2D + 3D)
│   ├── mvem_solver.py                # Pure-Python mixed VEM Darcy solver (2D + 3D)
│   │                                 #   + viscosity coupling, Perlin permeability, point sources
│   ├── vem_concentration.py          # Scalar VEM concentration solver (2D + 3D)
│   │                                 #   + viscosity-coupled transport, point sources, frame output
│   └── vem_solver.py                 # Legacy FEALPy-based VEM wrapper (optional)
├── utils/
│   ├── __init__.py
│   ├── config.py                     # Config, SimulationConfig, GridConfig, etc.
│   ├── adaptive_sampler.py           # AdaptiveSampler, MultiScaleSampler, ErrorGuidedSampler
│   └── utils.py                      # compute_error_metrics, save_results, get_device
├── visualization/
│   ├── __init__.py
│   ├── plot_utils.py                 # 2D/3D plots, error analysis, velocity fields,
│   │                                 #   VEM permeability/velocity plots, concentration frames
│   └── animation.py                  # Time evolution animations, characteristic animations
└── examples/
    ├── __init__.py
    ├── example_darcy_mvem.py              # mVEM Darcy solver demo
    ├── example_transport.py               # Characteristic + VEM transport demo
    ├── example_convergence.py             # Convergence test (manufactured solution)
    ├── example_triangular_mesh.py         # Triangular mesh generation demo
    └── example_point_source_miscible.py   # Miscible displacement with random permeability
```

---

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

**mVEM Darcy with Viscosity Coupling and Point Sources**:

```python
from model.fem import (
    ProblemData, solve_darcy_mixed_vem,
    channel_permeability_scalar, viscosity_from_concentration,
    make_perlin_like_field_sampler, find_cell_containing_point,
)

# Perlin-like random permeability field
perm_sampler = make_perlin_like_field_sampler(
    L=1.0, grid_res=128, value_range=(1.0, 1000.0),
    octaves=8, base_sigma_factor=12.0, seed=42,
)

def K_fun(pts):
    k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
    return np.stack([np.diag([ki, ki]) for ki in k])

# Problem with viscosity coupling and point sources
pde = ProblemData(
    K_fun=K_fun, K_inv_fun=K_inv_fun,
    div_u=lambda pts: np.zeros(len(pts)),
    g_f=lambda pts: np.zeros((len(pts), 2)),
    boundary_flux=lambda pts: np.zeros(len(pts)),
    c_initial=lambda pts: np.zeros(len(pts)),
    c_inlet=lambda pts, t: np.zeros(len(pts)),
    c_source=lambda pts, t: np.zeros(len(pts)),
    mu_resident=0.6,          # viscosity of resident fluid
    mu_injected=1.2,          # viscosity of injected fluid
    point_source_strengths={  # Dirac sources for Darcy
        (0.0, 0.5): 0.05,     # injector
        (1.0, 0.5): -0.05,    # producer
    },
)
result = solve_darcy_mixed_vem(mesh, pde)
```

**VEM Concentration Solver (pure Python, no FEALPy)**:

```python
from model.fem import (
    assemble_scalar_vem,
    solve_transport_characteristic_vem,
    nodal_interpolator,
)

# Assemble VEM matrices
scalar_vem = assemble_scalar_vem(mesh, diffusion=2e-4)

# Solve transport with characteristic tracing + viscosity coupling
trans = solve_transport_characteristic_vem(
    mesh, pde, darcy_result,
    T_end=5.0, fixed_dt=0.01,
    viscosity_update_every=20,           # re-solve Darcy every 20 steps
    darcy_update_callback=refresh_fn,    # callback to update Darcy with new viscosity
    point_sources={                      # concentration source term
        (0.0, 0.5): lambda c, t: 1.0 - c,
    },
    output_dir="frames", every_vis=10,   # save frames
)
# Returns: C, dt, nsteps, u_cell, umax, mass_history, frames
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
    plot_permeability_velocity, plot_concentration_frame,
)

# Standard plots
error = np.abs(c_pred - c_exact)
plot_results(X, Y, c_exact, c_pred, error)

# Velocity field
plot_velocity_field(X, Y, u_grid, v_grid, step_size=4)

# VEM-specific: permeability map + velocity quiver
plot_permeability_velocity(mesh, pde, darcy_result, output_dir="outputs")

# VEM-specific: individual concentration frame
plot_concentration_frame(
    mesh, C, t=0.5, step=50, output_dir="frames", pde=pde,
)

# Animation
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
    pressure_error=0.001, velocity_error=0.005, concentration_error=0.02,
)
save_results({'metrics': metrics, 'solution': c_pred}, output_dir='./outputs')
```

---

## Examples

Runnable example scripts are in `model/examples/`. Run them with:

```bash
# mVEM Darcy solver with manufactured exact solution
python -m model.examples.example_darcy_mvem

# Characteristic method + VEM transport
python -m model.examples.example_transport

# Convergence rate test on multiple mesh sizes
python -m model.examples.example_convergence

# Triangular mesh generation from quads
python -m model.examples.example_triangular_mesh

# Miscible displacement with Perlin permeability + viscosity coupling
python -m model.examples.example_point_source_miscible
```

All examples also work as scripts (`python model/examples/example_*.py`) — they auto-add the DCM root to `sys.path`.

---

## Numerical Methods Guide

This section provides a detailed, beginner-friendly explanation of each numerical method implemented in the library. The focus is on **understanding what the code does and why**.

---

### 5.1 Mixed VEM (mVEM) for Darcy Flow

#### Physical Background

Darcy's law describes fluid flow through porous media:

```
u = −(K/μ) ∇p       (Darcy's law)
∇·u = f             (mass conservation)
u·n = g             (boundary flux)
∫_Ω p dx = 0        (pressure normalisation)
```

where:
- **u** is the Darcy velocity (a vector field)
- **p** is the pressure (a scalar field)
- **K** is the permeability tensor (describes how easily fluid flows through the rock)
- **μ** is the fluid viscosity
- **f** represents sources/sinks (injection/production wells)
- **g** is prescribed flux on the boundary

#### Why a Mixed Formulation?

In a standard (primal) formulation, you substitute u = −K ∇p into the mass conservation equation to get a single equation for p. However, this approach:

1. Requires computing ∇p, then differentiating again → loss of accuracy for u
2. Performs poorly when K is highly heterogeneous (common in geological media)

The **mixed formulation** treats u and p as independent unknowns, solving them simultaneously. This:
- Preserves mass locally (element by element)
- Handles heterogeneous K robustly
- Gives accurate velocities — crucial for transport

The trade-off is that the discrete spaces for u and p must satisfy the **inf-sup (LBB) stability condition**. The mixed VEM spaces used here are proven inf-sup stable for arbitrary polygonal meshes.

#### Lowest-Order Mixed VEM Space

In the **lowest-order mixed VEM**, each polygonal element K has:

**Velocity DOFs (2·Nv + 1 per cell):**
- **Nv** edge-normal moments: `∫_e (u·n) ds` — the average normal flux across each edge
- **Nv** edge-tangential moments: `∫_e (u·n) (s − sₑ) ds` — the first moment of normal flux (linear variation)
- **1** cell interior moment: `∫_K (u·tₑ) dx` — the average tangential circulation

**Pressure DOFs (1 per cell):**
- Piecewise constant on each element

For a quadrilateral cell: Nv = 4 → 2·4 + 1 = 9 velocity DOFs + 1 pressure DOF.

#### Local Assembly Step-by-Step

The assembly of each cell's contribution proceeds as follows:

**Step 1 — Transition Matrix D** (maps polynomial basis to VEM DOFs):

The velocity is locally approximated in a polynomial space of degree ≤2:

```
m̂ᴀ(x) = K · ∇(hₖ · mᴀ(x))
```

where `mᴀ` are scaled monomials: `m = [x̂, ŷ, x̂², x̂ŷ, ŷ²]` with `x̂ = (x−xₖ)/hₖ`.

The matrix **D** (size `NdofA × 5`) is built by evaluating these basis functions at edge endpoints and integrating:
- `D[j, :]` = 0.5·(m̂(a)+m̂(b))·nₑ ⨉ hₑ for edge-normal DOFs
- `D[Nv+j, :]` = (1/12)·(m̂(b)−m̂(a))·nₑ for edge-tangential moment DOFs
- `D[-1, :]` = 0.5·(m̂(a)+m̂(b))·tₑ for the cell interior DOF

**Step 2 — Elliptic Projection Π₀**:

The consistency matrix `Bs = hₖ·(−I₁ + I₂)` involves two integrals:
- **I₁**: volume integral of monomials against constant test functions
- **I₂**: boundary integral using Simpson's quadrature (vertex, midpoint, vertex values)

The elliptic projection is computed as:
```
Gs = Bs @ D            (5×5 system)
Pis = Gs⁻¹ @ Bs        (5 × NdofA — maps DOFs to polynomial coefficients)
Pi = D @ Pis           (NdofA × NdofA — full projection)
```

**Step 3 — Local Stiffness Matrix**:

```
Aₖ = Pisᵀ @ Gs @ Pis   (consistency — Galerkin part)
   + ‖K⁻¹‖_F · (I − Π)ᵀ(I − Π)   (stability — ensures coercivity)
```

The stabilisation term is scaled by the Frobenius norm of K⁻¹. It penalises the non-polynomial part of the solution (the part that Π cannot capture). Without it, the method would be singular.

**Step 4 — Divergence Matrix Bₖ**:

For the divergence constraint `(∇·v, q)`:
```
Bₖ[j] = 1.0   for edge-normal DOFs  (first Nv entries)
Bₖ[j] = 0.0   for edge-tangential and interior DOFs
```
This encodes the discrete divergence theorem: the flux out of a cell equals the sum of edge-normal fluxes.

**Step 5 — Sign Handling**:

Edge signs ensure consistent orientation. If an edge belongs to the domain boundary, its sign is forced to +1 (outward normal convention). Otherwise:
```
sgnedge[j] = +1 if vertices(i) < vertices(i+1), else −1
```
All local matrices are scaled by outer products of these sign vectors.

#### Global Saddle-Point System

Assembling over all elements yields the global system:

```
[A    B    0] [u]   [g_u]
[Bᵀ   0    d] [p] = [f_p]
[0    dᵀ   0] [λ]   [0  ]
```

where:
- **A** (2·NE+NT × 2·NE+NT): velocity-velocity block — sparse, symmetric positive-definite
- **B** (2·NE+NT × NT): velocity-pressure coupling (divergence)
- **d** (NT × 1): element areas — enforces `∫ p dx = 0`
- **λ**: Lagrange multiplier for the zero-mean constraint

#### Boundary Conditions

Boundary fluxes are imposed **strongly** on boundary edge DOFs. For each boundary edge with prescribed flux `g = u·n`:

```
sol[eid] = ∫_e g(s) ds              (edge average, Simpson's rule)
sol[eid + NE] = ∫_e g(s)·(s−sₑ) ds  (first moment)
```

The DOFs (2 per boundary edge) are removed from the free system and moved to the RHS.

#### Solving and Post-Processing

The reduced system (after removing boundary DOFs) is solved with **scipy.sparse.linalg.spsolve** (sparse LU). For very large 3D systems (>50K DOFs), iterative solvers (GMRES, LSQR) are used as fallback.

Velocity at cell centroids is recovered:
```
uₖ = Π₀ u_h = Phₖ @ u_h|ₖ   evaluated via m̂(xₖ, yₖ)
```
where `Phₖ` is the signed projection matrix stored during assembly.

#### Key Functions

| Function | File | Description |
|----------|------|-------------|
| `solve_darcy_mixed_vem(mesh, pde)` | `mvem_solver.py` | Full 2D mVEM Darcy solver |
| `solve_darcy_mixed_vem_3d(mesh, pde)` | `mvem_solver.py` | 3D version with face-based DOFs |
| `projected_velocity_at_cell_centers(result)` | `mvem_solver.py` | Post-process: recover u at centroids |
| `ProblemData` | `mvem_solver.py` | Dataclass holding all PDE parameters |
| `DarcyResult` | `mvem_solver.py` | Result container (uh, ph, info) |

---

### 5.2 Scalar Conforming VEM for Diffusion

#### Physical Background

The concentration transport equation includes a diffusion term:

```
φ ∂c/∂t − ∇·(dₘ ∇c) = s
```

After the characteristic advection step, we solve:

```
(φ·M + dt·K) Cⁿ⁺¹ = φ·M·C* + dt·F
```

where:
- **M** is the mass matrix
- **K** is the stiffness (diffusion) matrix
- **C*** is the concentration after advection

#### Lowest-Order Conforming VEM (p=1)

The scalar VEM space on each polygon K has:
- **DOFs**: nodal values at vertices
- **Polynomial degree**: 1 (linear polynomials are exactly reproduced)

#### Local Assembly

The projection follows the same H¹-elliptic pattern as the mixed VEM but with a scalar basis:

**Basis**: `{1, x̂, ŷ}` (3 monomials) on each cell.

**Transition matrix D** (Nv × 3):
```
D[:, 0] = 1                    (constant)
D[:, 1] = (x − xₖ)/hₖ          (x-moment)
D[:, 2] = (y − yₖ)/hₖ          (y-moment)
```

**Consistency matrix B** (3 × Nv):
```
B[0, :] = 1/Nv                 (average)
B[1, :] = ∫ φ·nₓ / hₖ          (gradient x-component)
B[2, :] = ∫ φ·nᵧ / hₖ          (gradient y-component)
```

The projection is `Pis = G⁻¹ @ B` where `G = B @ D`.

**Consistency stiffness**: `A_cons = Pisᵀ @ G_grad @ Pis`

where `G_grad` is G with the constant row/column zeroed out (projects onto the gradient space).

**Stabilisation**: `A_stab = α · (I − Π)ᵀ (I − Π)`

with `α = trace(A_cons) / Nv` — the trace-based scaling ensures the correct asymptotic behaviour.

**Final local stiffness**: `Aₖ = dₘ · (A_cons + A_stab)`

#### Vertex-Lumped Mass Matrix

The mass matrix is **diagonal** (row-sum lumped):

```
M_diag[ia] += areaₖ / Nv   for each vertex ia of cell K
```

Lumping avoids solving a full mass matrix system (standard in explicit/semi-implicit methods).

#### Global System

The implicit Euler system solves:

```
(φ·M + dt·K) Cⁿ⁺¹ = φ·M·C* + dt·F
```

This is a sparse SPD system, factorized once with `scipy.sparse.linalg.factorized()` and reused at every time step (the matrix does not change when dₘ is constant).

#### Key Functions

| Function | File | Description |
|----------|------|-------------|
| `assemble_scalar_vem(mesh, diffusion)` | `vem_concentration.py` | Build M (lumped) and K (VEM stiffness) |
| `nodal_interpolator(node, values)` | `vem_concentration.py` | Build a scalar field interpolator |
| `assemble_scalar_load(mesh, source)` | `vem_concentration.py` | Vertex-lumped source vector |
| `ScalarVEM` | `vem_concentration.py` | Container: mesh, M, K |

---

### 5.3 Characteristic Method (RK4)

#### Physical Motivation

The advection term `u·∇c` is **hyperbolic** — it transports concentration along streamlines without diffusion. Standard Eulerian methods (upwinding, SUPG) introduce numerical diffusion. The **characteristic method** avoids this by following fluid particles in a Lagrangian frame.

#### Method

For each mesh node at position **X**, we trace backward along the velocity field to find where the fluid particle came from:

```
X* = X − ∫₀^{Δt} (u(X(s))/φ) ds
```

The concentration at time tⁿ at the departure point X* is the concentration at time tⁿ⁺¹ at X:
```
Cⁿ⁺¹(X) ≈ Cⁿ(X*)
```

#### RK4 Tracing

The backward trajectory is computed with classical 4th-order Runge-Kutta:

```
k₁ = v(X)
k₂ = v(X − ½Δt·k₁)
k₃ = v(X − ½Δt·k₂)
k₄ = v(X − Δt·k₃)
X* = X − (Δt/6)·(k₁ + 2k₂ + 2k₃ + k₄)
```

where `v = u/φ` is the advection velocity (Darcy velocity divided by porosity).

Points that trace outside the domain are **clipped** to the boundary — this corresponds to inflow from outside.

#### Interpolation

`Cⁿ(X*)` is evaluated by interpolating the nodal concentration field at the departure point:
- **LinearNDInterpolator** (linear on Delaunay triangulation) with **NearestNDInterpolator** fallback for extrapolation

#### Key Functions

| Function | File | Description |
|----------|------|-------------|
| `departure_points_rk4(points, vel, dt, phi, L)` | `mvem_solver.py` | Compute departure points via RK4 |
| `cell_center_sampler(mesh, values)` | `mvem_solver.py` | Build velocity interpolator from cell centers |

---

### 5.4 Viscosity Coupling (Quarter-Power Mixing Rule)

#### Physical Motivation

In **miscible displacement** (e.g., enhanced oil recovery), an injected fluid displaces a resident fluid. The two fluids have different viscosities (μᵣₑₛ, μᵢₙⱼ). As they mix, the effective viscosity depends on the local concentration:

- **c = 0**: pure resident fluid → μ = μᵣₑₛ
- **c = 1**: pure injected fluid → μ = μᵢₙⱼ
- **0 < c < 1**: mixture → intermediate μ

#### Quarter-Power Mixing Rule

A widely-used empirical model for viscosity blending:

```
μ(c) = [ (1−c)·μᵣₑₛ^(−1/4) + c·μᵢₙⱼ^(−1/4) ]^(−4)
```

This formula:
- Is smooth and monotonically interpolates between the two endpoint viscosities
- The exponent −1/4 (quarter-power) is motivated by experimental observations of fluid mixing in porous media
- Handles large viscosity ratios robustly (common ratios: 1:10 to 1:1000)

#### Effective Permeability

The effective permeability becomes:
```
K_eff = K_base / μ(c)
Ki_eff = Ki_base · μ(c)
```

where `K_base` is the intrinsic rock permeability (independent of fluid) and `μ(c)` is the concentration-dependent viscosity.

#### Sequential Coupling Algorithm

The Darcy and transport solves are **explicitly coupled**:

1. Solve Darcy with current concentration → get velocity **u**
2. Advance transport for N steps using **u**
3. Re-solve Darcy with updated concentration → new velocity
4. Repeat until final time

This avoids solving a fully-implicit non-linear system at each time step. The update frequency (`viscosity_update_every`) controls the trade-off between accuracy (more frequent updates) and cost (fewer Darcy solves).

#### Key Functions

| Function | File | Description |
|----------|------|-------------|
| `viscosity_from_concentration(c, μr, μi)` | `mvem_solver.py` | Quarter-power mixing rule |
| `local_K_at_cell(pde, xK)` | `mvem_solver.py` | K_eff = K/μ(c) at cell centroid |
| `solve_transport_characteristic_vem(..., viscosity_update_every, darcy_update_callback)` | `vem_concentration.py` | Transport with periodic Darcy re-solves |

---

### 5.5 Perlin-like Random Permeability Field

#### Geological Motivation

Real geological formations exhibit **spatially-correlated heterogeneity** — rock properties vary smoothly over certain length scales. Adjacent locations tend to have similar permeability, while distant locations may differ greatly. Independent (uncorrelated) random values at each point would be unphysical.

#### Multi-Octave Gaussian Smoothing

The library generates spatially-coherent random fields using a technique inspired by **Perlin noise**:

1. **Generate a uniform random grid** of size `grid_res × grid_res`
2. For each frequency **octave** (from coarse to fine):
   - Generate independent random noise on the grid
   - Smooth with a Gaussian filter of width `sigma`
   - Normalise to unit standard deviation
   - Add to the accumulated field with weight `amp`
   - Halve both `amp` and `sigma` for the next octave
3. **Normalise** the final field to the desired value range `[v_low, v_high]`
4. Build a **cubic spline interpolator** (`RegularGridInterpolator`) for continuous evaluation at arbitrary points

The result: a smooth, multi-scale random field that mimics natural geological heterogeneity.

#### Parameters

| Parameter | Effect |
|-----------|--------|
| `grid_res` | Spatial resolution of the random grid (higher = finer details) |
| `octaves` | Number of frequency bands (more = richer textures) |
| `base_sigma_factor` | Smoothing width of the finest octave (larger = smoother) |
| `seed` | Random seed for reproducibility |

#### Usage

The permeability sampler is a callable that accepts (n, 2) spatial coordinates and returns (n,) multiplier values:

```python
perm_sampler = make_perlin_like_field_sampler(
    L=1.0, grid_res=128, value_range=(1.0, 1000.0),
    octaves=8, base_sigma_factor=12.0, seed=42,
)
a = perm_sampler(points)  # multipliers at arbitrary locations
```

It can be passed to `channel_permeability_scalar()` to modulate a sinuous high-permeability channel:

```python
k = channel_permeability_scalar(pts, perm_sampler=perm_sampler)
# k = a(x,y) · max(exp(−((y−0.5−0.1·sin(10x))/0.1)²), 0.01) + 0.01
```

#### Key Functions

| Function | File | Description |
|----------|------|-------------|
| `make_perlin_like_field_sampler(...)` | `mvem_solver.py` | Build a Perlin-like random field sampler |
| `channel_permeability_scalar(pts, perm_sampler)` | `mvem_solver.py` | Sinuous channel × random modulation |

---

### 5.6 Point Source / Sink Handling

#### Physical Motivation

Wells (injectors and producers) are modelled as **point sources/sinks** — Dirac delta functions in the mass balance equation:

```
f(x,y) = Σᵢ qᵢ · δ(x−xᵢ, y−yᵢ)
```

where `qᵢ > 0` for injection and `qᵢ < 0` for production.

#### Discrete Implementation

Since the mesh does not have a node exactly at the well location, we need to:

1. **Locate the cell** containing the point using ray-casting (`point_in_polygon`)
2. **Add the source strength** directly to `rhs_p[cell_idx]` (the pressure RHS for that cell)

For the transport equation, a concentration source at the injector is distributed to the vertices of the containing cell:

```
rhs[source_nodes] += dt · (1 − c_at_source) / n_loc
```

#### Ray-Casting Algorithm

For each query point, iterate over all elements:
- Cast a horizontal ray from the point to +∞
- Count how many polygon edges it crosses
- If the count is odd → inside; even → outside

Fallback: if no cell is found, return the cell whose centroid is closest to the point.

#### Key Functions

| Function | File | Description |
|----------|------|-------------|
| `point_in_polygon(pt, poly)` | `mvem_solver.py` | Ray-casting inside/outside test |
| `find_cell_containing_point(mesh, pt)` | `mvem_solver.py` | Locate cell containing a point |
| `ProblemData.point_source_strengths` | `mvem_solver.py` | Dict of {(x,y): strength} |

---

## Key Concepts (Neural Network Methods)

### Deep Characteristic Method (DCM)

The DCM combines operator splitting with neural networks:

1. **Advection step** — Neural Characteristic Method (NCM) traces characteristics backward in time using the velocity field, then trains a neural network to interpolate concentration values at departure points.

2. **Diffusion step** — Implicit FEM/FDM solve for the diffusion operator using sparse linear solvers.

3. **Synchronization** — The FEM solution is projected back into the neural network to maintain consistency.

### Multi-Scale PINN

Uses multiple sub-networks operating at different frequency scales (k = 1, 2, 5, 10, 20) to capture both smooth and oscillatory components of PDE solutions. The Scale-PINN variant adds sequential correction terms for improved convergence.

### Adaptive Sampling

Algorithm 2 from the literature: samples points in three stages with decreasing sigma values, selecting points where the weight function exceeds a threshold. This concentrates training points in regions with high solution gradients.

### Triangular Mesh

The `GridGenerator` can split a structured quadrilateral mesh into triangles following the rule **"from left to right, top to bottom, right triangle first, then upper"**. Each quad cell `(i,j)` produces two triangles:
- Triangle 1 (lower-right): `(i,j) → (i+1,j) → (i+1,j+1)`
- Triangle 2 (upper-left): `(i,j) → (i+1,j+1) → (i,j+1)`

---

## Complete API Reference

### Grid (`model.grid`)

| Symbol | Description |
|--------|-------------|
| `GridGenerator(L, nx, ny)` | Structured quadrilateral grid on [0,L]², with optional triangular subdivision and PyTorch conversion |

### Neural Networks (`model.neural_network`)

| Symbol | Description |
|--------|-------------|
| `FieldNet` | Basic scalar field approximation MLP |
| `NSLNet` | Neural Strang-type Learning network |
| `MultiScaleNSLNet` | Multi-scale variant of NSLNet |
| `PressurePINN` | PINN for pressure field prediction |
| `ScaledPressurePINN` | Scaled variant of PressurePINN |
| `MultiScalePINN` | Multi-scale PINN with sub-networks at different frequencies |
| `SubNet` | Individual scale sub-network for MultiScalePINN |
| `ScalePINNWrapper` | Sequential correction wrapper for MultiScalePINN |
| `NCMNet` | Neural Characteristic Method network (concentration interpolation) |
| `FourierFeatureEncoder` | Fourier feature input encoding layer |
| `TransformerFlowNet` | Transformer-based velocity field network |
| `TransformerConcentrationNet` | Transformer-based concentration network |
| `create_flow_net(...)` | Factory for flow network (MLP or Transformer) |
| `create_concentration_net(...)` | Factory for concentration network (MLP or Transformer) |

### FEM / VEM (`model.fem`)

#### VEM Core (`vem_core.py`)

| Symbol | Description |
|--------|-------------|
| `MeshData` | 2D polygon mesh: node, elem, edge, centroids, areas, diameters, topology |
| `MeshData3D` | 3D polyhedral mesh: node, elem, face, volumes, face normals, tangents |
| `make_quad_mesh(nx, ny, L)` | Build structured quadrilateral mesh |
| `make_hex_mesh(nx, ny, nz, L)` | Build structured hexahedral mesh (3D) |
| `build_mesh_data(node, elem)` | Build full edge topology for 2D mesh |
| `build_mesh_data_3d(node, elem)` | Build full face topology for 3D mesh |
| `polygon_area_centroid(poly)` | Compute polygon area and centroid |
| `polygon_diameter(poly)` | Max vertex-vertex distance |
| `integral_polygon(f, poly)` | Integrate f over polygon (centroid triangulation) |
| `integral_polyhedron(f, verts, faces)` | Integrate f over polyhedron |
| `integral_face(f, verts)` | Integrate f over a polygonal face |
| `tri_quad_rule_degree5()` | Dunavant 7-point quadrature on reference triangle |
| `tet_quad_rule_degree3()` | 5-point quadrature on reference tetrahedron |
| `cross2d(a, b)` | 2D cross product aₓbᵧ − aᵧbₓ |
| `cross3d(a, b)` | 3D cross product |
| `triple_product(a, b, c)` | Scalar triple product a·(b×c) |
| `polygon_face_normal_area(verts)` | Compute face normal and area (3D) |
| `face_local_coords(pts, center, t1, t2, hf)` | Map face points to local (ξ,η) coordinates |
| `polyhedron_volume_centroid(verts, faces)` | Volume and centroid of polyhedron |
| `polyhedron_diameter(verts)` | Max vertex-vertex distance in polyhedron |

#### mVEM Darcy Solver (`mvem_solver.py`)

| Symbol | Description |
|--------|-------------|
| `ProblemData` | Problem specification: K_fun, K_inv_fun, div_u, g_f, boundary_flux, c_*, phi, d_m, L, mu_resident, mu_injected, concentration_sampler, point_source_strengths |
| `DarcyResult` | Darcy solution: uh (velocity DOFs), ph (pressure), info dict |
| `DarcyResult3D` | 3D Darcy solution |
| `solve_darcy_mixed_vem(mesh, pde)` | Assemble and solve 2D mVEM Darcy |
| `solve_darcy_mixed_vem_3d(mesh, pde)` | Assemble and solve 3D mVEM Darcy |
| `projected_velocity_at_cell_centers(result)` | Recover u at element centroids (2D) |
| `projected_velocity_at_cell_centers_3d(result)` | Recover u at element centroids (3D) |
| `cell_center_sampler(mesh, values)` | Build velocity interpolator from cell centers |
| `cell_center_sampler_3d(mesh, values)` | Build 3D velocity interpolator |
| `departure_points_rk4(points, vel, dt, phi, L)` | RK4 backward characteristic tracing |
| `departure_points_rk4_3d(points, vel, dt, phi, L)` | RK4 backward tracing (3D) |
| `channel_permeability_scalar(pts, perm_sampler)` | Sinuous high-K channel benchmark |
| `viscosity_from_concentration(c, μr, μi)` | Quarter-power viscosity mixing rule |
| `find_cell_containing_point(mesh, point)` | Locate cell containing a point |
| `make_perlin_like_field_sampler(...)` | Build Perlin-like random permeability field |
| `mh_eval_factory(K, xK, yK, hK)` | Velocity polynomial basis m̂(x) |
| `mh_eval_factory_3d(K, xK, yK, zK, hK)` | Velocity polynomial basis (3D) |
| `scaled_m_eval(points, xK, yK, hK)` | Scaled monomials [x̂, ŷ, x̂², x̂ŷ, ŷ²] |
| `scaled_m_eval_3d(points, xK, yK, zK, hK)` | Scaled monomials (3D, 9 functions) |

#### VEM Concentration (`vem_concentration.py`)

| Symbol | Description |
|--------|-------------|
| `ScalarVEM` | Container: mesh, mass matrix M, stiffness matrix K |
| `ScalarVEM3D` | 3D scalar VEM container |
| `assemble_scalar_vem(mesh, diffusion)` | Assemble M (lumped) and K (VEM stiffness) |
| `assemble_scalar_vem_3d(mesh, diffusion)` | 3D assembly |
| `nodal_interpolator(node, values)` | Linear interpolation with nearest-neighbour fallback |
| `nodal_interpolator_3d(node, values)` | 3D nodal interpolator |
| `assemble_scalar_load(mesh, source)` | Vertex-lumped load vector |
| `assemble_scalar_load_3d(mesh, source)` | 3D load vector |
| `solve_transport_characteristic_vem(mesh, pde, darcy, ...)` | Full transport solver with viscosity coupling, point sources, frame output |
| `solve_transport_characteristic_vem_3d(mesh, pde, darcy, ...)` | 3D transport solver |
| `left_boundary_nodes(mesh, L)` | Identify nodes on x=0 |
| `left_boundary_nodes_3d(mesh, L)` | Identify nodes on x=0 (3D) |
| `darcy_errors(mesh, pde, result, ...)` | Compute u and p L² errors |
| `concentration_error(mesh, scalar, C, C_exact)` | Compute C L² and L∞ errors |

#### Other FEM Solvers

| Symbol | Description |
|--------|-------------|
| `FEMSolver` | Bilinear Q1 FEM diffusion solver |
| `FEMMatrixAssembler` | FEM mass/stiffness/advection matrix assembly |
| `HybridSolver` | NCM neural net + FEM operator splitting |
| `DarcyFDMFlowSolver` | FDM 5-point stencil Darcy solver |
| `solve_darcy_fdm(...)` | Function-based FDM Darcy solver |
| `VEMDarcySolver` | FEALPy-based VEM Darcy (optional) |
| `VEMDiffusionSolver` | FEALPy-based VEM diffusion (optional) |
| `vem_grid_to_dof_values(...)` | FEALPy: grid → DOF conversion |
| `vem_dof_to_grid_values(...)` | FEALPy: DOF → grid conversion |

### Visualization (`model.visualization`)

| Symbol | Description |
|--------|-------------|
| `plot_results(X, Y, exact, pred, error)` | Side-by-side comparison plot |
| `plot_error_analysis(X, Y, exact, pred, metrics)` | Error analysis with metrics overlay |
| `plot_velocity_field(X, Y, u, v)` | Velocity quiver + streamlines |
| `plot_convergence_history(...)` | Convergence rate plot |
| `plot_multiple_solutions(X, Y, solutions)` | Overlay multiple solutions |
| `plot_permeability_velocity(mesh, pde, darcy, out)` | Permeability tripcolor + velocity quiver + channel line |
| `plot_concentration_frame(mesh, C, t, step, out, pde)` | Single concentration tripcolor frame |
| `create_animation(X, Y, frames, dt)` | Time-evolution animation |
| `create_characteristic_animation(...)` | Characteristic path animation |
| `create_error_animation(...)` | Error evolution animation |

### Utilities (`model.utils`)

| Symbol | Description |
|--------|-------------|
| `Config` | Complete simulation configuration dataclass |
| `SimulationConfig` | Alternative configuration |
| `GridConfig` | Grid-specific configuration |
| `NeuralNetworkConfig` | Neural network configuration |
| `FEMConfig` | FEM configuration |
| `AdaptiveSampler` | 3-stage adaptive point sampling |
| `MultiScaleSampler` | Multi-scale sampling strategy |
| `ErrorGuidedSampler` | Error-guided adaptive sampling |
| `compute_error_metrics(pred, exact)` | L2, Linf, relative L2 errors |
| `save_results(data, output_dir)` | Save results to disk |
| `print_error_report(...)` | Pretty-print error summary |
| `get_device()` | GPU/CPU device detection |

---

## Extending the Library

To add new functionality:

1. Create a new module file in the appropriate subpackage
2. Add classes/functions following existing patterns (type hints, docstrings)
3. Export from the subpackage's `__init__.py`
4. Export from `model/__init__.py` if it is public API
5. Add a runnable example in `model/examples/`
6. Update this README

---

## License

This library is provided for research and educational purposes.
