# Numerical Test Progress Tracking

> **Paper Section**: §4.4 Ablation Studies  
> **Created**: 2026-07-02  
> **Conda Environment**: `fealpy`  
> **Based on**: `deep_characteristic_method_fem/dcm_mvem_vem_elm.py`

---

## Status Overview

| Experiment | Status | Started | Completed | Key Result |
|------------|--------|---------|-----------|------------|
| A: Sync on/off | 🔄 Running | 2026-07-02 | - | N=128, T=1.0, 1000 steps |
| B: MLP vs ELM | ⏳ Pending | - | - | - |
| C: RK4 vs Euler | ⏳ Pending | - | - | - |
| D: Mesh/time-step sensitivity | ⏳ Pending | - | - | - |

---

## File Structure

```
numerical_test/
├── PROGRESS.md                  # This file
├── common.py                    # Shared code (solvers, networks, config)
├── experiment_a_sync.py         # Experiment A: Sync on/off
├── experiment_b_mlp_vs_elm.py   # Experiment B: MLP vs ELM
├── experiment_c_rk4_vs_euler.py # Experiment C: RK4 vs Euler
├── experiment_d_sensitivity.py  # Experiment D: Sensitivity analysis  
├── run_all.py                   # Master runner (with --exp flag)
└── outputs/
    ├── exp_a_sync_on/           # A1: sync=enabled
    ├── exp_a_sync_off/          # A2: sync=disabled
    ├── exp_b_elm/               # B1: ELM representation
    ├── exp_b_mlp/               # B2: MLP representation
    ├── exp_c_rk4/               # C1: RK4 characteristics
    ├── exp_c_euler/             # C2: First-order Euler
    ├── exp_d_N64/               # D1: N=64 coarser mesh
    ├── exp_d_N128/              # D2: N=128 baseline mesh
    ├── exp_d_N256/              # D3: N=256 finer mesh
    ├── exp_d_dt5e3/             # D4: dt=5e-3 larger step
    └── exp_d_reduced/           # D5: Reduced MLP epochs
```

---

## Experiment Configurations

### A: Neural Synchronization On/Off
- **sync=on**: Baseline (DCM with synchronization)
- **sync=off**: Skip the sync step after diffusion correction
- Fixed: N=128, dt=1e-3, ELM, RK4, T=1.0

### B: MLP vs ELM Representation
- **ELM**: hidden_dim=2048, ridge regression
- **MLP**: width=128, depth=4, Adam optimizer (6e4/2.5e4/800 epochs)
- Fixed: N=64, dt=1e-3, sync=on, RK4, T=0.5 (reduced for speed)

### C: RK4 vs First-Order Characteristic Tracing
- **RK4**: 4th-order Runge-Kutta departure points
- **Euler**: First-order Euler approximation
- Fixed: N=128, dt=1e-3, ELM, sync=on, T=1.0

### D: Mesh and Time-Step Sensitivity
- **N=64**: Coarser mesh (ELM, dt=1e-3, T=1.0)
- **N=128**: Baseline mesh (ELM, dt=1e-3, T=1.0)
- **N=256**: Finer mesh (ELM, dt=1e-3, T=1.0)
- **dt=5e-3**: Larger time step (ELM, N=128, T=1.0)
- **Reduced training**: Fewer MLP epochs (MLP, N=64, T=0.5)

---

## Running Instructions

```bash
conda activate fealpy
cd D:/code/dcm/DCM/numerical_test

# Run all experiments (can take hours)
python run_all.py

# Or run individual experiments
python run_all.py --exp A    # Only sync on/off
python run_all.py --exp B    # Only MLP vs ELM
python run_all.py --exp C    # Only RK4 vs Euler
python run_all.py --exp D    # Only sensitivity

# Or run experiment scripts directly
python experiment_a_sync.py
python experiment_b_mlp_vs_elm.py
python experiment_c_rk4_vs_euler.py
python experiment_d_sensitivity.py
```

---

## Environment Variables

Override any Config parameter via environment variables:
```bash
export DCM_N=64                    # Change mesh size
export DCM_DT=0.005                # Change time step
export DCM_TEND=0.5                # Change final time
export DCM_MODEL_TYPE=mlp          # Switch to MLP
export DCM_SYNC_ENABLED=0          # Disable sync
export DCM_USE_RK4=0               # Use Euler
export DCM_OUTPUT_DIR=outputs/test # Change output directory
```

---

## Session Log

### 2026-07-02 (Session 1)
- Created directory structure: `numerical_test/`
- Created `common.py` with shared infrastructure (Config, solvers, ELMNet, MLPNet, NeuralModel)
- Created `experiment_a_sync.py` — sync on/off comparison
- Created `experiment_b_mlp_vs_elm.py` — ELM vs MLP comparison
- Created `experiment_c_rk4_vs_euler.py` — RK4 vs Euler comparison
- Created `experiment_d_sensitivity.py` — mesh/dt/epochs sensitivity
- Created `run_all.py` — master runner with selective execution
- Pending: syntax verification and test run
- TBD...

---
