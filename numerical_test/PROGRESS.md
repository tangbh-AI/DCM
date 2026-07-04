# Numerical Test Progress Tracking

> **Paper Section**: §4.4 Ablation Studies  
> **Created**: 2026-07-02  
> **Conda Environment**: `fealpy`  
> **Based on**: `deep_characteristic_method_fem/dcm_mvem_vem_elm.py`

---

## Canonical Baseline

All experiments derive from a shared baseline via `baseline_config()`:

| Parameter | Value |
|-----------|-------|
| N | 128 |
| T_end | 1.0 |
| dt | 1e-3 |
| model_type | elm |
| elm_hidden_dim | 2048 |
| sync_enabled | True |
| use_rk4 | True |

Each experiment varies **only** the variable under test. Within each experiment, all other parameters = baseline.

> ⚡ **PARDISO (Intel MKL)** is used as the sparse solver (`_spsolve`), giving 16x speedup vs SuperLU at N=128.

## Status Overview

| Experiment | Status | Started | Completed | Key Result |
|------------|--------|---------|-----------|------------|
| A: Sync on/off | ✅ Verified | 2026-07-02 | 2026-07-04 | Bugs fixed, ready to run |
| B: MLP vs ELM | ✅ Verified | 2026-07-04 | 2026-07-04 | Reduced N=64,T=0.5; ready |
| C: RK4 vs Euler | ✅ Verified | 2026-07-04 | 2026-07-04 | Ready to run |
| D: Sensitivity | ✅ Verified | 2026-07-04 | 2026-07-04 | D5 T_end bug fixed; ready |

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
- **Variable**: `sync_enabled` (True / False)
- **Fixed**: N=128, dt=1e-3, T=1.0, ELM, RK4 (= baseline)

### B: MLP vs ELM Representation
- **Variable**: `model_type` (elm / mlp)
- **Fixed**: N=64, dt=1e-3, T=0.5, sync=on, RK4
- **Note**: Reduced N,T because MLP training is too slow at baseline scale.
  ELM vs MLP comparison is valid since both share identical N, T, dt.

### C: RK4 vs First-Order Characteristic Tracing
- **Variable**: `use_rk4` (True / False)
- **Fixed**: N=128, dt=1e-3, T=1.0, ELM, sync=on (= baseline)

### D: Mesh and Time-Step Sensitivity
- **D1 (N=64)**: Only N differs from baseline
- **D2 (N=128)**: Canonical baseline
- **D3 (N=256)**: Only N differs (high memory)
- **D4 (dt=5e-3)**: Only dt differs; vis/error intervals adjusted proportionally
- **D5 (reduced MLP)**: N=64, T=0.5, model=mlp; reduced epochs (5000/2000/200)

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
- Created `common.py` with shared infrastructure
- Created all 4 experiment scripts + `run_all.py`

### 2026-07-04 (Session 2)
- **Bug fixes:**
  - A2: T_end was 2.0 → fixed to 1.0 (baseline)
  - A2: vis_every was 50 → fixed to 500 (baseline)
  - D5: T_end was 1.0 → fixed to 0.5 (matches B_mlp scale)
- **Refactored with `baseline_config()`**: all experiments derive from one canonical
  baseline. Within each experiment ONLY the variable under test differs.
- **Integrated PARDISO (Intel MKL)**: 16x speedup vs SuperLU at N=128
- Verified all 4 experiments end-to-end with reduced parameters
- Ready for full-scale runs

---
