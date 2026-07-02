"""Quick verification of Experiments B, C, D — minimal parameters to catch bugs."""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Config, run_simulation

PASSED = []
FAILED = []


def verify(name, **overrides):
    """Run a minimal config and check it completes without error."""
    cfg = Config()
    # Ultra-minimal defaults for speed
    cfg.N = 16
    cfg.T_end = 0.02
    cfg.dt = 0.01
    cfg.model_type = "elm"
    cfg.sync_enabled = True
    cfg.use_rk4 = True
    cfg.vis_every = 1000
    cfg.error_every = 1000
    cfg.compare_reference = True
    cfg.save_figures = False
    cfg.elm_hidden_dim = 256

    # MLP defaults (if used)
    cfg.mlp_epochs_init = 50
    cfg.mlp_epochs_adv = 30
    cfg.mlp_epochs_sync = 10

    # Apply overrides
    for k, v in overrides.items():
        setattr(cfg, k, v)

    cfg.output_dir = f"outputs/_verify_{name}"

    print(f"\n{'='*60}")
    print(f"VERIFY {name}: {overrides}")
    print(f"{'='*60}")

    try:
        res = run_simulation(cfg)
        if res.get("final_metrics") is None:
            raise RuntimeError("No final_metrics returned")
        m = res["final_metrics"]
        print(f"  [OK] L2={m['l2']:.4e} rel={m['rel_l2']:.4e} linf={m['linf']:.4e} wall={res['wall_time']:.2f}s")
        PASSED.append(name)
        return res
    except Exception as e:
        print(f"  [FAIL] {e}")
        import traceback
        traceback.print_exc()
        FAILED.append((name, str(e)))
        return None


def main():
    os.makedirs("outputs", exist_ok=True)

    # ============================================================
    # Experiment B: MLP vs ELM
    # ============================================================
    print("\n" + "#" * 60)
    print("# B: MLP vs ELM Representation")
    print("#" * 60)

    verify("B_elm", model_type="elm", sync_enabled=True, use_rk4=True)
    verify("B_mlp", model_type="mlp", sync_enabled=True, use_rk4=True,
           mlp_epochs_init=50, mlp_epochs_adv=30, mlp_epochs_sync=10)

    # ============================================================
    # Experiment C: RK4 vs Euler
    # ============================================================
    print("\n" + "#" * 60)
    print("# C: RK4 vs First-Order Euler Characteristic Tracing")
    print("#" * 60)

    verify("C_rk4", use_rk4=True)
    verify("C_euler", use_rk4=False)

    # ============================================================
    # Experiment D: Sensitivity
    # ============================================================
    print("\n" + "#" * 60)
    print("# D: Mesh and Time-Step Sensitivity")
    print("#" * 60)

    verify("D_N64", N=64)
    verify("D_N128", N=128)
    # skip N=256 (too heavy for quick check, just trust the pattern)
    verify("D_dt5e3", N=64, dt=5e-3, T_end=0.02)
    verify("D_reduced_mlp", model_type="mlp", N=32,
           mlp_epochs_init=30, mlp_epochs_adv=20, mlp_epochs_sync=5,
           T_end=0.01, dt=0.01)

    # ============================================================
    # Summary
    # ============================================================
    print("\n" + "=" * 60)
    print("VERIFICATION SUMMARY")
    print("=" * 60)

    all_ok = True
    for name in PASSED:
        print(f"  [PASS] {name}")
    for name, err in FAILED:
        print(f"  [FAIL] {name}: {err}")
        all_ok = False

    print(f"\n{len(PASSED)}/{len(PASSED)+len(FAILED)} checks passed")
    if all_ok:
        print("ALL EXPERIMENTS VERIFIED — ready for full-scale run.")
    else:
        print("SOME CHECKS FAILED — review errors above.")
        sys.exit(1)


if __name__ == "__main__":
    main()
