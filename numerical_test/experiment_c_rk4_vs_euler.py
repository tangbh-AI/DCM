"""
Experiment C: RK4 vs First-Order Characteristic Tracing (Paper §4.4.C)

Compares characteristic integration accuracy:
  1. RK4: 4th-order Runge-Kutta departure point computation
  2. Euler: first-order Euler approximation X_i^n ≈ x_i - dt * b(x_i)

Fixed parameters:
  - N = 128, dt = 1e-3, T = 1.0
  - model_type = "elm", sync_enabled = True

Resumption: if outputs/experiment_c_summary.json exists with valid data, skip.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import Config, run_simulation, check_completed


SUMMARY_PATH = "outputs/experiment_c_summary.json"
EXPECTED_KEYS = ["rk4", "euler"]


def main():
    if check_completed(SUMMARY_PATH, EXPECTED_KEYS):
        print("[SKIP] Experiment C already completed.")
        return None

    results = {}
    os.makedirs("outputs", exist_ok=True)

    # --- Config C1: RK4 (baseline) ---
    print("\n" + "=" * 80)
    print("EXPERIMENT C1: RK4 Characteristic Tracing (baseline)")
    print("=" * 80)

    cfg_rk4 = Config()
    cfg_rk4.N = 128
    cfg_rk4.T_end = 1.0
    cfg_rk4.dt = 1e-3
    cfg_rk4.model_type = "elm"
    cfg_rk4.sync_enabled = True
    cfg_rk4.use_rk4 = True
    cfg_rk4.vis_every = 500
    cfg_rk4.error_every = 20
    cfg_rk4.output_dir = "outputs/exp_c_rk4"
    cfg_rk4.compare_reference = True
    cfg_rk4.save_figures = True

    res_rk4 = run_simulation(cfg_rk4)
    results["rk4"] = _extract_summary(res_rk4)
    print(f"\nRK4 complete. Wall time: {res_rk4['wall_time']:.2f}s")

    # --- Config C2: First-order Euler ---
    print("\n" + "=" * 80)
    print("EXPERIMENT C2: First-Order Euler Characteristic Tracing")
    print("=" * 80)

    cfg_euler = Config()
    cfg_euler.N = 128
    cfg_euler.T_end = 1.0
    cfg_euler.dt = 1e-3
    cfg_euler.model_type = "elm"
    cfg_euler.sync_enabled = True
    cfg_euler.use_rk4 = False  # <-- KEY: first-order Euler
    cfg_euler.vis_every = 500
    cfg_euler.error_every = 20
    cfg_euler.output_dir = "outputs/exp_c_euler"
    cfg_euler.compare_reference = True
    cfg_euler.save_figures = True

    res_euler = run_simulation(cfg_euler)
    results["euler"] = _extract_summary(res_euler)
    print(f"\nEuler complete. Wall time: {res_euler['wall_time']:.2f}s")

    _print_and_save(results, "EXPERIMENT C SUMMARY: RK4 vs First-Order Characteristic Tracing",
                    SUMMARY_PATH)
    return results


def _extract_summary(res):
    m = res["final_metrics"]
    return {
        "l2": m["l2"] if m else None,
        "rel_l2": m["rel_l2"] if m else None,
        "linf": m["linf"] if m else None,
        "rms": m["rms"] if m else None,
        "mass_abs_err": m["mass_abs_err"] if m else None,
        "mass_rel_err": m["mass_rel_err"] if m else None,
        "wall_time": res["wall_time"],
        "training_time": sum(d["time"] for d in res["training_times"]),
    }


def _print_and_save(results, title, path):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    for label, r in results.items():
        print(f"\n{label}:")
        for k, v in r.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6e}" if abs(v) < 0.1 else f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSummary saved to {path}")


if __name__ == "__main__":
    main()
