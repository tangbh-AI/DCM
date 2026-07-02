"""
Experiment A: Neural Synchronization On/Off (Paper §4.4.A)

Compares DCM with and without the neural synchronization step after the
VEM diffusion--source correction.

Fixed parameters:
  - N = 128, dt = 1e-3, T = 1.0
  - model_type = "elm" (ELM hidden_dim=2048)
  - use_rk4 = True

Two configurations:
  1. sync_enabled = True  (baseline)
  2. sync_enabled = False (no sync — the neural network drifts from VEM solution)

Resumption: if outputs/experiment_a_summary.json exists with valid data,
the entire experiment is skipped.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import Config, run_simulation, check_completed


SUMMARY_PATH = "outputs/experiment_a_summary.json"
EXPECTED_KEYS = ["sync_on", "sync_off"]


def main():
    if check_completed(SUMMARY_PATH, EXPECTED_KEYS):
        print("[SKIP] Experiment A already completed. Delete outputs/experiment_a_summary.json to re-run.")
        return None

    results = {}
    os.makedirs("outputs", exist_ok=True)

    # --- Config A1: Sync ON (baseline) ---
    print("\n" + "=" * 80)
    print("EXPERIMENT A1: Neural Synchronization ON (baseline)")
    print("=" * 80)

    cfg_sync_on = Config()
    cfg_sync_on.N = 128
    cfg_sync_on.T_end = 1.0
    cfg_sync_on.dt = 1e-3
    cfg_sync_on.model_type = "elm"
    cfg_sync_on.sync_enabled = True
    cfg_sync_on.use_rk4 = True
    cfg_sync_on.vis_every = 500
    cfg_sync_on.error_every = 20
    cfg_sync_on.output_dir = "outputs/exp_a_sync_on"
    cfg_sync_on.compare_reference = True
    cfg_sync_on.save_figures = True
    cfg_sync_on.make_interactive_plots = False

    res_on = run_simulation(cfg_sync_on)
    results["sync_on"] = _extract_summary(res_on)
    print(f"\nSync ON complete. Wall time: {res_on['wall_time']:.2f}s")

    # --- Config A2: Sync OFF ---
    print("\n" + "=" * 80)
    print("EXPERIMENT A2: Neural Synchronization OFF")
    print("=" * 80)

    cfg_sync_off = Config()
    cfg_sync_off.N = 128
    cfg_sync_off.T_end = 2.0
    cfg_sync_off.dt = 1e-3
    cfg_sync_off.model_type = "elm"
    cfg_sync_off.sync_enabled = False  # <-- KEY: no synchronization
    cfg_sync_off.use_rk4 = True
    cfg_sync_off.vis_every = 50
    cfg_sync_off.error_every = 20
    cfg_sync_off.output_dir = "outputs/exp_a_sync_off"
    cfg_sync_off.compare_reference = True
    cfg_sync_off.save_figures = True
    cfg_sync_off.make_interactive_plots = False

    res_off = run_simulation(cfg_sync_off)
    results["sync_off"] = _extract_summary(res_off)
    print(f"\nSync OFF complete. Wall time: {res_off['wall_time']:.2f}s")

    # --- Summary ---
    _print_summary(results)
    _save_summary(results, SUMMARY_PATH)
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


def _print_summary(results):
    print("\n" + "=" * 80)
    print("EXPERIMENT A SUMMARY: Neural Synchronization On/Off")
    print("=" * 80)
    for label, r in results.items():
        print(f"\n{label}:")
        for k, v in r.items():
            if isinstance(v, float):
                print(f"  {k}: {v:.6e}" if abs(v) < 0.1 else f"  {k}: {v:.4f}")
            else:
                print(f"  {k}: {v}")


def _save_summary(results, path):
    with open(path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nSummary saved to {path}")


if __name__ == "__main__":
    main()
