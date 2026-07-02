"""
Experiment B: MLP vs ELM Neural Representation (Paper §4.4.B)

Compares two neural network realizations for the DCM concentration field:
  1. ELM (Extreme Learning Machine): hidden_dim=2048, ridge regression
  2. MLP (Multilayer Perceptron): width=128, depth=4, Adam optimizer

Fixed parameters:
  - N = 64, dt = 1e-3, T = 0.5 (reduced for quicker comparison)
  - sync_enabled = True, use_rk4 = True

Resumption: if outputs/experiment_b_summary.json exists with valid data, skip.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import Config, run_simulation, check_completed


SUMMARY_PATH = "outputs/experiment_b_summary.json"
EXPECTED_KEYS = ["elm", "mlp"]


def main():
    if check_completed(SUMMARY_PATH, EXPECTED_KEYS):
        print("[SKIP] Experiment B already completed.")
        return None

    results = {}
    os.makedirs("outputs", exist_ok=True)

    # --- Config B1: ELM ---
    print("\n" + "=" * 80)
    print("EXPERIMENT B1: ELM Representation")
    print("=" * 80)

    cfg_elm = Config()
    cfg_elm.N = 64
    cfg_elm.T_end = 0.5
    cfg_elm.dt = 1e-3
    cfg_elm.model_type = "elm"
    cfg_elm.sync_enabled = True
    cfg_elm.use_rk4 = True
    cfg_elm.vis_every = 250
    cfg_elm.error_every = 10
    cfg_elm.output_dir = "outputs/exp_b_elm"
    cfg_elm.compare_reference = True
    cfg_elm.save_figures = True

    res_elm = run_simulation(cfg_elm)
    results["elm"] = _extract_summary(res_elm)
    print(f"\nELM complete. Wall time: {res_elm['wall_time']:.2f}s")

    # --- Config B2: MLP ---
    print("\n" + "=" * 80)
    print("EXPERIMENT B2: MLP Representation")
    print("=" * 80)

    cfg_mlp = Config()
    cfg_mlp.N = 64
    cfg_mlp.T_end = 0.5
    cfg_mlp.dt = 1e-3
    cfg_mlp.model_type = "mlp"
    cfg_mlp.sync_enabled = True
    cfg_mlp.use_rk4 = True
    cfg_mlp.mlp_hidden_width = 128
    cfg_mlp.mlp_depth = 4
    cfg_mlp.mlp_lr = 5e-4
    cfg_mlp.mlp_epochs_init = 20000
    cfg_mlp.mlp_epochs_adv = 10000
    cfg_mlp.mlp_epochs_sync = 400
    cfg_mlp.vis_every = 250
    cfg_mlp.error_every = 10
    cfg_mlp.output_dir = "outputs/exp_b_mlp"
    cfg_mlp.compare_reference = True
    cfg_mlp.save_figures = True

    res_mlp = run_simulation(cfg_mlp)
    results["mlp"] = _extract_summary(res_mlp)
    print(f"\nMLP complete. Wall time: {res_mlp['wall_time']:.2f}s")

    _print_and_save(results, "EXPERIMENT B SUMMARY: MLP vs ELM Representation", SUMMARY_PATH)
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
