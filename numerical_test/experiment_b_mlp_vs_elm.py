"""
Experiment B: MLP vs ELM Neural Representation (Paper §4.4.B)

Compares two neural network realizations for the DCM concentration field:
  1. ELM (Extreme Learning Machine): hidden_dim=2048, ridge regression
  2. MLP (Multilayer Perceptron): width=128, depth=4, Adam optimizer

Variable under test: model_type  (elm vs mlp)
All other parameters = consistent within this experiment.

NOTE: Reduced to N=64, T=0.5 because MLP training at N=128 would take
~16 h.  The comparison between ELM and MLP is still valid since both
configs share identical N, T, dt, sync, and RK4 settings.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import baseline_config, run_simulation, check_completed

# Reduced-scale base for ELM/MLP comparison (MLP too slow at N=128)
_B_SHARED = dict(N=64, T_end=0.5, vis_every=250, error_every=10)


SUMMARY_PATH = "outputs/experiment_b_summary.json"
EXPECTED_KEYS = ["elm", "mlp"]


def main():
    if check_completed(SUMMARY_PATH, EXPECTED_KEYS):
        print("[SKIP] Experiment B already completed.")
        return None

    results = {}
    os.makedirs("outputs", exist_ok=True)

    # --- Config B1: ELM (reduced scale, only model_type differs from B2) ---
    print("\n" + "=" * 80)
    print("EXPERIMENT B1: ELM Representation")
    print("=" * 80)

    cfg_elm = baseline_config(model_type="elm", output_dir="outputs/exp_b_elm", **_B_SHARED)
    res_elm = run_simulation(cfg_elm)
    results["elm"] = _extract_summary(res_elm)
    print(f"\nELM complete. Wall time: {res_elm['wall_time']:.2f}s")

    # --- Config B2: MLP (same as B1 except model_type and MLP settings) ---
    print("\n" + "=" * 80)
    print("EXPERIMENT B2: MLP Representation")
    print("=" * 80)

    cfg_mlp = baseline_config(model_type="mlp", output_dir="outputs/exp_b_mlp", **_B_SHARED)
    cfg_mlp.mlp_hidden_width = 128
    cfg_mlp.mlp_depth = 4
    cfg_mlp.mlp_lr = 5e-4
    cfg_mlp.mlp_epochs_init = 20000
    cfg_mlp.mlp_epochs_adv = 10000
    cfg_mlp.mlp_epochs_sync = 400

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
