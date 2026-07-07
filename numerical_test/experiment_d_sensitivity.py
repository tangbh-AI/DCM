"""
Experiment D: Mesh and Time-Step Sensitivity (Paper §4.4.D)

Each sub-experiment varies ONE parameter from the canonical baseline.
  D1. Coarser mesh:  N = 64      (baseline: N=128)
  D2. Baseline mesh: N = 128     (canonical baseline)
  D3. Finer mesh:    N = 256     (high memory!)
  D4. Larger dt:     dt = 5e-3   (baseline: dt=1e-3)
  D5. Reduced MLP training epochs (N=64, T=0.5 — reduced scale)

All (except D5) use: model_type="elm", sync_enabled=True, use_rk4=True,
which are the baseline values.

Resumption: Each sub-experiment checks its own output directory for completion.
The summary JSON is saved incrementally after each sub-experiment finishes.
"""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import baseline_config, run_simulation


SUMMARY_PATH = "outputs/experiment_d_summary.json"


def _is_sub_completed(output_dir):
    """Check if a sub-experiment has finished by looking for error_history.csv."""
    return os.path.exists(os.path.join(output_dir, "error_history.csv"))


def main():
    results = _load_existing_results()
    os.makedirs("outputs", exist_ok=True)

    # --- D1: N=64 (only N differs from baseline) ---
    if "N64" not in results or not _is_sub_completed("outputs/exp_d_N64"):
        print("\n" + "=" * 80)
        print("EXPERIMENT D1: Coarser Mesh (N=64)")
        print("=" * 80)
        cfg = baseline_config(N=64, output_dir="outputs/exp_d_N64")
        res = run_simulation(cfg)
        results["N64"] = _extract(res)
        _save_incremental(results)
    else:
        print("[SKIP] D1 (N=64) already completed.")

    # --- D2: N=128 (canonical baseline) ---
    if "N128" not in results or not _is_sub_completed("outputs/exp_d_N128"):
        print("\n" + "=" * 80)
        print("EXPERIMENT D2: Baseline Mesh (N=128) — canonical baseline")
        print("=" * 80)
        cfg = baseline_config(output_dir="outputs/exp_d_N128")
        res = run_simulation(cfg)
        results["N128"] = _extract(res)
        _save_incremental(results)
    else:
        print("[SKIP] D2 (N=128) already completed.")

    # --- D3: N=256 (only N differs) ---
    if "N256" not in results or not _is_sub_completed("outputs/exp_d_N256"):
        print("\n" + "=" * 80)
        print("EXPERIMENT D3: Finer Mesh (N=256) — HIGH MEMORY")
        print("=" * 80)
        cfg = baseline_config(N=256, output_dir="outputs/exp_d_N256")
        res = run_simulation(cfg)
        results["N256"] = _extract(res)
        _save_incremental(results)
    else:
        print("[SKIP] D3 (N=256) already completed.")

    # --- D4: dt=5e-3 (only dt differs; proportionally fewer steps → adjusted vis/error) ---
    if "dt5e-3" not in results or not _is_sub_completed("outputs/exp_d_dt5e3"):
        print("\n" + "=" * 80)
        print("EXPERIMENT D4: Larger Time Step (dt=5e-3)")
        print("=" * 80)
        cfg = baseline_config(dt=5e-3, vis_every=100, error_every=4,
                              output_dir="outputs/exp_d_dt5e3")
        res = run_simulation(cfg)
        results["dt5e-3"] = _extract(res)
        _save_incremental(results)
    else:
        print("[SKIP] D4 (dt=5e-3) already completed.")

    # --- D5: Reduced MLP (reduced scale: N=64, T=0.5; only epochs differ from B_mlp) ---
    if "reduced_mlp" not in results or not _is_sub_completed("outputs/exp_d_reduced"):
        print("\n" + "=" * 80)
        print("EXPERIMENT D5: Reduced MLP Training Epochs")
        print("=" * 80)
        cfg = baseline_config(model_type="mlp", N=64, T_end=0.5,
                              vis_every=250, error_every=10,
                              output_dir="outputs/exp_d_reduced")
        cfg.mlp_hidden_width = 128
        cfg.mlp_depth = 4
        cfg.mlp_lr = 5e-4
        cfg.mlp_epochs_init = 30000
        cfg.mlp_epochs_adv = 10000
        cfg.mlp_epochs_sync = 200
        res = run_simulation(cfg)
        results["reduced_mlp"] = _extract(res)
        _save_incremental(results)
    else:
        print("[SKIP] D5 (reduced MLP) already completed.")

    _print_and_save(results, "EXPERIMENT D SUMMARY: Mesh and Time-Step Sensitivity", SUMMARY_PATH)
    return results


def _extract(res):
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


def _load_existing_results():
    if os.path.exists(SUMMARY_PATH):
        try:
            with open(SUMMARY_PATH, "r") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def _save_incremental(results):
    with open(SUMMARY_PATH, "w") as f:
        json.dump(results, f, indent=2)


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
