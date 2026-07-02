"""
Master runner for all DCM ablation experiments (Paper §4.4).

Usage:
    python run_all.py              # Run all experiments
    python run_all.py --exp A      # Run only experiment A
    python run_all.py --exp B      # Run only experiment B
    python run_all.py --exp C      # Run only experiment C
    python run_all.py --exp D      # Run only experiment D

Results are saved to outputs/ directory with JSON summaries for each experiment.
"""

import os
import sys
import json
import argparse
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def update_progress(experiment: str, status: str, result: dict = None):
    """Update PROGRESS.md with the latest experiment status."""
    progress_path = os.path.join(os.path.dirname(__file__), "PROGRESS.md")

    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    log_entry = f"\n### {now}\n- **{experiment}**: {status}\n"
    if result:
        if result.get("final_metrics"):
            m = result["final_metrics"]
            log_entry += f"  - L2 error: {m['l2']:.4e}\n"
            log_entry += f"  - Relative L2: {m['rel_l2']:.4e}\n"
            log_entry += f"  - Linf error: {m['linf']:.4e}\n"
        log_entry += f"  - Wall time: {result.get('wall_time', 'N/A'):.2f}s\n" if isinstance(result.get('wall_time'), (int, float)) else f"  - Wall time: {result.get('wall_time', 'N/A')}\n"

    if os.path.exists(progress_path):
        with open(progress_path, "a", encoding="utf-8") as f:
            f.write(log_entry)
    print(f"Progress updated: {experiment} -> {status}")


def run_experiment_a():
    from experiment_a_sync import main
    return main()


def run_experiment_b():
    from experiment_b_mlp_vs_elm import main
    return main()


def run_experiment_c():
    from experiment_c_rk4_vs_euler import main
    return main()


def run_experiment_d():
    from experiment_d_sensitivity import main
    return main()


def main():
    parser = argparse.ArgumentParser(description="Run DCM ablation experiments")
    parser.add_argument("--exp", type=str, default="all",
                        choices=["all", "A", "B", "C", "D"],
                        help="Which experiment to run (default: all)")
    args = parser.parse_args()

    os.makedirs("outputs", exist_ok=True)

    experiments = {
        "A": ("Neural Synchronization On/Off", run_experiment_a),
        "B": ("MLP vs ELM Representation", run_experiment_b),
        "C": ("RK4 vs First-Order Characteristic Tracing", run_experiment_c),
        "D": ("Mesh and Time-Step Sensitivity", run_experiment_d),
    }

    if args.exp == "all":
        to_run = experiments
    else:
        to_run = {args.exp: experiments[args.exp]}

    all_results = {}

    for key, (desc, func) in to_run.items():
        print("\n" + "#" * 80)
        print(f"# Experiment {key}: {desc}")
        print("#" * 80)

        try:
            update_progress(f"Exp {key}", "STARTED")
            result = func()
            all_results[key] = result
            update_progress(f"Exp {key}", "COMPLETED", result)
        except Exception as e:
            print(f"\nERROR in Experiment {key}: {e}")
            import traceback
            traceback.print_exc()
            update_progress(f"Exp {key}", f"FAILED: {e}")
            all_results[key] = {"error": str(e)}

    # Final summary
    print("\n" + "=" * 80)
    print("ALL EXPERIMENTS COMPLETE")
    print("=" * 80)
    for key, result in all_results.items():
        if "error" in result:
            print(f"  Experiment {key}: FAILED - {result['error']}")
        else:
            print(f"  Experiment {key}: OK")
            for sub_key, sub_result in result.items():
                m = sub_result.get("final_metrics")
                if m:
                    print(f"    {sub_key}: L2={m['l2']:.4e}, rel={m['rel_l2']:.4e}, "
                          f"linf={m['linf']:.4e}, time={sub_result['wall_time']:.1f}s")


if __name__ == "__main__":
    main()
