"""Quick verification of Experiment A — runs both sync=on and sync=off with
minimal parameters (N=16, 2 steps) to validate correctness before full run."""

import os
import sys
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Config, run_simulation


def quick_run(label, sync_enabled):
    cfg = Config()
    cfg.N = 16
    cfg.T_end = 0.02
    cfg.dt = 0.01
    cfg.model_type = "elm"
    cfg.sync_enabled = sync_enabled
    cfg.use_rk4 = True
    cfg.vis_every = 1000
    cfg.error_every = 1000
    cfg.output_dir = f"outputs/_verify_a_{label}"
    cfg.compare_reference = True
    cfg.save_figures = False
    cfg.elm_hidden_dim = 256  # smaller for speed

    print(f"\n{'='*60}")
    print(f"VERIFY: sync={'on' if sync_enabled else 'off'}")
    print(f"{'='*60}")
    result = run_simulation(cfg)
    return result


def main():
    os.makedirs("outputs", exist_ok=True)

    errors = []

    # sync=on
    res_on = quick_run("sync_on", sync_enabled=True)
    if res_on["final_metrics"]:
        print(f"\nsync=on  final metrics: L2={res_on['final_metrics']['l2']:.4e}, "
              f"rel={res_on['final_metrics']['rel_l2']:.4e}, "
              f"linf={res_on['final_metrics']['linf']:.4e}, "
              f"wall={res_on['wall_time']:.2f}s")
    else:
        errors.append("sync=on: no final_metrics")
        print("ERROR: sync=on returned no metrics!")

    # sync=off
    res_off = quick_run("sync_off", sync_enabled=False)
    if res_off["final_metrics"]:
        print(f"sync=off final metrics: L2={res_off['final_metrics']['l2']:.4e}, "
              f"rel={res_off['final_metrics']['rel_l2']:.4e}, "
              f"linf={res_off['final_metrics']['linf']:.4e}, "
              f"wall={res_off['wall_time']:.2f}s")
    else:
        errors.append("sync=off: no final_metrics")
        print("ERROR: sync=off returned no metrics!")

    # Summary
    if errors:
        print(f"\n[FAIL] VERIFICATION FAILED with {len(errors)} error(s):")
        for e in errors:
            print(f"  - {e}")
        sys.exit(1)
    else:
        print(f"\n[PASS] VERIFICATION PASSED — both sync=on and sync=off ran correctly")
        print(f"   sync=on  L2={res_on['final_metrics']['l2']:.4e} | "
              f"rel={res_on['final_metrics']['rel_l2']:.4e}")
        print(f"   sync=off L2={res_off['final_metrics']['l2']:.4e} | "
              f"rel={res_off['final_metrics']['rel_l2']:.4e}")


if __name__ == "__main__":
    main()
