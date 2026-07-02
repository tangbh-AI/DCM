"""Quick smoke test to verify the pipeline works."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import Config, run_simulation

cfg = Config()
cfg.N = 16
cfg.T_end = 0.01
cfg.dt = 0.01
cfg.model_type = "elm"
cfg.sync_enabled = True
cfg.use_rk4 = True
cfg.vis_every = 1000
cfg.error_every = 1000
cfg.output_dir = "outputs/_smoke_test"
cfg.compare_reference = True
cfg.save_figures = False

print("Starting smoke test (N=16, T=0.01, 1 step)...")
result = run_simulation(cfg)
print("Smoke test PASSED!")
print(f"Wall time: {result['wall_time']:.2f}s")
if result["final_metrics"]:
    m = result["final_metrics"]
    print(f"L2 error: {m['l2']:.4e}")
    print(f"Relative L2: {m['rel_l2']:.4e}")
    print(f"Linf error: {m['linf']:.4e}")
