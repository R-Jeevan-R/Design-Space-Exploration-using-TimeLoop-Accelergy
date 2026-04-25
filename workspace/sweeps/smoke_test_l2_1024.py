"""Smoke test: run 6 configs with L2=1024KB to verify they complete successfully."""
import sys, random
sys.path.insert(0, "/home/workspace/sweeps")
import dse_sweep
from dse_sweep import build_configs, _run_config, DATAFLOWS, WORKLOAD_SETS, WORKSPACE

# Initialise module globals needed by _run_config (same as run_sweep does)
model = "llama3-8b"
dse_sweep._ACTIVE_WL_CONFIG = WORKLOAD_SETS[model]
dse_sweep._RESULTS_ROOT = WORKSPACE / "results" / f"dse_{model}"
dse_sweep._RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

all_configs = build_configs(DATAFLOWS)
l2_1024 = [c for c in all_configs if c["l2_bytes"] == 1024 * 1024]

random.seed(42)
selected = []
for df in DATAFLOWS:
    df_cfgs = [c for c in l2_1024 if c["dataflow"] == df]
    selected.extend(random.sample(df_cfgs, min(2, len(df_cfgs))))

print(f"Testing {len(selected)} configs with L2=1024KB:")
for c in selected:
    df, x, y, l1 = c["dataflow"], c["mesh_x"], c["mesh_y"], c["l1_B"]
    print(f"  {df} {x}x{y} L1={l1}B")
print()

results = []
for c in selected:
    df, x, y, l1 = c["dataflow"], c["mesh_x"], c["mesh_y"], c["l1_B"]
    print(f"--- Running {df} {x}x{y} L1={l1}B L2=1024KB ---", flush=True)
    r = _run_config(c)
    status = "OK" if r is not None else "FAIL"
    results.append((df, x, y, l1, status))
    print(f"  => {status}", flush=True)

print()
print("=== SMOKE TEST SUMMARY ===")
ok = sum(1 for *_, s in results if s == "OK")
for df, x, y, l1, s in results:
    print(f"  {df:4s} {x}x{y:2d} L1={l1:5d}B L2=1024KB : {s}")
print(f"\n{ok}/{len(results)} passed")
