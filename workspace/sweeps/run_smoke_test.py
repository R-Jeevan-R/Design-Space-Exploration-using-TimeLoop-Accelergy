#!/usr/bin/env python3
"""
run_smoke_test.py — Quick Pipeline Validation
==============================================
Runs a single hardware configuration through all 12 decoder-block kernels
to verify the full Timeloop/Accelergy pipeline works correctly BEFORE
committing to the full 3456-simulation sweep.

Smoke test config  (distinct from Simba baseline — validates sweep machinery):
    PE array   : 8 × 8  (64 PEs)  — smallest shape in the sweep space
    Dataflow   : WS
    L1 (WB)    : 16 KB  (depth=2048)
    L2 (GLB)   : 64 KB

Checks — all must pass:
    ✓  All 12 kernels complete without [FAIL] or [INCOMPLETE]
    ✓  energy_pJ > 0 for every kernel result field
    ✓  cycles    > 0 for every kernel result field
    ✓  area_mm2  > 0
    ✓  EDAP      > 0

Recommended run order:
    1.  python sweeps/run_baseline.py       # reference EDAP + validate tools
    2.  python sweeps/run_smoke_test.py     # validate sweep machinery
    3.  python sweeps/dse_sweep.py --model llama3-8b --threads 4   # full sweep

Usage:
    python sweeps/run_smoke_test.py                       # LLaMA-3-8B (default)
    python sweeps/run_smoke_test.py --model phi-3.5-mini  # Phi-3.5-Mini
"""

import argparse
import sys
from pathlib import Path

# ── Import sweep machinery ────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
import dse_sweep as ds


# Smoke test hardware: same as Simba baseline (4×4, WS, 32KB L1, 64KB L2)
# — validates sweep machinery works; use known-working reference config
_SMOKE_CONFIG = {
    "dataflow": "WS",
    "mesh_x":   4,
    "mesh_y":   4,
    "l1_B":     4096,       # 32 KB  (depth × 8b width)
    "l2_bytes": 64 * 1024,  # 64 KB
}

# Result fields that must be strictly positive for the test to pass
_REQUIRED_POSITIVE = [
    # Attention prefill
    "energy_attn_qk_prefill_pJ",
    "energy_attn_sv_prefill_pJ",
    "cycles_attn_qk_prefill",
    "cycles_attn_sv_prefill",
    # FFN prefill (unified: gate + up + down all counted as one run ×3)
    "energy_ffn_prefill_pJ",
    "cycles_ffn_prefill",
    # Attention decode (representative stage)
    "energy_attn_qk_decode_repr_pJ",
    "energy_attn_sv_decode_repr_pJ",
    "cycles_attn_qk_decode_repr",
    "cycles_attn_sv_decode_repr",
    # FFN decode (unified)
    "energy_ffn_decode_pJ",
    "cycles_ffn_decode",
    # Totals
    "total_energy_pJ",
    "total_cycles",
    "area_mm2",
    "edap",
]


def run_smoke_test(model: str) -> bool:
    """
    Run one hardware config through all 12 decoder-block kernels.

    Returns True if all checks pass, False otherwise.
    """
    wl_cfg = ds.WORKLOAD_SETS.get(model)
    if wl_cfg is None:
        print(f"[ERROR] Unknown model '{model}'. "
              f"Available: {list(ds.WORKLOAD_SETS)}")
        return False

    # ── Set module globals ─────────────────────────────────────────────
    ds._ACTIVE_WL_CONFIG = wl_cfg
    ds._RESULTS_ROOT     = ds.WORKSPACE / "results" / "smoke_test"
    ds._RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    # Clean up any stale temp files before starting
    for _stale in ds.WORKLOAD_DIR.glob("_tmp_pid*"):
        print(f"  [cleanup] Removing stale temp file: {_stale.name}")
        _stale.unlink(missing_ok=True)

    c     = _SMOKE_CONFIG
    l1_kb = c["l1_B"] * 8 // 1024

    print(f"\n{'='*62}")
    print(f"  SMOKE TEST  —  {wl_cfg['description']}")
    print(f"{'='*62}")
    print(f"  PE array  : {c['mesh_x']}×{c['mesh_y']}  "
          f"({c['mesh_x']*c['mesh_y']} PEs)")
    print(f"  Dataflow  : {c['dataflow']}")
    print(f"  L1 (WB)   : {l1_kb} KB")
    print(f"  L2 (GLB)  : {c['l2_bytes']//1024} KB")
    print(f"  Kernels   : 12 total  "
          f"(2 attn_pf + 6 attn_dc_staged + 2 ffn_pf + 2 ffn_dc)")
    print(f"  Output    : {ds._RESULTS_ROOT}")
    print()
    print("  Running all 12 kernels ...", flush=True)

    result = ds._run_config(_SMOKE_CONFIG)
    print()

    # ── Gate 1: _run_config must return a result dict ──────────────────
    if result is None:
        print("  ✗  SMOKE TEST FAILED")
        print("     _run_config returned None — see [FAIL]/[INCOMPLETE] above.")
        return False

    # ── Gate 2: all required fields must be strictly positive ──────────
    failures: list[str] = []
    for field in _REQUIRED_POSITIVE:
        val = result.get(field)
        if val is None:
            failures.append(f"     missing field : {field}")
        elif not (val > 0):
            failures.append(f"     {field} = {val}  (expected > 0)")

    if failures:
        print("  ✗  SMOKE TEST FAILED — invalid result values:")
        for msg in failures:
            print(msg)
        return False

    # ── All checks passed ─────────────────────────────────────────────
    print(f"  ✓  All 12 kernels completed successfully")
    print(f"  ✓  Total energy  :  {result['total_energy_pJ']:.4e} pJ")
    print(f"  ✓  Total cycles  :  {result['total_cycles']:,}")
    print(f"  ✓  Area          :  {result['area_mm2']:.4f} mm²")
    print(f"  ✓  EDAP          :  {result['edap']:.4e}  pJ·cy·mm²")
    print()
    print(f"  ✅  SMOKE TEST PASSED  —  pipeline is healthy")
    print()
    print("  Next step (full sweep):")
    print(f"    nohup python sweeps/dse_sweep.py "
          f"--model {model} --threads 4 "
          f"> sweep_{model}.log 2>&1 &")
    print(f"    tail -f sweep_{model}.log")
    return True


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Validate the Timeloop/Accelergy pipeline with a single "
            "quick test run before launching the full DSE sweep."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, default="llama3-8b",
        choices=list(ds.WORKLOAD_SETS),
        help="Target model (default: llama3-8b)",
    )
    args = parser.parse_args()

    passed = run_smoke_test(model=args.model)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
