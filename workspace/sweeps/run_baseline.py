#!/usr/bin/env python3
"""
run_baseline.py — Simba Baseline Configuration Runner
======================================================
Runs the Simba reference hardware through all 12 decoder-block kernels
(attention QK/SV + FFN gate-up/down, both prefill and decode phases) and
prints a detailed per-phase cost breakdown.

Run this FIRST before the smoke test or full sweep to:
  1. Verify Timeloop/Accelergy are working inside the Docker container
  2. Establish the reference EDAP anchor for DSE comparison
  3. Understand the per-phase cost split (attn vs FFN, prefill vs decode)

Simba baseline hardware (from SIMBA_BASELINE in dse_sweep.py):
    PE array   : 4 × 4  (16 PEs)
    Dataflow   : WS  (Weight-Stationary)
    L1 (WB)    : 32 KB  (depth=4096, width=64b)
    L2 (GLB)   : 64 KB

Results are saved to:
    workspace/results/baseline_<model>/baseline_result.csv
    workspace/results/baseline_<model>/  (per-kernel Timeloop output dirs)

Usage:
    python sweeps/run_baseline.py                       # LLaMA-3-8B (default)
    python sweeps/run_baseline.py --model phi-3.5-mini  # Phi-3.5-Mini
    python sweeps/run_baseline.py --dataflow IS         # override dataflow
"""

import argparse
import csv
import shutil
import sys
from pathlib import Path

# ── Import sweep machinery ────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))
import dse_sweep as ds


def run_baseline(model: str, dataflow: str | None = None) -> dict | None:
    """
    Run the Simba baseline config through all 12 decoder-block kernels.

    Returns the full result dict on success, or None on failure.
    """
    wl_cfg = ds.WORKLOAD_SETS.get(model)
    if wl_cfg is None:
        print(f"[ERROR] Unknown model '{model}'. "
              f"Available: {list(ds.WORKLOAD_SETS)}")
        return None

    # ── Set module globals used by _run_config ────────────────────────
    ds._ACTIVE_WL_CONFIG = wl_cfg
    ds._RESULTS_ROOT     = ds.WORKSPACE / "results" / f"baseline_{model}"
    ds._RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    # Clean up any stale temp files before starting
    for _stale in ds.WORKLOAD_DIR.glob("_tmp_pid*"):
        print(f"  [cleanup] Removing stale temp file: {_stale.name}")
        _stale.unlink(missing_ok=True)

    # ── Build config (override dataflow if requested) ─────────────────
    config = {
        "dataflow": (dataflow.upper() if dataflow
                     else ds.SIMBA_BASELINE["dataflow"]),
        "mesh_x":   ds.SIMBA_BASELINE["mesh_x"],
        "mesh_y":   ds.SIMBA_BASELINE["mesh_y"],
        "l1_B":     ds.SIMBA_BASELINE["l1_B"],
        "l2_bytes": ds.SIMBA_BASELINE["l2_KB"] * 1024,
    }

    l1_kb = config["l1_B"] * 8 // 1024
    l2_kb = config["l2_bytes"] // 1024
    n_pes = config["mesh_x"] * config["mesh_y"]

    print(f"\n{'='*62}")
    print(f"  Simba Baseline  —  {wl_cfg['description']}")
    print(f"{'='*62}")
    print(f"  PE array  : {config['mesh_x']}×{config['mesh_y']}  ({n_pes} PEs)")
    print(f"  Dataflow  : {config['dataflow']}")
    print(f"  L1 (WB)   : {l1_kb} KB")
    print(f"  L2 (GLB)  : {l2_kb} KB")
    print(f"  Kernels   : 10 total  "
          f"(2 attn_pf + 6 attn_dc_staged + 1 ffn_pf + 1 ffn_dc  each ×{wl_cfg['ffn_count']})")
    print(f"  Output    : {ds._RESULTS_ROOT}")
    print()

    # ── Migrate old ffn_gate_up_prefill cache → ffn_prefill ───────────
    # The kernel was renamed from ffn_gate_up to ffn.  If the old result
    # directory exists, copy the stats so _run_config's skip-cache fires
    # and we never attempt to build the ~21.8T-entry mapspace.
    run_tag  = (f"df{config['dataflow']}_pe{config['mesh_x']}x{config['mesh_y']}"
                f"_l1={config['l1_B'] * 8 // 1024}KB"
                f"_l2={config['l2_bytes'] // 1024}KB")
    run_root = ds._RESULTS_ROOT / run_tag
    for old_name, new_name in (("ffn_gate_up_prefill", "ffn_prefill"),
                                ("ffn_gate_up_decode",  "ffn_decode")):
        src = run_root / old_name
        dst = run_root / new_name
        dst.mkdir(parents=True, exist_ok=True)
        if not (dst / "timeloop-mapper.stats.txt").exists():
            src_stats = src / "timeloop-mapper.stats.txt"
            if src_stats.exists():
                for fname in ("timeloop-mapper.stats.txt",
                              "timeloop-mapper.ART_summary.yaml",
                              "timeloop-mapper.map.txt"):
                    f = src / fname
                    if f.exists():
                        shutil.copy(f, dst / fname)
                print(f"  [MIGRATE] {old_name} → {new_name}")

    result = ds._run_config(config)

    if result is None:
        print("\n[FAIL] Baseline run failed. "
              "Check [FAIL]/[INCOMPLETE] messages above.")
        return None

    _print_report(result, wl_cfg)
    _save_csv(result, model)
    return result


# ══════════════════════════════════════════════════════════════════════════
# Report printer
# ══════════════════════════════════════════════════════════════════════════

def _print_report(r: dict, wl_cfg: dict) -> None:
    kv      = wl_cfg["num_kv_groups"]
    gu_cnt  = wl_cfg["ffn_count"]
    steps   = r["decode_steps"]
    rep     = r["decode_rep_stage"]
    sep     = "-" * 62
    sep2    = "=" * 62

    def _bar(energy_pJ: float, total_pJ: float, width: int = 20) -> str:
        pct   = energy_pJ / total_pJ if total_pJ > 0 else 0
        filled = round(pct * width)
        return f"[{'█' * filled}{'░' * (width - filled)}] {pct*100:5.1f}%"

    total = r["total_energy_pJ"]

    print(f"\n{sep2}")
    print(f"  PHASE 1 — Attention Prefill")
    print(sep)
    E_qk = r["energy_attn_qk_prefill_pJ"]
    E_sv = r["energy_attn_sv_prefill_pJ"]
    T_qk = r["cycles_attn_qk_prefill"]
    T_sv = r["cycles_attn_sv_prefill"]
    print(f"  QKᵀ  {E_qk:>14.4e} pJ  {T_qk:>11,} cy  "
          f"{r['util_attn_qk_prefill_pct']:>5.1f}% util")
    print(f"  SV   {E_sv:>14.4e} pJ  {T_sv:>11,} cy")
    print(f"  Sub  {r['energy_attn_prefill_total_pJ']:>14.4e} pJ  "
          f"{r['cycles_attn_prefill_total']:>11,} cy  "
          f"{_bar(E_qk+E_sv, total)}")

    print(f"\n{sep2}")
    print(f"  PHASE 2 — FFN Prefill  (ffn ×{gu_cnt})")
    print(sep)
    E_gu = r["energy_ffn_prefill_pJ"]
    T_gu = r["cycles_ffn_prefill"]
    print(f"  ffn ×{gu_cnt}     {E_gu:>14.4e} pJ × {gu_cnt} = "
          f"{E_gu*gu_cnt:.4e} pJ  {T_gu:>11,} cy × {gu_cnt}")
    print(f"  Sub        {r['energy_ffn_prefill_total_pJ']:>14.4e} pJ  "
          f"{r['cycles_ffn_prefill_total']:>11,} cy  "
          f"{_bar(r['energy_ffn_prefill_total_pJ'], total)}")

    print(f"\n{sep2}")
    print(f"  PHASE 3 — Attention Decode  "
          f"(repr L={rep}, {steps} steps interp)")
    print(sep)
    E_qk_d = r["energy_attn_qk_decode_repr_pJ"]
    E_sv_d = r["energy_attn_sv_decode_repr_pJ"]
    T_qk_d = r["cycles_attn_qk_decode_repr"]
    T_sv_d = r["cycles_attn_sv_decode_repr"]
    print(f"  QKᵀ @L={rep}  {E_qk_d:>14.4e} pJ/step  {T_qk_d:>11,} cy/step  "
          f"{r['util_attn_qk_decode_repr_pct']:.1f}% util")
    print(f"  SV  @L={rep}  {E_sv_d:>14.4e} pJ/step  {T_sv_d:>11,} cy/step")
    print(f"  Interp total {r['energy_attn_decode_total_pJ']:>14.4e} pJ  "
          f"{r['cycles_attn_decode_total']:>11,} cy  "
          f"{_bar(r['energy_attn_decode_total_pJ'], total)}")

    print(f"\n{sep2}")
    print(f"  PHASE 4 — FFN Decode  (M=1/step × {steps} steps)")
    print(sep)
    E_gu_d = r["energy_ffn_decode_pJ"]
    T_gu_d = r["cycles_ffn_decode"]
    print(f"  ffn ×{gu_cnt}     {E_gu_d:>14.4e} pJ/step × {gu_cnt} = "
          f"{E_gu_d*gu_cnt:.4e} pJ/step  {T_gu_d:>11,} cy/step")
    print(f"  Scaled tot {r['energy_ffn_decode_total_pJ']:>14.4e} pJ  "
          f"{r['cycles_ffn_decode_total']:>11,} cy  "
          f"{_bar(r['energy_ffn_decode_total_pJ'], total)}")

    print(f"\n{sep2}")
    print(f"  TOTAL  (full decoder block)")
    print(f"  Note: attention energy × num_kv_groups={kv};  "
          f"FFN energy × 1 (per-layer)")
    print(sep2)
    print(f"  Total energy    :  {r['total_energy_pJ']:>14.4e} pJ")
    print(f"  Total cycles    :  {r['total_cycles']:>14,}")
    print(f"  Area            :  {r['area_mm2']:>14.4f} mm²")
    print(f"  EDAP            :  {r['edap']:>14.4e}  pJ·cy·mm²")
    print(sep)
    pf_pct = 100 * r["energy_prefill_total_pJ"] / total
    dc_pct = 100 * r["energy_decode_total_pJ"]  / total
    attn_e = (r["energy_attn_prefill_total_pJ"] +
              r["energy_attn_decode_total_pJ"]) * kv
    ffn_e  = (r["energy_ffn_prefill_total_pJ"] +
              r["energy_ffn_decode_total_pJ"])
    print(f"  Prefill energy  :  {r['energy_prefill_total_pJ']:>14.4e} pJ  "
          f"({pf_pct:.1f}% of total)")
    print(f"  Decode  energy  :  {r['energy_decode_total_pJ']:>14.4e} pJ  "
          f"({dc_pct:.1f}% of total)")
    print(f"  Attn total×{kv}  :  {attn_e:>14.4e} pJ  "
          f"({100*attn_e/total:.1f}% of total)")
    print(f"  FFN total       :  {ffn_e:>14.4e} pJ  "
          f"({100*ffn_e/total:.1f}% of total)")
    print()


# ══════════════════════════════════════════════════════════════════════════
# CSV save
# ══════════════════════════════════════════════════════════════════════════

def _save_csv(result: dict, model: str) -> None:
    out_dir  = ds.WORKSPACE / "results" / f"baseline_{model}"
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "baseline_result.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        writer.writeheader()
        writer.writerow(result)
    print(f"  Baseline CSV  →  {csv_path}")


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run Simba baseline (4×4 PE, WS, 32KB L1, 64KB L2) through the "
            "full decoder block and print a detailed per-phase cost breakdown."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, default="llama3-8b",
        choices=list(ds.WORKLOAD_SETS),
        help="Target model (default: llama3-8b)",
    )
    parser.add_argument(
        "--dataflow", type=str, default=None,
        choices=["WS", "OS", "IS"],
        help="Override dataflow (default: WS per SIMBA_BASELINE)",
    )
    args = parser.parse_args()

    result = run_baseline(model=args.model, dataflow=args.dataflow)
    sys.exit(0 if result is not None else 1)


if __name__ == "__main__":
    main()
