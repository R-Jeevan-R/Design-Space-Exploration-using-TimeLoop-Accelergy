#!/usr/bin/env python3
"""
Joint Prefill-Decode Design Space Exploration
==============================================
LLaMA-3-8B GQA attention on an edge systolic array.

Hypothesis
----------
Prefill (M=512) is compute-bound; decode (M=1) is memory-bound.
These two phases have OPPOSITE hardware requirements.
This sweep finds the Pareto-optimal configurations that minimise
the combined inference cost across both phases.

Design space  (720 Timeloop runs)
----------------------------------
  dataflows    : WS, OS, IS                       → 3
  array_shapes : 8×8, 16×16, 8×32, 32×8, 32×32  → 5
  l1_sizes     : 256, 512, 1024, 2048  B          → 4
  l2_sizes     : 64, 128, 256, 512, 1024, 2048 KB → 6
  phases       : prefill + decode (QK + SV)        → ×2 per config

Combined cost (one attention layer, Hkv=8 groups, 512 decode steps)
---------------------------------------------------------------------
  total_energy = (E_prefill_qk + E_prefill_sv + \
                  (E_decode_qk + E_decode_sv) * NUM_DECODE_STEPS) * NUM_GROUPS
  total_cycles = (T_prefill_qk + T_prefill_sv + \
                  (T_decode_qk + T_decode_sv) * NUM_DECODE_STEPS)
  edap         = total_energy × total_cycles × area

Usage (inside Docker container)
--------------------------------
  cd /home/workspace
  python sweeps/joint_dse_sweep.py [--threads N] [--output results/dse.csv]
"""

import argparse
import copy
import csv
import itertools
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path

import yaml

# ── Optional: parallel execution ──────────────────────────────────────
try:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    HAS_PARALLEL = True
except ImportError:
    HAS_PARALLEL = False

# ── Try pytimeloop (available inside Docker) ───────────────────────────
try:
    import pytimeloop.timeloopfe.v4 as tl
    HAS_PYTIMELOOP = True
except ImportError:
    HAS_PYTIMELOOP = False
    print("[WARN] pytimeloop not found – falling back to subprocess mode.")
    import subprocess

# ── Constants ──────────────────────────────────────────────────────────
# Resolve workspace robustly for both Docker and host execution.
# Priority:
#   1) /home/workspace (container mount)
#   2) parent of this script (local checkout)
_DOCKER_WS = Path("/home/workspace")
_LOCAL_WS  = Path(__file__).resolve().parents[1]
WORKSPACE  = _DOCKER_WS if (_DOCKER_WS / "top.yaml.jinja").exists() else _LOCAL_WS

RESULTS_ROOT = WORKSPACE / "results" / "dse_sweep"
TOP_JINJA    = WORKSPACE / "top.yaml.jinja"
ARCH_DIR     = WORKSPACE / "arch"
MAPSPACE_DIR = WORKSPACE / "mapspace"
WORKLOAD_DIR = WORKSPACE / "workloads"

# LLaMA-3-8B GQA parameters
NUM_GROUPS       = 8    # Hkv  (number of KV heads)
NUM_DECODE_STEPS = 512  # decode steps to amortise over

# ── Design space ───────────────────────────────────────────────────────
DATAFLOWS    = ["WS", "OS", "IS"]
ARRAY_SHAPES = [(8, 8), (16, 16), (8, 32), (32, 8), (32, 32)]
L1_SIZES_B   = [256, 512, 1024, 2048]           # bytes per PE
L2_SIZES_KB  = [64, 128, 256, 512, 1024, 2048]  # kilobytes

PROBLEM_PAIRS = [
    ("prefill_qk", "prefill_sv"),
    ("decode_qk",  "decode_sv"),
]


# ══════════════════════════════════════════════════════════════════════════
# Architecture generation
# ══════════════════════════════════════════════════════════════════════════

def _bytes_to_depth(size_bytes: int) -> int:
    """Convert a byte count to SRAM depth (rows of 64-bit = 8-byte words)."""
    return size_bytes // 8


def _dataflow_dataspace_constraints(dataflow: str) -> tuple[dict, dict]:
    """Return (shared_glb, reg) dataspace keep/bypass constraints for a dataflow.

    We intentionally keep all dataspaces in GLB so L2 size remains an active
    sweep dimension. Dataflow behavior is enforced at the PE register level.
    """
    df = dataflow.upper()
    glb = {"keep": ["A", "B", "Z"], "bypass": []}
    if df == "WS":
        # Weights stationary in reg
        reg = {"keep": ["B"], "bypass": ["A", "Z"]}
    elif df == "OS":
        # Partial sums stationary in reg
        reg = {"keep": ["Z"], "bypass": ["A", "B"]}
    elif df == "IS":
        # Inputs stationary in reg
        reg = {"keep": ["A"], "bypass": ["B", "Z"]}
    else:
        raise ValueError(f"Unsupported dataflow: {dataflow}")
    return glb, reg


def generate_arch_yaml(mesh_x: int, mesh_y: int,
                                             l1_bytes: int, l2_bytes: int,
                                             dataflow: str) -> str:
        """Return a Timeloop v0.4 architecture YAML string for the given parameters."""
        l1_depth = _bytes_to_depth(l1_bytes)
        l2_depth = _bytes_to_depth(l2_bytes)
        glb_ds, reg_ds = _dataflow_dataspace_constraints(dataflow)

        glb_keep = ", ".join(glb_ds["keep"])
        glb_bypass = ", ".join(glb_ds["bypass"])
        reg_keep = ", ".join(reg_ds["keep"])
        reg_bypass = ", ".join(reg_ds["bypass"])

        return textwrap.dedent(
                f"""\
                architecture:
                    version: 0.4
                    nodes:
                        - !Container
                            name: system

                        - !Component
                            name: DRAM
                            class: DRAM
                            attributes:
                                type: "LPDDR4"
                                width: 64
                                datawidth: DATAWIDTH
                                depth: 1073741824

                        - !Container
                            name: chip
                            attributes:
                                technology: "45nm"

                        - !Component
                            name: shared_glb
                            class: SRAM
                            attributes:
                                depth: {l2_depth}
                                width: 64
                                datawidth: DATAWIDTH
                            constraints:
                                dataspace:
                                    keep: [{glb_keep}]
                                    bypass: [{glb_bypass}]

                        - !Container
                            name: PE
                            spatial: {{meshX: {mesh_x}, meshY: {mesh_y}}}
                            constraints:
                                spatial:
                                    permutation: [M, N, K]
                                    split: 1

                        - !Component
                            name: reg
                            class: SRAM
                            subclass: register_file
                            attributes:
                                depth: {l1_depth}
                                width: 64
                                datawidth: DATAWIDTH
                            constraints:
                                dataspace:
                                    keep: [{reg_keep}]
                                    bypass: [{reg_bypass}]

                        - !Component
                            name: mac
                            class: intmac
                            attributes:
                                multiplier_width: DATAWIDTH
                                adder_width: DATAWIDTH * 2
                """
        )


# ══════════════════════════════════════════════════════════════════════════
# Result parsing
# ══════════════════════════════════════════════════════════════════════════

def _parse_stats_file(stats_path: Path) -> dict:
    """Parse key metrics from a timeloop-mapper.stats.txt file."""
    text = stats_path.read_text()
    out = {}

    def _find(pattern, cast=float):
        m = re.search(pattern, text, re.MULTILINE)
        return cast(m.group(1)) if m else None

    # Prefer final "Summary Stats" values; they represent full-topology totals.
    summary = re.search(
        r"Summary Stats\s*-+.*?Utilization:\s*([\d.]+)%.*?Cycles:\s*(\d+).*?Energy:\s*([\d.e+\-]+)\s*(uJ|pJ)",
        text,
        re.DOTALL,
    )
    if summary:
        util = float(summary.group(1))
        cyc = int(summary.group(2))
        e_val = float(summary.group(3))
        e_unit = summary.group(4)
        out["utilization"] = util
        out["cycles"] = cyc
        out["energy_pJ"] = e_val * (1e6 if e_unit == "uJ" else 1.0)
    else:
        # Fallbacks for non-standard stats layouts.
        out["energy_pJ"] = _find(r"Energy\s*:\s*([\d.e+\-]+)\s*pJ")
        out["cycles"] = _find(r"Cycles:\s+(\d+)", int)
        out["utilization"] = _find(r"Utilization:\s+([\d.]+)")

    out["dram_accesses"] = _find(r"DRAM.*?Accesses.*?:\s+(\d+)", int)
    return out


def _parse_art_total_area_mm2(art_summary_path: Path) -> float | None:
    """Parse total area from ART summary by summing per-entry area * instances."""
    if not art_summary_path.exists():
        return None

    data = yaml.safe_load(art_summary_path.read_text())
    table = data.get("ART_summary", {}).get("table_summary", [])
    if not table:
        return None

    total_um2 = 0.0
    for entry in table:
        name = str(entry.get("name", ""))
        area_each = float(entry.get("area", 0.0))
        m = re.search(r"\[(\d+)\.\.(\d+)\]", name)
        if m:
            lo = int(m.group(1))
            hi = int(m.group(2))
            instances = max(0, hi - lo + 1)
        else:
            instances = 1
        total_um2 += area_each * instances

    return total_um2 / 1e6


def parse_result(output_dir: Path) -> dict:
    """Return parsed stats from a Timeloop output directory."""
    stats_file = output_dir / "timeloop-mapper.stats.txt"
    if not stats_file.exists():
        return {}
    out = _parse_stats_file(stats_file)
    out["area_mm2"] = _parse_art_total_area_mm2(output_dir / "timeloop-mapper.ART_summary.yaml")
    return out


# ══════════════════════════════════════════════════════════════════════════
# Single-config runner
# ══════════════════════════════════════════════════════════════════════════

def _run_config(config: dict) -> dict | None:
    """
    Execute all four Timeloop runs for one (dataflow, shape, l1, l2) config.
    Returns a result dict or None on failure.
    """
    df       = config["dataflow"]
    mesh_x   = config["mesh_x"]
    mesh_y   = config["mesh_y"]
    l1_bytes = config["l1_bytes"]
    l2_bytes = config["l2_bytes"]

    tag = (f"df{df}_pe{mesh_x}x{mesh_y}"
           f"_l1={l1_bytes}B_l2={l2_bytes // 1024}KB")
    run_root = RESULTS_ROOT / tag
    run_root.mkdir(parents=True, exist_ok=True)

    # Write the generated arch YAML
    arch_data = generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes, df)
    # Use a unique filename to avoid collisions across parallel workers.
    arch_path = run_root / f"arch_{tag}.yaml"
    with open(arch_path, "w") as f:
        f.write(arch_data)

    # v4 mapspace only accepts a template string, so explicit WS/OS/IS behavior
    # is enforced in generated architecture dataspace constraints.
    constraints_file = "constraints_ws.yaml"

    kernels = {
        "prefill_qk": "prefill_qk.yaml",
        "prefill_sv": "prefill_sv.yaml",
        "decode_qk":  "decode_qk.yaml",
        "decode_sv":  "decode_sv.yaml",
    }

    stats = {}
    for kernel_name, problem_file in kernels.items():
        out_dir = run_root / kernel_name
        out_dir.mkdir(parents=True, exist_ok=True)

        ok = _run_timeloop(arch_path, problem_file, constraints_file, out_dir)
        if not ok:
            print(f"  [FAIL] {tag} / {kernel_name}")
            return None
        stats[kernel_name] = parse_result(out_dir)

    # ── Verify all four kernels produced usable results ──
    for name, s in stats.items():
        if not s.get("energy_pJ") or not s.get("cycles"):
            print(f"  [INCOMPLETE] {tag} / {name} – missing stats")
            return None

    # ── Compute combined inference cost ──────────────────────
    # Per single GQA group, per attention layer:
    #   prefill once + NUM_DECODE_STEPS × decode
    E_prefill = stats["prefill_qk"]["energy_pJ"] + stats["prefill_sv"]["energy_pJ"]
    E_decode  = stats["decode_qk"]["energy_pJ"]  + stats["decode_sv"]["energy_pJ"]
    T_prefill = stats["prefill_qk"]["cycles"]     + stats["prefill_sv"]["cycles"]
    T_decode  = stats["decode_qk"]["cycles"]      + stats["decode_sv"]["cycles"]

    total_energy = (E_prefill + E_decode * NUM_DECODE_STEPS) * NUM_GROUPS
    total_cycles = T_prefill + T_decode * NUM_DECODE_STEPS
    area_mm2     = stats["prefill_qk"].get("area_mm2") or 0.0
    edap         = total_energy * total_cycles * area_mm2

    return {
        "dataflow":       df,
        "mesh_x":         mesh_x,
        "mesh_y":         mesh_y,
        "num_pes":        mesh_x * mesh_y,
        "l1_B":           l1_bytes,
        "l2_KB":          l2_bytes // 1024,
        # Per-kernel energy (pJ, one GQA group)
        "E_prefill_qk":   stats["prefill_qk"]["energy_pJ"],
        "E_prefill_sv":   stats["prefill_sv"]["energy_pJ"],
        "E_decode_qk":    stats["decode_qk"]["energy_pJ"],
        "E_decode_sv":    stats["decode_sv"]["energy_pJ"],
        # Per-kernel cycles (one GQA group)
        "T_prefill_qk":   stats["prefill_qk"]["cycles"],
        "T_prefill_sv":   stats["prefill_sv"]["cycles"],
        "T_decode_qk":    stats["decode_qk"]["cycles"],
        "T_decode_sv":    stats["decode_sv"]["cycles"],
        # Utilisation
        "util_prefill_qk": stats["prefill_qk"].get("utilization", 0.0),
        "util_decode_qk":  stats["decode_qk"].get("utilization", 0.0),
        # Derived combined metrics
        "E_prefill_total":  E_prefill,
        "E_decode_total":   E_decode,
        "T_prefill_total":  T_prefill,
        "T_decode_total":   T_decode,
        "total_energy_pJ":  total_energy,
        "total_cycles":     total_cycles,
        "area_mm2":         area_mm2,
        "edap":             edap,
    }


def _run_timeloop(arch_path: Path, problem_file: str,
                  constraints_file: str, out_dir: Path) -> bool:
    """Run Timeloop for one kernel, return True on success."""
    if HAS_PYTIMELOOP:
        return _run_timeloop_pytimeloop(
            arch_path, problem_file, constraints_file, out_dir)
    return _run_timeloop_subprocess(
        arch_path, problem_file, constraints_file, out_dir)


def _run_timeloop_pytimeloop(arch_path: Path, problem_file: str,
                              constraints_file: str, out_dir: Path) -> bool:
    orig_dir = os.getcwd()
    dest = ARCH_DIR / arch_path.name
    try:
        # Ensure Jinja cwd()-based include paths resolve consistently.
        os.chdir(WORKSPACE)

        # Make generated architecture visible to top.yaml.jinja includes
        # before creating the Specification.
        shutil.copy(arch_path, dest)

        spec = tl.Specification.from_yaml_files(
            str(TOP_JINJA),
            jinja_parse_data={
                "arch":        arch_path.name,
                "problem":     problem_file,
                "constraints": constraints_file,
            },
        )
        tl.call_mapper(spec, output_dir=str(out_dir))
        return True
    except Exception as e:
        print(f"    pytimeloop error: {e}")
        return False
    finally:
        if dest.exists():
            dest.unlink()
        os.chdir(orig_dir)


def _run_timeloop_subprocess(arch_path: Path, problem_file: str,
                              constraints_file: str, out_dir: Path) -> bool:
    cmd = [
        "timeloop-mapper",
        str(arch_path),
        str(ARCH_DIR / "components" / "components.yaml"),
        str(WORKSPACE / "variables.yaml"),
        str(WORKSPACE / "mapper.yaml"),
        str(WORKLOAD_DIR / problem_file),
        str(MAPSPACE_DIR / constraints_file),
        "-o", str(out_dir),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=str(WORKSPACE))
    if result.returncode != 0:
        print(f"    stderr: {result.stderr[:400]}")
    return result.returncode == 0


# ══════════════════════════════════════════════════════════════════════════
# Main sweep
# ══════════════════════════════════════════════════════════════════════════

def build_configs() -> list[dict]:
    configs = []
    for df, shape, l1_B, l2_KB in itertools.product(
            DATAFLOWS, ARRAY_SHAPES, L1_SIZES_B, L2_SIZES_KB):
        configs.append({
            "dataflow": df,
            "mesh_x":   shape[0],
            "mesh_y":   shape[1],
            "l1_bytes": l1_B,
            "l2_bytes": l2_KB * 1024,
        })
    return configs


def run_sweep(num_threads: int = 1) -> list[dict]:
    if not TOP_JINJA.exists():
        raise RuntimeError(
            f"Could not find top-level spec at {TOP_JINJA}. "
            "Run from the project workspace or Docker-mounted /home/workspace."
        )

    if not HAS_PYTIMELOOP and shutil.which("timeloop-mapper") is None:
        raise RuntimeError(
            "pytimeloop is unavailable and 'timeloop-mapper' is not in PATH. "
            "Run this script inside the Timeloop Docker container (recommended)."
        )

    configs = build_configs()
    total   = len(configs)
    print(f"\nJoint DSE Sweep — {total} configurations")
    print(f"  Dataflows  : {DATAFLOWS}")
    print(f"  PE shapes  : {ARRAY_SHAPES}")
    print(f"  L1 sizes   : {L1_SIZES_B} B")
    print(f"  L2 sizes   : {L2_SIZES_KB} KB")
    print(f"  Decode steps: {NUM_DECODE_STEPS}  |  KV groups: {NUM_GROUPS}")
    print(f"  Workspace  : {WORKSPACE}")
    print(f"  Output dir : {RESULTS_ROOT}\n")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    results = []
    failed  = 0

    if num_threads > 1 and HAS_PARALLEL:
        with ProcessPoolExecutor(max_workers=num_threads) as pool:
            futures = {pool.submit(_run_config, c): c for c in configs}
            for i, fut in enumerate(as_completed(futures), 1):
                c = futures[fut]
                tag = (f"df{c['dataflow']}_pe{c['mesh_x']}x{c['mesh_y']}"
                       f"_l1={c['l1_bytes']}B_l2={c['l2_bytes']//1024}KB")
                try:
                    r = fut.result()
                    if r:
                        results.append(r)
                        print(f"  [{i:3d}/{total}] ✓  {tag}")
                    else:
                        failed += 1
                        print(f"  [{i:3d}/{total}] ✗  {tag}")
                except Exception as e:
                    failed += 1
                    print(f"  [{i:3d}/{total}] ✗  {tag}  ({e})")
    else:
        for i, c in enumerate(configs, 1):
            tag = (f"df{c['dataflow']}_pe{c['mesh_x']}x{c['mesh_y']}"
                   f"_l1={c['l1_bytes']}B_l2={c['l2_bytes']//1024}KB")
            print(f"  [{i:3d}/{total}] {tag} ...", end="", flush=True)
            r = _run_config(c)
            if r:
                results.append(r)
                print(f"  ✓")
            else:
                failed += 1
                print(f"  ✗")

    print(f"\nSweep complete: {len(results)} succeeded, {failed} failed.")
    return results


def save_csv(results: list[dict], csv_path: Path) -> None:
    if not results:
        print("[WARN] No results to save.")
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved → {csv_path}  ({len(results)} rows)")


def print_top_configs(results: list[dict], n: int = 10) -> None:
    if not results:
        return
    sorted_r = sorted(results, key=lambda r: r.get("edap", float("inf")))
    print(f"\nTop {n} configurations by EDAP:")
    print(f"{'Rank':>4}  {'Dataflow':>8}  {'PEs':>10}  "
          f"{'L1(B)':>6}  {'L2(KB)':>6}  "
          f"{'E_total(pJ)':>14}  {'Cycles':>12}  {'EDAP':>16}")
    print("-" * 90)
    for rank, r in enumerate(sorted_r[:n], 1):
        print(f"{rank:>4}  {r['dataflow']:>8}  "
              f"{r['mesh_x']}×{r['mesh_y']:>3}({r['num_pes']:>3}PE)  "
              f"{r['l1_B']:>6}  {r['l2_KB']:>6}  "
              f"{r['total_energy_pJ']:>14.2e}  {r['total_cycles']:>12,}  "
              f"{r['edap']:>16.4e}")


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Joint prefill–decode DSE for GQA on a systolic array")
    parser.add_argument(
        "--threads", type=int, default=1,
        help="Parallel worker processes (default: 1)")
    parser.add_argument(
        "--output", type=str,
        default=str(RESULTS_ROOT / "full_dse_results.csv"),
        help="Path for the output CSV")
    args = parser.parse_args()

    results  = run_sweep(num_threads=args.threads)
    csv_path = Path(args.output)
    save_csv(results, csv_path)
    print_top_configs(results)


if __name__ == "__main__":
    main()
