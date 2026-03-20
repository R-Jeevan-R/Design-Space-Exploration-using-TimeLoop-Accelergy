#!/usr/bin/env python3
"""
Joint prefill-decode Design Space Exploration (DSE)
===================================================
LLaMA-3-8B GQA attention on an edge systolic array.

Prefill (large M) is compute-heavy, while decode (M=1) is memory-heavy.
This sweep searches for hardware points that balance both phases jointly.

Design space
------------
    dataflows    : WS, OS, IS, KVS                   -> 4
    array_shapes : 8x8, 16x16, 8x32, 32x8, 32x32    -> 5
    l1_sizes     : 256, 512, 1024, 2048 B           -> 4
    l2_sizes     : 64, 128, 256, 512, 1024, 2048 KB -> 6
    base kernels : prefill_qk, prefill_sv            -> 2
    decode stages: decode_qk/decode_sv at 3 fixed lengths

Default workload count:
    480 hardware configs × (2 prefill + 3×2 decode-stage runs) = 3840 Timeloop runs.

Decode modeling
---------------
Decode is evaluated at 3 fixed KV lengths and aggregated over the full decode
window using linear interpolation. This keeps baseline and sweep accounting
consistent while reducing runs compared to per-token simulation.

Usage (inside Docker)
---------------------
    cd /home/workspace
    python sweeps/joint_dse_sweep.py --threads 4
"""

import argparse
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

# Fixed decode stages shared by sweep and baseline notebook.
# Stages span the decode interpolation window [start_len, end_len].
DECODE_INTERP_START_LEN = 512
DECODE_INTERP_STEPS     = NUM_DECODE_STEPS
DECODE_STAGE_LENGTHS    = [
    DECODE_INTERP_START_LEN,
    DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS // 2,
    DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1,
]

# ── Design space ───────────────────────────────────────────────────────
DATAFLOWS    = ["WS", "OS", "IS", "KVS"]
ARRAY_SHAPES = [(8, 8), (16, 16), (8, 32), (32, 8), (32, 32)]
L1_SIZES_B   = [256, 512, 1024, 2048]           # bytes per PE
L2_SIZES_KB  = [64, 128, 256, 512, 1024, 2048]  # kilobytes

KERNEL_FILES = {
    "prefill_qk": "prefill_qk.yaml",
    "prefill_sv": "prefill_sv.yaml",
    "decode_qk": "decode_qk.yaml",
    "decode_sv": "decode_sv.yaml",
}


# ══════════════════════════════════════════════════════════════════════════
# Architecture generation
# ══════════════════════════════════════════════════════════════════════════

def _bytes_to_depth(size_bytes: int) -> int:
    """Convert a byte count to SRAM depth (rows of 64-bit = 8-byte words)."""
    return size_bytes // 8


def _dataflow_dataspace_constraints(dataflow: str, kernel_name: str) -> tuple[dict, dict]:
    """Return (shared_glb, reg) dataspace keep/bypass constraints.

    L2 sweep sensitivity is preserved by default by keeping all dataspaces in GLB.
    Dataflow behavior is primarily expressed at the PE register level.

    KVS (KV-stationary) is decode-aware:
        - decode kernels: favor B (KV cache) residency at GLB
        - prefill kernels: fallback to WS-like behavior
    """
    df = dataflow.upper()
    is_decode = kernel_name.startswith("decode_")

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
    elif df == "KVS":
        if is_decode:
            # Decode-focused: bias KV cache (B) to remain in shared GLB.
            glb = {"keep": ["B", "Z"], "bypass": ["A"]}
            reg = {"keep": ["Z"], "bypass": ["A", "B"]}
        else:
            # Prefill fallback: WS-like behavior.
            reg = {"keep": ["B"], "bypass": ["A", "Z"]}
    else:
        raise ValueError(f"Unsupported dataflow: {dataflow}")
    return glb, reg


def generate_arch_yaml(mesh_x: int, mesh_y: int,
                       l1_bytes: int, l2_bytes: int,
                       dataflow: str, kernel_name: str) -> str:
    """Return a Timeloop v0.4 architecture YAML string for one kernel run."""
    l1_depth = _bytes_to_depth(l1_bytes)
    l2_depth = _bytes_to_depth(l2_bytes)
    glb_ds, reg_ds = _dataflow_dataspace_constraints(dataflow, kernel_name)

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


def _make_decode_stage_workload(kernel_name: str, stage_len: int, run_tag: str) -> str:
    """Materialize a temporary decode workload YAML with one staged KV length.

    For decode_qk, staged length maps to N.
    For decode_sv, staged length maps to K.

    Returns the temporary workload filename relative to WORKLOAD_DIR.
    """
    if kernel_name not in {"decode_qk", "decode_sv"}:
        raise ValueError(f"Unsupported decode kernel for staged workload: {kernel_name}")

    base_path = WORKLOAD_DIR / KERNEL_FILES[kernel_name]
    data = yaml.safe_load(base_path.read_text())
    instance = data["problem"]["instance"]

    if kernel_name == "decode_qk":
        instance["N"] = int(stage_len)
    else:
        instance["K"] = int(stage_len)

    tmp_name = f"_tmp_{run_tag}_{kernel_name}_L{stage_len}.yaml"
    tmp_path = WORKLOAD_DIR / tmp_name
    tmp_path.write_text(yaml.safe_dump(data, sort_keys=False))
    return tmp_name


def _linear_interp(x: float, xs: list[int], ys: list[float]) -> float:
    """Piecewise-linear interpolation with endpoint clamping."""
    if len(xs) != len(ys) or not xs:
        raise ValueError("xs and ys must be non-empty and have same length")
    if xs != sorted(xs):
        raise ValueError("xs must be sorted in ascending order")

    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]

    for i in range(1, len(xs)):
        if x <= xs[i]:
            x0, x1 = xs[i - 1], xs[i]
            y0, y1 = ys[i - 1], ys[i]
            if x1 == x0:
                return y1
            alpha = (x - x0) / (x1 - x0)
            return y0 + alpha * (y1 - y0)
    return ys[-1]


def _interpolated_decode_total(stage_lengths: list[int], stage_values: list[float],
                               start_len: int, steps: int) -> float:
    """Aggregate decode cost over token lengths using linear interpolation."""
    if steps <= 0:
        return 0.0

    total = 0.0
    for token_len in range(start_len, start_len + steps):
        total += _linear_interp(float(token_len), stage_lengths, stage_values)
    return total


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
    Execute Timeloop runs for one (dataflow, shape, l1, l2) config.

    Prefill kernels are run once each.
    Decode kernels are run at 3 fixed stage lengths, then aggregated over the
    full decode window by linear interpolation.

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

    constraints_by_df = {
        "WS": "constraints_ws.yaml",
        "OS": "constraints_os.yaml",
        "IS": "constraints_is.yaml",
        "KVS": "constraints_kvs.yaml",
    }
    constraints_file = constraints_by_df[df]

    # ── Prefill runs ─────────────────────────────────────────────────────
    prefill_stats = {}
    for kernel_name in ("prefill_qk", "prefill_sv"):
        out_dir = run_root / kernel_name
        out_dir.mkdir(parents=True, exist_ok=True)

        # Generate one architecture per kernel to allow decode-aware KVS behavior.
        arch_data = generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes, df, kernel_name)
        arch_path = run_root / f"arch_{tag}_{kernel_name}.yaml"
        with open(arch_path, "w") as f:
            f.write(arch_data)

        ok = _run_timeloop(arch_path, KERNEL_FILES[kernel_name], constraints_file, out_dir)
        if not ok:
            print(f"  [FAIL] {tag} / {kernel_name}")
            return None
        prefill_stats[kernel_name] = parse_result(out_dir)

    # ── Decode staged runs ───────────────────────────────────────────────
    decode_stage_stats = {"decode_qk": {}, "decode_sv": {}}
    for kernel_name in ("decode_qk", "decode_sv"):
        # Reuse one generated architecture per decode kernel for all stages.
        arch_data = generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes, df, kernel_name)
        arch_path = run_root / f"arch_{tag}_{kernel_name}.yaml"
        with open(arch_path, "w") as f:
            f.write(arch_data)

        for stage_len in DECODE_STAGE_LENGTHS:
            out_dir = run_root / f"{kernel_name}_L{stage_len}"
            out_dir.mkdir(parents=True, exist_ok=True)

            tmp_problem_file = _make_decode_stage_workload(kernel_name, stage_len, tag)
            tmp_problem_path = WORKLOAD_DIR / tmp_problem_file
            try:
                ok = _run_timeloop(arch_path, tmp_problem_file, constraints_file, out_dir)
            finally:
                if tmp_problem_path.exists():
                    tmp_problem_path.unlink()

            if not ok:
                print(f"  [FAIL] {tag} / {kernel_name}_L{stage_len}")
                return None

            decode_stage_stats[kernel_name][stage_len] = parse_result(out_dir)

    # ── Verify all kernels produced usable results ───────────────────────
    for name, s in prefill_stats.items():
        if not s.get("energy_pJ") or not s.get("cycles"):
            print(f"  [INCOMPLETE] {tag} / {name} – missing stats")
            return None

    for kernel_name in ("decode_qk", "decode_sv"):
        for stage_len in DECODE_STAGE_LENGTHS:
            s = decode_stage_stats[kernel_name][stage_len]
            if not s.get("energy_pJ") or not s.get("cycles"):
                print(f"  [INCOMPLETE] {tag} / {kernel_name}_L{stage_len} – missing stats")
                return None

    # Compute combined inference cost.
    # Per single GQA group, per attention layer:
    #   prefill once + decode aggregated by stage interpolation.
    E_prefill = prefill_stats["prefill_qk"]["energy_pJ"] + prefill_stats["prefill_sv"]["energy_pJ"]
    T_prefill = prefill_stats["prefill_qk"]["cycles"]     + prefill_stats["prefill_sv"]["cycles"]

    qk_energy_samples = [decode_stage_stats["decode_qk"][L]["energy_pJ"] for L in DECODE_STAGE_LENGTHS]
    qk_cycle_samples  = [decode_stage_stats["decode_qk"][L]["cycles"]    for L in DECODE_STAGE_LENGTHS]
    sv_energy_samples = [decode_stage_stats["decode_sv"][L]["energy_pJ"] for L in DECODE_STAGE_LENGTHS]
    sv_cycle_samples  = [decode_stage_stats["decode_sv"][L]["cycles"]    for L in DECODE_STAGE_LENGTHS]

    E_decode_total_qk = _interpolated_decode_total(
        DECODE_STAGE_LENGTHS, qk_energy_samples,
        start_len=DECODE_INTERP_START_LEN,
        steps=DECODE_INTERP_STEPS,
    )
    T_decode_total_qk = _interpolated_decode_total(
        DECODE_STAGE_LENGTHS, qk_cycle_samples,
        start_len=DECODE_INTERP_START_LEN,
        steps=DECODE_INTERP_STEPS,
    )
    E_decode_total_sv = _interpolated_decode_total(
        DECODE_STAGE_LENGTHS, sv_energy_samples,
        start_len=DECODE_INTERP_START_LEN,
        steps=DECODE_INTERP_STEPS,
    )
    T_decode_total_sv = _interpolated_decode_total(
        DECODE_STAGE_LENGTHS, sv_cycle_samples,
        start_len=DECODE_INTERP_START_LEN,
        steps=DECODE_INTERP_STEPS,
    )

    E_decode_total = E_decode_total_qk + E_decode_total_sv
    T_decode_total = T_decode_total_qk + T_decode_total_sv

    # Representative one-step decode metric uses middle stage for compatibility.
    rep_stage = DECODE_STAGE_LENGTHS[len(DECODE_STAGE_LENGTHS) // 2]
    E_decode_step_qk = decode_stage_stats["decode_qk"][rep_stage]["energy_pJ"]
    E_decode_step_sv = decode_stage_stats["decode_sv"][rep_stage]["energy_pJ"]
    T_decode_step_qk = decode_stage_stats["decode_qk"][rep_stage]["cycles"]
    T_decode_step_sv = decode_stage_stats["decode_sv"][rep_stage]["cycles"]

    total_energy = (E_prefill + E_decode_total) * NUM_GROUPS
    total_cycles = T_prefill + T_decode_total
    area_mm2     = prefill_stats["prefill_qk"].get("area_mm2") or 0.0
    edap         = total_energy * total_cycles * area_mm2

    result = {
        "dataflow":       df,
        "mesh_x":         mesh_x,
        "mesh_y":         mesh_y,
        "num_pes":        mesh_x * mesh_y,
        "l1_B":           l1_bytes,
        "l2_KB":          l2_bytes // 1024,
        # Per-kernel energy (pJ, one GQA group)
        "E_prefill_qk":   prefill_stats["prefill_qk"]["energy_pJ"],
        "E_prefill_sv":   prefill_stats["prefill_sv"]["energy_pJ"],
        "E_decode_qk":    E_decode_step_qk,
        "E_decode_sv":    E_decode_step_sv,
        # Per-kernel cycles (one GQA group)
        "T_prefill_qk":   prefill_stats["prefill_qk"]["cycles"],
        "T_prefill_sv":   prefill_stats["prefill_sv"]["cycles"],
        "T_decode_qk":    T_decode_step_qk,
        "T_decode_sv":    T_decode_step_sv,
        # Utilisation
        "util_prefill_qk": prefill_stats["prefill_qk"].get("utilization", 0.0),
        "util_decode_qk":  decode_stage_stats["decode_qk"][rep_stage].get("utilization", 0.0),
        # Decode metadata
        "decode_model": "fixed_stages_interpolated",
        "decode_stage_lengths": ",".join(str(L) for L in DECODE_STAGE_LENGTHS),
        "decode_steps": DECODE_INTERP_STEPS,
        "decode_start_len": DECODE_INTERP_START_LEN,
        "decode_end_len": DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1,
        "decode_len_sum": DECODE_INTERP_STEPS * (
            DECODE_INTERP_START_LEN + (DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1)
        ) / 2.0,
        # Derived combined metrics
        "E_prefill_total":  E_prefill,
        "E_decode_step_total": E_decode_total / DECODE_INTERP_STEPS,
        "E_decode_total":   E_decode_total,
        "T_prefill_total":  T_prefill,
        "T_decode_step_total": T_decode_total / DECODE_INTERP_STEPS,
        "T_decode_total":   T_decode_total,
        "total_energy_pJ":  total_energy,
        "total_cycles":     total_cycles,
        "area_mm2":         area_mm2,
        "edap":             edap,
    }

    for stage_len in DECODE_STAGE_LENGTHS:
        result[f"E_decode_qk_L{stage_len}"] = decode_stage_stats["decode_qk"][stage_len]["energy_pJ"]
        result[f"T_decode_qk_L{stage_len}"] = decode_stage_stats["decode_qk"][stage_len]["cycles"]
        result[f"E_decode_sv_L{stage_len}"] = decode_stage_stats["decode_sv"][stage_len]["energy_pJ"]
        result[f"T_decode_sv_L{stage_len}"] = decode_stage_stats["decode_sv"][stage_len]["cycles"]

    return result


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
    print(f"  Decode stages (fixed): {DECODE_STAGE_LENGTHS}")
    print(f"  Decode interpolation range: [{DECODE_INTERP_START_LEN}, "
          f"{DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1}] over {DECODE_INTERP_STEPS} steps")
    print(f"  KV groups: {NUM_GROUPS}")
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
