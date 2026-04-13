#!/usr/bin/env python3
"""
pad_sweep.py  —  Phase-Adaptive Dataflow (PAD) Sweep
=====================================================
Derived from joint_dse_sweep.py (Round 2).

PAD uses empirically identified best dataflows per inference phase:
    PAD_PREFILL_DF = "WS"   (wins prefill EDAP on 59.2% of configs)
    PAD_DECODE_DF  = "IS"   (wins decode  EDAP on 100%  of configs)

For each hardware config (shape × L1 × L2), PAD runs:
    - prefill kernels  →  WS constraints + WS arch
    - decode  kernels  →  IS constraints + IS arch

No hardware changes. Same physical memory hierarchy as the base sweep.
Only the dataspace routing constraints change at the phase boundary.

Design space (unchanged from base sweep):
    ARRAY_SHAPES  : (4,4), (8,8), (4,16), (16,4), (16,16)
    L1_DEPTHS     : 1024, 2048, 4096, 8192
    L2_SIZES_KB   : 32, 64, 128, 256, 512, 1024
    Total configs : 5 × 4 × 6 = 120

Each config runs 8 Timeloop jobs (2 prefill + 6 decode stages)
→ 960 total simulations.

Usage
-----
    python sweeps/pad_sweep.py              # single-threaded
    python sweeps/pad_sweep.py --threads 4  # parallel
"""

import argparse
import csv
import itertools
import os
import re
import shutil
import textwrap
import threading
from pathlib import Path

import yaml

# ── Optional parallel execution ───────────────────────────────────────────
try:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    HAS_PARALLEL = True
except ImportError:
    HAS_PARALLEL = False

# ── Try pytimeloop first (Docker), fall back to subprocess ────────────────
try:
    import pytimeloop.timeloopfe.v4 as tl
    HAS_PYTIMELOOP = True
except ImportError:
    HAS_PYTIMELOOP = False
    print("[WARN] pytimeloop not found – falling back to subprocess mode.")
    import subprocess

# ══════════════════════════════════════════════════════════════════════════
# Workspace resolution
# ══════════════════════════════════════════════════════════════════════════

_DOCKER_WS = Path("/home/workspace")
_LOCAL_WS  = Path(__file__).resolve().parents[1]
WORKSPACE  = _DOCKER_WS if (_DOCKER_WS / "top.yaml.jinja").exists() else _LOCAL_WS

RESULTS_ROOT = WORKSPACE / "results" / "pad_sweep"
TOP_JINJA    = WORKSPACE / "top.yaml.jinja"
ARCH_DIR     = WORKSPACE / "arch"
MAPSPACE_DIR = WORKSPACE / "mapspace"
WORKLOAD_DIR = WORKSPACE / "workloads"

# ══════════════════════════════════════════════════════════════════════════
# PAD configuration  (derived from Phase 2 analysis)
# ══════════════════════════════════════════════════════════════════════════

PAD_PREFILL_DF = "WS"   # wins prefill EDAP on 59.2% of hardware configs
PAD_DECODE_DF  = "IS"   # wins decode  EDAP on 100%  of hardware configs

# ── Dataflows available (KVS excluded) ───────────────────────────────────
# DATAFLOWS = ["WS", "OS", "IS"]   # base sweep dataflows — not used here
# DATAFLOWS = ["KVS"]              # removed — analytically unsound
DATAFLOWS = ["PAD"]                # this sweep runs PAD only

CONSTRAINTS_MAP = {
    "WS": "constraints_ws.yaml",
    "OS": "constraints_os.yaml",
    "IS": "constraints_is.yaml",
    # "KVS": "constraints_kvs.yaml",   # excluded
}

# ══════════════════════════════════════════════════════════════════════════
# LLaMA-3-8B GQA parameters
# ══════════════════════════════════════════════════════════════════════════

NUM_KV_GROUPS    = 8
NUM_DECODE_STEPS = 512

DECODE_INTERP_START_LEN = 512
DECODE_INTERP_STEPS     = NUM_DECODE_STEPS

DECODE_STAGE_LENGTHS = [
    DECODE_INTERP_START_LEN,
    DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS // 2,
    DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1,
]

MAC_ARRAY_WIDTH = 8

# ══════════════════════════════════════════════════════════════════════════
# Design space  (identical to base sweep — dataflow axis replaced by PAD)
# ══════════════════════════════════════════════════════════════════════════

ARRAY_SHAPES = [
    (4,  4),
    (8,  8),
    (4,  16),
    (16, 4),
    (16, 16),
]

L1_DEPTHS = [
    1024,
    2048,
    4096,   # Simba baseline
    8192,
]

L2_SIZES_KB = [
     32,
     64,    # Simba baseline
    128,
    256,
    512,
   1024,
]

KERNEL_FILES = {
    "prefill_qk": "prefill_qk.yaml",
    "prefill_sv": "prefill_sv.yaml",
    "decode_qk":  "decode_qk.yaml",
    "decode_sv":  "decode_sv.yaml",
}

SIMBA_BASELINE = {
    "dataflow": "WS",
    "mesh_x":   4,
    "mesh_y":   4,
    "l1_B":     4096,
    "l2_KB":    64,
}

# ══════════════════════════════════════════════════════════════════════════
# Incremental CSV writer
# ══════════════════════════════════════════════════════════════════════════

_csv_lock           = threading.Lock()
_csv_header_written = False


def _append_result_to_csv(result: dict, csv_path: Path) -> None:
    global _csv_header_written
    with _csv_lock:
        write_header = not _csv_header_written and not csv_path.exists()
        with open(csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(result.keys()))
            if write_header:
                writer.writeheader()
            writer.writerow(result)
        _csv_header_written = True


# ══════════════════════════════════════════════════════════════════════════
# PAD phase resolution
# ══════════════════════════════════════════════════════════════════════════

def _resolve_effective_df(kernel_name: str) -> str:
    """
    Return the effective static dataflow for a given kernel under PAD.

    PAD is not a hardware dataflow — it is a compile-time policy that
    selects the empirically optimal static dataflow per inference phase:
        prefill kernels  →  PAD_PREFILL_DF  (WS)
        decode  kernels  →  PAD_DECODE_DF   (IS)
    """
    if kernel_name.startswith("decode_"):
        return PAD_DECODE_DF
    return PAD_PREFILL_DF


def _resolve_constraints(kernel_name: str) -> str:
    """Return the constraints file for the effective dataflow of kernel_name."""
    return CONSTRAINTS_MAP[_resolve_effective_df(kernel_name)]


# ══════════════════════════════════════════════════════════════════════════
# Architecture generation
# ══════════════════════════════════════════════════════════════════════════

def _bytes_to_depth(size_bytes: int) -> int:
    return max(1, size_bytes // 8)


def _dataflow_dataspace_constraints(dataflow: str) -> tuple[dict, dict]:
    """
    Return (glb_constraints, reg_constraints) for a static dataflow.
    Only WS, OS, IS are valid here — KVS is excluded from this sweep.
    """
    df = dataflow.upper()

    if df == "WS":
        glb = {"keep": ["A", "Z"], "bypass": ["B"]}
        reg = {"keep": ["B"],      "bypass": ["A", "Z"]}
    elif df == "OS":
        glb = {"keep": ["A", "B"], "bypass": ["Z"]}
        reg = {"keep": ["Z"],      "bypass": ["A", "B"]}
    elif df == "IS":
        glb = {"keep": ["A", "Z"], "bypass": ["B"]}
        reg = {"keep": ["A"],      "bypass": ["B", "Z"]}
    # elif df == "KVS":   # excluded — analytically unsound for Timeloop
    #     ...
    else:
        raise ValueError(f"Unknown dataflow '{dataflow}'. Valid: WS, OS, IS")

    return glb, reg


def generate_arch_yaml(
        mesh_x: int, mesh_y: int,
        l1_bytes: int, l2_bytes: int,
        kernel_name: str,           # used to resolve effective PAD dataflow
) -> str:
    """
    Generate Timeloop v0.4 architecture YAML for one PAD kernel run.

    The effective dataflow is resolved per kernel:
        prefill_* → WS   (PAD_PREFILL_DF)
        decode_*  → IS   (PAD_DECODE_DF)

    Sequential L1 buffers (InputBuffer / WeightBuffer / AccumBuffer) replace
    the original !Parallel block to avoid the Timeloop v0.4 Catch-22 where
    !Parallel requires every dataspace to be hard-kept in exactly one branch,
    preventing the mapper from streaming B through GlobalBuffer on large tiles.
    """
    effective_df = _resolve_effective_df(kernel_name)
    glb_ds, reg_ds = _dataflow_dataspace_constraints(effective_df)

    l2_depth     = _bytes_to_depth(l2_bytes)
    weight_depth = _bytes_to_depth(l1_bytes)
    input_depth  = max(64, _bytes_to_depth(l1_bytes // 4))
    accum_depth  = 512
    accum_width  = 48
    reg_depth    = 64
    num_vmacs    = MAC_ARRAY_WIDTH

    glb_keep        = ", ".join(glb_ds["keep"])
    glb_bypass      = ", ".join(glb_ds["bypass"])
    reg_keep        = ", ".join(reg_ds["keep"])
    reg_bypass      = ", ".join(reg_ds["bypass"])
    glb_bypass_yaml = f"[{glb_bypass}]" if glb_bypass else "[]"
    reg_bypass_yaml = f"[{reg_bypass}]" if reg_bypass else "[]"

    return textwrap.dedent(f"""\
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
                  name: GlobalBuffer
                  class: SRAM
                  attributes:
                      depth: {l2_depth}
                      width: 64
                      datawidth: DATAWIDTH
                  constraints:
                      dataspace:
                          keep: [{glb_keep}]
                          bypass: {glb_bypass_yaml}

                - !Container
                  name: PE_Array
                  spatial: {{meshX: {mesh_x}, meshY: {mesh_y}}}
                  constraints:
                      spatial:
                          permutation: [M, N, K]
                          split: 1

                - !Component
                  name: InputBuffer
                  class: SRAM
                  subclass: register_file
                  attributes:
                      depth: {input_depth}
                      width: 64
                      datawidth: DATAWIDTH
                  constraints:
                      dataspace: {{keep: [A], bypass: [B, Z]}}

                - !Component
                  name: WeightBuffer
                  class: SRAM
                  subclass: register_file
                  attributes:
                      depth: {weight_depth}
                      width: 64
                      datawidth: DATAWIDTH
                  constraints:
                      dataspace: {{bypass: [A, Z]}}

                - !Component
                  name: AccumBuffer
                  class: SRAM
                  subclass: register_file
                  attributes:
                      depth: {accum_depth}
                      width: {accum_width}
                      datawidth: 24
                  constraints:
                      dataspace: {{keep: [Z], bypass: [A, B]}}

                - !Container
                  name: VectorMAC_Array
                  spatial: {{meshX: {num_vmacs}}}
                  constraints:
                      spatial:
                          factors: [M=1, N=1]
                          permutation: [K, M, N]

                - !Component
                  name: WeightRegs
                  class: SRAM
                  subclass: register_file
                  attributes:
                      depth: {reg_depth}
                      width: 64
                      datawidth: DATAWIDTH
                  constraints:
                      dataspace:
                          keep: [{reg_keep}]
                          bypass: {reg_bypass_yaml}

                - !Component
                  name: VMAC
                  class: intmac
                  attributes:
                      multiplier_width: DATAWIDTH
                      adder_width: 24
    """)


# ══════════════════════════════════════════════════════════════════════════
# Workload mutation for staged decode
# ══════════════════════════════════════════════════════════════════════════

def _pad_to_multiple(value: int, multiple: int) -> int:
    remainder = value % multiple
    return value if remainder == 0 else value + (multiple - remainder)


def _make_decode_stage_workload(kernel_name: str, stage_len: int,
                                run_tag: str) -> str:
    """
    Write a temporary decode workload YAML for one staged KV-cache length.
    K is padded to a multiple of MAC_ARRAY_WIDTH for decode_sv to satisfy
    the VectorMAC spatial tiling constraint.
    PID is embedded in the filename to prevent parallel worker collisions.
    """
    if kernel_name not in {"decode_qk", "decode_sv"}:
        raise ValueError(f"Invalid decode kernel: '{kernel_name}'")

    base_path = WORKLOAD_DIR / KERNEL_FILES[kernel_name]
    data      = yaml.safe_load(base_path.read_text())
    instance  = data["problem"]["instance"]

    if kernel_name == "decode_qk":
        instance["N"] = int(stage_len)
    else:
        padded_k = _pad_to_multiple(int(stage_len), MAC_ARRAY_WIDTH)
        if padded_k != stage_len:
            print(f"    [K-pad] {kernel_name} L{stage_len}: K {stage_len} -> {padded_k}")
        instance["K"] = padded_k

    tmp_name = f"_tmp_pid{os.getpid()}_{run_tag}_{kernel_name}_L{stage_len}.yaml"
    (WORKLOAD_DIR / tmp_name).write_text(yaml.safe_dump(data, sort_keys=False))
    return tmp_name


# ══════════════════════════════════════════════════════════════════════════
# Linear interpolation
# ══════════════════════════════════════════════════════════════════════════

def _linear_interp(x: float, xs: list, ys: list) -> float:
    if not xs or len(xs) != len(ys):
        raise ValueError("xs and ys must be non-empty with equal length.")
    if xs != sorted(xs):
        raise ValueError("xs must be sorted ascending.")
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            x0, x1 = xs[i - 1], xs[i]
            y0, y1 = ys[i - 1], ys[i]
            alpha   = (x - x0) / (x1 - x0) if x1 != x0 else 1.0
            return y0 + alpha * (y1 - y0)
    return ys[-1]


def _interpolated_decode_total(stage_lengths: list, stage_values: list,
                               start_len: int, steps: int) -> float:
    if steps <= 0:
        return 0.0
    return sum(
        _linear_interp(float(kv_len), stage_lengths, stage_values)
        for kv_len in range(start_len, start_len + steps)
    )


# ══════════════════════════════════════════════════════════════════════════
# Result parsing
# ══════════════════════════════════════════════════════════════════════════

def _parse_stats_file(stats_path: Path) -> dict:
    text = stats_path.read_text()
    out  = {}

    def _find(pattern, cast=float):
        m = re.search(pattern, text, re.MULTILINE)
        return cast(m.group(1)) if m else None

    summary = re.search(
        r"Summary Stats\s*-+.*?"
        r"Utilization:\s*([\d.]+)%.*?"
        r"Cycles:\s*(\d+).*?"
        r"Energy:\s*([\d.e+\-]+)\s*(uJ|pJ)",
        text, re.DOTALL,
    )
    if summary:
        out["utilization"] = float(summary.group(1))
        out["cycles"]      = int(summary.group(2))
        e_val, e_unit      = float(summary.group(3)), summary.group(4)
        out["energy_pJ"]   = e_val * (1e6 if e_unit == "uJ" else 1.0)
    else:
        out["energy_pJ"]   = _find(r"Energy\s*:\s*([\d.e+\-]+)\s*pJ")
        out["cycles"]      = _find(r"Cycles:\s+(\d+)", int)
        out["utilization"] = _find(r"Utilization:\s+([\d.]+)")

    out["dram_accesses"] = _find(r"DRAM.*?Accesses.*?:\s+(\d+)", int)
    return out


def _parse_art_total_area_mm2(art_summary_path: Path):
    if not art_summary_path.exists():
        return None
    data  = yaml.safe_load(art_summary_path.read_text())
    table = data.get("ART_summary", {}).get("table_summary", [])
    if not table:
        return None
    total_um2 = 0.0
    for entry in table:
        name      = str(entry.get("name", ""))
        area_each = float(entry.get("area", 0.0))
        m         = re.search(r"\[(\d+)\.\.(\d+)\]", name)
        instances = (int(m.group(2)) - int(m.group(1)) + 1) if m else 1
        total_um2 += area_each * max(0, instances)
    return total_um2 / 1e6


def parse_result(output_dir: Path) -> dict:
    stats_file = output_dir / "timeloop-mapper.stats.txt"
    if not stats_file.exists():
        return {}
    out = _parse_stats_file(stats_file)
    out["area_mm2"] = _parse_art_total_area_mm2(
        output_dir / "timeloop-mapper.ART_summary.yaml")
    return out


# ══════════════════════════════════════════════════════════════════════════
# Timeloop runner
# ══════════════════════════════════════════════════════════════════════════

def _run_timeloop(arch_path: Path, problem_file: str,
                  constraints_file: str, out_dir: Path) -> bool:
    if HAS_PYTIMELOOP:
        return _run_timeloop_pytimeloop(arch_path, problem_file,
                                        constraints_file, out_dir)
    return _run_timeloop_subprocess(arch_path, problem_file,
                                    constraints_file, out_dir)


def _run_timeloop_pytimeloop(arch_path, problem_file, constraints_file,
                              out_dir):
    tmp_arch = out_dir / f"_arch_tmp_{os.getpid()}.yaml"
    try:
        shutil.copy(arch_path, tmp_arch)
        spec = tl.Specification.from_yaml_files(
            str(TOP_JINJA),
            jinja_parse_data={
                "arch":        str(tmp_arch),
                "problem":     problem_file,
                "constraints": constraints_file,
            },
        )
        tl.call_mapper(spec, output_dir=str(out_dir))
        return True
    except Exception as exc:
        print(f"    [pytimeloop] {exc}")
        return False
    finally:
        if tmp_arch.exists():
            tmp_arch.unlink()


def _run_timeloop_subprocess(arch_path, problem_file, constraints_file,
                              out_dir):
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
    r = subprocess.run(cmd, capture_output=True, text=True,
                       cwd=str(WORKSPACE))
    if r.returncode != 0:
        print(f"    [timeloop-mapper stderr] {r.stderr[:400]}")
    return r.returncode == 0


# ══════════════════════════════════════════════════════════════════════════
# Single-configuration runner
# ══════════════════════════════════════════════════════════════════════════

def _run_config(config: dict, csv_path: Path = None) -> dict | None:
    """
    Run all Timeloop kernels for one PAD config.

    Prefill kernels use PAD_PREFILL_DF (WS) arch + constraints.
    Decode  kernels use PAD_DECODE_DF  (IS) arch + constraints.
    Both are resolved via _resolve_effective_df() per kernel.
    """
    mesh_x   = config["mesh_x"]
    mesh_y   = config["mesh_y"]
    l1_depth = config["l1_B"]
    l1_bytes = l1_depth * 8
    l2_bytes = config["l2_bytes"]

    run_tag  = (f"dfPAD_pe{mesh_x}x{mesh_y}"
                f"_l1={l1_bytes // 1024}KB_l2={l2_bytes // 1024}KB")
    run_root = RESULTS_ROOT / run_tag
    run_root.mkdir(parents=True, exist_ok=True)

    # ── Prefill runs  (effective df = WS) ────────────────────────────────
    prefill_stats = {}
    for kernel_name in ("prefill_qk", "prefill_sv"):
        out_dir = run_root / kernel_name
        out_dir.mkdir(parents=True, exist_ok=True)

        arch_path = run_root / f"arch_{run_tag}_{kernel_name}.yaml"
        arch_path.write_text(
            generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes,
                               kernel_name))   # effective_df resolved inside

        constraints_file = _resolve_constraints(kernel_name)
        if not _run_timeloop(arch_path, KERNEL_FILES[kernel_name],
                             constraints_file, out_dir):
            print(f"  [FAIL] {run_tag} / {kernel_name}")
            return None
        prefill_stats[kernel_name] = parse_result(out_dir)

    # ── Decode staged runs  (effective df = IS) ───────────────────────────
    decode_stage_stats = {"decode_qk": {}, "decode_sv": {}}

    for kernel_name in ("decode_qk", "decode_sv"):
        arch_path = run_root / f"arch_{run_tag}_{kernel_name}.yaml"
        arch_path.write_text(
            generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes,
                               kernel_name))   # effective_df resolved inside

        constraints_file = _resolve_constraints(kernel_name)

        for stage_len in DECODE_STAGE_LENGTHS:
            out_dir = run_root / f"{kernel_name}_L{stage_len}"
            out_dir.mkdir(parents=True, exist_ok=True)

            tmp_file = _make_decode_stage_workload(kernel_name, stage_len,
                                                   run_tag)
            tmp_path = WORKLOAD_DIR / tmp_file
            try:
                ok = _run_timeloop(arch_path, tmp_file,
                                   constraints_file, out_dir)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

            if not ok:
                print(f"  [FAIL] {run_tag} / {kernel_name}_L{stage_len}")
                return None
            decode_stage_stats[kernel_name][stage_len] = parse_result(out_dir)

    # ── Verify completeness ───────────────────────────────────────────────
    for name, s in prefill_stats.items():
        if not s.get("energy_pJ") or not s.get("cycles"):
            print(f"  [INCOMPLETE] {run_tag} / {name}")
            return None
    for kn in ("decode_qk", "decode_sv"):
        for sl in DECODE_STAGE_LENGTHS:
            s = decode_stage_stats[kn][sl]
            if not s.get("energy_pJ") or not s.get("cycles"):
                print(f"  [INCOMPLETE] {run_tag} / {kn}_L{sl}")
                return None

    # ── Aggregate ─────────────────────────────────────────────────────────
    energy_prefill = (prefill_stats["prefill_qk"]["energy_pJ"]
                      + prefill_stats["prefill_sv"]["energy_pJ"])
    cycles_prefill = (prefill_stats["prefill_qk"]["cycles"]
                      + prefill_stats["prefill_sv"]["cycles"])

    def _interp_total(kn, metric):
        samples = [decode_stage_stats[kn][L][metric]
                   for L in DECODE_STAGE_LENGTHS]
        return _interpolated_decode_total(
            DECODE_STAGE_LENGTHS, samples,
            DECODE_INTERP_START_LEN, DECODE_INTERP_STEPS)

    energy_decode_total = (_interp_total("decode_qk", "energy_pJ")
                           + _interp_total("decode_sv", "energy_pJ"))
    cycles_decode_total = (_interp_total("decode_qk", "cycles")
                           + _interp_total("decode_sv", "cycles"))

    rep_stage    = DECODE_STAGE_LENGTHS[len(DECODE_STAGE_LENGTHS) // 2]
    total_energy = (energy_prefill + energy_decode_total) * NUM_KV_GROUPS
    total_cycles = cycles_prefill + cycles_decode_total
    area_mm2     = prefill_stats["prefill_qk"].get("area_mm2") or 0.0
    edap         = total_energy * total_cycles * area_mm2

    result = {
        # ── Identity ──────────────────────────────────────────────────────
        "dataflow":               "PAD",
        "pad_prefill_df":         PAD_PREFILL_DF,
        "pad_decode_df":          PAD_DECODE_DF,
        "mesh_x":                 mesh_x,
        "mesh_y":                 mesh_y,
        "num_pes":                mesh_x * mesh_y,
        "l1_B":                   l1_depth,
        "l2_KB":                  l2_bytes // 1024,
        "l1_weight_kB":           l1_bytes // 1024,
        # ── Per-kernel energy ─────────────────────────────────────────────
        "energy_prefill_qk_pJ":   prefill_stats["prefill_qk"]["energy_pJ"],
        "energy_prefill_sv_pJ":   prefill_stats["prefill_sv"]["energy_pJ"],
        "energy_decode_qk_repr_pJ": decode_stage_stats["decode_qk"][rep_stage]["energy_pJ"],
        "energy_decode_sv_repr_pJ": decode_stage_stats["decode_sv"][rep_stage]["energy_pJ"],
        # ── Per-kernel cycles ─────────────────────────────────────────────
        "cycles_prefill_qk":      prefill_stats["prefill_qk"]["cycles"],
        "cycles_prefill_sv":      prefill_stats["prefill_sv"]["cycles"],
        "cycles_decode_qk_repr":  decode_stage_stats["decode_qk"][rep_stage]["cycles"],
        "cycles_decode_sv_repr":  decode_stage_stats["decode_sv"][rep_stage]["cycles"],
        # ── Utilisation ───────────────────────────────────────────────────
        "util_prefill_qk_pct":    prefill_stats["prefill_qk"].get("utilization", 0.0),
        "util_decode_qk_pct":     decode_stage_stats["decode_qk"][rep_stage].get("utilization", 0.0),
        # ── Aggregated totals ─────────────────────────────────────────────
        "energy_prefill_total_pJ":   energy_prefill,
        "energy_decode_total_pJ":    energy_decode_total,
        "energy_decode_per_step_pJ": energy_decode_total / DECODE_INTERP_STEPS,
        "cycles_prefill_total":      cycles_prefill,
        "cycles_decode_total":       cycles_decode_total,
        "cycles_decode_per_step":    cycles_decode_total / DECODE_INTERP_STEPS,
        "total_energy_pJ":           total_energy,
        "total_cycles":              total_cycles,
        "area_mm2":                  area_mm2,
        "edap":                      edap,
        # ── Metadata ──────────────────────────────────────────────────────
        "decode_model":           "3_stage_linear_interp",
        "decode_stage_lengths":   ",".join(str(L) for L in DECODE_STAGE_LENGTHS),
        "decode_steps":           DECODE_INTERP_STEPS,
        "decode_start_len":       DECODE_INTERP_START_LEN,
        "decode_end_len":         DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1,
        "decode_rep_stage":       rep_stage,
        "k_pad_applied":          any(
            _pad_to_multiple(L, MAC_ARRAY_WIDTH) != L
            for L in DECODE_STAGE_LENGTHS
        ),
    }

    # Per-stage decode columns (mirrors base sweep CSV schema)
    for stage_len in DECODE_STAGE_LENGTHS:
        result[f"energy_decode_qk_L{stage_len}_pJ"] = decode_stage_stats["decode_qk"][stage_len]["energy_pJ"]
        result[f"cycles_decode_qk_L{stage_len}"]    = decode_stage_stats["decode_qk"][stage_len]["cycles"]
        result[f"energy_decode_sv_L{stage_len}_pJ"] = decode_stage_stats["decode_sv"][stage_len]["energy_pJ"]
        result[f"cycles_decode_sv_L{stage_len}"]    = decode_stage_stats["decode_sv"][stage_len]["cycles"]

    if csv_path is not None:
        _append_result_to_csv(result, csv_path)

    return result


# ══════════════════════════════════════════════════════════════════════════
# Parallel wrapper
# ══════════════════════════════════════════════════════════════════════════

def _run_config_parallel(args):
    config, csv_path = args
    return _run_config(config, csv_path=csv_path)


# ══════════════════════════════════════════════════════════════════════════
# Main sweep
# ══════════════════════════════════════════════════════════════════════════

def build_configs() -> list[dict]:
    """120 hardware configs: 5 shapes × 4 L1 depths × 6 L2 sizes."""
    configs = []
    for shape, l1_depth, l2_KB in itertools.product(
            ARRAY_SHAPES, L1_DEPTHS, L2_SIZES_KB):
        configs.append({
            "mesh_x":   shape[0],
            "mesh_y":   shape[1],
            "l1_B":     l1_depth,
            "l2_bytes": l2_KB * 1024,
        })
    return configs


def run_sweep(num_threads: int = 1, csv_path: Path = None):
    global _csv_header_written

    if not TOP_JINJA.exists():
        raise RuntimeError(f"top.yaml.jinja not found at {TOP_JINJA}.")
    if not HAS_PYTIMELOOP and shutil.which("timeloop-mapper") is None:
        raise RuntimeError("Neither pytimeloop nor timeloop-mapper found.")

    _csv_header_written = csv_path is not None and csv_path.exists()

    configs = build_configs()
    total   = len(configs)

    print(f"\nPAD Sweep — {total} configurations × 8 runs = {total * 8} simulations")
    print(f"  PAD_PREFILL_DF : {PAD_PREFILL_DF}  (prefill kernels)")
    print(f"  PAD_DECODE_DF  : {PAD_DECODE_DF}   (decode  kernels)")
    print(f"  PE shapes      : {ARRAY_SHAPES}")
    print(f"  L1 depths      : {L1_DEPTHS}")
    print(f"  L2 sizes       : {L2_SIZES_KB} KB")
    print(f"  Decode stages  : {DECODE_STAGE_LENGTHS}")
    print(f"  Output CSV     : {csv_path}\n")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    results, failed = [], 0

    if num_threads > 1 and HAS_PARALLEL:
        args_list = [(c, csv_path) for c in configs]
        with ProcessPoolExecutor(max_workers=num_threads) as pool:
            futures = {pool.submit(_run_config_parallel, a): a[0]
                       for a in args_list}
            for i, fut in enumerate(as_completed(futures), 1):
                c   = futures[fut]
                tag = (f"PAD pe{c['mesh_x']}x{c['mesh_y']}"
                       f" l1={c['l1_B']*8//1024}KB l2={c['l2_bytes']//1024}KB")
                try:
                    r = fut.result()
                    if r:
                        results.append(r)
                        print(f"  [{i:3d}/{total}] ok   {tag}")
                    else:
                        failed += 1
                        print(f"  [{i:3d}/{total}] FAIL {tag}")
                except Exception as exc:
                    failed += 1
                    print(f"  [{i:3d}/{total}] ERR  {tag} ({exc})")
    else:
        for i, c in enumerate(configs, 1):
            tag = (f"PAD pe{c['mesh_x']}x{c['mesh_y']}"
                   f" l1={c['l1_B']*8//1024}KB l2={c['l2_bytes']//1024}KB")
            print(f"  [{i:3d}/{total}] {tag} ...", end="", flush=True)
            r = _run_config(c, csv_path=csv_path)
            if r:
                results.append(r)
                print("  ok")
            else:
                failed += 1
                print("  FAIL")

    print(f"\nPAD sweep complete: {len(results)} ok, {failed} failed.")
    return results


# ══════════════════════════════════════════════════════════════════════════
# CSV finalisation
# ══════════════════════════════════════════════════════════════════════════

def save_csv(results: list[dict], csv_path: Path) -> None:
    if not results:
        print("[WARN] No results to save.")
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved -> {csv_path}  ({len(results)} rows)")


def print_top_configs(results: list[dict], n: int = 10) -> None:
    if not results:
        return
    sorted_r = sorted(results, key=lambda r: r.get("edap", float("inf")))
    print(f"\nTop {n} PAD configurations by EDAP:")
    print(f"{'Rk':>3}  {'Shape':>8}  {'L1':>6}  {'L2':>6}  "
          f"{'E_tot (pJ)':>12}  {'Cycles':>12}  {'EDAP':>14}")
    print("-" * 72)
    for rank, r in enumerate(sorted_r[:n], 1):
        l1k = (r["l1_B"] * 8) // 1024
        print(f"{rank:>3}  {r['mesh_x']}x{r['mesh_y']:>2}({r['num_pes']:>3}PE)  "
              f"{l1k:>4}KB  {r['l2_KB']:>4}KB  "
              f"{r['total_energy_pJ']:>12.2e}  {r['total_cycles']:>12,}  "
              f"{r['edap']:>14.4e}")


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="PAD sweep: WS prefill + IS decode across all hardware configs")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output",  type=str,
                        default=str(RESULTS_ROOT / "pad_results.csv"))
    args = parser.parse_args()

    csv_path = Path(args.output)
    results  = run_sweep(num_threads=args.threads, csv_path=csv_path)
    save_csv(results, csv_path)
    print_top_configs(results)


if __name__ == "__main__":
    main()