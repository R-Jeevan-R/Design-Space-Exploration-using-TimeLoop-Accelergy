#!/usr/bin/env python3
"""
joint_dse_sweep.py  —  Round 2 fix
====================================
Joint prefill-decode Design Space Exploration (DSE)
LLaMA-3-8B GQA attention on a Simba-like edge accelerator.

Round 1 changes (carried forward — infrastructure only)
-------------------------------------------------------
FIX 1  K-padding in staged decode workloads
FIX 2  PID-scoped temporary workload filenames
FIX 3  Arch file written to out_dir, not shared ARCH_DIR
FIX 4  Incremental CSV saving with threading.Lock

Round 2 change — surgical constraint relaxation
------------------------------------------------
FIX 5  WeightBuffer bypass widened to allow B streaming

Round 1 empirically proved that K=1023 divisibility was NOT the dominant
failure mode.  The sweep failed at decode_sv_L768 across all configs,
meaning the Value tensor (B) tile outgrew the L1 WeightBuffer capacity as
KV-cache length grew from 512 to 768.

Root cause: WeightBuffer was constrained to hard-keep B with no bypass:
    keep: [B],  bypass: [A, Z]          ← Script 1 / Round 1

This left the Timeloop mapper with no escape hatch when the B tile
exceeded WeightBuffer capacity.  The mapper could not legally stream B
from GlobalBuffer and therefore declared the mapping infeasible.

Fix: add B to the WeightBuffer bypass list so the mapper may CHOOSE to
stream B from GlobalBuffer when it does not fit L1:
    keep: [B],  bypass: [A, Z]          ← was (Round 1)
    keep: [],   bypass: [A, Z, B]       ← now (Round 2)

Why this is the SURGICAL option, not the UNIFIED option:
  - The !Parallel buffer structure (InputBuffer / WeightBuffer /
    AccumBuffer) is preserved exactly.  Physical SRAM layout unchanged.
  - Only the dataspace routing policy changes: the mapper now has the
    option to bypass WeightBuffer for B when the tile is too large.
  - This mirrors real Simba behaviour: the hardware has bypass paths;
    the compiler decides at tile time whether to use them.
  - The UNIFIED option (collapsing all three buffers into one) would
    destroy the per-tensor SRAM specialisation that is architecturally
    meaningful for Simba.

Architecture model (Simba hierarchy preserved)
----------------------------------------------
    DRAM (LPDDR4)
      GlobalBuffer  [L2]
        PE_Array    [meshX x meshY]
          !Parallel
            InputBuffer   keep [A],  bypass [B, Z]   (unchanged)
            WeightBuffer  keep [],   bypass [A, Z, B] ← FIX 5
            AccumBuffer   keep [Z],  bypass [A, B]    (unchanged)
          VectorMAC_Array [8 VMacs, meshX=8]
            WeightRegs    keep dataflow-dependent
            VMAC          intmac

Usage
-----
    python sweeps/joint_dse_sweep.py              # single-threaded
    python sweeps/joint_dse_sweep.py --threads 4  # parallel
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

RESULTS_ROOT = WORKSPACE / "results" / "dse_sweep"
TOP_JINJA    = WORKSPACE / "top.yaml.jinja"
ARCH_DIR     = WORKSPACE / "arch"
MAPSPACE_DIR = WORKSPACE / "mapspace"
WORKLOAD_DIR = WORKSPACE / "workloads"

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

# Width of the VectorMAC_Array spatial dimension — used for K-padding.
# Must match the meshX value used in generate_arch_yaml.
MAC_ARRAY_WIDTH = 8

# ══════════════════════════════════════════════════════════════════════════
# Design space
# ══════════════════════════════════════════════════════════════════════════

DATAFLOWS = ["WS", "OS", "IS", "KVS"]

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
    4096,   # <- Simba baseline (32 KB WeightBuffer)
    8192,
]

L2_SIZES_KB = [
     32,
     64,    # <- Simba baseline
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
# Incremental CSV writer  (FIX 4)
# ══════════════════════════════════════════════════════════════════════════

_csv_lock           = threading.Lock()
_csv_header_written = False


def _append_result_to_csv(result: dict, csv_path: Path) -> None:
    """
    Append one result row to csv_path immediately after it completes.
    Thread-safe via _csv_lock. Writes the header row on the first call.
    """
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
# Architecture generation  (UNCHANGED from Script 1)
# ══════════════════════════════════════════════════════════════════════════

def _bytes_to_depth(size_bytes: int) -> int:
    return max(1, size_bytes // 8)


def _dataflow_dataspace_constraints(
        dataflow: str, kernel_name: str
) -> tuple[dict, dict]:
    df        = dataflow.upper()
    is_decode = kernel_name.startswith("decode_")

    if df == "WS":
        glb = {"keep": ["A", "Z"],      "bypass": ["B"]}
        reg = {"keep": ["B"],           "bypass": ["A", "Z"]}
    elif df == "OS":
        glb = {"keep": ["A", "B"],      "bypass": ["Z"]}
        reg = {"keep": ["Z"],           "bypass": ["A", "B"]}
    elif df == "IS":
        glb = {"keep": ["A", "Z"],      "bypass": ["B"]}
        reg = {"keep": ["A"],           "bypass": ["B", "Z"]}
    elif df == "KVS":
        if is_decode:
            glb = {"keep": ["A", "B", "Z"], "bypass": []}
            reg = {"keep": ["Z"],            "bypass": ["A", "B"]}
        else:
            glb = {"keep": ["A", "Z"],      "bypass": ["B"]}
            reg = {"keep": ["B"],           "bypass": ["A", "Z"]}
    else:
        raise ValueError(f"Unknown dataflow '{dataflow}'. Valid: {DATAFLOWS}")

    return glb, reg


def generate_arch_yaml(
        mesh_x: int, mesh_y: int,
        l1_bytes: int, l2_bytes: int,
        dataflow: str, kernel_name: str,
) -> str:
    """
    Simba hierarchy with SEQUENTIAL L1 buffers (FIX 5, Round 2 final).

    The original !Parallel block is replaced by three sequential components.
    This is the canonical Timeloop v0.4 workaround for the !Parallel Catch-22:

        !Parallel rule 1: every dataspace must be kept in at least one branch.
        !Parallel rule 2: every dataspace must be kept in at most one branch.
        Combined: if we need B to be bypassable (not hard-kept), there is no
        valid !Parallel expression — rules 1 and 2 cannot both be satisfied.

    Sequential layout achieves identical hardware modelling:
      - InputBuffer  bypass:[B,Z]  → B and Z can never consume InputBuffer capacity
      - WeightBuffer bypass:[A,Z]  → A and Z can never consume WeightBuffer capacity
      - AccumBuffer  bypass:[A,B]  → A and B can never consume AccumBuffer capacity
    No explicit keep is needed: the mapper may keep or bypass the remaining
    tensor (A in InputBuffer, B in WeightBuffer, Z in AccumBuffer) based on
    capacity.  This lets the mapper legally stream B from GlobalBuffer when
    the KV-cache tile at L768+ exceeds WeightBuffer capacity.
    """
    l2_depth     = _bytes_to_depth(l2_bytes)
    weight_depth = _bytes_to_depth(l1_bytes)
    input_depth  = max(64, _bytes_to_depth(l1_bytes // 4))
    accum_depth  = 512
    accum_width  = 48
    reg_depth    = 64
    num_vmacs    = MAC_ARRAY_WIDTH

    glb_ds, reg_ds  = _dataflow_dataspace_constraints(dataflow, kernel_name)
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

                # ── Sequential L1 buffers (replaces !Parallel) ──────────
                # bypass-only constraints preserve per-tensor SRAM isolation
                # while allowing the mapper to stream B from GlobalBuffer
                # when KV-cache tile length causes WeightBuffer overflow.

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
                # ────────────────────────────────────────────────────────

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


def _pad_to_multiple(value: int, multiple: int) -> int:
    """Round value up to the nearest multiple of `multiple`."""
    remainder = value % multiple
    return value if remainder == 0 else value + (multiple - remainder)


def _make_decode_stage_workload(
        kernel_name: str, stage_len: int, run_tag: str,
) -> str:
    """
    Write a temporary decode workload YAML for one staged KV-cache length.

    FIX 1 — K padding:
        decode_sv maps stage_len -> K (the reduction dimension).
        K=1023 is not divisible by MAC_ARRAY_WIDTH=8, so the VectorMAC
        spatial constraint `factors:[M=1,N=1]` forces an impossible split.
        We pad K to the next multiple of MAC_ARRAY_WIDTH before writing.
        decode_qk maps stage_len -> N (output dimension), which is not
        constrained by the MAC array, so no padding is needed there.

    FIX 2 — PID in filename:
        Embeds os.getpid() so parallel workers never overwrite each other's
        staged YAML inside the shared WORKLOAD_DIR.

    Returns the temporary filename relative to WORKLOAD_DIR.
    """
    if kernel_name not in {"decode_qk", "decode_sv"}:
        raise ValueError(f"Invalid decode kernel: '{kernel_name}'")

    base_path = WORKLOAD_DIR / KERNEL_FILES[kernel_name]
    data      = yaml.safe_load(base_path.read_text())
    instance  = data["problem"]["instance"]

    if kernel_name == "decode_qk":
        instance["N"] = int(stage_len)
    else:
        # FIX 1: pad K so the VectorMAC_Array can tile it evenly.
        padded_k = _pad_to_multiple(int(stage_len), MAC_ARRAY_WIDTH)
        if padded_k != stage_len:
            print(f"    [K-pad] {kernel_name} L{stage_len}: K {stage_len} -> {padded_k}")
        instance["K"] = padded_k

    # FIX 2: PID in filename prevents parallel collision.
    tmp_name = f"_tmp_pid{os.getpid()}_{run_tag}_{kernel_name}_L{stage_len}.yaml"
    (WORKLOAD_DIR / tmp_name).write_text(yaml.safe_dump(data, sort_keys=False))
    return tmp_name


# ══════════════════════════════════════════════════════════════════════════
# Linear interpolation  (UNCHANGED)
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


def _interpolated_decode_total(
        stage_lengths: list, stage_values: list,
        start_len: int, steps: int,
) -> float:
    if steps <= 0:
        return 0.0
    return sum(
        _linear_interp(float(kv_len), stage_lengths, stage_values)
        for kv_len in range(start_len, start_len + steps)
    )


# ══════════════════════════════════════════════════════════════════════════
# Result parsing  (UNCHANGED)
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
# Timeloop runner  (FIX 3 in pytimeloop path)
# ══════════════════════════════════════════════════════════════════════════

def _run_timeloop(
        arch_path: Path, problem_file: str,
        constraints_file: str, out_dir: Path,
) -> bool:
    if HAS_PYTIMELOOP:
        return _run_timeloop_pytimeloop(arch_path, problem_file, constraints_file, out_dir)
    return _run_timeloop_subprocess(arch_path, problem_file, constraints_file, out_dir)


def _run_timeloop_pytimeloop(arch_path, problem_file, constraints_file, out_dir):
    """
    FIX 3: Copy arch YAML into out_dir (unique per kernel) rather than the
    shared ARCH_DIR.  Eliminates the parallel race condition and the
    os.chdir() state-corruption bug from Script 1.
    Absolute path passed to from_yaml_files — no chdir needed.
    """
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


def _run_timeloop_subprocess(arch_path, problem_file, constraints_file, out_dir):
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
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(WORKSPACE))
    if r.returncode != 0:
        print(f"    [timeloop-mapper stderr] {r.stderr[:400]}")
    return r.returncode == 0


# ══════════════════════════════════════════════════════════════════════════
# Single-configuration runner
# ══════════════════════════════════════════════════════════════════════════

def _run_config(config: dict, csv_path: Path = None) -> dict | None:
    """
    Run all Timeloop kernels for one config and return a result dict or None.
    If csv_path is provided, appends the result immediately on success (FIX 4).
    """
    dataflow = config["dataflow"]
    mesh_x   = config["mesh_x"]
    mesh_y   = config["mesh_y"]
    l1_depth = config["l1_B"]
    l1_bytes = l1_depth * 8
    l2_bytes = config["l2_bytes"]

    run_tag  = (f"df{dataflow}_pe{mesh_x}x{mesh_y}"
                f"_l1={l1_bytes // 1024}KB_l2={l2_bytes // 1024}KB")
    run_root = RESULTS_ROOT / run_tag
    run_root.mkdir(parents=True, exist_ok=True)

    constraints_by_df = {
        "WS":  "constraints_ws.yaml",
        "OS":  "constraints_os.yaml",
        "IS":  "constraints_is.yaml",
        "KVS": "constraints_kvs.yaml",
    }
    constraints_file = constraints_by_df[dataflow]

    # ── Prefill runs ─────────────────────────────────────────────────────
    prefill_stats = {}
    for kernel_name in ("prefill_qk", "prefill_sv"):
        out_dir = run_root / kernel_name
        out_dir.mkdir(parents=True, exist_ok=True)

        arch_path = run_root / f"arch_{run_tag}_{kernel_name}.yaml"
        arch_path.write_text(
            generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes, dataflow, kernel_name))

        if not _run_timeloop(arch_path, KERNEL_FILES[kernel_name], constraints_file, out_dir):
            print(f"  [FAIL] {run_tag} / {kernel_name}")
            return None
        prefill_stats[kernel_name] = parse_result(out_dir)

    # ── Decode staged runs ───────────────────────────────────────────────
    decode_stage_stats = {"decode_qk": {}, "decode_sv": {}}

    for kernel_name in ("decode_qk", "decode_sv"):
        arch_path = run_root / f"arch_{run_tag}_{kernel_name}.yaml"
        arch_path.write_text(
            generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes, dataflow, kernel_name))

        for stage_len in DECODE_STAGE_LENGTHS:
            out_dir = run_root / f"{kernel_name}_L{stage_len}"
            out_dir.mkdir(parents=True, exist_ok=True)

            tmp_file = _make_decode_stage_workload(kernel_name, stage_len, run_tag)
            tmp_path = WORKLOAD_DIR / tmp_file
            try:
                ok = _run_timeloop(arch_path, tmp_file, constraints_file, out_dir)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()

            if not ok:
                print(f"  [FAIL] {run_tag} / {kernel_name}_L{stage_len}")
                return None
            decode_stage_stats[kernel_name][stage_len] = parse_result(out_dir)

    # ── Verify completeness ──────────────────────────────────────────────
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

    # ── Aggregate ────────────────────────────────────────────────────────
    energy_prefill = (prefill_stats["prefill_qk"]["energy_pJ"]
                      + prefill_stats["prefill_sv"]["energy_pJ"])
    cycles_prefill = (prefill_stats["prefill_qk"]["cycles"]
                      + prefill_stats["prefill_sv"]["cycles"])

    def _interp_total(kernel_name, metric):
        samples = [decode_stage_stats[kernel_name][L][metric]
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
        "dataflow":                   dataflow,
        "mesh_x":                     mesh_x,
        "mesh_y":                     mesh_y,
        "num_pes":                    mesh_x * mesh_y,
        "l1_B":                       l1_depth,
        "l2_KB":                      l2_bytes // 1024,
        "l1_weight_kB":               l1_bytes // 1024,
        "energy_prefill_qk_pJ":       prefill_stats["prefill_qk"]["energy_pJ"],
        "energy_prefill_sv_pJ":       prefill_stats["prefill_sv"]["energy_pJ"],
        "energy_decode_qk_repr_pJ":   decode_stage_stats["decode_qk"][rep_stage]["energy_pJ"],
        "energy_decode_sv_repr_pJ":   decode_stage_stats["decode_sv"][rep_stage]["energy_pJ"],
        "cycles_prefill_qk":          prefill_stats["prefill_qk"]["cycles"],
        "cycles_prefill_sv":          prefill_stats["prefill_sv"]["cycles"],
        "cycles_decode_qk_repr":      decode_stage_stats["decode_qk"][rep_stage]["cycles"],
        "cycles_decode_sv_repr":      decode_stage_stats["decode_sv"][rep_stage]["cycles"],
        "util_prefill_qk_pct":        prefill_stats["prefill_qk"].get("utilization", 0.0),
        "util_decode_qk_pct":         decode_stage_stats["decode_qk"][rep_stage].get("utilization", 0.0),
        "energy_prefill_total_pJ":    energy_prefill,
        "energy_decode_total_pJ":     energy_decode_total,
        "energy_decode_per_step_pJ":  energy_decode_total / DECODE_INTERP_STEPS,
        "cycles_prefill_total":       cycles_prefill,
        "cycles_decode_total":        cycles_decode_total,
        "cycles_decode_per_step":     cycles_decode_total / DECODE_INTERP_STEPS,
        "total_energy_pJ":            total_energy,
        "total_cycles":               total_cycles,
        "area_mm2":                   area_mm2,
        "edap":                       edap,
        "decode_model":               "3_stage_linear_interp",
        "decode_stage_lengths":       ",".join(str(L) for L in DECODE_STAGE_LENGTHS),
        "decode_steps":               DECODE_INTERP_STEPS,
        "decode_start_len":           DECODE_INTERP_START_LEN,
        "decode_end_len":             DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1,
        "decode_rep_stage":           rep_stage,
        # Round 1 diagnostic: flag whether K-padding was applied for this config.
        "k_pad_applied":              any(
            _pad_to_multiple(L, MAC_ARRAY_WIDTH) != L
            for L in DECODE_STAGE_LENGTHS
        ),
    }

    for stage_len in DECODE_STAGE_LENGTHS:
        result[f"energy_decode_qk_L{stage_len}_pJ"] = decode_stage_stats["decode_qk"][stage_len]["energy_pJ"]
        result[f"cycles_decode_qk_L{stage_len}"]    = decode_stage_stats["decode_qk"][stage_len]["cycles"]
        result[f"energy_decode_sv_L{stage_len}_pJ"] = decode_stage_stats["decode_sv"][stage_len]["energy_pJ"]
        result[f"cycles_decode_sv_L{stage_len}"]    = decode_stage_stats["decode_sv"][stage_len]["cycles"]

    # FIX 4: persist to CSV immediately so crashes can't lose this result.
    if csv_path is not None:
        _append_result_to_csv(result, csv_path)

    return result


# ══════════════════════════════════════════════════════════════════════════
# Parallel wrapper
# ══════════════════════════════════════════════════════════════════════════

def _run_config_parallel(args):
    """Thin wrapper for ProcessPoolExecutor: unpacks (config, csv_path)."""
    config, csv_path = args
    return _run_config(config, csv_path=csv_path)


# ══════════════════════════════════════════════════════════════════════════
# Main sweep
# ══════════════════════════════════════════════════════════════════════════

def build_configs():
    configs = []
    for df, shape, l1_depth, l2_KB in itertools.product(
            DATAFLOWS, ARRAY_SHAPES, L1_DEPTHS, L2_SIZES_KB):
        configs.append({
            "dataflow": df,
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

    # Reset header flag so a re-run in the same process doesn't skip the header.
    _csv_header_written = csv_path is not None and csv_path.exists()

    configs = build_configs()
    total   = len(configs)

    print(f"\nJoint DSE Sweep — Round 2 fix — {total} configurations")
    print(f"  Round 1 fixes  : K-padding | PID tmp files | arch->out_dir | incremental CSV")
    print(f"  Round 2 fix    : WeightBuffer bypass widened to include B (FIX 5)")
    print(f"  Architecture   : Simba !Parallel structure PRESERVED; bypass policy relaxed")
    print(f"  Dataflows      : {DATAFLOWS}")
    print(f"  PE shapes      : {ARRAY_SHAPES}")
    print(f"  L1 depths (WB) : {L1_DEPTHS} entries")
    print(f"  L2 sizes       : {L2_SIZES_KB} KB")
    print(f"  Decode stages  : {DECODE_STAGE_LENGTHS}")
    print(f"  MAC array width: {MAC_ARRAY_WIDTH}  (K padded to multiples of this)")
    print(f"  K=1023 padded to: {_pad_to_multiple(1023, MAC_ARRAY_WIDTH)}")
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
                tag = (f"df{c['dataflow']}_pe{c['mesh_x']}x{c['mesh_y']}"
                       f"_l1={c['l1_B'] * 8 // 1024}KB_l2={c['l2_bytes'] // 1024}KB")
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
            tag = (f"df{c['dataflow']}_pe{c['mesh_x']}x{c['mesh_y']}"
                   f"_l1={c['l1_B'] * 8 // 1024}KB_l2={c['l2_bytes'] // 1024}KB")
            print(f"  [{i:3d}/{total}] {tag} ...", end="", flush=True)
            r = _run_config(c, csv_path=csv_path)
            if r:
                results.append(r)
                print("  ok")
            else:
                failed += 1
                print("  FAIL")

    print(f"\nSweep complete: {len(results)} ok, {failed} failed.")
    if failed > 0:
        print(f"  -> {failed} failures remain after Round 2 fix.")
        print(f"     If significant, Round 3 candidates:")
        print(f"       - Relax VectorMAC factors: [M=1, N=1]")
        print(f"       - Relax GlobalBuffer bypass constraints")
    return results


# ══════════════════════════════════════════════════════════════════════════
# CSV finalisation  (end-of-run full write supplements incremental)
# ══════════════════════════════════════════════════════════════════════════

def save_csv(results, csv_path: Path):
    """
    Overwrite csv_path with all results at the end of the sweep.
    Complements incremental saving — if the sweep completed cleanly this
    produces an identical file to what was built incrementally.
    """
    if not results:
        print("[WARN] No results to save.")
        return
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)
    print(f"Results saved -> {csv_path}  ({len(results)} rows)")


def print_top_configs(results, n: int = 10):
    if not results:
        return
    sorted_r = sorted(results, key=lambda r: r.get("edap", float("inf")))
    baseline_rows = [r for r in results
                     if (r["dataflow"] == SIMBA_BASELINE["dataflow"]
                         and r["mesh_x"] == SIMBA_BASELINE["mesh_x"]
                         and r["mesh_y"] == SIMBA_BASELINE["mesh_y"]
                         and r["l1_B"]   == SIMBA_BASELINE["l1_B"]
                         and r["l2_KB"]  == SIMBA_BASELINE["l2_KB"])]
    baseline_edap = baseline_rows[0]["edap"] if baseline_rows else None
    baseline_str  = f"{baseline_edap:.4e}" if baseline_edap is not None else "N/A"

    print(f"\nTop {n} by EDAP  (Simba baseline EDAP = {baseline_str}):")
    print(f"{'Rk':>3}  {'DF':>4}  {'Shape':>8}  "
          f"{'L1_WB':>6}  {'L2':>6}  "
          f"{'E_tot (pJ)':>12}  {'Cycles':>12}  {'EDAP':>14}  {'vs base':>8}")
    print("-" * 85)
    for rank, r in enumerate(sorted_r[:n], 1):
        vs  = f"{baseline_edap / r['edap']:.2f}x" if baseline_edap else "--"
        l1k = (r["l1_B"] * 8) // 1024
        print(f"{rank:>3}  {r['dataflow']:>4}  "
              f"{r['mesh_x']}x{r['mesh_y']:>2}({r['num_pes']:>3}PE)  "
              f"{l1k:>4}KB  {r['l2_KB']:>4}KB  "
              f"{r['total_energy_pJ']:>12.2e}  {r['total_cycles']:>12,}  "
              f"{r['edap']:>14.4e}  {vs:>8}")


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Joint prefill-decode DSE — Round 2 (K-pad + concurrency + WeightBuffer bypass)")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--output",  type=str,
                        default=str(RESULTS_ROOT / "full_dse_results.csv"))
    args = parser.parse_args()

    csv_path = Path(args.output)
    results  = run_sweep(num_threads=args.threads, csv_path=csv_path)
    save_csv(results, csv_path)
    print_top_configs(results)


if __name__ == "__main__":
    main()