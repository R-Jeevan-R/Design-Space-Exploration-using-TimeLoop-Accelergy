#!/usr/bin/env python3
"""
joint_dse_sweep.py
==================
Joint prefill-decode Design Space Exploration (DSE)
LLaMA-3-8B GQA attention on a Simba-like edge accelerator.

Research question
-----------------
What is the optimal hardware configuration for LLaMA-3-8B GQA attention
on an edge device, jointly accounting for the compute-bound prefill phase
and the memory-bound decode phase?

  Prefill (M=512, N=512, K=128) -- compute-bound -> benefits from large PE arrays
  Decode  (M=1,   N grows,K=128) -- memory-bound  -> benefits from large on-chip KV cache

These two phases have OPPOSITE hardware requirements.  This sweep finds
Pareto-optimal configurations that minimise the combined inference cost.

Architecture model (consistent with arch/simba_like.yaml)
---------------------------------------------------------
Each generated architecture mirrors the Simba single-chiplet structure:

    DRAM (LPDDR4, off-chip)
      GlobalBuffer  [L2: l2_bytes shared, keep A+Z (or A+B+Z for KVS decode)]
        PE_Array    [meshX x meshY PEs]
          InputBuffer  [L1 input:  l1_bytes // 4,  keep A]      <- 1:4 ratio with WB
          WeightBuffer [L1 weight: l1_bytes,        keep B]      <- primary L1 knob
          AccumBuffer  [L1 accum:  3 KB fixed 24-bit, keep Z]
          VectorMAC_Array [8 VMacs/PE, fixed]
            WeightRegs  [512 B fixed per VMac, keep dataflow-dependent]
            VMAC        [intmac, 8-bit x 8-bit -> 24-bit]

Tensor mapping (Timeloop A/B/Z <-> GQA operands)
  A = Query (Q)  or  Attention-score (S)
  B = Key   (K) cache  or  Value (V) cache
  Z = Score (S) output or  Context  (O) output

Design space
------------
    dataflows    : WS, OS, IS, KVS                       -> 4
    array_shapes : (4,4),(8,8),(4,16),(16,4),(16,16)      -> 5
    l1_depths    : 1024, 2048, 4096, 8192 entries (8B words) -> 4
                  : 8, 16, 32, 64 KB WeightBuffer           -> 4
    l2_sizes     : 32, 64, 128, 256, 512, 1024 KB         -> 6
    ─────────────────────────────────────────────────────────
    Total: 4 x 5 x 4 x 6 = 480 hardware configurations

Per config: 2 prefill runs + 3 staged decode runs x 2 kernels = 8 Timeloop runs
Total Timeloop runs: 480 x 8 = 3840

Simba baseline (reference point in plots):
    dataflow=WS, shape=(4,4), l1=32KB WeightBuffer, l2=64KB GlobalBuffer
    -> matches arch/simba_like.yaml exactly

NOTE for notebook baseline_mask
--------------------------------
Use this in 01_baseline_experiment_simba.ipynb to identify the Simba baseline:

    baseline_mask = (
        (df["dataflow"] == "WS") &
        (df["mesh_x"]   == 4)    &
        (df["mesh_y"]   == 4)    &
        (df["l1_B"]     == 4096) &    # 4096 entries = 32 KB WeightBuffer
        (df["l2_KB"]    == 64)        # 64 KB GlobalBuffer
    )

Usage (inside Docker)
---------------------
    cd /home/workspace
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
from pathlib import Path

import yaml

# ── Optional: parallel execution ──────────────────────────────────────────
try:
    from concurrent.futures import ProcessPoolExecutor, as_completed
    HAS_PARALLEL = True
except ImportError:
    HAS_PARALLEL = False

# ── Try pytimeloop (preferred inside Docker) ───────────────────────────────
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
# LLaMA-3-8B GQA parameters (fixed -- not swept)
# ══════════════════════════════════════════════════════════════════════════

NUM_KV_GROUPS    = 8    # h_kv: number of KV heads / GQA groups
NUM_DECODE_STEPS = 512  # decode tokens to amortise cost over

# Decode interpolation: KV-cache length spans [START_LEN, START_LEN+STEPS-1]
DECODE_INTERP_START_LEN = 512   # KV length at first decode step (= n_prefill)
DECODE_INTERP_STEPS     = NUM_DECODE_STEPS

# Three KV-cache lengths sampled to interpolate decode cost over all 512 steps.
DECODE_STAGE_LENGTHS = [
    DECODE_INTERP_START_LEN,                               # 512  (start)
    DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS // 2,   # 768  (midpoint)
    DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1,    # 1023 (end)
]

# ══════════════════════════════════════════════════════════════════════════
# Design space definition
# ══════════════════════════════════════════════════════════════════════════

DATAFLOWS = ["WS", "OS", "IS", "KVS"]

# (meshX, meshY) PE array shapes.
# (4, 4) is the Simba baseline; all 16-PE variants are iso-area.
ARRAY_SHAPES = [
    (4,  4),    # 16 PEs -- Simba baseline
    (8,  8),    # 64 PEs
    (4,  16),   # 64 PEs -- tall (more N rows)
    (16, 4),    # 64 PEs -- wide (more M cols)
    (16, 16),   # 256 PEs
]

# l1_B is WeightBuffer depth in 64-bit words (8B each), preserved for CSV compatibility.
# InputBuffer depth is kept at l1_B // 4 (Simba ratio 8KB:32KB = 1:4).
# AccumBuffer is always fixed at 3 KB (Simba spec, 24-bit partial sums).
# Simba baseline: l1_B=4096 entries -> 32768 bytes -> 32 KB.
L1_DEPTHS = [
    1024,   #  8 KB WeightBuffer
    2048,   # 16 KB WeightBuffer
    4096,   # 32 KB WeightBuffer  <- Simba baseline
    8192,   # 64 KB WeightBuffer
]

# GlobalBuffer (L2) sizes in KB.
# Simba baseline: 64 KB.
# KV-cache per layer at first decode step: ~2 MB >> all L2 sizes here.
# The "cliff" where KV spills from L2 to DRAM is a key finding.
L2_SIZES_KB = [
     32,    #  32 KB
     64,    #  64 KB  <- Simba baseline
    128,    # 128 KB
    256,    # 256 KB
    512,    # 512 KB
   1024,    #   1 MB
]

# Workload filenames in WORKLOAD_DIR
KERNEL_FILES = {
    "prefill_qk": "prefill_qk.yaml",
    "prefill_sv": "prefill_sv.yaml",
    "decode_qk":  "decode_qk.yaml",
    "decode_sv":  "decode_sv.yaml",
}

# Simba baseline config -- used for result normalisation
SIMBA_BASELINE = {
    "dataflow": "WS",
    "mesh_x":   4,
    "mesh_y":   4,
    "l1_B":     4096,  # 4096 entries = 32 KB WeightBuffer
    "l2_KB":    64,          # 64 KB GlobalBuffer
}


# ══════════════════════════════════════════════════════════════════════════
# Architecture generation
# ══════════════════════════════════════════════════════════════════════════

def _bytes_to_depth(size_bytes: int) -> int:
    """Convert byte count to SRAM depth (number of 64-bit = 8-byte words)."""
    return max(1, size_bytes // 8)


def _dataflow_dataspace_constraints(
        dataflow: str, kernel_name: str
) -> tuple[dict, dict]:
    """
    Return (glb_constraints, reg_constraints) for GlobalBuffer and WeightRegs.

    The three per-PE L1 buffers always hold their designated tensors:
      InputBuffer  -> keep A
      WeightBuffer -> keep B
      AccumBuffer  -> keep Z
    Dataflow differences are expressed at GlobalBuffer (L2) and WeightRegs only.

    Dataflow semantics
    ------------------
    WS  (Weight-Stationary):
        B bypasses GlobalBuffer -> held stationary in WeightBuffer/WeightRegs.
        A streams from GlobalBuffer to InputBuffer.
        WeightRegs keeps B (innermost stationary tensor).

    OS  (Output-Stationary):
        Z (partial sums) stationary in WeightRegs across all A and B iterations.
        A and B both present at GlobalBuffer.
        WeightRegs keeps Z.

    IS  (Input-Stationary):
        A (Query) stationary in WeightRegs.
        B bypasses GlobalBuffer (streamed at L1 level).
        WeightRegs keeps A.

    KVS (KV-Stationary, decode-aware):
        Decode: B (KV cache) PINNED at GlobalBuffer (L2) -- never evicted to DRAM.
                WeightRegs keeps Z (OS-like innermost behaviour).
        Prefill: falls back to WS-like (B bypasses GlobalBuffer).
    """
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
            # Entire KV cache pinned at GlobalBuffer (L2) for decode steps.
            glb = {"keep": ["A", "B", "Z"], "bypass": []}
            reg = {"keep": ["Z"],            "bypass": ["A", "B"]}
        else:
            # Prefill fallback: WS-like behaviour.
            glb = {"keep": ["A", "Z"],      "bypass": ["B"]}
            reg = {"keep": ["B"],           "bypass": ["A", "Z"]}

    else:
        raise ValueError(
            f"Unknown dataflow '{dataflow}'. Valid choices: {DATAFLOWS}")

    return glb, reg


def generate_arch_yaml(
        mesh_x: int, mesh_y: int,
        l1_bytes: int, l2_bytes: int,
        dataflow: str, kernel_name: str,
) -> str:
    """
    Generate a Timeloop v0.4 architecture YAML string for one kernel run.

    Architecture mirrors arch/simba_like.yaml with parameterised sizes:
        l1_bytes -> WeightBuffer depth  (primary L1 knob)
                InputBuffer  = l1_bytes // 4 (Simba 8KB:32KB ratio)
                AccumBuffer  = 512 x 48b = 3 KB (fixed, 24-bit)
        l2_bytes -> GlobalBuffer depth
        mesh_x x mesh_y -> PE array shape
        8 VMacs/PE, 64-entry WeightRegs (both fixed at Simba baseline)
    """
    l2_depth     = _bytes_to_depth(l2_bytes)
    weight_depth = _bytes_to_depth(l1_bytes)
    input_depth  = max(64, _bytes_to_depth(l1_bytes // 4))  # 1:4 ratio
    accum_depth  = 512      # 3 KB, 24-bit partials (fixed)
    accum_width  = 48       # width is 2 x datawidth (24b), valid Timeloop storage geometry
    reg_depth    = 64       # 512 B per VMac (fixed)
    num_vmacs    = 8        # VMacs per PE (fixed)

    glb_ds, reg_ds = _dataflow_dataspace_constraints(dataflow, kernel_name)

    glb_keep   = ", ".join(glb_ds["keep"])
    glb_bypass = ", ".join(glb_ds["bypass"])
    reg_keep   = ", ".join(reg_ds["keep"])
    reg_bypass = ", ".join(reg_ds["bypass"])

    glb_bypass_yaml = f"[{glb_bypass}]" if glb_bypass else "[]"
    reg_bypass_yaml = f"[{reg_bypass}]" if reg_bypass else "[]"

    return textwrap.dedent(f"""\
        architecture:
            version: 0.4
            nodes:
                # System wrapper
                - !Container
                  name: system

                # Off-chip DRAM (LPDDR4)
                - !Component
                  name: DRAM
                  class: DRAM
                  attributes:
                      type: "LPDDR4"
                      width: 64
                      datawidth: DATAWIDTH
                      depth: 1073741824

                # Chip container
                - !Container
                  name: chip
                  attributes:
                      technology: "45nm"

                # L2 GlobalBuffer ({l2_bytes // 1024} KB)
                # Dataflow={dataflow}  kernel={kernel_name}
                # keep=[{glb_keep}]  bypass={glb_bypass_yaml}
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

                # PE Array ({mesh_x}x{mesh_y} = {mesh_x * mesh_y} PEs)
                - !Container
                  name: PE_Array
                  spatial: {{meshX: {mesh_x}, meshY: {mesh_y}}}
                  constraints:
                      spatial:
                          permutation: [M, N, K]
                          split: 1

                # Per-PE L1 buffers (parallel, one instance per PE each)
                - !Parallel
                  nodes:

                  # InputBuffer ({_bytes_to_depth(l1_bytes // 4) * 8 // 1024} KB per PE)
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

                  # WeightBuffer ({l1_bytes // 1024} KB per PE) -- primary L1 knob
                  - !Component
                    name: WeightBuffer
                    class: SRAM
                    subclass: register_file
                    attributes:
                        depth: {weight_depth}
                        width: 64
                        datawidth: DATAWIDTH
                    constraints:
                        dataspace: {{keep: [B], bypass: [A, Z]}}

                  # AccumBuffer (3 KB per PE, 24-bit, fixed)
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

                # VectorMAC Array ({num_vmacs} VMacs per PE, fixed)
                - !Container
                  name: VectorMAC_Array
                  spatial: {{meshX: {num_vmacs}}}
                  constraints:
                      spatial:
                          factors: [M=1, N=1]
                          permutation: [K, M, N]

                # WeightRegs per VMac (fixed, 512 B)
                # Dataflow={dataflow} -- keep=[{reg_keep}]  bypass={reg_bypass_yaml}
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

                # Vector MAC compute unit
                - !Component
                  name: VMAC
                  class: intmac
                  attributes:
                      multiplier_width: DATAWIDTH
                      adder_width: 24
    """)


# ══════════════════════════════════════════════════════════════════════════
# Decode staged-workload helpers
# ══════════════════════════════════════════════════════════════════════════

def _make_decode_stage_workload(
        kernel_name: str, stage_len: int, run_tag: str,
) -> str:
    """
    Write a temporary decode workload YAML with one staged KV-cache length.

    decode_qk: stage_len -> N (Key vectors to read)
    decode_sv: stage_len -> K (reduction over Value vectors)

    Returns the temporary filename relative to WORKLOAD_DIR.
    """
    if kernel_name not in {"decode_qk", "decode_sv"}:
        raise ValueError(f"Invalid decode kernel: '{kernel_name}'")

    base_path = WORKLOAD_DIR / KERNEL_FILES[kernel_name]
    data      = yaml.safe_load(base_path.read_text())
    instance  = data["problem"]["instance"]

    if kernel_name == "decode_qk":
        instance["N"] = int(stage_len)   # KV length -> N
    else:
        instance["K"] = int(stage_len)   # KV length -> K (reduction)

    tmp_name = f"_tmp_{run_tag}_{kernel_name}_L{stage_len}.yaml"
    (WORKLOAD_DIR / tmp_name).write_text(yaml.safe_dump(data, sort_keys=False))
    return tmp_name


# ══════════════════════════════════════════════════════════════════════════
# Linear interpolation for decode aggregation
# ══════════════════════════════════════════════════════════════════════════

def _linear_interp(x: float, xs: list, ys: list) -> float:
    """Piecewise-linear interpolation with endpoint clamping."""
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
    """
    Aggregate decode cost over the full decode window [start_len, start_len+steps).
    One interpolated value is summed per token position (KV-cache length).
    """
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
    """Parse key metrics from timeloop-mapper.stats.txt."""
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
    """Parse total die area from Accelergy ART summary YAML (returns mm2 or None)."""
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
    return total_um2 / 1e6  # um2 -> mm2


def parse_result(output_dir: Path) -> dict:
    """Return parsed stats from a Timeloop output directory."""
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

def _run_timeloop(
        arch_path: Path, problem_file: str,
        constraints_file: str, out_dir: Path,
) -> bool:
    if HAS_PYTIMELOOP:
        return _run_timeloop_pytimeloop(arch_path, problem_file, constraints_file, out_dir)
    return _run_timeloop_subprocess(arch_path, problem_file, constraints_file, out_dir)


def _run_timeloop_pytimeloop(arch_path, problem_file, constraints_file, out_dir):
    orig_dir = os.getcwd()
    dest     = ARCH_DIR / arch_path.name
    try:
        os.chdir(WORKSPACE)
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
    except Exception as exc:
        print(f"    [pytimeloop] {exc}")
        return False
    finally:
        if dest.exists():
            dest.unlink()
        os.chdir(orig_dir)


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

def _run_config(config: dict):
    """
    Run all Timeloop kernels for one (dataflow, shape, l1, l2) configuration.

    Runs: 2 prefill kernels + 3 staged decode runs x 2 decode kernels = 8 total.

    Combined inference cost (per GQA group, per attention layer):
        total_energy = (energy_prefill + energy_decode_total) * NUM_KV_GROUPS
        total_cycles =  cycles_prefill + cycles_decode_total
        edap         = total_energy * total_cycles * area_mm2

    Returns a result dict, or None on failure.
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

    # ── Verify all results complete ──────────────────────────────────────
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

    # ── Aggregate combined inference cost ────────────────────────────────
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

    energy_decode_total = _interp_total("decode_qk", "energy_pJ") + _interp_total("decode_sv", "energy_pJ")
    cycles_decode_total = _interp_total("decode_qk", "cycles")    + _interp_total("decode_sv", "cycles")

    rep_stage = DECODE_STAGE_LENGTHS[len(DECODE_STAGE_LENGTHS) // 2]

    total_energy = (energy_prefill + energy_decode_total) * NUM_KV_GROUPS
    total_cycles = cycles_prefill + cycles_decode_total
    area_mm2     = prefill_stats["prefill_qk"].get("area_mm2") or 0.0
    edap         = total_energy * total_cycles * area_mm2

    # ── Build result record ──────────────────────────────────────────────
    result = {
        # Config identifiers
        "dataflow":               dataflow,
        "mesh_x":                 mesh_x,
        "mesh_y":                 mesh_y,
        "num_pes":                mesh_x * mesh_y,
        "l1_B":                   l1_depth,
        "l2_KB":                  l2_bytes // 1024,
        "l1_weight_kB":           l1_bytes // 1024,
        # Per-kernel energy (pJ), one GQA group
        "energy_prefill_qk_pJ":   prefill_stats["prefill_qk"]["energy_pJ"],
        "energy_prefill_sv_pJ":   prefill_stats["prefill_sv"]["energy_pJ"],
        "energy_decode_qk_repr_pJ": decode_stage_stats["decode_qk"][rep_stage]["energy_pJ"],
        "energy_decode_sv_repr_pJ": decode_stage_stats["decode_sv"][rep_stage]["energy_pJ"],
        # Per-kernel cycles, one GQA group
        "cycles_prefill_qk":      prefill_stats["prefill_qk"]["cycles"],
        "cycles_prefill_sv":      prefill_stats["prefill_sv"]["cycles"],
        "cycles_decode_qk_repr":  decode_stage_stats["decode_qk"][rep_stage]["cycles"],
        "cycles_decode_sv_repr":  decode_stage_stats["decode_sv"][rep_stage]["cycles"],
        # Utilisation
        "util_prefill_qk_pct":    prefill_stats["prefill_qk"].get("utilization", 0.0),
        "util_decode_qk_pct":     decode_stage_stats["decode_qk"][rep_stage].get("utilization", 0.0),
        # Aggregated totals (all groups, full prefill + full 512-step decode)
        "energy_prefill_total_pJ": energy_prefill,
        "energy_decode_total_pJ":  energy_decode_total,
        "energy_decode_per_step_pJ": energy_decode_total / DECODE_INTERP_STEPS,
        "cycles_prefill_total":   cycles_prefill,
        "cycles_decode_total":    cycles_decode_total,
        "cycles_decode_per_step": cycles_decode_total / DECODE_INTERP_STEPS,
        "total_energy_pJ":        total_energy,
        "total_cycles":           total_cycles,
        "area_mm2":               area_mm2,
        "edap":                   edap,
        # Decode metadata
        "decode_model":           "3_stage_linear_interp",
        "decode_stage_lengths":   ",".join(str(L) for L in DECODE_STAGE_LENGTHS),
        "decode_steps":           DECODE_INTERP_STEPS,
        "decode_start_len":       DECODE_INTERP_START_LEN,
        "decode_end_len":         DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1,
        "decode_rep_stage":       rep_stage,
    }

    # Per-stage decode values (for KV-cache overflow cliff plots)
    for stage_len in DECODE_STAGE_LENGTHS:
        result[f"energy_decode_qk_L{stage_len}_pJ"] = decode_stage_stats["decode_qk"][stage_len]["energy_pJ"]
        result[f"cycles_decode_qk_L{stage_len}"]    = decode_stage_stats["decode_qk"][stage_len]["cycles"]
        result[f"energy_decode_sv_L{stage_len}_pJ"] = decode_stage_stats["decode_sv"][stage_len]["energy_pJ"]
        result[f"cycles_decode_sv_L{stage_len}"]    = decode_stage_stats["decode_sv"][stage_len]["cycles"]

    return result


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


def run_sweep(num_threads: int = 1):
    if not TOP_JINJA.exists():
        raise RuntimeError(f"top.yaml.jinja not found at {TOP_JINJA}.")
    if not HAS_PYTIMELOOP and shutil.which("timeloop-mapper") is None:
        raise RuntimeError("Neither pytimeloop nor timeloop-mapper found.")

    configs = build_configs()
    total   = len(configs)

    print(f"\nJoint DSE Sweep -- {total} configurations")
    print(f"  Dataflows      : {DATAFLOWS}")
    print(f"  PE shapes      : {ARRAY_SHAPES}")
    print(f"  L1 depths (WB) : {L1_DEPTHS} entries")
    print(f"  L1 sizes (WB)  : {[d * 8 // 1024 for d in L1_DEPTHS]} KB")
    print(f"  L2 sizes       : {L2_SIZES_KB} KB")
    print(f"  Decode stages  : {DECODE_STAGE_LENGTHS}")
    print(f"  Decode window  : [{DECODE_INTERP_START_LEN}, "
          f"{DECODE_INTERP_START_LEN + DECODE_INTERP_STEPS - 1}] ({DECODE_INTERP_STEPS} steps)")
    print(f"  KV groups      : {NUM_KV_GROUPS}")
    print(f"  Simba baseline : {SIMBA_BASELINE}")
    print(f"  Output dir     : {RESULTS_ROOT}\n")

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    results, failed = [], 0

    if num_threads > 1 and HAS_PARALLEL:
        with ProcessPoolExecutor(max_workers=num_threads) as pool:
            futures = {pool.submit(_run_config, c): c for c in configs}
            for i, fut in enumerate(as_completed(futures), 1):
                c   = futures[fut]
                tag = (f"df{c['dataflow']}_pe{c['mesh_x']}x{c['mesh_y']}"
                       f"_l1={c['l1_B'] * 8 // 1024}KB_l2={c['l2_bytes'] // 1024}KB")
                try:
                    r = fut.result()
                    if r:
                        results.append(r); print(f"  [{i:3d}/{total}] ok  {tag}")
                    else:
                        failed += 1;       print(f"  [{i:3d}/{total}] FAIL {tag}")
                except Exception as exc:
                    failed += 1;           print(f"  [{i:3d}/{total}] ERR  {tag} ({exc})")
    else:
        for i, c in enumerate(configs, 1):
            tag = (f"df{c['dataflow']}_pe{c['mesh_x']}x{c['mesh_y']}"
                   f"_l1={c['l1_B'] * 8 // 1024}KB_l2={c['l2_bytes'] // 1024}KB")
            print(f"  [{i:3d}/{total}] {tag} ...", end="", flush=True)
            r = _run_config(c)
            if r:
                results.append(r); print("  ok")
            else:
                failed += 1;       print("  FAIL")

    print(f"\nSweep complete: {len(results)} ok, {failed} failed.")
    return results


def save_csv(results, csv_path: Path):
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
    baseline_str = f"{baseline_edap:.4e}" if baseline_edap is not None else "N/A"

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
        description="Joint prefill-decode DSE for LLaMA-3-8B GQA on Simba-like edge accelerator.")
    parser.add_argument("--threads", type=int, default=1,
                        help="Parallel workers (default: 1)")
    parser.add_argument("--output", type=str,
                        default=str(RESULTS_ROOT / "full_dse_results.csv"),
                        help="Output CSV path")
    args = parser.parse_args()

    results  = run_sweep(num_threads=args.threads)
    csv_path = Path(args.output)
    save_csv(results, csv_path)
    print_top_configs(results)


if __name__ == "__main__":
    main()