#!/usr/bin/env python3
"""
dse_sweep.py — Decoder-Block Design Space Exploration
======================================================
Joint prefill-decode DSE over PE shape, L1/L2 sizes, and dataflow
for the full transformer decoder block on a Simba-like edge accelerator.

The sweep models both computationally dominant GEMM groups of one decoder layer:

    Attention  — GQA QKᵀ and SV kernels (prefill + staged KV-cache decode)
    FFN        — gate/up projection (×2, identical dims) + down projection

Excluded (non-GEMM or negligible cost):
    Q/K/V/O attention projection layers
    Non-linear functions: SwiGLU activation, Softmax, RMSNorm

FFN kernel design:
    Gate and up projections share identical dimensions, so a single Timeloop
    run is multiplied by ffn_count=3 (gate + up + down) for both energy and cycles.
    One base YAML per FFN layer type; M is mutated at runtime:
        prefill  →  M = seq_len  (512)
        decode   →  M = 1        (one token per autoregressive step)

Supported models:
    llama3-8b      LLaMA-3-8B  (default)
    phi-3.5-mini   Phi-3.5-Mini  (3.8B, MHA, hidden=3072, head_dim=96, ffn=8192)

Supported dataflows:
    WS   Weight-Stationary
    OS   Output-Stationary
    IS   Input-Stationary
    PAD  Phase-Adaptive: WS for prefill, IS for decode

Design space:
    PE shapes  : (8×8), (4×16), (16×16), (32×16)
                 [4×4  removed: fewest PEs, consistently worst EDAP]
                 [16×4 removed: same PE count as 4×16, ~4× worse decode TPT]
    L1         : 16 KB, 32 KB, 64 KB
                 [8 KB removed: too small; focus on proven mid-range]
    L2         : 128 KB, 256 KB, 512 KB, 1024 KB
                 [32, 64 KB removed: too small; larger L2 for decode FFN bandwidth]
    Dataflows  : WS, OS, IS, PAD

Total configs  : 4 × 3 × 4 × 4 = 192
Runs per config: 2 attn_pf + 6 attn_dc_stages + 2 ffn_pf_dc (unified) = 8
Total runs     : 192 × 8 = 1536 Timeloop simulations

Cost model:
    E_total = (E_attn_pf + E_attn_dc) × num_kv_groups
              + E_ffn_pf + E_ffn_dc
    T_total = T_attn_pf + T_ffn_pf + T_attn_dc + T_ffn_dc
    EDAP    = E_total × T_total × Area

Usage:
    python sweeps/dse_sweep.py                          # LLaMA-3-8B
    python sweeps/dse_sweep.py --model phi-3.5-mini     # Phi-3.5-Mini
    python sweeps/dse_sweep.py --dataflows WS,IS        # subset of dataflows
    python sweeps/dse_sweep.py --threads 4              # parallel
    python sweeps/dse_sweep.py --output /path/to.csv    # custom CSV path
"""

import argparse
import csv
import itertools
import os
import re
import shutil
import textwrap
import fcntl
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

TOP_JINJA    = WORKSPACE / "top.yaml.jinja"
ARCH_DIR     = WORKSPACE / "arch"
MAPSPACE_DIR = WORKSPACE / "mapspace"
WORKLOAD_DIR = WORKSPACE / "workloads"

# ══════════════════════════════════════════════════════════════════════════
# Model + workload configurations
# ══════════════════════════════════════════════════════════════════════════
#
# Each entry defines the kernels, workload files, and aggregation parameters
# for a (model, workload_type) pair.
#
# Attention workloads use staged decode (N or K grows with KV-cache length)
# and scale energy by num_kv_groups to get the full-layer cost.
#
# FC workloads use a single decode run (M=1 is constant regardless of
# sequence length) and scale decode energy by decode_steps.

WORKLOAD_SETS = {
    # ── LLaMA-3-8B ────────────────────────────────────────────────────────
    # hidden=4096, num_heads=32, num_kv_heads=8, head_dim=128
    # intermediate=14336 (SwiGLU FFN)
    "llama3-8b": {
        "description": "LLaMA-3-8B Decoder Block (GQA Attention + SwiGLU FFN)",
        # ── Attention (GQA) ──────────────────────────────────────────────
        "num_kv_groups":           8,
        "decode_interp_start_len": 512,
        "decode_interp_steps":     512,
        "decode_stage_lengths":    [512, 768, 1023],
        # Dimension varied per staged-decode kernel
        "decode_varying_dim": {
            "attn_qk_decode": "N",   # N = kv_seq_len in QKᵀ
            "attn_sv_decode": "K",   # K = kv_seq_len in SV (padded to MAC multiple)
        },
        "attn_files": {
            "attn_qk_prefill": "prefill_qk.yaml",
            "attn_sv_prefill": "prefill_sv.yaml",
            "attn_qk_decode":  "decode_qk.yaml",
            "attn_sv_decode":  "decode_sv.yaml",
        },
        # ── FFN (SwiGLU: gate × 1 + up × 1 + down × 1 = ffn × 3) ───────────
        # All 3 projections have identical MAC count (M×hidden×intermediate).
        # Model as one Timeloop run multiplied by 3 — avoids OOM mapspace
        # build for the down projection (same huge mapspace as gate/up).
        "ffn_count":     3,         # gate + up + down (all same MAC budget)
        "ffn_prefill_M": 512,       # process full sequence in one shot
        "ffn_decode_M":  1,         # one token per autoregressive step
        "decode_steps":  512,       # number of decode steps (scales FFN decode cost)
        "ffn_files": {
            "ffn": "ffn_gate_up_llama3.yaml",   # base M=512; mutated to M=1 for decode
        },
    },

    # ── Phi-3.5-Mini ──────────────────────────────────────────────────────
    # hidden=3072, num_heads=32, num_kv_heads=32 (full MHA), head_dim=96
    # intermediate=8192 (SwiGLU FFN); num_kv_groups=1 (no GQA)
    "phi-3.5-mini": {
        "description": "Phi-3.5-Mini Decoder Block (MHA Attention + SwiGLU FFN)",
        # Full MHA: num_attention_heads == num_key_value_heads → num_kv_groups=1
        # Energy multiplier is ×1, so total_energy = attn_pf + attn_dc + ffn_pf + ffn_dc
        "num_kv_groups":           1,
        "decode_interp_start_len": 512,
        "decode_interp_steps":     512,
        "decode_stage_lengths":    [512, 768, 1023],
        "decode_varying_dim": {
            "attn_qk_decode": "N",   # N = kv_cache_len in QKᵀ
            "attn_sv_decode": "K",   # K = kv_cache_len in SV (padded to MAC multiple)
        },
        "attn_files": {
            "attn_qk_prefill": "prefill_qk_phi35mini.yaml",
            "attn_sv_prefill": "prefill_sv_phi35mini.yaml",
            "attn_qk_decode":  "decode_qk_phi35mini.yaml",
            "attn_sv_decode":  "decode_sv_phi35mini.yaml",
        },
        # SwiGLU FFN: gate + up + down all share same MAC count → run ×3
        "ffn_count":     3,
        "ffn_prefill_M": 512,
        "ffn_decode_M":  1,
        "decode_steps":  512,
        "ffn_files": {
            "ffn": "ffn_gate_up_phi35mini.yaml",   # base M=512; mutated to M=1 for decode
        },
    },
}

# ══════════════════════════════════════════════════════════════════════════
# Design space
# ══════════════════════════════════════════════════════════════════════════

DATAFLOWS = ["OS", "IS", "PAD"]  # WS excluded — fanout violations on large PE arrays

ARRAY_SHAPES = [
    (8,  8),    # 64 PEs — balanced square; validate first
    (4,  16),
    (8, 16),   # 64 PEs — wide; validate second  
    (16, 16),   # 256 PEs — add after 8×8 and 4×16 pass
    (32, 16),   # 512 PEs — add after smaller arrays pass
]

L1_DEPTHS = [
    2048,   # 16 KB
    4096,   # 32 KB  ← Simba baseline
    8192,   # 64 KB
]

L2_SIZES_KB = [
    128,    # Larger L2 for decode FFN bandwidth relief
    256,    # (Baseline is 64 KB; test larger)
    512,    # Larger L2 improves FFN decode throughput
    1024,   # Very large L2 for high-parallelism configs
]

# PAD: empirically optimal per-phase static dataflow
# Note: WS prefill may have fanout issues on large arrays; use OS as alternative if needed
PAD_PREFILL_DF = "OS"   # Use OS for prefill (WS has fanout violations)
PAD_DECODE_DF  = "IS"   # decode  is memory-bound  → IS minimises KV-cache reloads

CONSTRAINTS_MAP = {
    "WS": "constraints_ws.yaml",
    "OS": "constraints_os.yaml",
    "IS": "constraints_is.yaml",
}

# Width of the VectorMAC_Array spatial dimension used for K-padding.
# Must match the meshX value in generate_arch_yaml.
MAC_ARRAY_WIDTH = 8

# Simba single-chiplet baseline reference (used for EDAP comparison only)
SIMBA_BASELINE = {
    "dataflow": "WS",
    "mesh_x":   4,
    "mesh_y":   4,
    "l1_B":     4096,
    "l2_KB":    64,
}

# ══════════════════════════════════════════════════════════════════════════
# Module-level active workload (set by run_sweep before pool workers start)
# ══════════════════════════════════════════════════════════════════════════

_ACTIVE_WL_CONFIG: dict = {}
_RESULTS_ROOT: Path = WORKSPACE / "results" / "dse_sweep"

# ══════════════════════════════════════════════════════════════════════════
# Incremental CSV writer  (cross-process safe)
# ══════════════════════════════════════════════════════════════════════════


def _append_result_to_csv(result: dict, csv_path: Path) -> None:
    """
    Append one result row to csv_path, writing the header on first write.

    Uses fcntl.LOCK_EX for cross-process safety when running with
    ProcessPoolExecutor (--threads > 1).  Each call flushes and fsyncs
    immediately so in-progress results are visible during long sweeps
    (e.g. via `tail -f results.csv` in another terminal).
    """
    with open(csv_path, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            need_header = (f.tell() == 0)
            writer = csv.DictWriter(f, fieldnames=list(result.keys()))
            if need_header:
                writer.writeheader()
            writer.writerow(result)
            f.flush()
            os.fsync(f.fileno())
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


# ══════════════════════════════════════════════════════════════════════════
# Dataflow helpers
# ══════════════════════════════════════════════════════════════════════════

def _resolve_effective_df(dataflow: str, kernel_name: str) -> str:
    """
    Return the static dataflow to use for a given kernel.

    For PAD, selects per-phase:
        prefill kernels  →  PAD_PREFILL_DF  (WS)
        decode  kernels  →  PAD_DECODE_DF   (IS)
    For static dataflows, returns the dataflow unchanged.
    """
    if dataflow == "PAD":
        is_decode = (kernel_name.startswith("decode_")
                     or kernel_name.endswith("_decode"))
        return PAD_DECODE_DF if is_decode else PAD_PREFILL_DF
    return dataflow


def _dataflow_dataspace_constraints(effective_df: str) -> tuple[dict, dict]:
    """
    Return (glb_constraints, reg_constraints) for a resolved static dataflow.
    Only WS, OS, IS are valid — KVS is excluded.
    """
    df = effective_df.upper()

    if df == "WS":
        glb = {"keep": ["A", "Z"], "bypass": ["B"]}
        reg = {"keep": ["B"],      "bypass": ["A", "Z"]}
    elif df == "OS":
        glb = {"keep": ["A", "B"], "bypass": ["Z"]}
        reg = {"keep": ["Z"],      "bypass": ["A", "B"]}
    elif df == "IS":
        glb = {"keep": ["A", "Z"], "bypass": ["B"]}
        reg = {"keep": ["A"],      "bypass": ["B", "Z"]}
    else:
        raise ValueError(
            f"Unknown dataflow '{effective_df}'. Valid static dataflows: WS, OS, IS"
        )
    return glb, reg


# ══════════════════════════════════════════════════════════════════════════
# Architecture YAML generation
# ══════════════════════════════════════════════════════════════════════════

def _bytes_to_depth(size_bytes: int) -> int:
    return max(1, size_bytes // 8)


def generate_arch_yaml(
        mesh_x: int, mesh_y: int,
        l1_bytes: int, l2_bytes: int,
        effective_df: str,
) -> str:
    """
    Generate Timeloop v0.4 architecture YAML for the Simba-like hierarchy.

    Uses sequential L1 buffers (InputBuffer / WeightBuffer / AccumBuffer)
    instead of the original !Parallel block. This avoids the Timeloop v0.4
    !Parallel Catch-22 where every dataspace must be hard-kept in exactly one
    branch, preventing the mapper from streaming B from GlobalBuffer when the
    KV-cache tile (decode_sv at long sequences) exceeds WeightBuffer capacity.

    Sequential layout achieves identical hardware semantics:
        InputBuffer  bypass:[B,Z]  → only A can use InputBuffer capacity
        WeightBuffer bypass:[A,Z]  → A,Z cannot consume WeightBuffer; B may stream
        AccumBuffer  bypass:[A,B]  → only Z can use AccumBuffer capacity
    """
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

                # ── Sequential L1 buffers (replaces !Parallel) ──────────
                # Bypass-only constraints preserve per-tensor SRAM isolation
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


# ══════════════════════════════════════════════════════════════════════════
# Workload mutation helpers
# ══════════════════════════════════════════════════════════════════════════

def _pad_to_multiple(value: int, multiple: int) -> int:
    remainder = value % multiple
    return value if remainder == 0 else value + (multiple - remainder)


def _make_attn_decode_stage_workload(
        kernel_name: str,
        stage_len: int,
        run_tag: str,
        wl_config: dict,
) -> str:
    """
    Write a temporary attention-decode workload YAML for one KV-cache stage length.

    The dimension to vary (N for attn_qk_decode, K for attn_sv_decode) is given
    by wl_config["decode_varying_dim"][kernel_name].

    K-padding: attn_sv_decode maps stage_len → K (reduction dimension).
    K must be padded to a multiple of MAC_ARRAY_WIDTH to satisfy the
    VectorMAC spatial constraint `factors:[M=1, N=1]`.

    PID embedding in filename prevents parallel worker file collisions.
    Returns the temporary filename (relative to WORKLOAD_DIR).
    """
    varying_dim = wl_config["decode_varying_dim"][kernel_name]
    base_path   = WORKLOAD_DIR / wl_config["attn_files"][kernel_name]
    data        = yaml.safe_load(base_path.read_text())
    instance    = data["problem"]["instance"]

    if varying_dim == "K":
        padded = _pad_to_multiple(int(stage_len), MAC_ARRAY_WIDTH)
        if padded != stage_len:
            print(f"    [K-pad] {kernel_name} L{stage_len}: K {stage_len} → {padded}")
        instance["K"] = padded
    else:
        instance[varying_dim] = int(stage_len)

    tmp_name = f"_tmp_pid{os.getpid()}_{run_tag}_{kernel_name}_L{stage_len}.yaml"
    (WORKLOAD_DIR / tmp_name).write_text(yaml.safe_dump(data, sort_keys=False))
    return tmp_name


def _make_ffn_decode_workload(
        kernel_name: str,
        run_tag: str,
        wl_config: dict,
) -> str:
    """
    Write a temporary FFN workload YAML with M set to ffn_decode_M (=1) for
    single-token autoregressive decode.

    The base YAML has M=seq_len (512) for prefill; this helper mutates M to 1
    so that the same file describes the per-step decode GEMM.  The resulting
    per-step energy and cycles are scaled by decode_steps in _run_config.

    PID embedding in filename prevents parallel worker file collisions.
    Returns the temporary filename (relative to WORKLOAD_DIR).
    """
    base_path = WORKLOAD_DIR / wl_config["ffn_files"][kernel_name]
    data      = yaml.safe_load(base_path.read_text())
    data["problem"]["instance"]["M"] = int(wl_config["ffn_decode_M"])
    tmp_name  = f"_tmp_pid{os.getpid()}_{run_tag}_{kernel_name}_decode.yaml"
    (WORKLOAD_DIR / tmp_name).write_text(yaml.safe_dump(data, sort_keys=False))
    return tmp_name


# ══════════════════════════════════════════════════════════════════════════
# Linear interpolation  (attention staged-decode aggregation)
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

def _run_timeloop(
        arch_path: Path, problem_file: str,
        constraints_file: str, out_dir: Path,
) -> bool:
    if HAS_PYTIMELOOP:
        return _run_timeloop_pytimeloop(arch_path, problem_file, constraints_file, out_dir)
    return _run_timeloop_subprocess(arch_path, problem_file, constraints_file, out_dir)


def _run_timeloop_pytimeloop(arch_path, problem_file, constraints_file, out_dir):
    """
    Copy arch YAML into out_dir (unique per kernel) to avoid parallel race
    conditions and os.chdir() state-corruption. Absolute path passed to
    from_yaml_files — no chdir needed.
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
# Per-kernel arch write helper
# ══════════════════════════════════════════════════════════════════════════

def _write_arch(
        run_root: Path, run_tag: str, kernel_name: str,
        mesh_x: int, mesh_y: int, l1_bytes: int, l2_bytes: int,
        effective_df: str,
) -> Path:
    arch_path = run_root / f"arch_{run_tag}_{kernel_name}.yaml"
    arch_path.write_text(generate_arch_yaml(mesh_x, mesh_y, l1_bytes, l2_bytes, effective_df))
    return arch_path


# ══════════════════════════════════════════════════════════════════════════
# Single-configuration runner
# ══════════════════════════════════════════════════════════════════════════

def _run_config(config: dict, csv_path: Path = None) -> dict | None:
    """
    Run all 12 Timeloop kernels for one (hardware config, dataflow) point.

    Four sequential phases:
        1. Attention prefill   — attn_qk_prefill, attn_sv_prefill   (2 runs)
        2. Attention decode    — staged [L=512, 768, 1023] for each  (6 runs)
        3. FFN prefill         — ffn_gate_up, ffn_down (base M=512)  (2 runs)
        4. FFN decode          — ffn_gate_up, ffn_down (M=1 mutated) (2 runs)

    Cost model:
        E_total = (E_attn_pf + E_attn_dc) × num_kv_groups + E_ffn_pf + E_ffn_dc
        T_total = T_attn_pf + T_ffn_pf + T_attn_dc + T_ffn_dc
        EDAP    = E_total × T_total × Area

    Returns a result dict or None on failure.  Appends to csv_path immediately
    on success (crash-safe incremental saving).
    """
    wl_config = _ACTIVE_WL_CONFIG
    dataflow  = config["dataflow"]
    mesh_x    = config["mesh_x"]
    mesh_y    = config["mesh_y"]
    l1_depth  = config["l1_B"]
    l1_bytes  = l1_depth * 8
    l2_bytes  = config["l2_bytes"]

    run_tag  = (f"df{dataflow}_pe{mesh_x}x{mesh_y}"
                f"_l1={l1_bytes // 1024}KB_l2={l2_bytes // 1024}KB")
    run_root = _RESULTS_ROOT / run_tag
    run_root.mkdir(parents=True, exist_ok=True)

    # ── Phase 1: Attention prefill ─────────────────────────────────────
    attn_prefill_stats: dict[str, dict] = {}
    for kernel_name in ("attn_qk_prefill", "attn_sv_prefill"):
        eff_df           = _resolve_effective_df(dataflow, kernel_name)
        constraints_file = CONSTRAINTS_MAP[eff_df]
        arch_path        = _write_arch(run_root, run_tag, kernel_name,
                                       mesh_x, mesh_y, l1_bytes, l2_bytes, eff_df)
        out_dir = run_root / kernel_name
        out_dir.mkdir(parents=True, exist_ok=True)

        if (out_dir / "timeloop-mapper.stats.txt").exists():
            print(f"  [SKIP] {run_tag} / {kernel_name}  (cached)")
        elif not _run_timeloop(arch_path, wl_config["attn_files"][kernel_name],
                               constraints_file, out_dir):
            print(f"  [FAIL] {run_tag} / {kernel_name}")
            return None
        attn_prefill_stats[kernel_name] = parse_result(out_dir)

    # ── Phase 2: Attention decode (staged KV-cache lengths) ────────────
    stage_lengths = wl_config["decode_stage_lengths"]
    attn_decode_stats: dict[str, dict] = {
        "attn_qk_decode": {}, "attn_sv_decode": {}
    }
    for kernel_name in ("attn_qk_decode", "attn_sv_decode"):
        eff_df           = _resolve_effective_df(dataflow, kernel_name)
        constraints_file = CONSTRAINTS_MAP[eff_df]
        arch_path        = _write_arch(run_root, run_tag, kernel_name,
                                       mesh_x, mesh_y, l1_bytes, l2_bytes, eff_df)
        for stage_len in stage_lengths:
            out_dir = run_root / f"{kernel_name}_L{stage_len}"
            out_dir.mkdir(parents=True, exist_ok=True)
            if (out_dir / "timeloop-mapper.stats.txt").exists():
                print(f"  [SKIP] {run_tag} / {kernel_name}_L{stage_len}  (cached)")
            else:
                tmp_file = _make_attn_decode_stage_workload(
                    kernel_name, stage_len, run_tag, wl_config)
                tmp_path = WORKLOAD_DIR / tmp_file
                try:
                    ok = _run_timeloop(arch_path, tmp_file, constraints_file, out_dir)
                finally:
                    if tmp_path.exists():
                        tmp_path.unlink()
                if not ok:
                    print(f"  [FAIL] {run_tag} / {kernel_name}_L{stage_len}")
                    return None
            attn_decode_stats[kernel_name][stage_len] = parse_result(out_dir)

    # ── Phase 3: FFN prefill (base YAML, M=seq_len) ────────────────────
    ffn_prefill_stats: dict[str, dict] = {}
    for ffn_kernel in ("ffn",):
        eff_df           = _resolve_effective_df(dataflow, ffn_kernel)
        constraints_file = CONSTRAINTS_MAP[eff_df]
        arch_path        = _write_arch(run_root, run_tag, f"{ffn_kernel}_prefill",
                                       mesh_x, mesh_y, l1_bytes, l2_bytes, eff_df)
        out_dir = run_root / f"{ffn_kernel}_prefill"
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "timeloop-mapper.stats.txt").exists():
            print(f"  [SKIP] {run_tag} / {ffn_kernel}_prefill  (cached)")
        elif not _run_timeloop(arch_path, wl_config["ffn_files"][ffn_kernel],
                               constraints_file, out_dir):
            print(f"  [FAIL] {run_tag} / {ffn_kernel}_prefill")
            return None
        ffn_prefill_stats[ffn_kernel] = parse_result(out_dir)

    # ── Phase 4: FFN decode (temp YAML with M=1, scaled by decode_steps) ──
    ffn_decode_stats: dict[str, dict] = {}
    for ffn_kernel in ("ffn",):
        eff_df           = _resolve_effective_df(dataflow, f"{ffn_kernel}_decode")
        constraints_file = CONSTRAINTS_MAP[eff_df]
        arch_path        = _write_arch(run_root, run_tag, f"{ffn_kernel}_decode",
                                       mesh_x, mesh_y, l1_bytes, l2_bytes, eff_df)
        out_dir = run_root / f"{ffn_kernel}_decode"
        out_dir.mkdir(parents=True, exist_ok=True)
        if (out_dir / "timeloop-mapper.stats.txt").exists():
            print(f"  [SKIP] {run_tag} / {ffn_kernel}_decode  (cached)")
        else:
            tmp_file = _make_ffn_decode_workload(ffn_kernel, run_tag, wl_config)
            tmp_path = WORKLOAD_DIR / tmp_file
            try:
                ok = _run_timeloop(arch_path, tmp_file, constraints_file, out_dir)
            finally:
                if tmp_path.exists():
                    tmp_path.unlink()
            if not ok:
                print(f"  [FAIL] {run_tag} / {ffn_kernel}_decode")
                return None
        ffn_decode_stats[ffn_kernel] = parse_result(out_dir)

    # ── Verify all results are present ────────────────────────────────
    for name, s in attn_prefill_stats.items():
        if not s.get("energy_pJ") or not s.get("cycles"):
            print(f"  [INCOMPLETE] {run_tag} / {name}")
            print(f"       Parsed result: {s}")
            out_dir = run_root / name
            stats_file = out_dir / "timeloop-mapper.stats.txt"
            if stats_file.exists():
                lines = len(stats_file.read_text().split('\n'))
                print(f"       stats.txt exists but has {lines} lines (empty?)")
            else:
                print(f"       stats.txt doesn't exist at {stats_file}")
            return None
    for kn in ("attn_qk_decode", "attn_sv_decode"):
        for sl in stage_lengths:
            s = attn_decode_stats[kn][sl]
            if not s.get("energy_pJ") or not s.get("cycles"):
                print(f"  [INCOMPLETE] {run_tag} / {kn}_L{sl}")
                return None
    for name, s in ffn_prefill_stats.items():
        if not s.get("energy_pJ") or not s.get("cycles"):
            print(f"  [INCOMPLETE] {run_tag} / {name}_prefill")
            return None
    for name, s in ffn_decode_stats.items():
        if not s.get("energy_pJ") or not s.get("cycles"):
            print(f"  [INCOMPLETE] {run_tag} / {name}_decode")
            return None

    # ── Aggregate ──────────────────────────────────────────────────────
    num_kv        = wl_config["num_kv_groups"]
    ffn_cnt       = wl_config["ffn_count"]
    interp_start  = wl_config["decode_interp_start_len"]
    interp_steps  = wl_config["decode_interp_steps"]
    dec_steps     = wl_config["decode_steps"]
    rep_stage     = stage_lengths[len(stage_lengths) // 2]   # = 768

    # Attention prefill
    E_attn_qk_pf   = attn_prefill_stats["attn_qk_prefill"]["energy_pJ"]
    E_attn_sv_pf   = attn_prefill_stats["attn_sv_prefill"]["energy_pJ"]
    T_attn_qk_pf   = attn_prefill_stats["attn_qk_prefill"]["cycles"]
    T_attn_sv_pf   = attn_prefill_stats["attn_sv_prefill"]["cycles"]
    E_attn_prefill = E_attn_qk_pf + E_attn_sv_pf
    T_attn_prefill = T_attn_qk_pf + T_attn_sv_pf

    # FFN prefill (gate × 1 + up × 1 + down × 1 = ffn × 3)
    E_ffn_pf      = ffn_prefill_stats["ffn"]["energy_pJ"]
    T_ffn_pf      = ffn_prefill_stats["ffn"]["cycles"]
    E_ffn_prefill = E_ffn_pf * ffn_cnt
    T_ffn_prefill = T_ffn_pf * ffn_cnt

    # Attention decode (piecewise-linear interpolation over L = start..start+steps-1)
    def _interp_total(kn: str, metric: str) -> float:
        samples = [attn_decode_stats[kn][L][metric] for L in stage_lengths]
        return _interpolated_decode_total(stage_lengths, samples, interp_start, interp_steps)

    E_attn_decode  = _interp_total("attn_qk_decode", "energy_pJ") + \
                     _interp_total("attn_sv_decode",  "energy_pJ")
    T_attn_decode  = _interp_total("attn_qk_decode", "cycles") + \
                     _interp_total("attn_sv_decode",  "cycles")

    # FFN decode (M=1 per step × ffn_cnt × decode_steps)
    E_ffn_dc     = ffn_decode_stats["ffn"]["energy_pJ"]
    T_ffn_dc     = ffn_decode_stats["ffn"]["cycles"]
    E_ffn_decode = E_ffn_dc * ffn_cnt * dec_steps
    T_ffn_decode = T_ffn_dc * ffn_cnt * dec_steps

    # Overall totals
    #  Energy: attention scaled by num_kv_groups (one group per QK/SV invocation);
    #          FFN is per-layer (no group factor)
    #  Cycles: sequential execution on single chip; no group multiplier
    total_energy = (E_attn_prefill + E_attn_decode) * num_kv + E_ffn_prefill + E_ffn_decode
    total_cycles = T_attn_prefill + T_ffn_prefill + T_attn_decode + T_ffn_decode
    area_mm2     = attn_prefill_stats["attn_qk_prefill"].get("area_mm2") or 0.0
    edap         = total_energy * total_cycles * area_mm2

    # ── Build result dict ─────────────────────────────────────────────
    result: dict = {
        # ── Hardware identity ─────────────────────────────────────────
        "dataflow":       dataflow,
        "mesh_x":         mesh_x,
        "mesh_y":         mesh_y,
        "num_pes":        mesh_x * mesh_y,
        "l1_B":           l1_depth,
        "l2_KB":          l2_bytes // 1024,
        "l1_weight_kB":   l1_bytes // 1024,
        "pad_prefill_df": PAD_PREFILL_DF if dataflow == "PAD" else "",
        "pad_decode_df":  PAD_DECODE_DF  if dataflow == "PAD" else "",

        # ── Attention prefill per-kernel ──────────────────────────────
        "energy_attn_qk_prefill_pJ": E_attn_qk_pf,
        "energy_attn_sv_prefill_pJ": E_attn_sv_pf,
        "cycles_attn_qk_prefill":    T_attn_qk_pf,
        "cycles_attn_sv_prefill":    T_attn_sv_pf,
        "util_attn_qk_prefill_pct":  attn_prefill_stats["attn_qk_prefill"].get("utilization", 0.0),

        # ── FFN prefill (1 run × ffn_cnt=3 applied in totals) ─────────────
        "energy_ffn_prefill_pJ":   E_ffn_pf,
        "cycles_ffn_prefill":      T_ffn_pf,
        "util_ffn_prefill_pct":    ffn_prefill_stats["ffn"].get("utilization", 0.0),

        # ── Attention decode representative stage (L=768) ─────────────
        "energy_attn_qk_decode_repr_pJ": attn_decode_stats["attn_qk_decode"][rep_stage]["energy_pJ"],
        "energy_attn_sv_decode_repr_pJ": attn_decode_stats["attn_sv_decode"][rep_stage]["energy_pJ"],
        "cycles_attn_qk_decode_repr":    attn_decode_stats["attn_qk_decode"][rep_stage]["cycles"],
        "cycles_attn_sv_decode_repr":    attn_decode_stats["attn_sv_decode"][rep_stage]["cycles"],
        "util_attn_qk_decode_repr_pct":  attn_decode_stats["attn_qk_decode"][rep_stage].get("utilization", 0.0),

        # ── FFN decode (M=1 single step; ×ffn_cnt×dec_steps in totals) ────
        "energy_ffn_decode_pJ":    E_ffn_dc,
        "cycles_ffn_decode":       T_ffn_dc,
        "util_ffn_decode_pct":     ffn_decode_stats["ffn"].get("utilization", 0.0),

        # ── Aggregated totals ─────────────────────────────────────────
        # Prefill
        "energy_attn_prefill_total_pJ":  E_attn_prefill,          # (qk+sv), before ×num_kv
        "energy_ffn_prefill_total_pJ":   E_ffn_prefill,            # ffn×3
        "energy_prefill_total_pJ":       E_attn_prefill + E_ffn_prefill,
        # Decode
        "energy_attn_decode_total_pJ":   E_attn_decode,            # interp, before ×num_kv
        "energy_ffn_decode_total_pJ":    E_ffn_decode,              # ffn×3×steps
        "energy_decode_total_pJ":        E_attn_decode + E_ffn_decode,
        # Overall
        "total_energy_pJ":               total_energy,              # (attn_pf+attn_dc)×kv + ffn
        # Cycles
        "cycles_attn_prefill_total":     T_attn_prefill,
        "cycles_ffn_prefill_total":      T_ffn_prefill,
        "cycles_prefill_total":          T_attn_prefill + T_ffn_prefill,
        "cycles_attn_decode_total":      T_attn_decode,
        "cycles_ffn_decode_total":       T_ffn_decode,
        "cycles_decode_total":           T_attn_decode + T_ffn_decode,
        "total_cycles":                  total_cycles,
        "area_mm2":                      area_mm2,
        "edap":                          edap,

        # ── Metadata ──────────────────────────────────────────────────
        "num_kv_groups":       num_kv,
        "ffn_count":           ffn_cnt,
        "decode_steps":        dec_steps,
        "decode_model":        "3_stage_linear_interp",
        "decode_stage_lengths": ",".join(str(L) for L in stage_lengths),
        "decode_start_len":    interp_start,
        "decode_end_len":      interp_start + interp_steps - 1,
        "decode_rep_stage":    rep_stage,
        "k_pad_applied":       any(
            _pad_to_multiple(L, MAC_ARRAY_WIDTH) != L for L in stage_lengths
        ),
    }

    # Per-stage attention decode columns
    for sl in stage_lengths:
        result[f"energy_attn_qk_decode_L{sl}_pJ"] = attn_decode_stats["attn_qk_decode"][sl]["energy_pJ"]
        result[f"cycles_attn_qk_decode_L{sl}"]    = attn_decode_stats["attn_qk_decode"][sl]["cycles"]
        result[f"energy_attn_sv_decode_L{sl}_pJ"] = attn_decode_stats["attn_sv_decode"][sl]["energy_pJ"]
        result[f"cycles_attn_sv_decode_L{sl}"]    = attn_decode_stats["attn_sv_decode"][sl]["cycles"]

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
# Config builder
# ══════════════════════════════════════════════════════════════════════════

def build_configs(active_dataflows: list[str]) -> list[dict]:
    configs = []
    for df, shape, l1_depth, l2_KB in itertools.product(
            active_dataflows, ARRAY_SHAPES, L1_DEPTHS, L2_SIZES_KB):
        configs.append({
            "dataflow": df,
            "mesh_x":   shape[0],
            "mesh_y":   shape[1],
            "l1_B":     l1_depth,
            "l2_bytes": l2_KB * 1024,
        })
    return configs


# ══════════════════════════════════════════════════════════════════════════
# Main sweep
# ══════════════════════════════════════════════════════════════════════════

def run_sweep(
        model: str,
        active_dataflows: list[str],
        num_threads: int = 1,
        csv_path: Path = None,
) -> list[dict]:
    global _csv_header_written, _ACTIVE_WL_CONFIG, _RESULTS_ROOT

    if model not in WORKLOAD_SETS:
        raise ValueError(
            f"Unknown model '{model}'. Available: {list(WORKLOAD_SETS)}")

    _ACTIVE_WL_CONFIG = WORKLOAD_SETS[model]
    _RESULTS_ROOT     = WORKSPACE / "results" / f"dse_{model}"
    _RESULTS_ROOT.mkdir(parents=True, exist_ok=True)

    # Clean up leftover temp workload files from any previous crashed run.
    # These are safe to remove: _run_config always regenerates them fresh.
    for _stale in WORKLOAD_DIR.glob("_tmp_pid*"):
        print(f"  [cleanup] Removing stale temp file: {_stale.name}")
        _stale.unlink(missing_ok=True)

    if not TOP_JINJA.exists():
        raise RuntimeError(f"top.yaml.jinja not found at {TOP_JINJA}.")
    if not HAS_PYTIMELOOP and shutil.which("timeloop-mapper") is None:
        raise RuntimeError("Neither pytimeloop nor timeloop-mapper found.")

    wl_cfg        = _ACTIVE_WL_CONFIG
    configs       = build_configs(active_dataflows)

    # ── Skip configs already present in an existing CSV (resume support) ──
    completed_keys: set[tuple] = set()
    if csv_path and csv_path.exists():
        with open(csv_path, newline="") as _f:
            for row in csv.DictReader(_f):
                try:
                    completed_keys.add((
                        row["dataflow"],
                        int(row["mesh_x"]),
                        int(row["mesh_y"]),
                        int(row["l1_B"]),
                        int(row["l2_KB"]),
                    ))
                except (KeyError, ValueError):
                    pass
        if completed_keys:
            before = len(configs)
            configs = [
                c for c in configs
                if (c["dataflow"], c["mesh_x"], c["mesh_y"],
                    c["l1_B"], c["l2_bytes"] // 1024) not in completed_keys
            ]
            print(f"  [resume] {len(completed_keys)} configs already in CSV — "
                  f"skipping them ({before - len(configs)} filtered, "
                  f"{len(configs)} remaining)")

    total         = len(configs)
    stage_lengths = wl_cfg["decode_stage_lengths"]
    runs_per_cfg  = (2                          # attn prefill: 2 kernels
                     + 2 * len(stage_lengths)   # attn decode staged: 2 kernels × 3 stages
                     + 2)                       # ffn unified: 1 prefill + 1 decode

    print(f"\nDSE Sweep — {wl_cfg['description']}")
    print(f"  Model          : {model}")
    print(f"  Dataflows      : {active_dataflows}  (PAD = {PAD_PREFILL_DF} prefill + {PAD_DECODE_DF} decode)")
    print(f"  PE shapes      : {ARRAY_SHAPES}")
    print(f"  L1 depths (WB) : {L1_DEPTHS}  (× 8 bytes each)")
    print(f"  L2 sizes       : {L2_SIZES_KB} KB")
    print(f"  Attn decode    : staged KV lengths {stage_lengths}  (piecewise-linear interp)")
    print(f"  FFN decode     : M=1 per step × {wl_cfg['decode_steps']} steps  "
          f"(ffn ×{wl_cfg['ffn_count']})")
    print(f"  Configs        : {total}")
    print(f"  Runs per cfg   : {runs_per_cfg}")
    print(f"  Total runs     : {total * runs_per_cfg}")
    print(f"  Results dir    : {_RESULTS_ROOT}")
    print(f"  Output CSV     : {csv_path}\n")

    results, failed = [], 0

    if num_threads > 1 and HAS_PARALLEL:
        args_list = [(c, csv_path) for c in configs]
        with ProcessPoolExecutor(max_workers=num_threads) as pool:
            futures = {pool.submit(_run_config_parallel, a): a[0]
                       for a in args_list}
            for i, fut in enumerate(as_completed(futures), 1):
                c   = futures[fut]
                tag = (f"df{c['dataflow']}_pe{c['mesh_x']}x{c['mesh_y']}"
                       f"_l1={c['l1_B']*8//1024}KB_l2={c['l2_bytes']//1024}KB")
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
                   f"_l1={c['l1_B']*8//1024}KB_l2={c['l2_bytes']//1024}KB")
            print(f"  [{i:3d}/{total}] {tag} ...", end="", flush=True)
            r = _run_config(c, csv_path=csv_path)
            if r:
                results.append(r)
                print("  ok")
            else:
                failed += 1
                print("  FAIL")

    print(f"\nSweep complete: {len(results)} ok, {failed} failed.")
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
    print(f"Results saved → {csv_path}  ({len(results)} rows)")


# ══════════════════════════════════════════════════════════════════════════
# Top configs summary
# ══════════════════════════════════════════════════════════════════════════

def print_top_configs(results: list[dict], n: int = 10) -> None:
    if not results:
        return
    sorted_r      = sorted(results, key=lambda r: r.get("edap", float("inf")))
    baseline_rows = [r for r in results
                     if (r["dataflow"] == SIMBA_BASELINE["dataflow"]
                         and r["mesh_x"] == SIMBA_BASELINE["mesh_x"]
                         and r["mesh_y"] == SIMBA_BASELINE["mesh_y"]
                         and r["l1_B"]   == SIMBA_BASELINE["l1_B"]
                         and r["l2_KB"]  == SIMBA_BASELINE["l2_KB"])]
    baseline_edap = baseline_rows[0]["edap"] if baseline_rows else None
    baseline_str  = f"{baseline_edap:.4e}" if baseline_edap is not None else "N/A (baseline shape not in sweep)"

    print(f"\nTop {n} configurations by EDAP  (Simba baseline EDAP = {baseline_str}):")
    print(f"{'Rk':>3}  {'DF':>5}  {'Shape':>8}  "
          f"{'L1':>6}  {'L2':>6}  "
          f"{'E_tot (pJ)':>12}  {'Cycles':>12}  {'EDAP':>14}  {'vs base':>8}")
    print("-" * 88)
    for rank, r in enumerate(sorted_r[:n], 1):
        vs  = f"{baseline_edap / r['edap']:.2f}×" if baseline_edap else "--"
        l1k = (r["l1_B"] * 8) // 1024
        print(f"{rank:>3}  {r['dataflow']:>5}  "
              f"{r['mesh_x']}×{r['mesh_y']:>2}({r['num_pes']:>3}PE)  "
              f"{l1k:>4}KB  {r['l2_KB']:>4}KB  "
              f"{r['total_energy_pJ']:>12.2e}  {r['total_cycles']:>12,}  "
              f"{r['edap']:>14.4e}  {vs:>8}")


# ══════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Decoder-block DSE: PE shape × L1 × L2 × dataflow.\n"
            "Sweeps the full decoder layer (Attention QK/SV + FFN gate-up/down).\n"
            "Models: llama3-8b, phi-3.5-mini\n"
            "Dataflows: WS, OS, IS, PAD  (KVS excluded)"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--model", type=str, default="llama3-8b",
        choices=list(WORKLOAD_SETS),
        help="Target model (default: llama3-8b)",
    )
    parser.add_argument(
        "--dataflows", type=str, default=",".join(DATAFLOWS),
        help=f"Comma-separated dataflows to sweep (default: {','.join(DATAFLOWS)})",
    )
    parser.add_argument(
        "--threads", type=int, default=1,
        help="Number of parallel Timeloop workers (default: 1)",
    )
    parser.add_argument(
        "--output", type=str, default="",
        help="Path for results CSV (default: results/dse_<model>/results.csv)",
    )
    args = parser.parse_args()

    active_dataflows = [df.strip().upper() for df in args.dataflows.split(",")]
    for df in active_dataflows:
        if df not in DATAFLOWS:
            parser.error(f"Unknown dataflow '{df}'. Valid: {DATAFLOWS}")

    results_dir = WORKSPACE / "results" / f"dse_{args.model}"
    csv_path    = Path(args.output) if args.output else results_dir / "results.csv"

    results = run_sweep(
        model            = args.model,
        active_dataflows = active_dataflows,
        num_threads      = args.threads,
        csv_path         = csv_path,
    )
    save_csv(results, csv_path)
    print_top_configs(results)


if __name__ == "__main__":
    main()
