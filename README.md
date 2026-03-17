# GQA Attention Co-Design: Prefill vs Decode on Edge Accelerators

**Course:** IISc Bengaluru — SysML  
**Target model:** LLaMA-3-8B  Grouped-Query Attention (GQA)  
**Tool stack:** Timeloop v0.4 + Accelergy, pytimeloop Python API  

---

## Research Question

> What is the optimal hardware configuration for LLaMA-3-8B GQA attention inference on an
> edge device, accounting jointly for the compute-bound prefill phase and the memory-bound
> decode phase?

## Core Insight

| Phase   | GEMM dims (one GQA group) | Characteristic       |
|---------|---------------------------|----------------------|
| Prefill | M=512, N=512, K=128       | Compute-bound – large M means high PE utilisation |
| Decode  | M=1,   N=512, K=128       | Memory-bound  – reads full KV cache; PE utilisation ≈ 1/N_PEs |

**These two phases have opposite hardware requirements.**  The sweep identifies configurations
that minimise the *combined* inference cost.

## Baseline

```
Weight-Stationary systolic array
  PE array: 16 × 16  (256 PEs)
  L2 (shared_glb): 256 KB
  L1 (per-PE reg):  512 B
  Technology: 45 nm  |  DRAM: LPDDR4
```

## Quick Start (Docker)

```bash
# 1. Start the Timeloop/Accelergy container
docker run -it --rm \
  -v "$(pwd)/workspace:/home/workspace" \
  -p 8888:8888 \
  timeloopaccelergy/timeloop-accelergy-pytorch:latest

# 2. Inside the container – run the baseline notebook
jupyter lab --ip=0.0.0.0 --no-browser --allow-root
# Open http://localhost:8888 → notebooks/01_baseline_experiment.ipynb

# 3. Run the full 720-config joint DSE sweep
python sweeps/joint_dse_sweep.py --threads 4
# Results → results/dse_sweep/full_dse_results.csv
```

## Recommended Setup: Run Everything on Remote Ubuntu

Use your Mac only for SSH access/monitoring, and execute all runs on Ubuntu.

```bash
# 0) On Ubuntu: install Docker + compose plugin + tmux
sudo apt update
sudo apt install -y docker.io docker-compose-plugin tmux git
sudo usermod -aG docker "$USER"
newgrp docker

# 1) Clone your repo on Ubuntu
git clone <your-repo-url>
cd "SysML Project"

# 2) Start a persistent tmux session so long sweeps survive disconnects
tmux new -s timeloop

# 3) Start Jupyter container on Ubuntu
docker compose up -d

# 4) Run full sweep inside the same container
docker compose exec timeloop python sweeps/joint_dse_sweep.py --threads 4

# 5) Detach from tmux safely (project keeps running)
# Press: Ctrl+b then d
```

From your Mac browser, open:

```text
http://<ubuntu-host-or-ip>:8888
```

### Image Tag Notes (Important)

- `docker-compose.yml` defaults to `timeloopaccelergy/timeloop-accelergy-pytorch:latest` (works for typical Ubuntu x86_64).
- If you intentionally run on Apple Silicon locally, override with:

```bash
TIMELOOP_IMAGE=timeloopaccelergy/timeloop-accelergy-pytorch:latest-arm64 docker compose up -d
```

## Project Structure

```
SysML Project/
├── README.md
├── docker-compose.yml
└── workspace/
    ├── arch/
    │   ├── systolic_array.yaml          ← baseline arch (16×16, 256KB L2, 512B L1)
    │   └── components/
    │       └── components.yaml          ← intmac + register_file Accelergy classes
    ├── mapspace/
    │   ├── constraints_ws.yaml          ← Weight-Stationary dataflow
    │   ├── constraints_os.yaml          ← Output-Stationary dataflow
    │   └── constraints_is.yaml          ← Input-Stationary dataflow
    ├── workloads/
    │   ├── prefill_qk.yaml              ← Prefill Q×K^T  (M=512, N=512, K=128)
    │   ├── decode_qk.yaml               ← Decode  Q×K^T  (M=1,   N=512, K=128)
    │   ├── prefill_sv.yaml              ← Prefill S×V    (M=512, N=128, K=512)
    │   └── decode_sv.yaml               ← Decode  S×V    (M=1,   N=128, K=512)
    ├── sweeps/
    │   └── joint_dse_sweep.py           ← 720-run joint prefill+decode DSE
    ├── notebooks/
    │   └── 01_baseline_experiment.ipynb ← Baseline runs + all analysis plots
    ├── results/
    │   ├── baseline/                    ← Per-kernel Timeloop output (created by notebook)
    │   └── dse_sweep/                   ← Sweep output + full_dse_results.csv
    ├── top.yaml.jinja                   ← Spec template (Jinja2)
    ├── variables.yaml                   ← Global variables (technology, bitwidth)
    └── mapper.yaml                      ← Mapper settings (EDAP, 8 threads)
```

## Design Space  (720 Timeloop runs)

| Axis        | Values                              | Count |
|-------------|-------------------------------------|-------|
| Dataflow    | WS, OS, IS                          | 3     |
| Array shape | 8×8, 16×16, 8×32, 32×8, 32×32      | 5     |
| L1 size     | 256 B, 512 B, 1 KB, 2 KB (per PE)  | 4     |
| L2 size     | 64–2048 KB                          | 6     |
| Phases      | prefill_qk + prefill_sv + decode_qk + decode_sv | ×4 |

## LLaMA-3-8B GQA Parameters

| Parameter       | Value |
|-----------------|-------|
| Q heads (Hq)    | 32    |
| KV heads (Hkv)  | 8     |
| GQA group ratio | 4     |
| Head dim        | 128   |
| Seq len         | 512   |
| KV cache / layer | 2 MB (all groups) |

## Analysis Plots Produced

1. **Prefill–Decode Tension** – PE utilisation and amortised energy by phase
2. **Energy Breakdown** – Per-component stacked bar (DRAM vs L2 vs L1 vs MAC)
3. **KV-Cache Overflow Cliff** – Decode energy vs L2 size (sharp drop at 128/256 KB)
4. **Array Shape × Dataflow Heatmap** – EDAP relative to baseline
5. **Pareto Frontier** – Total energy vs total cycles, coloured by area

## Combined Cost Metric

```
total_energy = (E_prefill_qk + E_prefill_sv
              + (E_decode_qk + E_decode_sv) × 512 decode steps) × 8 KV groups
total_cycles = T_prefill + T_decode × 512
edap         = total_energy × total_cycles × area_mm²
```
| KV Heads (GQA groups) | 8 |
| Head dim (d_k) | 128 |
| Hidden dim | 4096 |
| Group ratio | 4 Q heads per KV head |
| Sequence length | variable (explore 512, 1024, 2048) |

## Experiment Plan

1. **Baseline:** Systolic array (output-stationary) running Q×K^T and S×V GEMMs
2. **Dataflow sweep:** Compare output-stationary, weight-stationary, row-stationary
3. **Memory hierarchy:** Vary scratchpad sizes, number of levels
4. **NoC topology:** Explore mesh, tree, bus interconnects
5. **Scaling:** Sweep PE array dimensions (8×8 → 32×32)
6. **Edge constraints:** Fix area/power budgets, find Pareto-optimal configs
