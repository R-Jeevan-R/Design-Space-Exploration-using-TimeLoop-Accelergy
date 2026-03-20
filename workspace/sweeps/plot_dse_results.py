#!/usr/bin/env python3
"""Generate analysis plots for joint GQA DSE results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def _select_baseline(df: pd.DataFrame) -> pd.Series:
    cand = df[
        (df["dataflow"] == "WS")
        & (df["mesh_x"] == 16)
        & (df["mesh_y"] == 16)
        & (df["l1_B"] == 512)
        & (df["l2_KB"] == 256)
    ]
    if cand.empty:
        return df.nsmallest(1, "edap").iloc[0]
    return cand.iloc[0]


def _safe_log(v: pd.Series) -> pd.Series:
    return np.log10(np.maximum(v.astype(float), 1e-12))


def _plot_pareto(df: pd.DataFrame, baseline: pd.Series, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    for df_name, g in df.groupby("dataflow"):
        ax.scatter(g["total_energy_pJ"], g["total_cycles"], s=28, alpha=0.55, label=df_name)

    best = df.nsmallest(1, "edap").iloc[0]
    ax.scatter([baseline["total_energy_pJ"]], [baseline["total_cycles"]], s=120, marker="x", c="black", label="baseline")
    ax.scatter([best["total_energy_pJ"]], [best["total_cycles"]], s=120, marker="*", c="red", label="best_edap")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Total energy (pJ)")
    ax.set_ylabel("Total cycles")
    ax.set_title("Pareto Frontier: Energy vs Cycles")
    ax.grid(True, alpha=0.25)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _plot_area_energy(df: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(8.0, 5.2))
    sc = ax.scatter(
        df["area_mm2"],
        _safe_log(df["total_energy_pJ"]),
        c=_safe_log(df["total_cycles"]),
        cmap="viridis",
        s=40,
        alpha=0.75,
    )
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label("log10(total_cycles)")
    ax.set_xlabel("Area (mm^2)")
    ax.set_ylabel("log10(total_energy_pJ)")
    ax.set_title("Area-Energy-Cycle Tradeoff")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _plot_prefill_decode_split(df: pd.DataFrame, out: Path) -> None:
    x = np.arange(len(df))
    y_prefill = df["E_prefill_total"].to_numpy()
    y_decode = df["E_decode_total"].to_numpy()

    fig, ax = plt.subplots(figsize=(9.0, 4.8))
    ax.scatter(y_prefill, y_decode, c=_safe_log(df["edap"]), cmap="plasma", alpha=0.65, s=34)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Prefill energy contribution (pJ, per group)")
    ax.set_ylabel("Decode energy contribution (pJ, per group)")
    ax.set_title("Prefill vs Decode Energy Tension")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _plot_dataflow_summary(df: pd.DataFrame, out: Path) -> None:
    summary = (
        df.groupby("dataflow", as_index=False)
        .agg(
            mean_edap=("edap", "mean"),
            median_edap=("edap", "median"),
            best_edap=("edap", "min"),
        )
        .sort_values("best_edap")
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.bar(summary["dataflow"], summary["best_edap"], alpha=0.85, label="best")
    ax.plot(summary["dataflow"], summary["median_edap"], marker="o", color="black", label="median")
    ax.set_yscale("log")
    ax.set_ylabel("EDAP")
    ax.set_title("Dataflow Summary (Lower is Better)")
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def _plot_kv_growth_impact(df: pd.DataFrame, out: Path) -> None:
    if "decode_model" not in df.columns or "decode_len_sum" not in df.columns:
        return

    grouped = (
        df.groupby(["decode_model", "dataflow"], as_index=False)
        .agg(total_energy_pJ=("total_energy_pJ", "median"), total_cycles=("total_cycles", "median"))
    )

    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    xpos = np.arange(len(grouped))
    labels = grouped["decode_model"] + "-" + grouped["dataflow"]
    ax.bar(xpos, grouped["total_energy_pJ"], alpha=0.8)
    ax.set_yscale("log")
    ax.set_xticks(xpos)
    ax.set_xticklabels(labels, rotation=40, ha="right")
    ax.set_ylabel("Median total energy (pJ)")
    ax.set_title("Decode Model Impact by Dataflow")
    ax.grid(True, axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate DSE analysis plots from CSV.")
    parser.add_argument("--csv", type=str, default="results/dse_sweep/full_dse_results.csv", help="Input CSV path")
    parser.add_argument("--outdir", type=str, default="results/dse_sweep/plots", help="Output directory for plot PNGs")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    if df.empty:
        raise RuntimeError("Input CSV has no rows")

    baseline = _select_baseline(df)

    _plot_pareto(df, baseline, outdir / "pareto_frontier.png")
    _plot_area_energy(df, outdir / "area_energy_cycles.png")
    _plot_prefill_decode_split(df, outdir / "prefill_decode_energy_tension.png")
    _plot_dataflow_summary(df, outdir / "dataflow_summary.png")
    _plot_kv_growth_impact(df, outdir / "decode_model_impact.png")

    print(f"Saved plots to {outdir}")


if __name__ == "__main__":
    main()
