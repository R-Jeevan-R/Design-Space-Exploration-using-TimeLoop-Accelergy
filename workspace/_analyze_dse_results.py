import pandas as pd
import numpy as np


def pareto_count(df):
    pts = df[["total_energy_pJ", "total_cycles"]].sort_values("total_energy_pJ").to_numpy()
    front = []
    besty = float("inf")
    for e, t in pts:
        if t < besty:
            front.append((e, t))
            besty = t
    return len(front)


df = pd.read_csv("results/dse_sweep/full_dse_results.csv")

if "decode_model" in df.columns:
    # Compare within one decode model to keep baselines consistent.
    preferred_model = "growth" if (df["decode_model"] == "growth").any() else df["decode_model"].iloc[0]
    df = df[df["decode_model"] == preferred_model].copy()
    print("DECODE_MODEL", preferred_model)

baseline_rows = df[
    (df.dataflow == "WS")
    & (df.mesh_x == 16)
    & (df.mesh_y == 16)
    & (df.l1_B == 512)
    & (df.l2_KB == 256)
]
baseline = baseline_rows.iloc[0] if not baseline_rows.empty else df.nsmallest(1, "edap").iloc[0]

best_edap = df.nsmallest(1, "edap").iloc[0]
best_energy = df.nsmallest(1, "total_energy_pJ").iloc[0]
best_cycles = df.nsmallest(1, "total_cycles").iloc[0]

print("rows", len(df))
print("BEST_EDAP", best_edap[["dataflow", "mesh_x", "mesh_y", "l1_B", "l2_KB"]].to_dict())
print("BEST_ENERGY", best_energy[["dataflow", "mesh_x", "mesh_y", "l1_B", "l2_KB"]].to_dict())
print("BEST_CYCLES", best_cycles[["dataflow", "mesh_x", "mesh_y", "l1_B", "l2_KB"]].to_dict())

for key in ["total_energy_pJ", "total_cycles", "edap"]:
    x = float(baseline[key] / best_edap[key])
    red = float((1 - best_edap[key] / baseline[key]) * 100)
    print("IMPROV", key, round(x, 3), round(red, 2))

for name, row in [("baseline", baseline), ("best", best_edap)]:
    ep = float(row.E_prefill_total * 8)
    ed = float(row.E_decode_total * 8)
    tp = float(row.T_prefill_total)
    td = float(row.T_decode_total)
    print("SHARE", name, round(ed / (ep + ed) * 100, 2), round(td / (tp + td) * 100, 2))

pref_rank = df.E_prefill_total.rank(method="average")
dec_rank = df.E_decode_total.rank(method="average")
rank_corr = float(np.corrcoef(pref_rank, dec_rank)[0, 1])
print("RANK_CORR", round(rank_corr, 4))

print("DATAFLOW_MEAN_EDAP")
print(df.groupby("dataflow")["edap"].mean().sort_values().to_string())

print("TOP10")
print(
    df.nsmallest(10, "edap")[[
        "dataflow", "mesh_x", "mesh_y", "l1_B", "l2_KB",
        "total_energy_pJ", "total_cycles", "area_mm2", "edap"
    ]].to_string(index=False)
)

subset = df[(df.dataflow == "WS") & (df.mesh_x == 16) & (df.mesh_y == 16) & (df.l1_B == 512)].sort_values("l2_KB")
print("L2_TREND_WS_16x16_L1_512")
print(subset[["l2_KB", "E_decode_total", "E_prefill_total", "total_energy_pJ", "total_cycles", "edap"]].to_string(index=False))

if "decode_len_sum" in df.columns:
    print("DECODE_LEN_SUM", float(df["decode_len_sum"].iloc[0]))

print("PARETO_COUNT", pareto_count(df))
