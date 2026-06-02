import pandas as pd

df = pd.read_csv("csv_outputs/summary_results.csv")

# Find best p1 for Alg2 and Alg3 for each (graph, k)
rows = []

for (graph, k), g in df.groupby(["graph", "k"], dropna=False):
    # Algorithm 1 does not depend on p1 — just take the first value
    alg1 = g["alg1_avg_D_size"].iloc[0]

    # Best Alg2 (minimum |D|)
    best_alg2_row = g.loc[g["alg2_avg_D_size"].idxmin()]
    best_alg2     = best_alg2_row["alg2_avg_D_size"]
    best_alg2_p1  = best_alg2_row["p1"]

    # Best Alg3 (minimum |D|)
    best_alg3_row = g.loc[g["alg3_avg_D_size"].idxmin()]
    best_alg3     = best_alg3_row["alg3_avg_D_size"]
    best_alg3_p1  = best_alg3_row["p1"]

    fj = g["fink_jacobson_bound"].iloc[0]

    rows.append({
        "graph": graph,
        "k": k,

        "alg1_mean_D": alg1,

        "best_alg2_p1":    best_alg2_p1,
        "best_alg2_mean_D": best_alg2,
        "alg2_improvement":         alg1 - best_alg2,
        "alg2_improvement_percent": 100 * (alg1 - best_alg2) / alg1 if alg1 else 0,

        "best_alg3_p1":    best_alg3_p1,
        "best_alg3_mean_D": best_alg3,
        "alg3_improvement":         alg1 - best_alg3,
        "alg3_improvement_percent": 100 * (alg1 - best_alg3) / alg1 if alg1 else 0,

        "fink_jacobson_bound": fj,
    })

benchmark = pd.DataFrame(rows)
benchmark.to_csv("csv_outputs/benchmark_algorithm_comparison.csv", index=False)

# Pretty print
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)
pd.set_option("display.float_format", lambda x: f"{x:.2f}")

print(benchmark)
print(f"\nSaved: csv_outputs/benchmark_algorithm_comparison.csv")
