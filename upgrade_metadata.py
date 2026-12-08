"""
Back-fill the three new graph columns onto the EXISTING Erdos metadata, without
regenerating any graphs.

  graph_seed      : recovered exactly by replaying the SEED=42 RNG stream
                    (verified: reproduces every p_edge to 1e-16, zero discards).
  component_count : 1 for all (every stored graph was required connected).
  degree_skewness : needs the degree sequence -> reads each graphml (the slow part).

Writes data/Erdos/E_metadata.csv in place (keeps a .bak once).  Resumable: if
degree_skewness is already present for a row it is not recomputed.

Run:  python upgrade_metadata.py
"""
import random
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

MODEL_DIR = Path("data/Erdos")
CSV       = MODEL_DIR / "E_metadata.csv"
P_MIN, P_MAX, SEED = 0.07, 0.90, 42


def recover_seeds(n_rows, p_edge):
    """Replay the generator stream; assert alignment against stored p_edge."""
    random.seed(SEED); np.random.seed(SEED)
    ps, seeds = [], []
    for _ in range(n_rows):
        ps.append(random.uniform(P_MIN, P_MAX))
        seeds.append(random.randint(0, 2**32 - 1))
    if np.max(np.abs(np.array(ps) - p_edge)) > 1e-9:
        raise SystemExit("ABORT: replayed p_edge does not match stored p_edge "
                         "(generator params changed or graphs were discarded).")
    return seeds


def _skew(a):
    a = np.asarray(a, dtype=float); s = a.std()
    return float(((a - a.mean()) ** 3).mean() / s ** 3) if s > 0 else 0.0


def main():
    df = pd.read_csv(CSV)
    if not (MODEL_DIR / "E_metadata.bak.csv").exists():
        df.to_csv(MODEL_DIR / "E_metadata.bak.csv", index=False)
        print("backup -> E_metadata.bak.csv")

    # 1) graph_seed (instant, exact)
    df["graph_seed"] = recover_seeds(len(df), df["p_edge"].values)
    print("graph_seed recovered for", len(df), "graphs")

    # 2) component_count (instant; all stored graphs are connected)
    df["component_count"] = df.get("connected", True).astype(bool).map({True: 1, False: np.nan}) \
        if "connected" in df.columns else 1

    # 3) degree_skewness (reads graphs; resumable)
    if "degree_skewness" not in df.columns:
        df["degree_skewness"] = np.nan
    todo = df["degree_skewness"].isna()
    print(f"degree_skewness: {todo.sum()} graphs to read")
    for i, row in df[todo].iterrows():
        G = nx.read_graphml(MODEL_DIR / row["file"])
        degs = np.array([d for _, d in G.degree()])
        df.at[i, "degree_skewness"] = _skew(degs)
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(df)}", flush=True)
            df.to_csv(CSV, index=False)      # checkpoint

    # reorder so new cols sit with their neighbours
    order = ["graph_id", "model", "tag", "graph_seed", "nodes", "edges", "density",
             "average_degree", "minimum_degree", "maximum_degree", "degree_std",
             "degree_variance", "degree_skewness", "clustering_coefficient",
             "diameter", "connected", "component_count", "p_edge", "file"]
    df = df[[c for c in order if c in df.columns] +
            [c for c in df.columns if c not in order]]
    df.to_csv(CSV, index=False)
    print("saved:", CSV)
    print(df[["graph_id", "graph_seed", "degree_skewness", "component_count"]].head().to_string())


if __name__ == "__main__":
    main()
