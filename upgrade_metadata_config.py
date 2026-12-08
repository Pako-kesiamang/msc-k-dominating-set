"""
Back-fill graph_seed / degree_skewness / component_count onto the EXISTING
Configuration-Model metadata (data/Configuration Model/C_metadata.csv) by
replaying the generator deterministically (SEED=42).

The replay reproduces the identical accepted graphs in order (same RNG stream as
graph_generation.ipynb), so we recover each graph's seed and compute the two new
stats in one pass -- then VERIFY alignment against the stored `edges` before
writing anything.

Run:  python upgrade_metadata_config.py
"""
import random
from pathlib import Path
import numpy as np
import pandas as pd
import networkx as nx

MODEL_DIR  = Path("data/Configuration Model")
CSV        = MODEL_DIR / "C_metadata.csv"
NUM_GRAPHS = 1000
NUM_NODES  = 50
FLOOR_MAX  = NUM_NODES // 2
SEED       = 42


def generate_degree_sequence(n, floor, cap):
    degrees = [random.randint(floor, cap) for _ in range(n)]
    if sum(degrees) % 2 != 0:
        candidates = [i for i, d in enumerate(degrees) if d < cap]
        if candidates:
            degrees[random.choice(candidates)] += 1
    return degrees


def generate_simple_graph(n, floor, cap):
    seq = generate_degree_sequence(n, floor, cap)
    gseed = random.randint(0, 2**32 - 1)
    G = nx.Graph(nx.configuration_model(seq, seed=gseed))
    G.remove_edges_from(nx.selfloop_edges(G))
    return G, gseed


def _skew(a):
    a = np.asarray(a, dtype=float); s = a.std()
    return float(((a - a.mean()) ** 3).mean() / s ** 3) if s > 0 else 0.0


def main():
    random.seed(SEED); np.random.seed(SEED)
    rows, accepted = [], 0
    while accepted < NUM_GRAPHS:
        floor = random.randint(1, FLOOR_MAX)
        cap = random.randint(floor + 1, NUM_NODES - 1)
        G, gseed = generate_simple_graph(NUM_NODES, floor, cap)
        if G.number_of_nodes() != NUM_NODES or not nx.is_connected(G) or nx.number_of_selfloops(G) > 0:
            continue
        accepted += 1
        degs = np.array([d for _, d in G.degree()])
        rows.append(dict(graph_seed=gseed, degree_skewness=_skew(degs),
                         component_count=nx.number_connected_components(G),
                         _edges=G.number_of_edges()))
    rep = pd.DataFrame(rows)

    df = pd.read_csv(CSV)
    assert len(df) == len(rep), f"row mismatch {len(df)} vs {len(rep)}"
    mism = int((df["edges"].values != rep["_edges"].values).sum())
    if mism:
        raise SystemExit(f"ABORT: {mism} graphs' edge counts differ -> replay not aligned")
    print("alignment OK: all", len(df), "edge counts match the replay")

    if not (MODEL_DIR / "C_metadata.bak.csv").exists():
        df.to_csv(MODEL_DIR / "C_metadata.bak.csv", index=False)
        print("backup -> C_metadata.bak.csv")

    df["graph_seed"] = rep["graph_seed"].values
    df["degree_skewness"] = rep["degree_skewness"].values
    df["component_count"] = rep["component_count"].values

    order = ["graph_id", "model", "tag", "graph_seed", "nodes", "edges", "density",
             "average_degree", "minimum_degree", "maximum_degree", "degree_std",
             "degree_variance", "degree_skewness", "clustering_coefficient",
             "diameter", "connected", "component_count", "degree_floor",
             "degree_cap", "file"]
    df = df[[c for c in order if c in df.columns] +
            [c for c in df.columns if c not in order]]
    df.to_csv(CSV, index=False)
    print("saved:", CSV)
    print(df[["graph_id", "graph_seed", "degree_skewness", "component_count"]].head().to_string())
    print("skewness range: %.3f .. %.3f" % (df.degree_skewness.min(), df.degree_skewness.max()))


if __name__ == "__main__":
    main()
