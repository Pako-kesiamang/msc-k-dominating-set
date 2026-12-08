"""
Executable, checkpointed twin of Configurationmodel.ipynb (identical logic and
SEED, so it produces the same graphs) -- used because a notebook can't run
resumably in the background. Generates n=1000 Configuration-Model graphs and
writes the new graph columns (graph_seed, degree_skewness, component_count,
degree_variance) alongside the originals.

Output (notebook-native): generated_graphs/graph_000001.edgelist + graph_metadata.csv
Metadata is checkpointed every CHECKPOINT accepted graphs, so a partial run is
not lost.  Set NUM_GRAPHS at the top (50 = first analysis batch; 1000 = full).

Run:  python generate_config.py
"""
import os
import random
import time
import networkx as nx
import numpy as np
import pandas as pd

# ---- config (mirrors Configurationmodel.ipynb) ----
NUM_GRAPHS   = 50            # first batch; set 1000 for the full dataset
NUM_NODES    = 1000
MIN_DEGREE   = 3
MAX_DEGREE   = NUM_NODES - 1
MIN_CAP      = 6
MAX_ATTEMPTS = 200000
SEED         = 42
OUTPUT_DIR   = "generated_graphs"
METADATA_FILE = "graph_metadata.csv"
CHECKPOINT   = 10

random.seed(SEED)
np.random.seed(SEED)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def generate_degree_sequence(n, min_degree, max_degree, min_cap):
    cap = random.randint(min_cap, max_degree)
    degrees = [random.randint(min_degree, cap) for _ in range(n)]
    if sum(degrees) % 2 != 0:
        candidates = [i for i, d in enumerate(degrees) if d < max_degree]
        if candidates:
            degrees[random.choice(candidates)] += 1
    return degrees, cap


def generate_simple_graph(n, min_degree, max_degree, min_cap):
    seq, cap = generate_degree_sequence(n, min_degree, max_degree, min_cap)
    graph_seed = random.randint(0, 2**32 - 1)
    G = nx.Graph(nx.configuration_model(seq, seed=graph_seed))
    G.remove_edges_from(nx.selfloop_edges(G))
    return G, seq, cap, graph_seed


def _skew(a):
    a = np.asarray(a, dtype=float); s = a.std()
    return float(((a - a.mean()) ** 3).mean() / s ** 3) if s > 0 else 0.0


def main():
    metadata, accepted, attempts, discarded = [], 0, 0, 0
    t0 = time.time()
    print(f"Generating {NUM_GRAPHS} Configuration-Model graphs, n={NUM_NODES}", flush=True)
    while accepted < NUM_GRAPHS and attempts < MAX_ATTEMPTS:
        attempts += 1
        G, _seq, cap, graph_seed = generate_simple_graph(NUM_NODES, MIN_DEGREE, MAX_DEGREE, MIN_CAP)
        if G.number_of_nodes() != NUM_NODES or not nx.is_connected(G) or nx.number_of_selfloops(G) > 0:
            discarded += 1
            continue
        accepted += 1
        graph_id = accepted
        degrees = np.array([d for _, d in G.degree()])
        path = os.path.join(OUTPUT_DIR, f"graph_{graph_id:06d}.edgelist")
        nx.write_edgelist(G, path, data=False)
        metadata.append({
            "graph_id": graph_id,
            "graph_seed": graph_seed,
            "nodes": G.number_of_nodes(),
            "edges": G.number_of_edges(),
            "average_degree": float(degrees.mean()),
            "minimum_degree": int(degrees.min()),
            "maximum_degree": int(degrees.max()),
            "degree_std": float(degrees.std()),
            "degree_variance": float(degrees.var()),
            "degree_skewness": _skew(degrees),
            "density": nx.density(G),
            "clustering_coefficient": nx.average_clustering(G),
            "diameter": nx.diameter(G),
            "connected": True,
            "component_count": nx.number_connected_components(G),
            "degree_floor": MIN_DEGREE,
            "degree_cap": cap,
            "file": path,
        })
        if accepted % CHECKPOINT == 0:
            pd.DataFrame(metadata).to_csv(METADATA_FILE, index=False)
            print(f"  accepted {accepted}/{NUM_GRAPHS} (attempts {attempts}, "
                  f"discarded {discarded}) {(time.time()-t0)/60:.1f} min", flush=True)
    pd.DataFrame(metadata).to_csv(METADATA_FILE, index=False)
    print(f"Done: {accepted} accepted, {attempts} attempts, {(time.time()-t0)/60:.1f} min "
          f"-> {METADATA_FILE}", flush=True)


if __name__ == "__main__":
    main()
