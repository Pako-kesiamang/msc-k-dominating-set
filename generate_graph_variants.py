"""
Generate EVERY parameter variant of each random-graph family at fixed n.

Nothing is held constant except the number of vertices (N). Each family
enumerates its full parameter space (the cross-product of all its parameters):

  - Erdos-Renyi        erdos_renyi_graph(n, p)          p in 0.1..0.9
  - Barabasi-Albert    barabasi_albert_graph(n, m)      m in 1..9
  - Watts-Strogatz     watts_strogatz_graph(n, k, p)    k in {2,4,6,8,10} x p in 0.1..0.9
  - Random Regular     random_regular_graph(d, n)       d in 1..9   (n*d must be even)

No connectivity filter here -- every graph is generated and its `connected`
flag recorded. Selecting only connected graphs is a later step
(flip REQUIRE_CONNECTED = True).

Outputs (graph_variants_outputs/):
  - one PNG per family (its full variant grid)
  - graph_variants_all_n50_metrics.csv  (every graph, params + metrics)
"""

import os
import csv
import math
import itertools
import matplotlib.pyplot as plt
import networkx as nx

# ──────────────────────────────────────────────────────────────────────────────
# Config -- only N is fixed; every family sweeps ALL of its own parameters
# ──────────────────────────────────────────────────────────────────────────────
N          = 50
SEED       = 42
OUTPUT_DIR = "graph_variants_outputs"

REQUIRE_CONNECTED = False   # later: True keeps only connected graphs

ER_P   = [round(0.1 * i, 1) for i in range(1, 10)]   # 0.1 .. 0.9
BA_M   = list(range(1, 10))                           # 1 .. 9
WS_K   = [2, 4, 6, 8, 10]                             # ring neighbours (even, < N)
WS_P   = [round(0.1 * i, 1) for i in range(1, 10)]   # rewire prob 0.1 .. 0.9
REG_D  = list(range(1, 10))                           # 1 .. 9  (N*d even for N=50)


# ──────────────────────────────────────────────────────────────────────────────
# Family definitions -- each declares its FULL parameter grid
# ──────────────────────────────────────────────────────────────────────────────
FAMILIES = [
    {
        "name": "Erdos-Renyi", "color": "skyblue",
        "params": [{"p": p} for p in ER_P],
        "build":  lambda n, p: nx.erdos_renyi_graph(n, p, seed=SEED),
        "label":  lambda pr: f"p={pr['p']}",
        "grid":   None,
    },
    {
        "name": "Barabasi-Albert", "color": "lightgreen",
        "params": [{"m": m} for m in BA_M],
        "build":  lambda n, m: nx.barabasi_albert_graph(n, m, seed=SEED),
        "label":  lambda pr: f"m={pr['m']}",
        "grid":   None,
    },
    {
        "name": "Watts-Strogatz", "color": "lightcoral",
        # full cross-product of k and p -- nothing held constant
        "params": [{"k": k, "p": p} for k, p in itertools.product(WS_K, WS_P)],
        "build":  lambda n, k, p: nx.watts_strogatz_graph(n, k, p, seed=SEED),
        "label":  lambda pr: f"k={pr['k']}, p={pr['p']}",
        "grid":   (len(WS_K), len(WS_P)),   # rows = k, cols = p
    },
    {
        "name": "Random Regular", "color": "khaki",
        "params": [{"d": d} for d in REG_D],
        "build":  lambda n, d: nx.random_regular_graph(d, n, seed=SEED),
        "label":  lambda pr: f"d={pr['d']}",
        "grid":   None,
    },
]


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────
def graph_metrics_dict(graph):
    n = graph.number_of_nodes()
    degrees = list(dict(graph.degree()).values())
    avg_degree = sum(degrees) / n if n else 0
    connected = nx.is_connected(graph) if n else False
    return {
        'nodes': n,
        'edges': graph.number_of_edges(),
        'connected': connected,
        'num_components': nx.number_connected_components(graph),
        'actual_density': nx.density(graph),
        'avg_degree': avg_degree,
        'degree_variance': sum((d - avg_degree) ** 2 for d in degrees) / n if n else 0,
        'min_degree': min(degrees) if degrees else 0,
        'max_degree': max(degrees) if degrees else 0,
        'clustering_coefficient': nx.average_clustering(graph) if n else 0,
        'diameter': nx.diameter(graph) if n > 1 and connected else '',
        'avg_shortest_path': nx.average_shortest_path_length(graph) if n > 1 and connected else '',
        'degeneracy': max(nx.core_number(graph).values()) if n else 0,
    }


def params_string(pr):
    return ";".join(f"{key}={val}" for key, val in pr.items())


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    metric_rows = []
    total = 0

    for fam in FAMILIES:
        name, color = fam["name"], fam["color"]
        variants = []   # (label, params, G, metrics)

        for pr in fam["params"]:
            G = fam["build"](N, **pr)
            m = graph_metrics_dict(G)
            label = fam["label"](pr)
            variants.append((label, pr, G, m))

            metric_rows.append({
                "family": name,
                "parameters": params_string(pr),
                "variant": label,
                **m,
            })
            total += 1

        # figure grid dimensions for this family
        if fam["grid"]:
            rows, cols = fam["grid"]
        else:
            cols = math.ceil(math.sqrt(len(variants)))
            rows = math.ceil(len(variants) / cols)

        fig, axes = plt.subplots(rows, cols, figsize=(3.0 * cols, 3.2 * rows), squeeze=False)
        n_conn = sum(1 for (_, _, _, m) in variants if m["connected"])
        fig.suptitle(f"{name}  —  n={N}, {len(variants)} variants "
                     f"({n_conn} connected, red = disconnected)",
                     fontsize=13, fontweight="bold")

        axes_flat = axes.flatten()
        for i, (label, pr, G, m) in enumerate(variants):
            ax = axes_flat[i]
            conn = m["connected"]

            if REQUIRE_CONNECTED and not conn:
                ax.axis("off")
                ax.set_title(f"{label}\n(dropped)", fontsize=7, color="red")
                continue

            pos = nx.spring_layout(G, seed=SEED)
            nx.draw_networkx(
                G, pos=pos, ax=ax,
                node_size=40, node_color=color,
                with_labels=False, edge_color="gray", width=0.35,
            )
            ax.set_title(
                f"{label}\nedges={m['edges']}, deg~{m['avg_degree']:.1f}\n"
                f"comps={m['num_components']}, conn={conn}",
                fontsize=7, color=("black" if conn else "red"),
            )
            ax.axis("off")

        for j in range(len(variants), len(axes_flat)):
            axes_flat[j].axis("off")

        plt.tight_layout()
        safe = name.lower().replace("-", "_").replace(" ", "_")
        fig_path = os.path.join(OUTPUT_DIR, f"variants_{safe}_n{N}.png")
        plt.savefig(fig_path, dpi=140, bbox_inches="tight")
        plt.close(fig)
        print(f"{name:<18}: {len(variants):>2} variants, {n_conn} connected  ->  {fig_path}")

    # master metrics CSV
    csv_path = os.path.join(OUTPUT_DIR, f"graph_variants_all_n{N}_metrics.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    n_conn_total = sum(1 for row in metric_rows if row["connected"])
    print(f"\nTotal graphs generated: {total}")
    print(f"Connected: {n_conn_total} / {total}   "
          f"(disconnected: {total - n_conn_total})")
    print(f"Saved metrics: {csv_path}")
