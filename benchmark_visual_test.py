"""
Visual test for the three benchmark blocks before running the full experiment.

This script does NOT run the k-domination algorithms.
It only generates benchmark graph examples, computes structural metrics,
saves a small CSV, and creates plots so you can visually check whether the
benchmark design makes sense.

Blocks:
A. Density sweep:
   ER graphs with n=100 and p=0.1, 0.3, 0.5, 0.8

B. Fixed density, varied degree variance:
   Same n and same m, but different edge distribution:
   regular-like, G(n,m), hub-heavy

C. Fixed n, varied diameter:
   Grid graphs 1x64, 2x32, 4x16, 8x8
"""

import math
import csv
import os
import random
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

MASTER_SEED = 20260601
OUTPUT_DIR = "benchmark_visual_outputs"

# Block A
BLOCK_A_N = 100
BLOCK_A_ER_DENSITIES = [0.1, 0.3, 0.5, 0.8]

# Block B
BLOCK_B_N = 100
BLOCK_B_DENSITY = 0.1

# Block C
BLOCK_C_GRID_SHAPES = [(1, 64), (2, 32), (4, 16), (8, 8)]

# Visual options
DRAW_LABELS = False
NODE_SIZE = 15


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def ensure_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def edge_count_from_density(n, density):
    return int(round(density * math.comb(n, 2)))


def graph_metrics(G):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    degrees = [d for _, d in G.degree()]

    avg_degree = sum(degrees) / n if n else 0
    degree_variance = sum((d - avg_degree) ** 2 for d in degrees) / n if n else 0

    if n > 1 and nx.is_connected(G):
        diameter = nx.diameter(G)
        avg_shortest_path = nx.average_shortest_path_length(G)
    else:
        diameter = float("inf")
        avg_shortest_path = float("inf")

    return {
        "nodes": n,
        "edges": m,
        "density": nx.density(G),
        "avg_degree": avg_degree,
        "degree_variance": degree_variance,
        "min_degree": min(degrees) if degrees else 0,
        "max_degree": max(degrees) if degrees else 0,
        "clustering": nx.average_clustering(G) if n else 0,
        "diameter": diameter,
        "avg_shortest_path": avg_shortest_path,
        "degeneracy": max(nx.core_number(G).values()) if n else 0,
    }


def save_metrics_csv(records):
    path = os.path.join(OUTPUT_DIR, "benchmark_visual_graph_metrics.csv")

    fieldnames = [
        "block", "graph_name", "graph_model", "parameters",
        "nodes", "edges", "density", "avg_degree", "degree_variance",
        "min_degree", "max_degree", "clustering", "diameter",
        "avg_shortest_path", "degeneracy"
    ]

    rows = []
    for record in records:
        metrics = graph_metrics(record["graph"])
        rows.append({
            "block": record["block"],
            "graph_name": record["graph_name"],
            "graph_model": record["graph_model"],
            "parameters": record["parameters"],
            **metrics
        })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Saved metrics: {path}")


def print_metrics_table(records):
    print("\n" + "=" * 120)
    print("Benchmark visual test: graph structure summary")
    print("=" * 120)
    print(
        f"{'Block':<10} {'Graph':<28} {'n':>5} {'m':>6} "
        f"{'dens':>8} {'avg_deg':>8} {'deg_var':>9} "
        f"{'min':>5} {'max':>5} {'diam':>6} {'asp':>8}"
    )
    print("-" * 120)

    for record in records:
        metrics = graph_metrics(record["graph"])
        print(
            f"{record['block']:<10} {record['graph_name']:<28} "
            f"{metrics['nodes']:>5} {metrics['edges']:>6} "
            f"{metrics['density']:>8.4f} {metrics['avg_degree']:>8.2f} "
            f"{metrics['degree_variance']:>9.2f} {metrics['min_degree']:>5} "
            f"{metrics['max_degree']:>5} {str(metrics['diameter']):>6} "
            f"{metrics['avg_shortest_path']:>8.2f}"
        )


# ──────────────────────────────────────────────────────────────────────────────
# Graph generators
# ──────────────────────────────────────────────────────────────────────────────

def connected_gnp_graph(n, p, seed, max_attempts=10_000):
    s = seed
    for _ in range(max_attempts):
        G = nx.erdos_renyi_graph(n, p, seed=s)
        if nx.is_connected(G):
            return G, s
        s += 1
    raise RuntimeError(f"Could not generate connected G(n,p), n={n}, p={p}")


def connected_gnm_graph(n, m, seed, max_attempts=10_000):
    s = seed
    for _ in range(max_attempts):
        G = nx.gnm_random_graph(n, m, seed=s)
        if nx.is_connected(G):
            return G, s
        s += 1
    raise RuntimeError(f"Could not generate connected G(n,m), n={n}, m={m}")


def near_regular_graph(n, m, seed):
    """
    Same n and m, low degree variance.
    Constructs an almost-regular degree sequence and randomizes it with swaps.
    """
    total_degree = 2 * m
    base_degree = total_degree // n
    remainder = total_degree - base_degree * n

    degree_sequence = [base_degree + 1] * remainder + [base_degree] * (n - remainder)

    if not nx.is_graphical(degree_sequence):
        raise ValueError("Degree sequence is not graphical.")

    G = nx.havel_hakimi_graph(degree_sequence)
    G = nx.convert_node_labels_to_integers(G)

    rng = random.Random(seed)

    G_swapped = G.copy()
    try:
        nx.double_edge_swap(
            G_swapped,
            nswap=min(10 * m, 5000),
            max_tries=max(100 * m, 1000),
            seed=rng
        )
        # keep the swapped version only if it stays connected
        if nx.is_connected(G_swapped):
            G = G_swapped
    except nx.NetworkXError:
        pass

    return G


def hub_heavy_graph(n, m, seed):
    """
    Same n and m, high degree variance.
    Starts from a star and adds remaining edges preferentially toward
    already high-degree vertices.
    """
    if m < n - 1:
        raise ValueError("Need m >= n-1 for connected hub-heavy graph.")

    max_edges = math.comb(n, 2)
    if m > max_edges:
        raise ValueError(f"m={m} exceeds max possible edges {max_edges} for n={n}.")

    rng = random.Random(seed)
    G = nx.star_graph(n - 1)

    while G.number_of_edges() < m:
        nodes = list(G.nodes())
        weights = [G.degree(v) + 1 for v in nodes]

        u = rng.choices(nodes, weights=weights, k=1)[0]
        v = rng.choices(nodes, weights=weights, k=1)[0]

        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v)

    return G


def grid_graph_with_pos(rows, cols):
    G_grid = nx.grid_2d_graph(rows, cols)

    mapping = {}
    pos = {}

    for idx, node in enumerate(G_grid.nodes()):
        mapping[node] = idx
        r, c = node
        pos[idx] = (c, -r)

    G = nx.relabel_nodes(G_grid, mapping)
    return G, pos


# ──────────────────────────────────────────────────────────────────────────────
# Build benchmark examples
# ──────────────────────────────────────────────────────────────────────────────

def build_visual_records():
    records = []

    # Block A: ER density sweep
    for p in BLOCK_A_ER_DENSITIES:
        seed = MASTER_SEED + int(p * 10_000)
        G, actual_seed = connected_gnp_graph(BLOCK_A_N, p, seed)

        records.append({
            "block": "A",
            "graph_name": f"ER p={p}",
            "graph_model": "G(n,p)",
            "parameters": f"n={BLOCK_A_N}, p={p}, seed={actual_seed}",
            "graph": G,
            "pos": nx.spring_layout(G, seed=42),
        })

    # Block B: ONE Erdos-Renyi graph fixes n and m.
    # The three members all share that same n and m and differ ONLY in how
    # the edges are distributed across vertices (i.e. degree variance).
    n = BLOCK_B_N
    G_er, er_seed = connected_gnp_graph(n, BLOCK_B_DENSITY, MASTER_SEED + 200)
    m = G_er.number_of_edges()              # the single ER graph defines the edge budget
    density_actual = nx.density(G_er)

    G_regular = near_regular_graph(n, m, MASTER_SEED + 100)   # redistribute -> low variance
    G_hub     = hub_heavy_graph(n, m, MASTER_SEED + 300)      # redistribute -> high variance

    block_b_graphs = [
        ("Regular-like", "near-regular (same n,m)", G_regular,
         "low degree variance"),
        ("ER base", "G(n,p) base graph", G_er,
         f"medium degree variance, p={BLOCK_B_DENSITY}, seed={er_seed}"),
        ("Hub-heavy", "preferential (same n,m)", G_hub,
         "high degree variance"),
    ]
    print(f"\nBlock B edge budget from single ER graph: "
          f"n={n}, m={m}, density={density_actual:.4f}")

    for name, model, G, note in block_b_graphs:
        records.append({
            "block": "B",
            "graph_name": name,
            "graph_model": model,
            "parameters": f"n={n}, m={m}, density={BLOCK_B_DENSITY}, {note}",
            "graph": G,
            "pos": nx.spring_layout(G, seed=42),
        })

    # Block C: grids, fixed n, varied diameter
    for rows, cols in BLOCK_C_GRID_SHAPES:
        G, pos = grid_graph_with_pos(rows, cols)

        records.append({
            "block": "C",
            "graph_name": f"Grid {rows}x{cols}",
            "graph_model": "grid_2d_graph",
            "parameters": f"rows={rows}, cols={cols}, n={G.number_of_nodes()}",
            "graph": G,
            "pos": pos,
        })

    return records


# ──────────────────────────────────────────────────────────────────────────────
# Plotting
# ──────────────────────────────────────────────────────────────────────────────

def draw_graph_collection(records, block, title, filename):
    subset = [r for r in records if r["block"] == block]

    fig, axes = plt.subplots(1, len(subset), figsize=(5 * len(subset), 5))

    if len(subset) == 1:
        axes = [axes]

    fig.suptitle(title, fontsize=14)

    for ax, record in zip(axes, subset):
        G = record["graph"]
        pos = record["pos"]
        metrics = graph_metrics(G)

        nx.draw(
            G,
            pos=pos,
            ax=ax,
            with_labels=DRAW_LABELS,
            node_size=NODE_SIZE,
            font_size=6,
            width=0.8
        )

        ax.set_title(
            f"{record['graph_name']}\n"
            f"m={metrics['edges']}, avg deg={metrics['avg_degree']:.2f}\n"
            f"deg var={metrics['degree_variance']:.2f}, diam={metrics['diameter']}"
        )
        ax.axis("off")

    path = os.path.join(OUTPUT_DIR, filename)
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {path}")


def plot_block_b_degree_histograms(records):
    subset = [r for r in records if r["block"] == "B"]

    fig, axes = plt.subplots(1, len(subset), figsize=(5 * len(subset), 4))
    if len(subset) == 1:
        axes = [axes]

    fig.suptitle("Block B: Same n and m, different degree distributions", fontsize=14)

    for ax, record in zip(axes, subset):
        G = record["graph"]
        degrees = [d for _, d in G.degree()]
        metrics = graph_metrics(G)

        ax.hist(degrees, bins=range(min(degrees), max(degrees) + 2), align="left")
        ax.set_title(
            f"{record['graph_name']}\n"
            f"deg var={metrics['degree_variance']:.2f}, max={metrics['max_degree']}"
        )
        ax.set_xlabel("Degree")
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "block_B_degree_histograms.png")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {path}")


def plot_structure_scatter(records):
    xs, ys, labels = [], [], []

    for record in records:
        metrics = graph_metrics(record["graph"])
        xs.append(metrics["degree_variance"])
        # use a large finite value for plotting if diameter is inf
        diam = metrics["diameter"]
        ys.append(diam if diam != float("inf") else 0)
        labels.append(f"{record['block']}: {record['graph_name']}")

    plt.figure(figsize=(8, 6))
    plt.scatter(xs, ys)

    for x, y, label in zip(xs, ys, labels):
        plt.annotate(label, (x, y), fontsize=8, xytext=(5, 5), textcoords="offset points")

    plt.title("Benchmark structure map")
    plt.xlabel("Degree variance")
    plt.ylabel("Diameter")
    plt.grid(True, alpha=0.3)

    path = os.path.join(OUTPUT_DIR, "structure_map_degree_variance_vs_diameter.png")
    plt.tight_layout()
    plt.savefig(path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved plot: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    ensure_output_dir()

    records = build_visual_records()

    print_metrics_table(records)
    save_metrics_csv(records)

    draw_graph_collection(
        records,
        block="A",
        title="Block A: Density sweep using Erdos-Renyi graphs",
        filename="block_A_density_sweep_graphs.png"
    )

    draw_graph_collection(
        records,
        block="B",
        title="Block B: Fixed density, varied degree variance",
        filename="block_B_fixed_density_degree_variance_graphs.png"
    )

    draw_graph_collection(
        records,
        block="C",
        title="Block C: Fixed n, varied diameter using grid graphs",
        filename="block_C_fixed_n_varied_diameter_grids.png"
    )

    plot_block_b_degree_histograms(records)
    plot_structure_scatter(records)

    print("\nDone.")
    print(f"Outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
