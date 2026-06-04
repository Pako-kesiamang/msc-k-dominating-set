"""
Variance-focused experiment.

For each Erdos-Renyi probability p in P_VALUES:
  1. Generate one connected ER graph G(n, p)  -> this fixes the edge budget m.
  2. Build a Regular-like graph and a Hub-heavy graph with the SAME n and m.

So at every p we get a triple (Regular, ER, Hub) that shares n and m and
differs ONLY in degree variance. Sweeping p moves the density / edge-budget
axis; the three distributions move the variance axis.

NOTE: p enters the Regular / Hub graphs only through m (the edge count).
Reusing the exact ER edge set cannot change variance (degree-preserving),
so we reuse the edge BUDGET m, not the literal edges.
"""

import os
import math
import random
import networkx as nx
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────────────

N            = 100
P_VALUES     = [0.2, 0.4, 0.6, 0.8]
MASTER_SEED  = 20260601
OUTPUT_DIR   = "variance_experiment_outputs"

# k-domination algorithm sweep
K_VALUES     = [1, 2, 4]
P1_VALUES    = [round(x * 0.1, 1) for x in range(1, 10)]   # 0.1 .. 0.9
NUM_RUNS     = 30                                          # runs averaged per setting

FAMILY_COLORS = {"Regular": "#2a9d8f", "ER": "#457b9d", "Hub": "#e63946"}
ALG_COLORS    = {"Alg1": "steelblue", "Alg2": "darkorange", "Alg3": "green"}
FAMILY_ORDER  = ["Regular", "ER", "Hub"]   # ascending degree variance


# ──────────────────────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────────────────────

def degree_stats(G):
    n = G.number_of_nodes()
    degrees = [d for _, d in G.degree()]
    avg = sum(degrees) / n if n else 0.0
    var = sum((d - avg) ** 2 for d in degrees) / n if n else 0.0
    return {
        "m": G.number_of_edges(),
        "avg_degree": avg,
        "degree_variance": var,
        "min_degree": min(degrees) if degrees else 0,
        "max_degree": max(degrees) if degrees else 0,
        "connected": nx.is_connected(G) if n else False,
    }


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


def near_regular_graph(n, m, seed):
    """Same n and m, LOW degree variance (almost-regular degree sequence)."""
    total_degree = 2 * m
    base = total_degree // n
    remainder = total_degree - base * n
    degree_sequence = [base + 1] * remainder + [base] * (n - remainder)

    if not nx.is_graphical(degree_sequence):
        raise ValueError("Degree sequence is not graphical.")

    G = nx.convert_node_labels_to_integers(nx.havel_hakimi_graph(degree_sequence))

    rng = random.Random(seed)
    G_swapped = G.copy()
    try:
        nx.double_edge_swap(
            G_swapped,
            nswap=min(10 * m, 5000),
            max_tries=max(100 * m, 1000),
            seed=rng,
        )
        if nx.is_connected(G_swapped):
            G = G_swapped
    except nx.NetworkXError:
        pass
    return G


def hub_heavy_graph(n, m, seed):
    """Same n and m, HIGH degree variance (edges concentrated on hubs)."""
    if m < n - 1:
        raise ValueError("Need m >= n-1 for a connected hub-heavy graph.")
    max_edges = math.comb(n, 2)
    if m > max_edges:
        raise ValueError(f"m={m} exceeds max edges {max_edges} for n={n}.")

    rng = random.Random(seed)
    G = nx.star_graph(n - 1)               # n nodes, n-1 edges, one central hub

    max_attempts = 200 * m
    attempts = 0
    while G.number_of_edges() < m and attempts < max_attempts:
        nodes = list(G.nodes())
        weights = [G.degree(v) + 1 for v in nodes]    # preferential to high degree
        u = rng.choices(nodes, weights=weights, k=1)[0]
        v = rng.choices(nodes, weights=weights, k=1)[0]
        attempts += 1
        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v)

    # fallback: top up by connecting highest-degree non-adjacent pairs
    if G.number_of_edges() < m:
        order = sorted(G.nodes(), key=lambda x: G.degree(x), reverse=True)
        for i in range(len(order)):
            if G.number_of_edges() >= m:
                break
            for j in range(i + 1, len(order)):
                if G.number_of_edges() >= m:
                    break
                a, b = order[i], order[j]
                if not G.has_edge(a, b):
                    G.add_edge(a, b)
    return G


# ──────────────────────────────────────────────────────────────────────────────
# k-domination algorithms (Alg1 standard, Alg2 static, Alg3 sequential)
# ──────────────────────────────────────────────────────────────────────────────

def compute_p(graph, k):
    """Average-degree probabilistic parameter."""
    n = graph.number_of_nodes()
    if n == 0:
        return 1.0
    delta = int(sum(dict(graph.degree()).values()) / n)
    delta_0 = delta - k + 1
    if delta_0 <= 0 or delta < k - 1:
        return 1.0
    b_k_minus_1 = math.comb(delta, k - 1)
    if b_k_minus_1 == 0:
        return 1.0
    return 1 - 1 / (pow((b_k_minus_1 * (1 + delta_0)), (1 / delta_0)))


def is_k_dominating(graph, D, k):
    D = set(D)
    for v in graph:
        if v not in D and sum(1 for nb in graph[v] if nb in D) < k:
            return False
    return True


def algorithm1(graph, k):
    """Standard randomized: single-stage selection + repair."""
    p = compute_p(graph, k)
    A = {v for v in graph.nodes() if random.random() < p}
    B = {v for v in graph.nodes()
         if v not in A and len(set(graph.neighbors(v)) & A) < k}
    return A | B


def algorithm2(graph, k, p1):
    """Two-stage static: A1 (prob p1) -> A2 (prob p2) -> separate repair set B."""
    p2 = compute_p(graph, k)
    A1 = {v for v in graph.nodes() if random.random() < p1}
    A2 = {v for v in A1 if random.random() < p2}
    B  = {v for v in graph.nodes()
          if v not in A2 and len(set(graph.neighbors(v)) & A2) < k}
    return A2 | B


def algorithm3(graph, k, p1):
    """Two-stage sequential: A1 -> A2 -> repair added directly into A2."""
    p2 = compute_p(graph, k)
    A1 = {v for v in graph.nodes() if random.random() < p1}
    A2 = {v for v in A1 if random.random() < p2}
    for v in graph.nodes():
        if v not in A2 and len(set(graph.neighbors(v)) & A2) < k:
            A2.add(v)
    return A2


def avg_alg1(graph, k):
    return sum(len(algorithm1(graph, k)) for _ in range(NUM_RUNS)) / NUM_RUNS


def best_over_p1(graph, k, alg):
    """Return (best_avg_|D|, best_p1) minimising average |D| over the p1 sweep."""
    best_avg, best_p1 = None, None
    for p1 in P1_VALUES:
        avg = sum(len(alg(graph, k, p1)) for _ in range(NUM_RUNS)) / NUM_RUNS
        if best_avg is None or avg < best_avg:
            best_avg, best_p1 = avg, p1
    return best_avg, best_p1


def run_algorithms_on_triples(triples):
    """results[p][family][k] = {'alg1':v, 'alg2':(v,p1), 'alg3':(v,p1), 'var':var}."""
    random.seed(MASTER_SEED)
    results = {}
    for p in P_VALUES:
        results[p] = {}
        for family in FAMILY_ORDER:
            G = triples[p][family]
            var = degree_stats(G)["degree_variance"]
            results[p][family] = {"var": var}
            for k in K_VALUES:
                results[p][family][k] = {
                    "alg1": avg_alg1(G, k),
                    "alg2": best_over_p1(G, k, algorithm2),
                    "alg3": best_over_p1(G, k, algorithm3),
                }
    return results


def print_algorithm_table(results):
    print("\n" + "=" * 92)
    print("k-domination |D| vs degree variance  (Alg2/Alg3 = best over p1, avg of "
          f"{NUM_RUNS} runs)")
    print("=" * 92)
    for k in K_VALUES:
        print(f"\n--- k = {k} ---")
        print(f"{'p':>5} {'family':<9} {'deg_var':>9} {'Alg1':>8} "
              f"{'Alg2 (p1)':>14} {'Alg3 (p1)':>14}")
        print("-" * 72)
        for p in P_VALUES:
            for family in FAMILY_ORDER:
                r = results[p][family]
                a1 = r[k]["alg1"]
                a2, a2p1 = r[k]["alg2"]
                a3, a3p1 = r[k]["alg3"]
                print(f"{p:>5} {family:<9} {r['var']:>9.1f} {a1:>8.1f} "
                      f"{a2:>8.1f} ({a2p1:>3}) {a3:>8.1f} ({a3p1:>3})")
            print("-" * 72)


# ──────────────────────────────────────────────────────────────────────────────
# Build the triples
# ──────────────────────────────────────────────────────────────────────────────

def build_triples():
    """Return {p: {'ER':G, 'Regular':G, 'Hub':G, 'm':m, 'seed':s}}."""
    triples = {}
    for p in P_VALUES:
        seed = MASTER_SEED + int(p * 10_000)
        G_er, er_seed = connected_gnp_graph(N, p, seed)
        m = G_er.number_of_edges()

        G_reg = near_regular_graph(N, m, seed + 1)
        G_hub = hub_heavy_graph(N, m, seed + 2)

        triples[p] = {
            "ER": G_er, "Regular": G_reg, "Hub": G_hub,
            "m": m, "seed": er_seed,
        }
    return triples


def print_table(triples):
    print("\n" + "=" * 90)
    print("Variance experiment — one ER per p fixes m; Regular & Hub share that n and m")
    print("=" * 90)
    print(f"{'p':>5} {'family':<10} {'n':>5} {'m':>6} {'avg_deg':>8} "
          f"{'deg_var':>10} {'min':>5} {'max':>5} {'conn':>6}")
    print("-" * 90)
    for p in P_VALUES:
        for family in ["Regular", "ER", "Hub"]:
            s = degree_stats(triples[p][family])
            print(f"{p:>5} {family:<10} {N:>5} {s['m']:>6} {s['avg_degree']:>8.2f} "
                  f"{s['degree_variance']:>10.2f} {s['min_degree']:>5} "
                  f"{s['max_degree']:>5} {str(s['connected']):>6}")
        print("-" * 90)


# ──────────────────────────────────────────────────────────────────────────────
# Plots
# ──────────────────────────────────────────────────────────────────────────────

def plot_degree_histograms(triples):
    """Grid: rows = p, cols = [Regular, ER, Hub], each cell a degree histogram."""
    families = ["Regular", "ER", "Hub"]
    fig, axes = plt.subplots(len(P_VALUES), 3, figsize=(14, 3.2 * len(P_VALUES)))
    fig.suptitle("Degree distributions: rows = ER probability p, columns = graph family\n"
                 "(within each row n and m are identical — only variance changes)",
                 fontsize=13, fontweight="bold")

    for row, p in enumerate(P_VALUES):
        for col, family in enumerate(families):
            ax = axes[row, col]
            G = triples[p][family]
            s = degree_stats(G)
            degrees = [d for _, d in G.degree()]

            ax.hist(degrees, bins=range(min(degrees), max(degrees) + 2),
                    align="left", color=FAMILY_COLORS[family], alpha=0.85)
            ax.set_title(f"p={p}  {family}  (m={s['m']}, var={s['degree_variance']:.1f})",
                         fontsize=9)
            ax.grid(True, alpha=0.3)
            if col == 0:
                ax.set_ylabel(f"p = {p}\nfrequency", fontsize=9)
            if row == len(P_VALUES) - 1:
                ax.set_xlabel("degree")

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "degree_histograms_grid.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")


def plot_variance_vs_p(triples):
    """Degree variance vs p, one line per family (log y scale)."""
    families = ["Regular", "ER", "Hub"]
    plt.figure(figsize=(9, 6))

    for family in families:
        variances = [degree_stats(triples[p][family])["degree_variance"] for p in P_VALUES]
        plt.plot(P_VALUES, variances, marker="o", linewidth=2,
                 color=FAMILY_COLORS[family], label=family)
        for p, v in zip(P_VALUES, variances):
            plt.annotate(f"{v:.0f}", (p, v), fontsize=8,
                         xytext=(4, 4), textcoords="offset points")

    plt.yscale("log")
    plt.title("Degree variance vs ER probability p\n(each p: Regular, ER, Hub share the same n and m)",
              fontsize=12, fontweight="bold")
    plt.xlabel("ER probability p (controls edge budget m)")
    plt.ylabel("degree variance (log scale)")
    plt.xticks(P_VALUES)
    plt.grid(True, alpha=0.3, which="both")
    plt.legend()

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "variance_vs_p.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")


def plot_algorithm_comparison(results):
    """
    Grid: rows = k, cols = p (density).
    In each cell: x = family ordered by variance (Regular < ER < Hub),
    y = |D| for Alg1, Alg2-best, Alg3-best.
    Shows how |D| responds to degree variance at each density.
    """
    nrows, ncols = len(K_VALUES), len(P_VALUES)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.6 * nrows),
                             squeeze=False)
    fig.suptitle("k-domination |D| vs degree variance\n"
                 "rows = k,  columns = ER probability p  "
                 "(within each cell n & m fixed; variance increases left to right)",
                 fontsize=13, fontweight="bold")

    xpos = list(range(len(FAMILY_ORDER)))

    for row, k in enumerate(K_VALUES):
        for col, p in enumerate(P_VALUES):
            ax = axes[row][col]
            variances = [results[p][f]["var"] for f in FAMILY_ORDER]

            y_alg1 = [results[p][f][k]["alg1"]    for f in FAMILY_ORDER]
            y_alg2 = [results[p][f][k]["alg2"][0] for f in FAMILY_ORDER]
            y_alg3 = [results[p][f][k]["alg3"][0] for f in FAMILY_ORDER]

            ax.plot(xpos, y_alg1, "o--", color=ALG_COLORS["Alg1"], label="Alg1")
            ax.plot(xpos, y_alg2, "s-",  color=ALG_COLORS["Alg2"], label="Alg2")
            ax.plot(xpos, y_alg3, "^-",  color=ALG_COLORS["Alg3"], label="Alg3")

            ax.set_xticks(xpos)
            ax.set_xticklabels([f"{f}\nvar={v:.0f}" for f, v in zip(FAMILY_ORDER, variances)],
                               fontsize=7)
            ax.set_title(f"p={p}, k={k}", fontsize=9)
            ax.grid(True, alpha=0.3)
            if col == 0:
                ax.set_ylabel(f"k={k}\n|D|", fontsize=9)
            if row == 0 and col == ncols - 1:
                ax.legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "algorithm_D_vs_variance.png")
    plt.savefig(path, dpi=200, bbox_inches="tight")
    print(f"Saved: {path}")


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    triples = build_triples()
    print_table(triples)
    plot_degree_histograms(triples)
    plot_variance_vs_p(triples)

    results = run_algorithms_on_triples(triples)
    print_algorithm_table(results)
    plot_algorithm_comparison(results)

    print(f"\nDone. Outputs in: {OUTPUT_DIR}")
    plt.show()


if __name__ == "__main__":
    main()
