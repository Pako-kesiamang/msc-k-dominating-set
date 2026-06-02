import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from probabilistic_algorithm import (
    probabilistic_k_dom,
    improved_probabilistic_k_dom,
    is_k_dominating,
)

# ----------------------------
# Configuration
# ----------------------------
K_VALUES  = [1, 2, 3, 4]
SEED      = 42
P1_VALUES = [round(x, 2) for x in np.arange(0.1, 1.0, 0.1)]

# Erdos-Renyi graphs to test: (n, p_edge, label)
ER_GRAPHS = [
    (20,  0.2, "ER  n=20  p=0.2"),
    (20,  0.4, "ER  n=20  p=0.4"),
    (20,  0.6, "ER  n=20  p=0.6"),
    (50,  0.2, "ER  n=50  p=0.2"),
    (50,  0.4, "ER  n=20  p=0.4"),
    (50,  0.6, "ER  n=20  p=0.6"),
    (100,  0.2, "ER  n=50  p=0.2")
]

COLORS = {1: "#e63946", 2: "#457b9d", 3: "#2a9d8f", 4: "#e9c46a"}


def build_er(n, p_edge, seed=SEED):
    G = nx.erdos_renyi_graph(n, p_edge, seed=seed)
    # ensure connected
    while not nx.is_connected(G):
        G = nx.erdos_renyi_graph(n, p_edge, seed=seed + 1)
    return G


def run_simulation(G, graph_label):
    degrees = [d for _, d in G.degree()]
    avg_deg = sum(degrees) / len(degrees)

    print(f"\n{'='*65}")
    print(f"Graph : {graph_label}")
    print(f"  n={G.number_of_nodes()}  m={G.number_of_edges()}  "
          f"avg_deg={avg_deg:.2f}  min_deg={min(degrees)}  max_deg={max(degrees)}")
    print(f"{'='*65}")

    # --- normal probabilistic (single run, no p1) ---
    normal = {}
    for k in K_VALUES:
        D, p = probabilistic_k_dom(G, k, seed=SEED)
        valid = is_k_dominating(G, D, k)
        normal[k] = (len(D), p, valid)

    # --- improved probabilistic over all p1 values ---
    improved = {k: {} for k in K_VALUES}
    for p1 in P1_VALUES:
        for k in K_VALUES:
            D, p1_used, p2_used = improved_probabilistic_k_dom(G, k, p1=p1, seed=SEED)
            valid = is_k_dominating(G, D, k)
            improved[k][p1] = (len(D), p1_used, p2_used, valid)

    # --- print table ---
    print(f"\n{'p1':<6}", end="")
    for k in K_VALUES:
        print(f"  k={k}(imp)  k={k}(norm)", end="")
    print()
    print("-" * (6 + len(K_VALUES) * 20))

    for p1 in P1_VALUES:
        print(f"{p1:<6}", end="")
        for k in K_VALUES:
            imp_size  = improved[k][p1][0]
            norm_size = normal[k][0]
            print(f"  {imp_size:<9}  {norm_size:<9}", end="")
        print()

    return normal, improved


def plot_simulation(G, graph_label, normal, improved):
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        f"Improved vs Normal Probabilistic — {graph_label}",
        fontsize=13, fontweight="bold"
    )

    for ax, k in zip(axes.flat, K_VALUES):
        imp_sizes  = [improved[k][p1][0] for p1 in P1_VALUES]
        norm_size  = normal[k][0]

        ax.plot(P1_VALUES, imp_sizes,
                marker="o", linewidth=2, color=COLORS[k], label="Improved")
        ax.axhline(norm_size, linestyle="--", linewidth=1.5,
                   color="gray", label=f"Normal (|D|={norm_size})")

        # mark best
        best_idx = int(np.argmin(imp_sizes))
        best_p1  = P1_VALUES[best_idx]
        best_val = imp_sizes[best_idx]
        ax.scatter([best_p1], [best_val], s=130, zorder=5,
                   color=COLORS[k], edgecolors="black", linewidths=1.5)
        ax.annotate(f"best p1={best_p1}\n|D|={best_val}",
                    xy=(best_p1, best_val),
                    xytext=(best_p1 + 0.04, best_val + 0.4),
                    fontsize=8)

        ax.set_title(f"k = {k}", fontsize=11, fontweight="bold")
        ax.set_xlabel("p1", fontsize=9)
        ax.set_ylabel("|D|", fontsize=9)
        ax.set_xticks(P1_VALUES)
        ax.set_ylim(0, G.number_of_nodes() + 2)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    for n, p_edge, label in ER_GRAPHS:
        G = build_er(n, p_edge)
        normal, improved = run_simulation(G, label)
        plot_simulation(G, label, normal, improved)
