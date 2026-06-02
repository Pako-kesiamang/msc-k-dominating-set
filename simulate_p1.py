import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from probabilistic_algorithm import (
    probabilistic_k_dom,
    improved_probabilistic_k_dom,
    is_k_dominating,
)

ROWS      = 4
COLS      = 8
K_VALUES  = [1, 2, 3, 4]
SEED      = 42
P1_VALUES = [round(x, 2) for x in np.arange(0.1, 1.0, 0.1)]   # 0.1, 0.2, ..., 0.9


def build_planar_grid(rows, cols):
    G = nx.grid_2d_graph(rows, cols)
    mapping = {node: idx for idx, node in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)


if __name__ == "__main__":
    G = build_planar_grid(ROWS, COLS)

    # --- run normal once (independent of p1) ---
    normal = {}
    for k in K_VALUES:
        D, p = probabilistic_k_dom(G, k, seed=SEED)
        normal[k] = len(D)

    # --- run improved for each p1 ---
    # results[k][p1] = |D|
    results = {k: {} for k in K_VALUES}

    print(f"\n{'p1':<6}", end="")
    for k in K_VALUES:
        print(f"  k={k}(imp)  k={k}(norm)", end="")
    print()
    print("-" * (6 + len(K_VALUES) * 20))

    for p1 in P1_VALUES:
        print(f"{p1:<6}", end="")
        for k in K_VALUES:
            D, _, _ = improved_probabilistic_k_dom(G, k, p1=p1, seed=SEED)
            results[k][p1] = len(D)
            print(f"  {len(D):<9}  {normal[k]:<9}", end="")
        print()

    # --- plot: one line per k, x=p1, y=|D| ---
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    fig.suptitle(
        f"Improved vs Normal Probabilistic Method k-dominating set over p1  ({ROWS}x{COLS} Planar Grid)",
        fontsize=14, fontweight="bold"
    )

    colors = {1: "#e63946", 2: "#457b9d", 3: "#2a9d8f", 4: "#e9c46a"}

    for ax, k in zip(axes.flat, K_VALUES):
        imp_sizes  = [results[k][p1] for p1 in P1_VALUES]
        norm_size  = normal[k]

        ax.plot(P1_VALUES, imp_sizes,
                marker="o", linewidth=2, color=colors[k], label="Improved")
        ax.axhline(norm_size, linestyle="--", linewidth=1.5,
                   color="gray", label=f"Normal (|D|={norm_size})")

        # mark best improved
        best_p1  = P1_VALUES[int(np.argmin(imp_sizes))]
        best_val = min(imp_sizes)
        ax.scatter([best_p1], [best_val], s=120, zorder=5,
                   color=colors[k], edgecolors="black", linewidths=1.5)
        ax.annotate(f"best p1={best_p1}\n|D|={best_val}",
                    xy=(best_p1, best_val),
                    xytext=(best_p1 + 0.05, best_val + 0.3),
                    fontsize=8, color="black")

        ax.set_title(f"k = {k}", fontsize=11, fontweight="bold")
        ax.set_xlabel("p1", fontsize=9)
        ax.set_ylabel("|D|", fontsize=9)
        ax.set_xticks(P1_VALUES)
        ax.set_ylim(0, G.number_of_nodes() + 2)
        ax.legend(fontsize=8)
        ax.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.show()
