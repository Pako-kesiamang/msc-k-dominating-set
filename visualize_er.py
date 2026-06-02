import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from probabilistic_algorithm import (
    probabilistic_k_dom,
    improved_probabilistic_k_dom,
    is_k_dominating,
)

# ----------------------------
# Configuration — change these
# ----------------------------
N        = 20
P_EDGE   = 0.3
P1       = 0.5
K_VALUES = [1, 2, 3, 4]
SEED     = 42

IMPROVED_COLORS = {1: "#e63946", 2: "#457b9d", 3: "#2a9d8f", 4: "#e9c46a"}
NORMAL_COLOR    = "#6a0572"


def build_er(n, p_edge, seed):
    G = nx.erdos_renyi_graph(n, p_edge, seed=seed)
    while not nx.is_connected(G):
        seed += 1
        G = nx.erdos_renyi_graph(n, p_edge, seed=seed)
    return G


def draw_panel(ax, G, pos, D, color, title):
    node_colors = [color if n in D else "#d3d3d3" for n in G.nodes()]
    nx.draw(
        G, pos, ax=ax,
        with_labels=True,
        node_color=node_colors,
        node_size=600,
        font_size=8,
        font_weight="bold",
        edge_color="#bbbbbb",
    )
    ax.set_title(title, fontsize=9, pad=6)
    ax.axis("off")
    ax.legend(
        handles=[
            Patch(color=color,     label=f"D  (|D|={len(D)})"),
            Patch(color="#d3d3d3", label="V \\ D"),
        ],
        loc="upper right", fontsize=7
    )


if __name__ == "__main__":
    G   = build_er(N, P_EDGE, SEED)
    pos = nx.spring_layout(G, seed=SEED)

    degrees = [d for _, d in G.degree()]
    print(f"Erdos-Renyi Graph: n={G.number_of_nodes()}  m={G.number_of_edges()}  "
          f"p_edge={P_EDGE}  avg_deg={sum(degrees)/len(degrees):.2f}")
    print(f"p1 (improved) = {P1}\n")

    # --- run both algorithms ---
    normal_results   = {}
    improved_results = {}

    for k in K_VALUES:
        D_n, p_n            = probabilistic_k_dom(G, k, seed=SEED)
        D_i, p1_i, p2_i     = improved_probabilistic_k_dom(G, k, p1=P1, seed=SEED)
        normal_results[k]   = (D_n, p_n,  is_k_dominating(G, D_n, k))
        improved_results[k] = (D_i, p1_i, p2_i, is_k_dominating(G, D_i, k))

        print(f"k={k}  |  Normal: |D|={len(D_n)} valid={normal_results[k][2]}  "
              f"|  Improved: |D|={len(D_i)} valid={improved_results[k][3]}  "
              f"|  p={p_n:.3f}  p1={p1_i:.3f}  p2={p2_i:.3f}")

    # --- 4 rows x 2 cols: left=normal, right=improved ---
    fig, axes = plt.subplots(4, 2, figsize=(13, 22))
    fig.suptitle(
        f"Normal vs Improved Probabilistic — Erdos-Renyi  (n={N}, p={P_EDGE}, p1={P1})",
        fontsize=13, fontweight="bold"
    )

    for row, k in enumerate(K_VALUES):
        D_n, p_n, valid_n          = normal_results[k]
        D_i, p1_i, p2_i, valid_i  = improved_results[k]

        draw_panel(
            axes[row, 0], G, pos, D_n,
            color=NORMAL_COLOR,
            title=f"[Normal]  k={k}  |  |D|={len(D_n)}  |  p={p_n:.3f}  |  valid={valid_n}"
        )
        draw_panel(
            axes[row, 1], G, pos, D_i,
            color=IMPROVED_COLORS[k],
            title=f"[Improved]  k={k}  |  |D|={len(D_i)}  |  p1={p1_i:.3f}  p2={p2_i:.3f}  |  valid={valid_i}"
        )

    plt.tight_layout()
    plt.show()
