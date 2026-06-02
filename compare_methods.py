import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from probabilistic_algorithm import (
    probabilistic_k_dom,
    improved_probabilistic_k_dom,
    is_k_dominating,
)

ROWS     = 4
COLS     = 8
K_VALUES = [1, 2, 3, 4]
SEED     = 42
P1       = 0.75

IMPROVED_COLORS = {1: "#e63946", 2: "#457b9d", 3: "#2a9d8f", 4: "#e9c46a"}
NORMAL_COLOR    = "#6a0572"


def build_planar_grid(rows, cols):
    G = nx.grid_2d_graph(rows, cols)
    mapping = {node: idx for idx, node in enumerate(G.nodes())}
    G = nx.relabel_nodes(G, mapping)
    pos = {idx: (idx % cols, -(idx // cols)) for idx in G.nodes()}
    return G, pos


def draw_panel(ax, G, pos, D, color, title):
    node_colors = [color if n in D else "#d3d3d3" for n in G.nodes()]
    nx.draw(
        G, pos, ax=ax,
        with_labels=True,
        node_color=node_colors,
        node_size=700,
        font_size=9,
        font_weight="bold",
        edge_color="#aaaaaa",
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
    G, pos = build_planar_grid(ROWS, COLS)

    print(f"Graph: {ROWS}x{COLS} planar grid  |  n={G.number_of_nodes()}, m={G.number_of_edges()}")
    print(f"{'─'*58}")
    print(f"{'k':<4} {'|D| Normal':>12} {'|D| Improved':>14} {'p (normal)':>12} {'p1 / p2':>14}")
    print(f"{'─'*58}")

    normal_results   = {}
    improved_results = {}

    for k in K_VALUES:
        D_n, p_n               = probabilistic_k_dom(G, k, seed=SEED)
        D_i, p1_i, p2_i        = improved_probabilistic_k_dom(G, k, p1=P1, seed=SEED)
        valid_n                = is_k_dominating(G, D_n, k)
        valid_i                = is_k_dominating(G, D_i, k)
        normal_results[k]      = (D_n, p_n, valid_n)
        improved_results[k]    = (D_i, p1_i, p2_i, valid_i)

        print(f"k={k}  |  Normal: |D|={len(D_n)} valid={valid_n}  "
              f"|  Improved: |D|={len(D_i)} valid={valid_i}  "
              f"|  p={p_n:.3f}  |  p1={p1_i:.3f} p2={p2_i:.3f}")

    # --- 4 rows x 2 columns: left = normal, right = improved ---
    fig, axes = plt.subplots(4, 2, figsize=(12, 20))
    fig.suptitle(
        f"Normal vs Improved Probabilistic k-Dominating Sets  ({ROWS}x{COLS} Planar Grid)",
        fontsize=14, fontweight="bold"
    )

    # column headers
    axes[0, 0].set_title(f"Normal Probabilistic\nk=1  |  ...", fontsize=9)
    axes[0, 1].set_title(f"Improved Probabilistic\nk=1  |  ...", fontsize=9)

    for row, k in enumerate(K_VALUES):
        D_n, p_n, valid_n          = normal_results[k]
        D_i, p1_i, p2_i, valid_i  = improved_results[k]

        # --- Normal (left column) ---
        draw_panel(
            axes[row, 0], G, pos, D_n,
            color=NORMAL_COLOR,
            title=f"[Normal]  k={k}  |  |D|={len(D_n)}  |  p={p_n:.3f}  |  valid={valid_n}"
        )

        # --- Improved (right column) ---
        draw_panel(
            axes[row, 1], G, pos, D_i,
            color=IMPROVED_COLORS[k],
            title=f"[Improved]  k={k}  |  |D|={len(D_i)}  |  p1={p1_i:.3f}  p2={p2_i:.3f}  |  valid={valid_i}"
        )

    plt.tight_layout()
    plt.show()
