import networkx as nx
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

from probabilistic_algorithm import improved_probabilistic_k_dom, is_k_dominating

ROWS     = 4
COLS     = 4
K_VALUES = [1, 2, 3, 4]
COLORS   = {1: "#e63946", 2: "#457b9d", 3: "#2a9d8f", 4: "#e9c46a"}
SEED     = 42
P1       = None    # set a float e.g. 0.5 for custom p1, or None for default ln(delta)/delta


def build_grid(rows, cols):
    G = nx.grid_2d_graph(rows, cols)
    mapping = {node: idx for idx, node in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)


def grid_pos(G, cols):
    return {node: (node % cols, -(node // cols)) for node in G.nodes()}


if __name__ == "__main__":
    G   = build_grid(ROWS, COLS)
    pos = grid_pos(G, COLS)

    print(f"Graph: {ROWS}x{COLS} grid  |  n={G.number_of_nodes()}, m={G.number_of_edges()}")

    results = {}
    for k in K_VALUES:
        D, p1_used, p2_used = improved_probabilistic_k_dom(G, k, p1=P1, seed=SEED)
        valid               = is_k_dominating(G, D, k)
        results[k]          = (D, p1_used, p2_used, valid)

        print(f"\n--- k = {k} ---")
        print(f"  p1 (stage 1)   : {p1_used:.4f}")
        print(f"  p2 (stage 2)   : {p2_used:.4f}")
        print(f"  |D|            : {len(D)}  | valid: {valid}")
        print(f"  D              : {sorted(D)}")

    # --- combined 2x2 figure ---
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(
        f"Improved Probabilistic k-Dominating Sets on {ROWS}x{COLS} Grid",
        fontsize=14, fontweight="bold"
    )

    for ax, k in zip(axes.flat, K_VALUES):
        D, p1_used, p2_used, valid = results[k]
        color       = COLORS[k]
        node_colors = [color if n in D else "#d3d3d3" for n in G.nodes()]

        nx.draw(
            G, pos, ax=ax,
            with_labels=True,
            node_color=node_colors,
            node_size=700,
            font_size=9,
            font_weight="bold",
            edge_color="#aaaaaa"
        )
        ax.set_title(
            f"k={k}  |  |D|={len(D)}  |  p1={p1_used:.3f}  |  p2={p2_used:.3f}  |  valid={valid}",
            fontsize=9
        )
        ax.axis("off")
        ax.legend(
            handles=[
                Patch(color=color,     label=f"D  (|D|={len(D)})"),
                Patch(color="#d3d3d3", label="V \\ D"),
            ],
            loc="upper right", fontsize=8
        )

    plt.tight_layout()
    plt.show()
