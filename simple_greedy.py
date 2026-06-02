import networkx as nx
import random
from itertools import combinations
import matplotlib.pyplot as plt


def grid_pos(G, cols=6):
    pos = {}
    for node in G.nodes():
        x = node % cols
        y = node // cols
        pos[node] = (x, -y)
    return pos

def plot_graph_with_highlight(G, D=None, title="Graph", pos=None):
    if pos is None:
        pos = nx.spring_layout(G, seed=42)

    plt.figure(figsize=(6, 6))
    node_colors = ["red" if (D is not None and n in D) else "lightgray" for n in G.nodes()]
    nx.draw(
        G, pos,
        with_labels=True,
        node_color=node_colors,
        node_size=650,
        font_size=8,
        edge_color="gray"
    )
    plt.title(title)
    plt.axis("off")
    plt.show()

# -----------------------------
# 1) Build unweighted 6x6 grid
# -----------------------------
def build_grid(rows=6, cols=6):
    G = nx.grid_2d_graph(rows, cols)
    mapping = {node: idx for idx, node in enumerate(G.nodes())}
    return nx.relabel_nodes(G, mapping)

# -----------------------------
# 2) Algorithm 2: Greedy k-dominating set
# -----------------------------
def greedy_k_dom_set_alg2(Gx, k, D=None, seed=None):
    nodes = list(Gx.nodes())
    neigh = {v: set(Gx.neighbors(v)) for v in nodes}

    if D is None:
        D = set()
    else:
        D = set(D)

    if seed is not None and len(D) == 0:
        D.add(seed)

    iterations = 0

    while True:
        U = {v for v in nodes if v not in D and len(neigh[v] & D) < k}
        if not U:
            break

        u = max(
            (v for v in nodes if v not in D),
            key=lambda v: (len(neigh[v] & U), len(neigh[v]), -v)
        )
        D.add(u)
        iterations += 1

    return D, iterations

# -----------------------------
# 3) Check k-domination
# -----------------------------
def is_k_dominating(Gx, D, k):
    D = set(D)
    for v in Gx.nodes():
        if v in D:
            continue
        if sum(1 for nbr in Gx.neighbors(v) if nbr in D) < k:
            return False
    return True

# -----------------------------
# 4) Exact minimum k-dominating set (brute force)
# -----------------------------
def exact_min_k_dom(Gx, k):
    nodes = list(Gx.nodes())
    for r in range(1, len(nodes) + 1):
        for subset in combinations(nodes, r):
            if is_k_dominating(Gx, set(subset), k):
                return set(subset)
    return None

# -----------------------------
# 5) Run test + plot
# -----------------------------
if __name__ == "__main__":
    G = build_grid(6, 6)
    print("Graph: n =", G.number_of_nodes(), ", m =", G.number_of_edges())

    pos = grid_pos(G, cols=6)
    plot_graph_with_highlight(G, title="Unweighted 6x6 Grid", pos=pos)

    for k in [1, 2, 3, 4]:
        seed = random.choice(list(G.nodes()))
        D_greedy, iters = greedy_k_dom_set_alg2(G, k, seed=seed)
        ok = is_k_dominating(G, D_greedy, k)
        D_exact = exact_min_k_dom(G, k)

        print(f"\n--- k = {k} ---")
        print("Greedy size:", len(D_greedy), "| iterations:", iters, "| valid:", ok)
        print("Exact  size:", len(D_exact))
        print("Greedy set:", sorted(D_greedy))
        print("Exact  set:", sorted(D_exact))

        plot_graph_with_highlight(G, D_greedy, title=f"Greedy {k}-Dominating Set", pos=pos)
        plot_graph_with_highlight(G, D_exact, title=f"Exact Minimum {k}-Dominating Set", pos=pos)
