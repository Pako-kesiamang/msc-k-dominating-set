import networkx as nx
import heapq
import math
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
# 1) Build weighted 6x6 grid
# -----------------------------
def build_weighted_grid(rows=6, cols=6):
    G = nx.grid_2d_graph(rows, cols)
    mapping = {node: idx for idx, node in enumerate(G.nodes())}
    G = nx.relabel_nodes(G, mapping)
    for u, v in G.edges():
        G[u][v]["weight"] = 1.0
    return G


# -----------------------------
# 4) Compute inclusion probability p
#    p = 1 - 1 / ( δ₀ · sqrt( C(δ₀, k-1) · (1 + δ₀) ) )
#    where δ₀ = min degree, C(δ₀, k-1) = binomial coefficient b_{k-1}
# -----------------------------
def compute_p(Gx, k):
    degrees = [d for _, d in Gx.degree()]
    delta_0 = max(min(degrees), 1)
    b_k1 = math.comb(delta_0, min(k - 1, delta_0))   # C(δ₀, k-1)
    denom = delta_0 * math.sqrt(b_k1 * (1 + delta_0))
    if denom == 0:
        return 0.5
    p = 1.0 - 1.0 / denom
    return max(0.01, min(p, 0.99))

# -----------------------------
# 5) Algorithm 3: Randomized k-dominating set
# -----------------------------
def probabilistic_k_dom(Gx, k, p=None, seed=None):
    if seed is not None:
        random.seed(seed)

    if p is None:
        p = compute_p(Gx, k)

    nodes = list(Gx.nodes())

    # Step 2: random candidate set A
    A = {v for v in nodes if random.random() < p}

    # Step 3: repair set B — vertices not k-dominated by A
    B = set()
    for v in nodes:
        if v in A:
            continue
        if sum(1 for nbr in Gx.neighbors(v) if nbr in A) < k:
            B.add(v)

    # Step 4: D = A ∪ B
    D = A | B
    return D, p

# -----------------------------
# 6) Check k-domination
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
# 7) Exact minimum (brute force, small graphs only)
# -----------------------------
def exact_min_k_dom(Gx, k):
    nodes = list(Gx.nodes())
    for r in range(1, len(nodes) + 1):
        for subset in combinations(nodes, r):
            if is_k_dominating(Gx, set(subset), k):
                return set(subset)
    return None

# -----------------------------
# 8) Run + plot
# -----------------------------
if __name__ == "__main__":
    G = build_weighted_grid(6, 6)
    radius = 1.0
    G_rt = build_reachability_graph(G, radius=radius)

    print("Base graph:         n =", G.number_of_nodes(), ", m =", G.number_of_edges())
    print("Reachability graph: n =", G_rt.number_of_nodes(), ", m =", G_rt.number_of_edges())

    pos = grid_pos(G_rt, cols=6)
    plot_graph_with_highlight(G_rt, title=f"Reachability Graph (radius={radius})", pos=pos)

    for k in [1, 2, 3, 4]:
        p_val = compute_p(G_rt, k)
        D, p_used = probabilistic_k_dom(G_rt, k, seed=42)
        valid = is_k_dominating(G_rt, D, k)

        print(f"\n--- k = {k} ---")
        print(f"  p (computed)         : {p_val:.4f}")
        print(f"  |D| (probabilistic)  : {len(D)}  | valid: {valid}")
        print(f"  D = {sorted(D)}")

        plot_graph_with_highlight(
            G_rt, D,
            title=f"Probabilistic {k}-Dom Set  (p={p_val:.3f})",
            pos=pos
        )
