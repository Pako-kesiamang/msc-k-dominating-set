import random
import networkx as nx
import matplotlib.pyplot as plt

from utils import compute_p, is_k_dominating


def two_stage_static_k_dominating_set(graph, k, p1):
    p2 = compute_p(graph, k)

    A1 = set()
    for v in graph.nodes():
        if random.random() < p1:
            A1.add(v)

    A2 = set()
    for v in A1:
        if random.random() < p2:
            A2.add(v)

    B = set()
    for v in graph.nodes():
        if v not in A2:
            if len(set(graph.neighbors(v)).intersection(A2)) < k:
                B.add(v)

    D = A2.union(B)
    return D


if __name__ == "__main__":
    k  = 2
    p1 = 0.4  # play with this

    # Erdos-Renyi
    G_er = nx.erdos_renyi_graph(50, 0.12, seed=42)
    D_er = two_stage_static_k_dominating_set(G_er, k, p1)
    print('Is k-dominating:', is_k_dominating(G_er, D_er, k))
    print('|D|:', len(D_er))

    pos = nx.spring_layout(G_er, seed=42)
    node_colors = ['red' if v in D_er else 'lightblue' for v in G_er.nodes()]
    nx.draw(G_er, pos, node_color=node_colors, with_labels=True, node_size=300, font_size=8)
    plt.title(f'Algorithm 2 - Erdos-Renyi  k={k}  |D|={len(D_er)}')
    plt.show()

    # Planar (grid)
    G_planar = nx.convert_node_labels_to_integers(nx.grid_2d_graph(8, 8))
    D_planar = two_stage_static_k_dominating_set(G_planar, k, p1)
    print('Is k-dominating:', is_k_dominating(G_planar, D_planar, k))
    print('|D|:', len(D_planar))
