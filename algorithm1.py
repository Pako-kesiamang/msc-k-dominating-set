import random
import networkx as nx
import matplotlib.pyplot as plt

from utils import compute_p, is_k_dominating


def randomized_k_dominating_set(graph, k):
    p = compute_p(graph, k)

    A = set()
    for v in graph.nodes():
        if random.random() < p:
            A.add(v)

    B = set()
    for v in graph.nodes():
        if v not in A:
            if len(set(graph.neighbors(v)).intersection(A)) < k:
                B.add(v)

    D = A.union(B)
    return D


if __name__ == "__main__":
    k = 2

    # Erdos-Renyi
    G_er = nx.erdos_renyi_graph(50, 0.12, seed=42)
    D_er = randomized_k_dominating_set(G_er, k)
    print('Is k-dominating:', is_k_dominating(G_er, D_er, k))
    print('|D|:', len(D_er))

    pos = nx.spring_layout(G_er, seed=42)
    node_colors = ['red' if v in D_er else 'lightblue' for v in G_er.nodes()]
    nx.draw(G_er, pos, node_color=node_colors, with_labels=True, node_size=300, font_size=8)
    plt.title(f'Algorithm 1 - Erdos-Renyi  k={k}  |D|={len(D_er)}')
    plt.show()

    # Planar (grid)
    G_planar = nx.convert_node_labels_to_integers(nx.grid_2d_graph(8, 8))
    D_planar = randomized_k_dominating_set(G_planar, k)
    print('Is k-dominating:', is_k_dominating(G_planar, D_planar, k))
    print('|D|:', len(D_planar))
