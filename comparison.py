import random
import networkx as nx
import matplotlib.pyplot as plt

from utils import compute_p, is_k_dominating
from algorithm1 import randomized_k_dominating_set
from algorithm2 import two_stage_static_k_dominating_set
from algorithm3 import two_stage_sequential_k_dominating_set


def compare_on_graph(graph, k, graph_name):
    p1_values = [round(x, 1) for x in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]]

    sizes_alg1 = []
    sizes_alg2 = []
    sizes_alg3 = []

    # Algorithm 1 does not use p1 — same result for all p1
    D1 = randomized_k_dominating_set(graph, k)
    alg1_size = len(D1)

    for p1 in p1_values:
        D2 = two_stage_static_k_dominating_set(graph, k, p1)
        D3 = two_stage_sequential_k_dominating_set(graph, k, p1)
        sizes_alg1.append(alg1_size)
        sizes_alg2.append(len(D2))
        sizes_alg3.append(len(D3))

    # Print table
    print(f'\n=== {graph_name} (k={k}) ===')
    print(f'{"p1":<6} {"Alg1 |D|":<12} {"Alg2 |D|":<12} {"Alg3 |D|":<12}')
    print('-' * 42)
    for i, p1 in enumerate(p1_values):
        print(f'{p1:<6} {sizes_alg1[i]:<12} {sizes_alg2[i]:<12} {sizes_alg3[i]:<12}')

    # Plot
    plt.figure(figsize=(9, 5))
    plt.plot(p1_values, sizes_alg1, 'o--', label='Alg 1 (no p1, fixed)', color='steelblue')
    plt.plot(p1_values, sizes_alg2, 's-', label='Alg 2 (two-stage static)', color='darkorange')
    plt.plot(p1_values, sizes_alg3, '^-', label='Alg 3 (two-stage sequential)', color='green')
    plt.xticks(p1_values)
    plt.xlabel('p1')
    plt.ylabel('|D| (dominating set size)')
    plt.title(f'Comparison — {graph_name}  (k={k})')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    k = 2

    G_er = nx.erdos_renyi_graph(50, 0.12, seed=42)
    compare_on_graph(G_er, k, 'Erdos-Renyi')

    G_planar = nx.convert_node_labels_to_integers(nx.grid_2d_graph(8, 8))
    compare_on_graph(G_planar, k, 'Planar (Grid 8x8)')
