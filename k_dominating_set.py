import math
import time
import random
import networkx as nx
import matplotlib.pyplot as plt


# ──────────────────────────────────────────────────────────────────────────────
# Shared
# ──────────────────────────────────────────────────────────────────────────────

def compute_p(graph, k):
    delta = int(sum(dict(graph.degree()).values()) / len(graph.nodes()))
    delta_0 = delta - k + 1
    if delta_0 <= 0 or delta < k - 1:
        return 1.0
    b_k_minus_1 = math.comb(delta, k - 1)
    if b_k_minus_1 == 0:
        return 1.0
    p = 1 - 1 / (pow((b_k_minus_1 * (1 + delta_0)), (1 / delta_0)))
    return p


def is_k_dominating(graph, D, k):
    for v in graph:
        if v not in D:
            count = sum(1 for neighbor in graph[v] if neighbor in D)
            if count < k:
                return False
    return True


def make_connected_erdos_renyi(n, p_edge, seed=42):
    G = nx.erdos_renyi_graph(n, p_edge, seed=seed)
    s = seed
    while not nx.is_connected(G):
        s += 1
        G = nx.erdos_renyi_graph(n, p_edge, seed=s)
    return G


def graph_stats(graph):
    n        = graph.number_of_nodes()
    m        = graph.number_of_edges()
    density  = nx.density(graph)
    avg_deg  = sum(dict(graph.degree()).values()) / n
    if nx.is_connected(graph):
        diameter = nx.diameter(graph)
    else:
        diameter = float('inf')
    return n, m, density, avg_deg, diameter


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 1 — Standard Randomized
# ──────────────────────────────────────────────────────────────────────────────

def algorithm1(graph, k):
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
    return D, p


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 2 — Two-Stage Static Correction
# ──────────────────────────────────────────────────────────────────────────────

def algorithm2(graph, k, p1):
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
    return D, p1, p2


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 3 — Two-Stage Sequential Correction
# ──────────────────────────────────────────────────────────────────────────────

def algorithm3(graph, k, p1):
    p2 = compute_p(graph, k)

    A1 = set()
    for v in graph.nodes():
        if random.random() < p1:
            A1.add(v)

    A2 = set()
    for v in A1:
        if random.random() < p2:
            A2.add(v)

    for v in graph.nodes():
        if v not in A2:
            if len(set(graph.neighbors(v)).intersection(A2)) < k:
                A2.add(v)

    D = A2
    return D, p1, p2


# ──────────────────────────────────────────────────────────────────────────────
# Simulation
# ──────────────────────────────────────────────────────────────────────────────

def run_simulation(graph, graph_name):
    k_values  = [1, 2, 4, 8]
    p1_values = [round(x * 0.1, 1) for x in range(1, 10)]

    # Per-algorithm time per k
    times = {'Alg1': {k: 0.0 for k in k_values},
             'Alg2': {k: 0.0 for k in k_values},
             'Alg3': {k: 0.0 for k in k_values}}

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f'p1 Sweep — {graph_name}', fontsize=14)

    for ax, k in zip(axes, k_values):
        sizes_alg1, sizes_alg2, sizes_alg3 = [], [], []

        print(f'\n{"="*55}')
        print(f'  {graph_name}  |  k={k}')
        print(f'{"="*55}')
        print(f'  {"p1":<6} {"Alg1 |D|":<12} {"Alg2 |D|":<12} {"Alg3 |D|":<12}')
        print(f'  {"-"*42}')

        # Algorithm 1 does not depend on p1 — run once
        start = time.time()
        D1, p = algorithm1(graph, k)
        times['Alg1'][k] += time.time() - start
        alg1_size = len(D1)

        for p1 in p1_values:
            start = time.time()
            D2, _, _ = algorithm2(graph, k, p1)
            times['Alg2'][k] += time.time() - start

            start = time.time()
            D3, _, _ = algorithm3(graph, k, p1)
            times['Alg3'][k] += time.time() - start

            sizes_alg1.append(alg1_size)
            sizes_alg2.append(len(D2))
            sizes_alg3.append(len(D3))

            print(f'  {p1:<6} {alg1_size:<12} {len(D2):<12} {len(D3):<12}')

        ax.plot(p1_values, sizes_alg1, 'o--', label='Alg 1', color='steelblue')
        ax.plot(p1_values, sizes_alg2, 's-',  label='Alg 2', color='darkorange')
        ax.plot(p1_values, sizes_alg3, '^-',  label='Alg 3', color='green')
        ax.set_title(f'k={k}')
        ax.set_xlabel('p1')
        ax.set_ylabel('|D|')
        ax.set_xticks(p1_values)
        ax.tick_params(axis='x', labelsize=8)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    return times


def print_timing_table(times, graph_name):
    k_values = [1, 2, 4, 8]
    print(f'\n{"="*70}')
    print(f'  Timing Table — {graph_name}  (seconds)')
    print(f'{"="*70}')
    header = f'  {"Algorithm":<38} ' + ' '.join(f'{"k="+str(k):>8}' for k in k_values) + f' {"Total":>10}'
    print(header)
    print(f'  {"-"*66}')
    labels = {'Alg1': 'Algorithm 1 — Standard Randomized',
              'Alg2': 'Algorithm 2 — Two-Stage Static',
              'Alg3': 'Algorithm 3 — Two-Stage Sequential'}
    for alg in ['Alg1', 'Alg2', 'Alg3']:
        row_vals = [times[alg][k] for k in k_values]
        total = sum(row_vals)
        row = f'  {labels[alg]:<38} ' + ' '.join(f'{v:>8.5f}' for v in row_vals) + f' {total:>10.5f}'
        print(row)
    print(f'{"="*70}')


def print_graph_info(name, stats):
    n, m, density, avg_deg, diameter = stats
    print(f'\n  {name}')
    print(f'    Nodes      : {n}')
    print(f'    Edges      : {m}')
    print(f'    Density    : {density:.4f}')
    print(f'    Avg degree : {avg_deg:.2f}')
    print(f'    Diameter   : {diameter}')


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    G_er     = make_connected_erdos_renyi(50, 0.25, seed=42)
    G_planar = nx.convert_node_labels_to_integers(nx.grid_2d_graph(8, 8))

    # ── Graph info ────────────────────────────────────────────────────────────
    print(f'\n{"="*55}')
    print('  Graph structure')
    print(f'{"="*55}')
    print_graph_info('Erdos-Renyi (connected)', graph_stats(G_er))
    print_graph_info('Planar (Grid 8x8)',       graph_stats(G_planar))

    # ── Show Erdos-Renyi once (just to confirm connectivity) ──────────────────
    pos = nx.spring_layout(G_er, seed=42)
    nx.draw(G_er, pos, node_color='lightblue', with_labels=True, node_size=300, font_size=8)
    plt.title(f'Erdos-Renyi (connected={nx.is_connected(G_er)})')
    plt.show()

    # ── Simulations ───────────────────────────────────────────────────────────
    times_er     = run_simulation(G_er,     'Erdos-Renyi (connected)')
    times_planar = run_simulation(G_planar, 'Planar (Grid 8x8)')

    # ── Timing tables ─────────────────────────────────────────────────────────
    print_timing_table(times_er,     'Erdos-Renyi (connected)')
    print_timing_table(times_planar, 'Planar (Grid 8x8)')
