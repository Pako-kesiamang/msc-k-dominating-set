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
    degrees  = list(dict(graph.degree()).values())
    avg_deg  = sum(degrees) / n
    max_deg  = max(degrees)
    if nx.is_connected(graph):
        diameter = nx.diameter(graph)
    else:
        diameter = float('inf')
    return n, m, density, avg_deg, max_deg, diameter


def fink_jacobson_bound(graph, k):
    """Theorem 2(i), Fink and Jacobson:  gamma_k(G) >= k*n / (k + Delta)."""
    n       = graph.number_of_nodes()
    max_deg = max(dict(graph.degree()).values())
    return k * n / (k + max_deg)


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

NUM_RUNS = 10        # each setting is run this many times and averaged
K_VALUES = [1, 2, 4]  # domination parameters to test


def run_simulation(graph, graph_name):
    k_values  = K_VALUES
    p1_values = [round(x * 0.1, 1) for x in range(1, 10)]

    # Per-algorithm average time per single run, per k
    times = {'Alg1': {k: 0.0 for k in k_values},
             'Alg2': {k: 0.0 for k in k_values},
             'Alg3': {k: 0.0 for k in k_values}}

    fig, axes = plt.subplots(1, len(k_values), figsize=(6 * len(k_values), 5))
    fig.suptitle(f'p1 Sweep — {graph_name}  (averaged over {NUM_RUNS} runs)', fontsize=14)

    for ax, k in zip(axes, k_values):
        sizes_alg1, sizes_alg2, sizes_alg3 = [], [], []

        print(f'\n{"="*55}')
        print(f'  {graph_name}  |  k={k}   (average of {NUM_RUNS} runs)')
        print(f'{"="*55}')
        print(f'  {"p1":<6} {"Alg1 |D|":<12} {"Alg2 |D|":<12} {"Alg3 |D|":<12}')
        print(f'  {"-"*42}')

        # Algorithm 1 does not depend on p1 — run NUM_RUNS times, average
        total_size, total_time = 0, 0.0
        for _ in range(NUM_RUNS):
            start = time.time()
            D1, p = algorithm1(graph, k)
            total_time += time.time() - start
            total_size += len(D1)
        alg1_avg = total_size / NUM_RUNS
        times['Alg1'][k] = total_time / NUM_RUNS

        sum_t2, sum_t3, calls = 0.0, 0.0, 0
        for p1 in p1_values:
            tot2, tot3 = 0, 0
            for _ in range(NUM_RUNS):
                start = time.time()
                D2, _, _ = algorithm2(graph, k, p1)
                sum_t2 += time.time() - start

                start = time.time()
                D3, _, _ = algorithm3(graph, k, p1)
                sum_t3 += time.time() - start

                tot2 += len(D2)
                tot3 += len(D3)
                calls += 1

            avg2 = tot2 / NUM_RUNS
            avg3 = tot3 / NUM_RUNS

            sizes_alg1.append(alg1_avg)
            sizes_alg2.append(avg2)
            sizes_alg3.append(avg3)

            print(f'  {p1:<6} {alg1_avg:<12.2f} {avg2:<12.2f} {avg3:<12.2f}')

        times['Alg2'][k] = sum_t2 / calls
        times['Alg3'][k] = sum_t3 / calls

        # Fink-Jacobson lower bound, Theorem 2(i):  gamma_k(G) >= k*n/(k+Delta)
        fj = fink_jacobson_bound(graph, k)

        ax.plot(p1_values, sizes_alg1, 'o--', label='Alg 1', color='steelblue')
        ax.plot(p1_values, sizes_alg2, 's-',  label='Alg 2', color='darkorange')
        ax.plot(p1_values, sizes_alg3, '^-',  label='Alg 3', color='green')
        ax.axhline(fj, color='red', linestyle=':', linewidth=2,
                   label=f'F-J bound = {fj:.1f}')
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
    k_values = K_VALUES
    print(f'\n{"="*70}')
    print(f'  Timing Table — {graph_name}  (average seconds per run)')
    print(f'{"="*70}')
    header = f'  {"Algorithm":<38} ' + ' '.join(f'{"k="+str(k):>8}' for k in k_values) + f' {"Mean":>10}'
    print(header)
    print(f'  {"-"*66}')
    labels = {'Alg1': 'Algorithm 1 — Standard Randomized',
              'Alg2': 'Algorithm 2 — Two-Stage Static',
              'Alg3': 'Algorithm 3 — Two-Stage Sequential'}
    for alg in ['Alg1', 'Alg2', 'Alg3']:
        row_vals = [times[alg][k] for k in k_values]
        mean = sum(row_vals) / len(row_vals)
        row = f'  {labels[alg]:<38} ' + ' '.join(f'{v:>8.5f}' for v in row_vals) + f' {mean:>10.5f}'
        print(row)
    print(f'{"="*70}')


def print_graph_info(name, stats):
    n, m, density, avg_deg, max_deg, diameter = stats
    print(f'\n  {name}')
    print(f'    Nodes      : {n}')
    print(f'    Edges      : {m}')
    print(f'    Density    : {density:.4f}')
    print(f'    Avg degree : {avg_deg:.2f}')
    print(f'    Max degree : {max_deg}')
    print(f'    Diameter   : {diameter}')


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    # Erdos-Renyi at different edge probabilities (controls density)
    er_densities = [0.2, 0.4, 0.6]
    er_graphs    = [(make_connected_erdos_renyi(50, p, seed=42),
                     f'Erdos-Renyi (p={p})')
                    for p in er_densities]
    G_planar = nx.convert_node_labels_to_integers(nx.grid_2d_graph(8, 8))

    # ── Graph info ────────────────────────────────────────────────────────────
    print(f'\n{"="*55}')
    print('  Graph structure')
    print(f'{"="*55}')
    for G, name in er_graphs:
        print_graph_info(name, graph_stats(G))
    print_graph_info('Planar (Grid 8x8)', graph_stats(G_planar))

    # ── Show the Erdos-Renyi graphs once (just to confirm connectivity) ───────
    fig, axes = plt.subplots(1, len(er_graphs), figsize=(6 * len(er_graphs), 6))
    fig.suptitle('Erdos-Renyi graphs at different densities', fontsize=14)
    for ax, (G, name) in zip(axes, er_graphs):
        pos = nx.spring_layout(G, seed=42)
        nx.draw(G, pos, ax=ax, node_color='lightblue', with_labels=True,
                node_size=200, font_size=6)
        ax.set_title(f'{name}  connected={nx.is_connected(G)}')
    plt.tight_layout()
    plt.show()

    # ── Simulations ───────────────────────────────────────────────────────────
    er_times = [(run_simulation(G, name), name) for G, name in er_graphs]
    times_planar = run_simulation(G_planar, 'Planar (Grid 8x8)')

    # ── Timing tables ─────────────────────────────────────────────────────────
    for times, name in er_times:
        print_timing_table(times, name)
    print_timing_table(times_planar, 'Planar (Grid 8x8)')
