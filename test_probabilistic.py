"""
Test: Algorithm 3 (Randomized k-dominating set) on random graphs.
Compares dominating set size across multiple random graph types and k values.
"""
import networkx as nx
import random
import math
from probabilistic_method import probabilistic_k_dom, is_k_dominating, compute_p


# -----------------------------
# Random graph generators
# -----------------------------
def make_erdos_renyi(n=20, p_edge=0.3, seed=None):
    return nx.erdos_renyi_graph(n, p_edge, seed=seed)

def make_barabasi_albert(n=20, m=3, seed=None):
    return nx.barabasi_albert_graph(n, m, seed=seed)

def make_random_regular(n=20, d=4, seed=None):
    if n * d % 2 != 0:
        n += 1
    return nx.random_regular_graph(d, n, seed=seed)

def make_watts_strogatz(n=20, k_ws=4, p_rewire=0.3, seed=None):
    return nx.watts_strogatz_graph(n, k_ws, p_rewire, seed=seed)


# -----------------------------
# Run trials for one graph + k
# -----------------------------
def run_trials(G, k, trials=50, seed=0):
    if G.number_of_edges() == 0:
        return None

    sizes = []
    valid_count = 0
    p_val = compute_p(G, k)

    for t in range(trials):
        D, _ = probabilistic_k_dom(G, k, p=p_val, seed=seed + t)
        sizes.append(len(D))
        if is_k_dominating(G, D, k):
            valid_count += 1

    return {
        "k": k,
        "p": round(p_val, 4),
        "n": G.number_of_nodes(),
        "m": G.number_of_edges(),
        "avg_size": round(sum(sizes) / len(sizes), 2),
        "min_size": min(sizes),
        "max_size": max(sizes),
        "valid_pct": round(100 * valid_count / trials, 1),
        "trials": trials,
    }


# -----------------------------
# Main test suite
# -----------------------------
if __name__ == "__main__":
    TRIALS = 100
    K_VALUES = [1, 2, 3]
    SEED = 42

    graph_factories = {
        "Erdos-Renyi (n=20, p=0.3)":    lambda: make_erdos_renyi(n=20, p_edge=0.3, seed=SEED),
        "Barabasi-Albert (n=20, m=3)":   lambda: make_barabasi_albert(n=20, m=3, seed=SEED),
        "Random Regular (n=20, d=4)":    lambda: make_random_regular(n=20, d=4, seed=SEED),
        "Watts-Strogatz (n=20, k=4)":    lambda: make_watts_strogatz(n=20, k_ws=4, p_rewire=0.3, seed=SEED),
    }

    for graph_name, factory in graph_factories.items():
        G = factory()
        print(f"\n{'='*60}")
        print(f"Graph: {graph_name}")
        print(f"  Nodes: {G.number_of_nodes()}, Edges: {G.number_of_edges()}")
        degrees = [d for _, d in G.degree()]
        print(f"  Degree — min: {min(degrees)}, max: {max(degrees)}, "
              f"avg: {sum(degrees)/len(degrees):.2f}")
        print(f"{'─'*60}")
        print(f"  {'k':<4} {'p':<8} {'avg|D|':<10} {'min|D|':<10} {'max|D|':<10} {'valid%'}")
        print(f"  {'─'*52}")

        for k in K_VALUES:
            result = run_trials(G, k, trials=TRIALS, seed=SEED)
            if result:
                print(f"  {result['k']:<4} {result['p']:<8} {result['avg_size']:<10} "
                      f"{result['min_size']:<10} {result['max_size']:<10} {result['valid_pct']}%")

    # -----------------------------
    # Scale test: grow n, fixed k=2
    # -----------------------------
    print(f"\n{'='*60}")
    print("Scale test: Erdos-Renyi, k=2, varying n")
    print(f"{'─'*60}")
    print(f"  {'n':<8} {'p_edge':<8} {'p_alg':<8} {'avg|D|':<10} {'valid%'}")
    print(f"  {'─'*44}")

    for n in [10, 20, 40, 80, 150]:
        p_edge = 0.15
        G = make_erdos_renyi(n=n, p_edge=p_edge, seed=SEED)
        if G.number_of_edges() == 0:
            continue
        result = run_trials(G, k=2, trials=50, seed=SEED)
        if result:
            print(f"  {n:<8} {p_edge:<8} {result['p']:<8} {result['avg_size']:<10} {result['valid_pct']}%")
