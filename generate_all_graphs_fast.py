"""
Fast exhaustive enumeration of ALL connected non-isomorphic graphs on N nodes,
saving per-graph parameters/metrics to CSV (same schema as the ER package)
and each graph as its own GraphML file for easy trace-back.

Method (much faster than the naive 2^C(n,2) version):
  1) EDGE AUGMENTATION -- start from all non-isomorphic trees on n nodes
     (= all connected graphs with n-1 edges) and repeatedly add one edge.
     Every connected graph with m edges contains a connected spanning
     subgraph with m-1 edges, so this reaches everything and never touches
     a disconnected graph.
  2) CANONICAL HASHING -- bucket by (edge count, degree sequence, WL hash),
     exact nx.is_isomorphic check only inside a bucket.

Known counts (connected, non-isomorphic):
    n=5: 21    n=6: 112    n=7: 853    n=8: 11,117    n=9: 261,080
Runtime: n<=6 instant, n=7 seconds, n=8 a few minutes, n=9 hours.
n=10 (11.7M graphs) is NOT practical in Python -- use nauty's `geng`.

Outputs (under all_graphs_n{N}/):
    graph_structure.csv           one row per graph -- same columns as the ER
                                  package (graph_id, graph_model, n_parameter,
                                  p_edge_parameter, graph_seed, actual_edges,
                                  actual_density, avg_degree, degree_variance,
                                  min_degree, max_degree, diameter,
                                  avg_shortest_path, clustering_coefficient,
                                  degeneracy) + graphml_file + graph6
    all_connected_graphs_n{N}.g6  every graph, one graph6 code per line
    graphs_graphml/m{edges}/graph_{id}.graphml
                                  each graph individually, grouped by edge
                                  count, metadata embedded inside the file

Trace-back: any CSV row -> its graphml_file, or reconstruct directly from the
graph6 code with  nx.from_graph6_bytes(b'<code>').  The whole set reloads with
nx.read_graph6('all_connected_graphs_n{N}.g6').

Note: p_edge_parameter and graph_seed are blank -- exhaustive enumeration is
deterministic and parameter-free apart from n; they are kept only so the CSV
schema matches the random-graph experiments.
"""

import csv
import time
from itertools import combinations
from pathlib import Path

import networkx as nx


# ──────────────────────────────────────────────────────────────────────────────
# Enumeration
# ──────────────────────────────────────────────────────────────────────────────

def canonical_key(G):
    """Invariant key: (m, degree sequence, WL hash). Different key => not
    isomorphic; same key still gets an exact VF2 check inside the bucket."""
    degs = tuple(sorted(d for _, d in G.degree()))
    wl = nx.weisfeiler_lehman_graph_hash(G, iterations=3)
    return (G.number_of_edges(), degs, wl)


def all_connected_graphs(n, verbose=True):
    """All connected non-isomorphic graphs on n nodes, by edge augmentation."""
    t0 = time.time()
    current = [nx.Graph(t) for t in nx.nonisomorphic_trees(n)]
    all_graphs = list(current)
    max_edges = n * (n - 1) // 2

    m = n - 1
    while m < max_edges:
        t_level = time.time()
        buckets = {}
        for G in current:
            for u, v in combinations(range(n), 2):
                if G.has_edge(u, v):
                    continue
                H = G.copy()
                H.add_edge(u, v)
                key = canonical_key(H)
                bucket = buckets.setdefault(key, [])
                if not any(nx.is_isomorphic(H, K) for K in bucket):
                    bucket.append(H)
        current = [G for bucket in buckets.values() for G in bucket]
        all_graphs.extend(current)
        m += 1
        if verbose:
            print(f'  m={m:>2} edges: {len(current):>6} new graphs '
                  f'(total {len(all_graphs)})   '
                  f'[level {time.time() - t_level:6.1f}s | elapsed {time.time() - t0:7.1f}s]')

    return all_graphs


# ──────────────────────────────────────────────────────────────────────────────
# Per-graph parameters / metrics (ER-package column schema)
# ──────────────────────────────────────────────────────────────────────────────

def graph6_code(G):
    """Canonical graph6 string -- the compact trace-back code for this graph."""
    return nx.to_graph6_bytes(G, header=False).decode().strip()


def calculate_metrics(G, graph_number, n):
    degrees = [d for _, d in G.degree()]
    avg_degree = sum(degrees) / n
    graph_id = f'n{n}_g{graph_number:06d}'
    m = G.number_of_edges()
    return {
        'graph_id': graph_id,
        'graph_model': 'exhaustive',
        'n_parameter': n,
        'p_edge_parameter': '',        # not applicable (no randomness)
        'graph_seed': '',              # not applicable (deterministic)
        'actual_edges': m,
        'actual_density': nx.density(G),
        'avg_degree': avg_degree,
        'degree_variance': sum((d - avg_degree) ** 2 for d in degrees) / n,
        'min_degree': min(degrees),
        'max_degree': max(degrees),
        'diameter': nx.diameter(G),
        'avg_shortest_path': nx.average_shortest_path_length(G),
        'clustering_coefficient': nx.average_clustering(G),
        'degeneracy': max(nx.core_number(G).values()),
        'graphml_file': f'graphs_graphml/m{m:02d}/graph_{graph_number:06d}.graphml',
        'graph6': graph6_code(G),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Saving
# ──────────────────────────────────────────────────────────────────────────────

def save_graphml(G, row, out_dir):
    """One .graphml per graph, grouped by edge count; metadata embedded inside
    the file so it stays traceable even when separated from the CSV."""
    H = G.copy()
    H.graph['graph_id'] = row['graph_id']
    H.graph['graph_model'] = row['graph_model']
    H.graph['n_parameter'] = row['n_parameter']
    H.graph['actual_edges'] = row['actual_edges']
    H.graph['graph6'] = row['graph6']

    path = out_dir / row['graphml_file']
    path.parent.mkdir(parents=True, exist_ok=True)
    nx.write_graphml(H, path)


def save_all(graphs, n, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)

    # master .g6 file (one canonical code per line, instantly reloadable)
    g6_path = out_dir / f'all_connected_graphs_n{n}.g6'
    with open(g6_path, 'wb') as f:
        for G in graphs:
            f.write(nx.to_graph6_bytes(G, header=False))

    # per-graph CSV rows + individual GraphML files
    t_save = time.time()
    rows = []
    for idx, G in enumerate(graphs, start=1):
        row = calculate_metrics(G, idx, n)
        rows.append(row)
        save_graphml(G, row, out_dir)
        if idx % 1000 == 0:
            elapsed = time.time() - t_save
            rate = idx / elapsed
            eta = (len(graphs) - idx) / rate
            print(f'  saved {idx}/{len(graphs)} graphs...   '
                  f'[{elapsed:6.1f}s elapsed, ~{eta:5.0f}s remaining]')

    csv_path = out_dir / 'graph_structure.csv'
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f'\nSaved {len(rows)} graphs:')
    print(f'  parameters CSV : {csv_path}')
    print(f'  graph6 master  : {g6_path}')
    print(f'  graphml files  : {out_dir / "graphs_graphml"}  (grouped by edge count)')


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main():
    # ────────────────────────────────────────────────────────────────
    #  N nodes. Instant to 6, seconds for 7, ~minutes for 8 (11,117
    #  graphs/files), hours for 9 (261k files). 10 is not feasible.
    # ────────────────────────────────────────────────────────────────
    N = 9

    t0 = time.time()
    print(f'Enumerating all connected non-isomorphic graphs on {N} nodes...')
    graphs = all_connected_graphs(N)
    t_enum = time.time() - t0
    print(f'\nFound {len(graphs)} graphs in {t_enum:.1f}s')

    print('Computing parameters and saving each graph...')
    t1 = time.time()
    save_all(graphs, N, Path(f'all_graphs_n{N}'))
    t_save = time.time() - t1

    total = time.time() - t0
    print(f'\n{"="*50}')
    print(f'  Timing summary (N={N}, {len(graphs)} graphs)')
    print(f'{"="*50}')
    print(f'  Enumeration      : {t_enum:8.1f}s')
    print(f'  Metrics + saving : {t_save:8.1f}s')
    print(f'  TOTAL            : {total:8.1f}s  ({total/60:.1f} min)')


if __name__ == '__main__':
    main()
