import math
import csv
import os
import time
import random
import statistics
from collections import defaultdict
import networkx as nx
import matplotlib.pyplot as plt

from ilp_kdominating import kdominating_set as ilp_kdominating_set  # exact optimal (ILP)


# ──────────────────────────────────────────────────────────────────────────────
# Experiment configuration
# ──────────────────────────────────────────────────────────────────────────────

MASTER_SEED = 50

# Number of randomized algorithm runs per graph, per k, per p1
NUM_RUNS = 1

# Generate this many DIFFERENT random ER graphs for each density/parameter setting.
# Each graph gets its own reproducible seed (saved to graph_catalog.csv), so any
# specific graph can be regenerated and inspected later via regenerate_graph.py.
NUM_ER_GRAPHS_PER_PARAM = 50

# k values to test
K_VALUES = [1, 2, 4]

# p1 sweep for Algorithms 2 and 3
P1_VALUES = [round(x * 0.1, 1) for x in range(1, 10)]

# ER benchmark parameters
ER_N_VALUES = [50]
ER_DENSITIES = [0.1, 0.3, 0.5, 0.8]

# Planar grid benchmark parameters
# Same number of vertices (64), different shapes/diameters.
GRID_SHAPES = [(1, 64), (2, 32), (4, 16), (8, 8)]

# Plotting many graphs can slow the experiment down.
PLOT_INDIVIDUAL_SIMULATION_CURVES = False
PLOT_ER_GRAPH_IMAGES = False

# Saving all edges for many dense graphs can create large CSV files.
SAVE_GRAPH_NODES_AND_EDGES = True


# ──────────────────────────────────────────────────────────────────────────────
# Shared probability / validation functions
# ──────────────────────────────────────────────────────────────────────────────

def compute_p(graph, k):
    """
    Average-degree version of the probabilistic parameter.

    delta is taken as floor(average degree), consistent with the current
    heuristic adaptation being tested.
    """
    n = graph.number_of_nodes()
    if n == 0:
        return 1.0

    delta = int(sum(dict(graph.degree()).values()) / n)
    delta_0 = delta - k + 1

    if delta_0 <= 0 or delta < k - 1:
        return 1.0

    b_k_minus_1 = math.comb(delta, k - 1)
    if b_k_minus_1 == 0:
        return 1.0

    p = 1 - 1 / (pow((b_k_minus_1 * (1 + delta_0)), (1 / delta_0)))
    return p


def is_k_dominating(graph, D, k):
    """
    Open-neighbourhood k-domination:
    each vertex outside D must have at least k neighbours in D.
    """
    D = set(D)
    for v in graph:
        if v not in D:
            count = sum(1 for neighbor in graph[v] if neighbor in D)
            if count < k:
                return False
    return True


def nodes_to_string(nodes):
    return ';'.join(str(v) for v in sorted(nodes))


# ──────────────────────────────────────────────────────────────────────────────
# Graph generation
# ──────────────────────────────────────────────────────────────────────────────

def make_connected_erdos_renyi(n, p_edge, seed=42, max_attempts=10_000):
    """
    Generate a connected Erdős-Rényi graph G(n,p).

    Returns:
        G, actual_seed, attempts
    """
    s = seed
    for attempt in range(1, max_attempts + 1):
        G = nx.erdos_renyi_graph(n, p_edge, seed=s)
        if nx.is_connected(G):
            return G, s, attempt
        s += 1

    raise RuntimeError(
        f"Failed to generate connected ER graph after {max_attempts} attempts "
        f"(n={n}, p={p_edge}, initial_seed={seed})."
    )


def make_grid_graph(rows, cols):
    """
    Generate a planar grid graph with integer labels.
    """
    G = nx.grid_2d_graph(rows, cols)
    return nx.convert_node_labels_to_integers(G)


def make_graph_record(
    graph,
    graph_id,
    graph_family,
    graph_model,
    graph_seed,
    generation_parameters,
    n_parameter,
    p_edge='',
    grid_rows='',
    grid_cols='',
    instance_index='',
    parameter_group=''
):
    """
    Store graph object together with metadata used in all CSV outputs.
    """
    return {
        'graph': graph,
        'graph_id': graph_id,
        'graph_family': graph_family,
        'graph_model': graph_model,
        'graph_seed': graph_seed,
        'generation_parameters': generation_parameters,
        'n_parameter': n_parameter,
        'p_edge': p_edge,
        'grid_rows': grid_rows,
        'grid_cols': grid_cols,
        'instance_index': instance_index,
        'parameter_group': parameter_group,
    }


def build_benchmark_graphs():
    """
    Build benchmark graphs:
      - many connected Erdős-Rényi graphs per density parameter
      - several planar grid shapes with the same number of vertices
    """
    graph_records = []

    # ER benchmark family
    for n in ER_N_VALUES:
        for p_edge in ER_DENSITIES:
            parameter_group = f"ER_n{n}_p{p_edge}"
            for instance_idx in range(NUM_ER_GRAPHS_PER_PARAM):
                initial_seed = MASTER_SEED + n * 10_000 + int(p_edge * 10_000) * 100 + instance_idx

                G, actual_seed, attempts = make_connected_erdos_renyi(
                    n=n,
                    p_edge=p_edge,
                    seed=initial_seed
                )

                graph_id = f"{parameter_group}_i{instance_idx:03d}_seed{actual_seed}"
                generation_parameters = (
                    f"n={n};p_edge={p_edge};initial_seed={initial_seed};"
                    f"actual_seed={actual_seed};attempts={attempts}"
                )

                graph_records.append(
                    make_graph_record(
                        graph=G,
                        graph_id=graph_id,
                        graph_family='Erdos-Renyi',
                        graph_model='G(n,p)',
                        graph_seed=actual_seed,
                        generation_parameters=generation_parameters,
                        n_parameter=n,
                        p_edge=p_edge,
                        instance_index=instance_idx,
                        parameter_group=parameter_group
                    )
                )

    # Planar grid benchmark family
    for instance_idx, (rows, cols) in enumerate(GRID_SHAPES):
        G = make_grid_graph(rows, cols)
        n = G.number_of_nodes()
        parameter_group = f"Grid_{rows}x{cols}_n{n}"
        graph_id = parameter_group
        generation_parameters = f"rows={rows};cols={cols};n={n}"

        graph_records.append(
            make_graph_record(
                graph=G,
                graph_id=graph_id,
                graph_family='Planar Grid',
                graph_model='grid_2d_graph',
                graph_seed='',
                generation_parameters=generation_parameters,
                n_parameter=n,
                grid_rows=rows,
                grid_cols=cols,
                instance_index=instance_idx,
                parameter_group=parameter_group
            )
        )

    return graph_records


# ──────────────────────────────────────────────────────────────────────────────
# Graph metrics
# ──────────────────────────────────────────────────────────────────────────────

def graph_metrics_dict(graph):
    n = graph.number_of_nodes()
    m = graph.number_of_edges()
    density = nx.density(graph)

    degrees = list(dict(graph.degree()).values())
    avg_deg = sum(degrees) / n if n > 0 else 0.0
    degree_variance = sum((d - avg_deg) ** 2 for d in degrees) / n if n > 0 else 0.0

    min_deg = min(degrees) if degrees else 0
    max_deg = max(degrees) if degrees else 0

    clustering_coefficient = nx.average_clustering(graph) if n > 0 else 0.0
    degeneracy = max(nx.core_number(graph).values()) if n > 0 else 0

    if n > 1 and nx.is_connected(graph):
        diameter = nx.diameter(graph)
        avg_shortest_path = nx.average_shortest_path_length(graph)
    else:
        diameter = float('inf')
        avg_shortest_path = float('inf')

    return {
        'nodes': n,
        'edges': m,
        'density': density,
        'avg_degree': avg_deg,
        'degree_variance': degree_variance,
        'min_degree': min_deg,
        'max_degree': max_deg,
        'clustering_coefficient': clustering_coefficient,
        'diameter': diameter,
        'avg_shortest_path': avg_shortest_path,
        'degeneracy': degeneracy,
    }


def fink_jacobson_bound(graph, k):
    """
    Theorem 2(i), Fink & Jacobson:
        gamma_k(G) >= k*n / (k + Delta).
    """
    n = graph.number_of_nodes()
    max_deg = max(dict(graph.degree()).values())
    return k * n / (k + max_deg)


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 1 — Standard Randomized
# ──────────────────────────────────────────────────────────────────────────────

def algorithm1(graph, k, rng=None):
    rng = rng or random
    p = compute_p(graph, k)

    A = {v for v in graph.nodes() if rng.random() < p}
    B = {
        v for v in graph.nodes()
        if v not in A and len(set(graph.neighbors(v)) & A) < k
    }

    return A | B, p


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 2 — Two-Stage Static Correction
# ──────────────────────────────────────────────────────────────────────────────

def algorithm2(graph, k, p1, rng=None):
    rng = rng or random
    p2 = compute_p(graph, k)

    A1 = {v for v in graph.nodes() if rng.random() < p1}
    A2 = {v for v in A1 if rng.random() < p2}

    B = {
        v for v in graph.nodes()
        if v not in A2 and len(set(graph.neighbors(v)) & A2) < k
    }

    return A2 | B, p1, p2


# ──────────────────────────────────────────────────────────────────────────────
# Algorithm 3 — Two-Stage Sequential Correction
# ──────────────────────────────────────────────────────────────────────────────

def algorithm3(graph, k, p1, rng=None):
    rng = rng or random
    p2 = compute_p(graph, k)

    A1 = {v for v in graph.nodes() if rng.random() < p1}
    A2 = {v for v in A1 if rng.random() < p2}

    for v in graph.nodes():
        if v not in A2 and len(set(graph.neighbors(v)) & A2) < k:
            A2.add(v)

    return A2, p1, p2


# ──────────────────────────────────────────────────────────────────────────────
# CSV configuration
# ──────────────────────────────────────────────────────────────────────────────

OUTPUT_DIR = 'csv_outputs'

RAW_RESULTS_CSV = os.path.join(OUTPUT_DIR, 'raw_simulation_results.csv')
SUMMARY_RESULTS_CSV = os.path.join(OUTPUT_DIR, 'summary_results.csv')
GROUPED_SUMMARY_RESULTS_CSV = os.path.join(OUTPUT_DIR, 'grouped_summary_results.csv')
TIMING_RESULTS_CSV = os.path.join(OUTPUT_DIR, 'timing_results.csv')
GRAPH_STRUCTURE_CSV = os.path.join(OUTPUT_DIR, 'graph_structure.csv')
GRAPH_NODES_CSV = os.path.join(OUTPUT_DIR, 'graph_nodes.csv')
GRAPH_EDGES_CSV = os.path.join(OUTPUT_DIR, 'graph_edges.csv')
GRAPH_CATALOG_CSV = os.path.join(OUTPUT_DIR, 'graph_catalog.csv')

CSV_FILES = [
    RAW_RESULTS_CSV,
    SUMMARY_RESULTS_CSV,
    GROUPED_SUMMARY_RESULTS_CSV,
    TIMING_RESULTS_CSV,
    GRAPH_STRUCTURE_CSV,
    GRAPH_NODES_CSV,
    GRAPH_EDGES_CSV,
    GRAPH_CATALOG_CSV,
]

META_FIELDNAMES = [
    'graph_id',
    'graph_family',
    'graph_model',
    'graph_seed',
    'generation_parameters',
    'n_parameter',
    'p_edge',
    'grid_rows',
    'grid_cols',
    'instance_index',
    'parameter_group',
]

GRAPH_METRIC_FIELDNAMES = [
    'nodes',
    'edges',
    'density',
    'avg_degree',
    'degree_variance',
    'min_degree',
    'max_degree',
    'clustering_coefficient',
    'diameter',
    'avg_shortest_path',
    'degeneracy',
]

RAW_FIELDNAMES = [
    *META_FIELDNAMES,
    *GRAPH_METRIC_FIELDNAMES,
    'k',
    'p1',
    'algorithm',
    'run',
    'run_seed',
    'p',
    'p2',
    'D_size',
    'run_time_seconds',
    'is_k_dominating',
    'D_nodes',
]

SUMMARY_FIELDNAMES = [
    *META_FIELDNAMES,
    *GRAPH_METRIC_FIELDNAMES,
    'k',
    'p1',
    'alg1_avg_D_size',
    'alg2_avg_D_size',
    'alg3_avg_D_size',
    'ilp_D_size',
    'fink_jacobson_bound',
]

GROUPED_SUMMARY_FIELDNAMES = [
    'graph_family',
    'graph_model',
    'parameter_group',
    'n_parameter',
    'p_edge',
    'grid_rows',
    'grid_cols',
    'num_graphs',
    'k',
    'p1',
    'alg1_mean_D_size',
    'alg1_std_D_size',
    'alg2_mean_D_size',
    'alg2_std_D_size',
    'alg3_mean_D_size',
    'alg3_std_D_size',
    'ilp_mean_D_size',
    'ilp_std_D_size',
    'fink_jacobson_bound_mean',
    'density_mean',
    'avg_degree_mean',
    'degree_variance_mean',
    'min_degree_mean',
    'max_degree_mean',
    'clustering_coefficient_mean',
    'diameter_mean',
    'avg_shortest_path_mean',
    'degeneracy_mean',
]

TIMING_FIELDNAMES = [
    *META_FIELDNAMES,
    *GRAPH_METRIC_FIELDNAMES,
    'algorithm_code',
    'algorithm',
    'k',
    'avg_time_seconds',
]

GRAPH_STRUCTURE_FIELDNAMES = [
    *META_FIELDNAMES,
    *GRAPH_METRIC_FIELDNAMES,
]

GRAPH_NODES_FIELDNAMES = [
    *META_FIELDNAMES,
    *GRAPH_METRIC_FIELDNAMES,
    'node',
    'degree',
]

GRAPH_EDGES_FIELDNAMES = [
    *META_FIELDNAMES,
    *GRAPH_METRIC_FIELDNAMES,
    'u',
    'v',
]

# Lightweight reproducibility index: just what is needed to regenerate &
# identify each graph (one row per graph).
GRAPH_CATALOG_FIELDNAMES = [
    'graph_id',
    'graph_family',
    'graph_model',
    'parameter_group',
    'n_parameter',
    'p_edge',
    'grid_rows',
    'grid_cols',
    'instance_index',
    'graph_seed',
    'generation_parameters',
    'nodes',
    'edges',
    'density',
    'avg_degree',
    'degree_variance',
]


def reset_csv_outputs():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    for path in CSV_FILES:
        if os.path.exists(path):
            os.remove(path)


def append_rows_to_csv(path, rows, fieldnames):
    if not rows:
        return

    os.makedirs(os.path.dirname(path), exist_ok=True)
    write_header = not os.path.exists(path) or os.path.getsize(path) == 0

    with open(path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)

        if write_header:
            writer.writeheader()

        writer.writerows(rows)


def graph_meta(record):
    return {key: record[key] for key in META_FIELDNAMES}


def save_graph_dataset_csv(graph_records):
    structure_rows, node_rows, edge_rows = [], [], []

    for record in graph_records:
        graph = record['graph']
        meta = graph_meta(record)
        metrics = graph_metrics_dict(graph)

        structure_rows.append({**meta, **metrics})

        if SAVE_GRAPH_NODES_AND_EDGES:
            for node, degree in graph.degree():
                node_rows.append({**meta, **metrics, 'node': node, 'degree': degree})

            for u, v in graph.edges():
                edge_rows.append({**meta, **metrics, 'u': u, 'v': v})

    append_rows_to_csv(GRAPH_STRUCTURE_CSV, structure_rows, GRAPH_STRUCTURE_FIELDNAMES)

    if SAVE_GRAPH_NODES_AND_EDGES:
        append_rows_to_csv(GRAPH_NODES_CSV, node_rows, GRAPH_NODES_FIELDNAMES)
        append_rows_to_csv(GRAPH_EDGES_CSV, edge_rows, GRAPH_EDGES_FIELDNAMES)


def save_graph_catalog_csv(graph_records):
    """
    Write a small reproducibility index: one row per graph with the seed and
    parameters needed to regenerate and identify it later.
    """
    rows = []
    for record in graph_records:
        metrics = graph_metrics_dict(record['graph'])
        rows.append({
            'graph_id': record['graph_id'],
            'graph_family': record['graph_family'],
            'graph_model': record['graph_model'],
            'parameter_group': record['parameter_group'],
            'n_parameter': record['n_parameter'],
            'p_edge': record['p_edge'],
            'grid_rows': record['grid_rows'],
            'grid_cols': record['grid_cols'],
            'instance_index': record['instance_index'],
            'graph_seed': record['graph_seed'],
            'generation_parameters': record['generation_parameters'],
            'nodes': metrics['nodes'],
            'edges': metrics['edges'],
            'density': metrics['density'],
            'avg_degree': metrics['avg_degree'],
            'degree_variance': metrics['degree_variance'],
        })
    append_rows_to_csv(GRAPH_CATALOG_CSV, rows, GRAPH_CATALOG_FIELDNAMES)


def save_timing_csv(times, record):
    labels = {
        'Alg1': 'Algorithm 1 - Standard Randomized',
        'Alg2': 'Algorithm 2 - Two-Stage Static',
        'Alg3': 'Algorithm 3 - Two-Stage Sequential',
        'ILP':  'ILP - Exact Optimum',
    }

    graph = record['graph']
    meta = graph_meta(record)
    metrics = graph_metrics_dict(graph)

    rows = []
    for alg in ['Alg1', 'Alg2', 'Alg3', 'ILP']:
        for k in K_VALUES:
            rows.append({
                **meta,
                **metrics,
                'algorithm_code': alg,
                'algorithm': labels[alg],
                'k': k,
                'avg_time_seconds': times[alg][k],
            })

    append_rows_to_csv(TIMING_RESULTS_CSV, rows, TIMING_FIELDNAMES)


# ──────────────────────────────────────────────────────────────────────────────
# Grouped summary
# ──────────────────────────────────────────────────────────────────────────────

def mean_value(values):
    return statistics.mean(values) if values else ''


def std_value(values):
    return statistics.pstdev(values) if len(values) > 1 else 0.0


def save_grouped_summary_csv(summary_rows):
    """
    Aggregate graph-level summaries by graph family and generation parameters.
    """
    groups = defaultdict(list)

    for row in summary_rows:
        key = (
            row['graph_family'],
            row['graph_model'],
            row['parameter_group'],
            row['n_parameter'],
            row['p_edge'],
            row['grid_rows'],
            row['grid_cols'],
            row['k'],
            row['p1'],
        )
        groups[key].append(row)

    grouped_rows = []

    for key, rows in groups.items():
        (
            graph_family,
            graph_model,
            parameter_group,
            n_parameter,
            p_edge,
            grid_rows,
            grid_cols,
            k,
            p1,
        ) = key

        unique_graphs = {row['graph_id'] for row in rows}

        grouped_rows.append({
            'graph_family': graph_family,
            'graph_model': graph_model,
            'parameter_group': parameter_group,
            'n_parameter': n_parameter,
            'p_edge': p_edge,
            'grid_rows': grid_rows,
            'grid_cols': grid_cols,
            'num_graphs': len(unique_graphs),
            'k': k,
            'p1': p1,

            'alg1_mean_D_size': mean_value([row['alg1_avg_D_size'] for row in rows]),
            'alg1_std_D_size': std_value([row['alg1_avg_D_size'] for row in rows]),
            'alg2_mean_D_size': mean_value([row['alg2_avg_D_size'] for row in rows]),
            'alg2_std_D_size': std_value([row['alg2_avg_D_size'] for row in rows]),
            'alg3_mean_D_size': mean_value([row['alg3_avg_D_size'] for row in rows]),
            'alg3_std_D_size': std_value([row['alg3_avg_D_size'] for row in rows]),

            'ilp_mean_D_size': mean_value([row['ilp_D_size'] for row in rows]),
            'ilp_std_D_size': std_value([row['ilp_D_size'] for row in rows]),

            'fink_jacobson_bound_mean': mean_value([row['fink_jacobson_bound'] for row in rows]),

            'density_mean': mean_value([row['density'] for row in rows]),
            'avg_degree_mean': mean_value([row['avg_degree'] for row in rows]),
            'degree_variance_mean': mean_value([row['degree_variance'] for row in rows]),
            'min_degree_mean': mean_value([row['min_degree'] for row in rows]),
            'max_degree_mean': mean_value([row['max_degree'] for row in rows]),
            'clustering_coefficient_mean': mean_value([row['clustering_coefficient'] for row in rows]),
            'diameter_mean': mean_value([row['diameter'] for row in rows]),
            'avg_shortest_path_mean': mean_value([row['avg_shortest_path'] for row in rows]),
            'degeneracy_mean': mean_value([row['degeneracy'] for row in rows]),
        })

    append_rows_to_csv(
        GROUPED_SUMMARY_RESULTS_CSV,
        grouped_rows,
        GROUPED_SUMMARY_FIELDNAMES
    )


# ──────────────────────────────────────────────────────────────────────────────
# Core simulation
# ──────────────────────────────────────────────────────────────────────────────

def run_simulation(record):
    graph = record['graph']
    graph_id = record['graph_id']
    meta = graph_meta(record)
    graph_metrics = graph_metrics_dict(graph)

    raw_rows = []
    summary_rows = []

    times = {
        'Alg1': {k: 0.0 for k in K_VALUES},
        'Alg2': {k: 0.0 for k in K_VALUES},
        'Alg3': {k: 0.0 for k in K_VALUES},
        'ILP':  {k: 0.0 for k in K_VALUES},
    }

    if PLOT_INDIVIDUAL_SIMULATION_CURVES:
        fig, axes = plt.subplots(1, len(K_VALUES), figsize=(6 * len(K_VALUES), 5))
        if len(K_VALUES) == 1:
            axes = [axes]
        fig.suptitle(f'p1 Sweep — {graph_id} (averaged over {NUM_RUNS} runs)', fontsize=14)
    else:
        axes = [None] * len(K_VALUES)

    for ax, k in zip(axes, K_VALUES):
        sizes_alg1, sizes_alg2, sizes_alg3 = [], [], []

        print(f'\n{"="*80}')
        print(f'  {graph_id}  |  k={k}   (average of {NUM_RUNS} runs)')
        print(f'{"="*80}')
        print(f'  {"p1":<6} {"Alg1 |D|":<12} {"Alg2 |D|":<12} {"Alg3 |D|":<12}')
        print(f'  {"-"*42}')

        # Algorithm 1: no p1 dependency
        total_size, total_time = 0, 0.0

        for run_id in range(1, NUM_RUNS + 1):
            run_seed = MASTER_SEED + int(record['instance_index'] or 0) * 1_000_000 + k * 10_000 + run_id * 10 + 1
            rng = random.Random(run_seed)

            start = time.time()
            D1, p = algorithm1(graph, k, rng=rng)
            elapsed = time.time() - start

            total_time += elapsed
            total_size += len(D1)

            raw_rows.append({
                **meta,
                **graph_metrics,
                'k': k,
                'p1': '',
                'algorithm': 'Alg1',
                'run': run_id,
                'run_seed': run_seed,
                'p': p,
                'p2': '',
                'D_size': len(D1),
                'run_time_seconds': elapsed,
                'is_k_dominating': is_k_dominating(graph, D1, k),
                'D_nodes': nodes_to_string(D1),
            })

        alg1_avg = total_size / NUM_RUNS
        times['Alg1'][k] = total_time / NUM_RUNS
        fj = fink_jacobson_bound(graph, k)

        # ILP: exact minimum k-dominating set (deterministic — one solve, no p1)
        start = time.time()
        D_ilp = ilp_kdominating_set(graph, k)
        ilp_elapsed = time.time() - start
        ilp_size = len(D_ilp)
        times['ILP'][k] = ilp_elapsed

        raw_rows.append({
            **meta,
            **graph_metrics,
            'k': k,
            'p1': '',
            'algorithm': 'ILP',
            'run': 1,
            'run_seed': '',
            'p': '',
            'p2': '',
            'D_size': ilp_size,
            'run_time_seconds': ilp_elapsed,
            'is_k_dominating': is_k_dominating(graph, D_ilp, k),
            'D_nodes': nodes_to_string(D_ilp),
        })

        print(f'  ILP (exact optimum): |D| = {ilp_size}')

        sum_t2, sum_t3, calls = 0.0, 0.0, 0

        for p1 in P1_VALUES:
            tot2, tot3 = 0, 0

            for run_id in range(1, NUM_RUNS + 1):
                p1_code = int(round(p1 * 10))

                run_seed2 = MASTER_SEED + int(record['instance_index'] or 0) * 1_000_000 + k * 10_000 + p1_code * 1_000 + run_id * 10 + 2
                rng2 = random.Random(run_seed2)

                start = time.time()
                D2, _, p2 = algorithm2(graph, k, p1, rng=rng2)
                elapsed2 = time.time() - start
                sum_t2 += elapsed2

                run_seed3 = MASTER_SEED + int(record['instance_index'] or 0) * 1_000_000 + k * 10_000 + p1_code * 1_000 + run_id * 10 + 3
                rng3 = random.Random(run_seed3)

                start = time.time()
                D3, _, p2_3 = algorithm3(graph, k, p1, rng=rng3)
                elapsed3 = time.time() - start
                sum_t3 += elapsed3

                raw_rows.append({
                    **meta,
                    **graph_metrics,
                    'k': k,
                    'p1': p1,
                    'algorithm': 'Alg2',
                    'run': run_id,
                    'run_seed': run_seed2,
                    'p': '',
                    'p2': p2,
                    'D_size': len(D2),
                    'run_time_seconds': elapsed2,
                    'is_k_dominating': is_k_dominating(graph, D2, k),
                    'D_nodes': nodes_to_string(D2),
                })

                raw_rows.append({
                    **meta,
                    **graph_metrics,
                    'k': k,
                    'p1': p1,
                    'algorithm': 'Alg3',
                    'run': run_id,
                    'run_seed': run_seed3,
                    'p': '',
                    'p2': p2_3,
                    'D_size': len(D3),
                    'run_time_seconds': elapsed3,
                    'is_k_dominating': is_k_dominating(graph, D3, k),
                    'D_nodes': nodes_to_string(D3),
                })

                tot2 += len(D2)
                tot3 += len(D3)
                calls += 1

            avg2 = tot2 / NUM_RUNS
            avg3 = tot3 / NUM_RUNS

            sizes_alg1.append(alg1_avg)
            sizes_alg2.append(avg2)
            sizes_alg3.append(avg3)

            summary_row = {
                **meta,
                **graph_metrics,
                'k': k,
                'p1': p1,
                'alg1_avg_D_size': alg1_avg,
                'alg2_avg_D_size': avg2,
                'alg3_avg_D_size': avg3,
                'ilp_D_size': ilp_size,
                'fink_jacobson_bound': fj,
            }
            summary_rows.append(summary_row)

            print(f'  {p1:<6} {alg1_avg:<12.2f} {avg2:<12.2f} {avg3:<12.2f}')

        times['Alg2'][k] = sum_t2 / calls if calls else 0.0
        times['Alg3'][k] = sum_t3 / calls if calls else 0.0

        if PLOT_INDIVIDUAL_SIMULATION_CURVES and ax is not None:
            ax.plot(P1_VALUES, sizes_alg1, 'o--', label='Alg 1 (Standard)', color='steelblue')
            ax.plot(P1_VALUES, sizes_alg2, 's-', label='Alg 2 (Static)', color='darkorange')
            ax.plot(P1_VALUES, sizes_alg3, '^-', label='Alg 3 (Sequential)', color='green')
            ax.axhline(fj, color='red', linestyle=':', linewidth=2, label=f'F-J bound = {fj:.1f}')
            ax.set_title(f'k={k}', fontsize=11, fontweight='bold')
            ax.set_xlabel('p1')
            ax.set_ylabel('|D|')
            ax.set_xticks(P1_VALUES)
            ax.tick_params(axis='x', labelsize=8)
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)

    if PLOT_INDIVIDUAL_SIMULATION_CURVES:
        plt.tight_layout()
        plt.show()

    append_rows_to_csv(RAW_RESULTS_CSV, raw_rows, RAW_FIELDNAMES)
    append_rows_to_csv(SUMMARY_RESULTS_CSV, summary_rows, SUMMARY_FIELDNAMES)

    return times, summary_rows


def print_timing_table(times, graph_id):
    labels = {
        'Alg1': 'Algorithm 1 - Standard Randomized',
        'Alg2': 'Algorithm 2 - Two-Stage Static',
        'Alg3': 'Algorithm 3 - Two-Stage Sequential',
        'ILP':  'ILP - Exact Optimum',
    }

    print(f'\n{"="*80}')
    print(f'  Timing — {graph_id}  (avg seconds per run)')
    print(f'{"="*80}')

    header = (
        f'  {"Algorithm":<38} '
        + ' '.join(f'{"k="+str(k):>8}' for k in K_VALUES)
        + f'{"Mean":>10}'
    )
    print(header)
    print(f'  {"-"*76}')

    for alg in ['Alg1', 'Alg2', 'Alg3', 'ILP']:
        vals = [times[alg][k] for k in K_VALUES]
        mean = sum(vals) / len(vals)
        print(
            f'  {labels[alg]:<38} '
            + ' '.join(f'{v:>8.5f}' for v in vals)
            + f'{mean:>10.5f}'
        )

    print(f'{"="*80}')


def print_graph_info(record):
    graph = record['graph']
    metrics = graph_metrics_dict(graph)

    print(f'\n  {record["graph_id"]}')
    print(f'    Family                   : {record["graph_family"]}')
    print(f'    Model                    : {record["graph_model"]}')
    print(f'    Parameters               : {record["generation_parameters"]}')
    print(f'    Nodes                    : {metrics["nodes"]}')
    print(f'    Edges                    : {metrics["edges"]}')
    print(f'    Density                  : {metrics["density"]:.4f}')
    print(f'    Avg degree               : {metrics["avg_degree"]:.2f}')
    print(f'    Degree variance          : {metrics["degree_variance"]:.4f}')
    print(f'    Min degree               : {metrics["min_degree"]}')
    print(f'    Max degree               : {metrics["max_degree"]}')
    print(f'    Clustering coefficient   : {metrics["clustering_coefficient"]:.4f}')
    print(f'    Diameter                 : {metrics["diameter"]}')
    print(f'    Avg shortest path length : {metrics["avg_shortest_path"]:.4f}')
    print(f'    Degeneracy               : {metrics["degeneracy"]}')


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    reset_csv_outputs()

    graph_records = build_benchmark_graphs()

    print(f'\n{"="*80}')
    print('  Graph benchmark structure')
    print(f'{"="*80}')
    print(f'  Total benchmark graphs: {len(graph_records)}')

    # Print only a few examples to avoid flooding the console.
    for record in graph_records[:10]:
        print_graph_info(record)

    save_graph_dataset_csv(graph_records)
    save_graph_catalog_csv(graph_records)
    print(f'  Graph catalog (seeds) saved to: {GRAPH_CATALOG_CSV}')

    if PLOT_ER_GRAPH_IMAGES:
        er_examples = [r for r in graph_records if r['graph_family'] == 'Erdos-Renyi'][:4]
        fig, axes = plt.subplots(1, len(er_examples), figsize=(6 * len(er_examples), 6))
        if len(er_examples) == 1:
            axes = [axes]
        fig.suptitle('Example Erdős-Rényi graphs', fontsize=14)

        for ax, record in zip(axes, er_examples):
            graph = record['graph']
            nx.draw(
                graph,
                nx.spring_layout(graph, seed=42),
                ax=ax,
                node_color='lightblue',
                with_labels=True,
                node_size=200,
                font_size=6
            )
            ax.set_title(record['graph_id'])

        plt.tight_layout()
        plt.show()

    all_summary_rows = []

    for idx, record in enumerate(graph_records, start=1):
        print(f'\n\nRunning graph {idx}/{len(graph_records)}: {record["graph_id"]}')

        times, summary_rows = run_simulation(record)
        all_summary_rows.extend(summary_rows)

        print_timing_table(times, record['graph_id'])
        save_timing_csv(times, record)

    save_grouped_summary_csv(all_summary_rows)

    print(f'\nCSV files saved in: {OUTPUT_DIR}')
    print(f'Grouped benchmark summary saved to: {GROUPED_SUMMARY_RESULTS_CSV}')
