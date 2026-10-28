import math
import random
import numpy as np
import pandas as pd
import networkx as nx

from itertools import combinations
from pathlib import Path


# ============================================================
# CONFIGURATION
# ============================================================

OUTPUT_FILE = "graph_generation_parameter_space.xlsx"

# Graph sizes to explore
N_VALUES = [50]

# Number of independent graphs for every parameter combination
REPLICATES = 5

# Base random seed
BASE_SEED = 42

# For expensive metrics, only calculate them below this size
EXPENSIVE_METRIC_LIMIT = 500


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def safe_float(value):
    """Convert numpy values to normal Python floats."""
    if value is None:
        return None

    try:
        value = float(value)

        if math.isnan(value) or math.isinf(value):
            return None

        return value

    except Exception:
        return None


def graph_statistics(G):
    """
    Calculate structural statistics for a generated graph.
    """

    n = G.number_of_nodes()
    m = G.number_of_edges()

    if n == 0:
        return {
            "nodes": 0,
            "edges": 0,
            "average_degree": 0,
            "density": 0,
            "degree_min": 0,
            "degree_max": 0,
            "degree_std": 0,
            "degree_variance": 0,
            "clustering": 0,
            "connected": False,
            "components": 0,
            "diameter": None,
            "average_shortest_path": None,
            "assortativity": None
        }

    degrees = np.array([d for _, d in G.degree()])

    connected = nx.is_connected(G) if n > 0 else False

    # Clustering
    clustering = nx.average_clustering(G)

    # Assortativity
    try:
        assortativity = safe_float(nx.degree_assortativity_coefficient(G))
    except Exception:
        assortativity = None

    # Expensive metrics
    diameter = None
    average_shortest_path = None

    if n <= EXPENSIVE_METRIC_LIMIT and connected:

        try:
            diameter = nx.diameter(G)
        except Exception:
            pass

        try:
            average_shortest_path = nx.average_shortest_path_length(G)
        except Exception:
            pass

    return {
        "nodes": n,
        "edges": m,
        "average_degree": safe_float(np.mean(degrees)),
        "density": safe_float(nx.density(G)),
        "degree_min": int(np.min(degrees)),
        "degree_max": int(np.max(degrees)),
        "degree_std": safe_float(np.std(degrees)),
        "degree_variance": safe_float(np.var(degrees)),
        "clustering": safe_float(clustering),
        "connected": connected,
        "components": nx.number_connected_components(G),
        "diameter": diameter,
        "average_shortest_path": average_shortest_path,
        "assortativity": assortativity
    }


# ============================================================
# GRAPH GENERATORS
# ============================================================

def generate_er(n, p, seed):
    """
    Erdős–Rényi G(n,p)
    """

    return nx.gnp_random_graph(
        n=n,
        p=p,
        seed=seed
    )


def generate_ba(n, m, seed):
    """
    Barabási–Albert preferential attachment.
    """

    if m >= n:
        return None

    return nx.barabasi_albert_graph(
        n=n,
        m=m,
        seed=seed
    )


def generate_ws(n, k, p, seed):
    """
    Watts–Strogatz small-world model.
    """

    if k >= n:
        return None

    if k < 2:
        return None

    if k % 2 != 0:
        return None

    return nx.watts_strogatz_graph(
        n=n,
        k=k,
        p=p,
        seed=seed
    )


def generate_random_geometric(n, radius, seed):
    """
    Random geometric graph.
    """

    return nx.random_geometric_graph(
        n=n,
        radius=radius,
        seed=seed
    )


def generate_random_regular(n, degree, seed):
    """
    Random d-regular graph.
    """

    if degree >= n:
        return None

    # nd must be even
    if (n * degree) % 2 != 0:
        return None

    return nx.random_regular_graph(
        d=degree,
        n=n,
        seed=seed
    )


def generate_powerlaw_cluster(n, m, p, seed):
    """
    Powerlaw Cluster Graph.
    """

    if m >= n:
        return None

    return nx.powerlaw_cluster_graph(
        n=n,
        m=m,
        p=p,
        seed=seed
    )


def generate_holme_kim(n, m, p, seed):
    """
    Holme-Kim style power-law graph.

    NetworkX's powerlaw_cluster_graph is used as the
    implementation of this family.
    """

    if m >= n:
        return None

    return nx.powerlaw_cluster_graph(
        n=n,
        m=m,
        p=p,
        seed=seed
    )


def generate_sbm(n, communities, p_in, p_out, seed):
    """
    Stochastic Block Model.

    Communities are approximately equal sized.
    """

    if communities < 2:
        return None

    sizes = [n // communities] * communities

    remainder = n % communities

    for i in range(remainder):
        sizes[i] += 1

    probabilities = []

    for i in range(communities):

        row = []

        for j in range(communities):

            if i == j:
                row.append(p_in)

            else:
                row.append(p_out)

        probabilities.append(row)

    return nx.stochastic_block_model(
        sizes,
        probabilities,
        seed=seed
    )


# ============================================================
# CONFIGURATION MODEL
# ============================================================

def generate_configuration(n, distribution, seed):

    rng = np.random.default_rng(seed)

    if distribution == "poisson":

        degrees = rng.poisson(
            lam=4,
            size=n
        )

        degrees = np.maximum(degrees, 1)

    elif distribution == "powerlaw":

        degrees = rng.zipf(
            a=2.5,
            size=n
        )

        degrees = np.clip(
            degrees,
            1,
            n - 1
        )

    elif distribution == "uniform":

        degrees = rng.integers(
            low=1,
            high=max(2, n // 5),
            size=n
        )

    elif distribution == "bimodal":

        degrees = []

        for _ in range(n):

            if rng.random() < 0.5:
                degrees.append(
                    rng.integers(1, 4)
                )
            else:
                degrees.append(
                    rng.integers(
                        max(4, n // 5),
                        max(5, n // 2)
                    )
                )

        degrees = np.array(degrees)

    else:
        return None

    # Degree sum must be even
    if np.sum(degrees) % 2 != 0:
        degrees[0] += 1

    degrees = np.minimum(
        degrees,
        n - 1
    )

    G = nx.configuration_model(
        degrees,
        seed=seed
    )

    # Remove self loops
    G.remove_edges_from(
        nx.selfloop_edges(G)
    )

    # Configuration model produces a MultiGraph
    G = nx.Graph(G)

    return G


# ============================================================
# MAIN EXPERIMENT GENERATOR
# ============================================================

def run_experiment():

    results = []

    graph_id = 0

    # --------------------------------------------------------
    # Loop over graph sizes
    # --------------------------------------------------------

    for n in N_VALUES:

        print(f"\n========== N = {n} ==========")

        # ====================================================
        # 1. ERDŐS–RÉNYI
        # ====================================================

        er_probabilities = [
            0.001,
            0.005,
            0.01,
            0.02,
            0.05,
            0.10,
            0.20,
            0.30,
            0.50,
            0.70,
            0.90
        ]

        for p in er_probabilities:

            for replicate in range(REPLICATES):

                seed = BASE_SEED + graph_id
                graph_id += 1

                G = generate_er(
                    n,
                    p,
                    seed
                )

                if G is None:
                    continue

                stats = graph_statistics(G)

                results.append({
                    "graph_id": graph_id,
                    "model": "Erdos-Renyi",
                    "n": n,
                    "replicate": replicate,
                    "seed": seed,

                    "p": p,

                    "m": None,
                    "k": None,
                    "m_parameter": None,

                    "p_long": None,
                    "p_in": None,
                    "p_out": None,

                    "radius": None,
                    "communities": None,
                    "degree_distribution": None,

                    **stats
                })

        # ====================================================
        # 2. BARABÁSI–ALBERT
        # ====================================================

        ba_m_values = [
            1,
            2,
            3,
            4,
            5,
            8,
            10
        ]

        for m in ba_m_values:

            if m >= n:
                continue

            for replicate in range(REPLICATES):

                seed = BASE_SEED + graph_id
                graph_id += 1

                G = generate_ba(
                    n,
                    m,
                    seed
                )

                if G is None:
                    continue

                stats = graph_statistics(G)

                results.append({
                    "graph_id": graph_id,
                    "model": "Barabasi-Albert",
                    "n": n,
                    "replicate": replicate,
                    "seed": seed,

                    "p": None,

                    "m": m,
                    "k": None,
                    "m_parameter": m,

                    "p_long": None,
                    "p_in": None,
                    "p_out": None,

                    "radius": None,
                    "communities": None,
                    "degree_distribution": None,

                    **stats
                })

        # ====================================================
        # 3. WATTS–STROGATZ
        # ====================================================

        ws_k_values = [
            2,
            4,
            6,
            8,
            10,
            12
        ]

        ws_p_values = [
            0.0,
            0.01,
            0.05,
            0.10,
            0.25,
            0.50,
            0.75,
            1.0
        ]

        for k in ws_k_values:

            if k >= n or k % 2 != 0:
                continue

            for p in ws_p_values:

                for replicate in range(REPLICATES):

                    seed = BASE_SEED + graph_id
                    graph_id += 1

                    G = generate_ws(
                        n,
                        k,
                        p,
                        seed
                    )

                    if G is None:
                        continue

                    stats = graph_statistics(G)

                    results.append({
                        "graph_id": graph_id,
                        "model": "Watts-Strogatz",
                        "n": n,
                        "replicate": replicate,
                        "seed": seed,

                        "p": p,

                        "m": None,
                        "k": k,
                        "m_parameter": None,

                        "p_long": None,
                        "p_in": None,
                        "p_out": None,

                        "radius": None,
                        "communities": None,
                        "degree_distribution": None,

                        **stats
                    })

        # ====================================================
        # 4. RANDOM GEOMETRIC
        # ====================================================

        radius_values = [
            0.05,
            0.10,
            0.15,
            0.20,
            0.25,
            0.30,
            0.40,
            0.50,
            0.70
        ]

        for radius in radius_values:

            for replicate in range(REPLICATES):

                seed = BASE_SEED + graph_id
                graph_id += 1

                G = generate_random_geometric(
                    n,
                    radius,
                    seed
                )

                stats = graph_statistics(G)

                results.append({
                    "graph_id": graph_id,
                    "model": "Random Geometric",
                    "n": n,
                    "replicate": replicate,
                    "seed": seed,

                    "p": None,

                    "m": None,
                    "k": None,
                    "m_parameter": None,

                    "p_long": None,
                    "p_in": None,
                    "p_out": None,

                    "radius": radius,
                    "communities": None,
                    "degree_distribution": None,

                    **stats
                })

        # ====================================================
        # 5. RANDOM REGULAR
        # ====================================================

        regular_degrees = [
            2,
            3,
            4,
            5,
            6,
            8,
            10,
            15,
            20
        ]

        for degree in regular_degrees:

            if degree >= n:
                continue

            if (n * degree) % 2 != 0:
                continue

            for replicate in range(REPLICATES):

                seed = BASE_SEED + graph_id
                graph_id += 1

                G = generate_random_regular(
                    n,
                    degree,
                    seed
                )

                if G is None:
                    continue

                stats = graph_statistics(G)

                results.append({
                    "graph_id": graph_id,
                    "model": "Random Regular",
                    "n": n,
                    "replicate": replicate,
                    "seed": seed,

                    "p": None,

                    "m": None,
                    "k": degree,
                    "m_parameter": None,

                    "p_long": None,
                    "p_in": None,
                    "p_out": None,

                    "radius": None,
                    "communities": None,
                    "degree_distribution": None,

                    **stats
                })

        # ====================================================
        # 6. POWERLAW CLUSTER
        # ====================================================

        plc_m_values = [
            1,
            2,
            3,
            4,
            5
        ]

        plc_p_values = [
            0.0,
            0.1,
            0.25,
            0.5,
            0.75,
            1.0
        ]

        for m in plc_m_values:

            if m >= n:
                continue

            for p in plc_p_values:

                for replicate in range(REPLICATES):

                    seed = BASE_SEED + graph_id
                    graph_id += 1

                    G = generate_powerlaw_cluster(
                        n,
                        m,
                        p,
                        seed
                    )

                    if G is None:
                        continue

                    stats = graph_statistics(G)

                    results.append({
                        "graph_id": graph_id,
                        "model": "Powerlaw Cluster",
                        "n": n,
                        "replicate": replicate,
                        "seed": seed,

                        "p": p,

                        "m": m,
                        "k": None,
                        "m_parameter": m,

                        "p_long": None,
                        "p_in": None,
                        "p_out": None,

                        "radius": None,
                        "communities": None,
                        "degree_distribution": None,

                        **stats
                    })

        # ====================================================
        # 7. STOCHASTIC BLOCK MODEL
        # ====================================================

        community_values = [
            2,
            3,
            4,
            5,
            10
        ]

        p_in_values = [
            0.05,
            0.10,
            0.20,
            0.40,
            0.60,
            0.80
        ]

        p_out_values = [
            0.001,
            0.005,
            0.01,
            0.02,
            0.05,
            0.10,
            0.20
        ]

        for communities in community_values:

            if communities > n:
                continue

            for p_in in p_in_values:

                for p_out in p_out_values:

                    for replicate in range(REPLICATES):

                        seed = BASE_SEED + graph_id
                        graph_id += 1

                        G = generate_sbm(
                            n,
                            communities,
                            p_in,
                            p_out,
                            seed
                        )

                        if G is None:
                            continue

                        stats = graph_statistics(G)

                        results.append({
                            "graph_id": graph_id,
                            "model": "Stochastic Block Model",
                            "n": n,
                            "replicate": replicate,
                            "seed": seed,

                            "p": None,

                            "m": None,
                            "k": None,
                            "m_parameter": None,

                            "p_long": None,
                            "p_in": p_in,
                            "p_out": p_out,

                            "radius": None,
                            "communities": communities,
                            "degree_distribution": None,

                            **stats
                        })

        # ====================================================
        # 8. CONFIGURATION MODEL
        # ====================================================

        distributions = [
            "poisson",
            "powerlaw",
            "uniform",
            "bimodal"
        ]

        for distribution in distributions:

            for replicate in range(REPLICATES):

                seed = BASE_SEED + graph_id
                graph_id += 1

                G = generate_configuration(
                    n,
                    distribution,
                    seed
                )

                if G is None:
                    continue

                stats = graph_statistics(G)

                results.append({
                    "graph_id": graph_id,
                    "model": "Configuration Model",
                    "n": n,
                    "replicate": replicate,
                    "seed": seed,

                    "p": None,

                    "m": None,
                    "k": None,
                    "m_parameter": None,

                    "p_long": None,
                    "p_in": None,
                    "p_out": None,

                    "radius": None,
                    "communities": None,
                    "degree_distribution": distribution,

                    **stats
                })

    # ========================================================
    # CREATE DATAFRAME
    # ========================================================

    df = pd.DataFrame(results)

    # Put important columns first
    first_columns = [
        "graph_id",
        "model",
        "n",
        "replicate",
        "seed",

        "nodes",
        "edges",
        "average_degree",
        "density",

        "degree_min",
        "degree_max",
        "degree_std",
        "degree_variance",

        "clustering",
        "connected",
        "components",
        "diameter",
        "average_shortest_path",
        "assortativity",

        "p",
        "m",
        "k",
        "m_parameter",

        "p_in",
        "p_out",

        "radius",
        "communities",
        "degree_distribution"
    ]

    df = df[
        [c for c in first_columns if c in df.columns]
    ]

    # ========================================================
    # SUMMARY BY MODEL
    # ========================================================

    summary = (
        df
        .groupby(["model", "n"])
        .agg(
            number_of_graphs=("graph_id", "count"),

            mean_edges=("edges", "mean"),
            min_edges=("edges", "min"),
            max_edges=("edges", "max"),

            mean_average_degree=("average_degree", "mean"),

            mean_density=("density", "mean"),

            mean_degree_std=("degree_std", "mean"),

            mean_clustering=("clustering", "mean"),

            connected_fraction=("connected", "mean"),

            mean_components=("components", "mean")
        )
        .reset_index()
    )

    # ========================================================
    # PARAMETER SUMMARY
    # ========================================================

    parameter_summary = (
        df
        .groupby(["model"])
        .agg(
            graphs_generated=("graph_id", "count"),

            n_min=("n", "min"),
            n_max=("n", "max"),

            average_degree_min=("average_degree", "min"),
            average_degree_max=("average_degree", "max"),

            density_min=("density", "min"),
            density_max=("density", "max"),

            clustering_min=("clustering", "min"),
            clustering_max=("clustering", "max"),

            degree_std_min=("degree_std", "min"),
            degree_std_max=("degree_std", "max")
        )
        .reset_index()
    )

    # ========================================================
    # WRITE EXCEL
    # ========================================================

    with pd.ExcelWriter(
        OUTPUT_FILE,
        engine="openpyxl"
    ) as writer:

        df.to_excel(
            writer,
            sheet_name="All Graphs",
            index=False
        )

        summary.to_excel(
            writer,
            sheet_name="Model Summary",
            index=False
        )

        parameter_summary.to_excel(
            writer,
            sheet_name="Parameter Summary",
            index=False
        )

    print("\n======================================")
    print("EXPERIMENT COMPLETE")
    print("======================================")
    print(f"Graphs generated: {len(df)}")
    print(f"Excel file: {OUTPUT_FILE}")


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":
    run_experiment() 