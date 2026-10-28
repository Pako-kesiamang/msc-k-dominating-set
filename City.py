import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import random
import time


# ============================================================
# SETTINGS
# ============================================================

# Approximate bounding boxes
# (north, south, east, west)

CITIES = {
    "Johannesburg": {
        "north": -25.65,
        "south": -26.35,
        "east": 28.25,
        "west": 27.75
    },

    "Cape Town": {
        "north": -33.40,
        "south": -34.10,
        "east": 18.75,
        "west": 18.25
    }
}

NETWORK_TYPE = "drive"

# Number of samples used for shortest-path estimation
N_SAMPLES = 100

random.seed(42)
np.random.seed(42)


# ============================================================
# OSMNX VERSION
# ============================================================

print("=" * 70)
print("OSMnx version:", ox.__version__)
print("=" * 70)


# ============================================================
# LOAD GRAPH USING BOUNDING BOX
# ============================================================

def load_city_graph(city_name, bounds):

    print("\n" + "=" * 70)
    print(f"LOADING {city_name}")
    print("=" * 70)

    start_time = time.time()

    # OSMnx expects bbox as:
    # (left, bottom, right, top)
    bbox = (
        bounds["west"],
        bounds["south"],
        bounds["east"],
        bounds["north"]
    )

    print("Downloading road network...")

    G = ox.graph.graph_from_bbox(
        bbox=bbox,
        network_type=NETWORK_TYPE
    )

    print("Original graph:")
    print(f"Nodes: {G.number_of_nodes():,}")
    print(f"Edges: {G.number_of_edges():,}")

    # --------------------------------------------------------
    # Convert to undirected
    # --------------------------------------------------------

    G = ox.convert.to_undirected(G)

    # --------------------------------------------------------
    # Convert MultiGraph to simple Graph
    # --------------------------------------------------------

    H = nx.Graph()

    H.add_nodes_from(G.nodes())

    for u, v, data in G.edges(data=True):

        if u == v:
            continue

        length = data.get("length", 1)

        if H.has_edge(u, v):

            # Keep shortest edge
            if length < H[u][v]["length"]:
                H[u][v]["length"] = length

        else:

            H.add_edge(
                u,
                v,
                length=length
            )

    elapsed = time.time() - start_time

    print("\nSimple undirected graph:")
    print(f"Nodes: {H.number_of_nodes():,}")
    print(f"Edges: {H.number_of_edges():,}")
    print(f"Loading time: {elapsed:.2f} seconds")

    return H


# ============================================================
# DEGREE DISTRIBUTION
# ============================================================

def calculate_degree_distribution(G):

    degrees = [
        degree
        for node, degree in G.degree()
    ]

    unique_degrees, counts = np.unique(
        degrees,
        return_counts=True
    )

    distribution = pd.DataFrame({

        "degree": unique_degrees,

        "number_of_vertices": counts
    })

    distribution["proportion"] = (
        distribution["number_of_vertices"]
        / len(degrees)
    )

    return distribution


# ============================================================
# BASIC PARAMETERS
# ============================================================

def calculate_basic_metrics(G):

    n = G.number_of_nodes()
    m = G.number_of_edges()

    degrees = [
        degree
        for node, degree in G.degree()
    ]

    # --------------------------------------------------------
    # 1. Number of vertices
    # --------------------------------------------------------

    average_degree = (
        sum(degrees) / n
    )

    # --------------------------------------------------------
    # 2. Minimum / maximum degree
    # --------------------------------------------------------

    minimum_degree = min(degrees)
    maximum_degree = max(degrees)

    # --------------------------------------------------------
    # 3. Density
    # --------------------------------------------------------

    density = nx.density(G)

    # --------------------------------------------------------
    # 4. Connectedness
    # --------------------------------------------------------

    connected = nx.is_connected(G)

    # --------------------------------------------------------
    # 5. Components
    # --------------------------------------------------------

    components = list(
        nx.connected_components(G)
    )

    number_components = len(components)

    component_sizes = sorted(
        [len(c) for c in components],
        reverse=True
    )

    largest_component_size = (
        component_sizes[0]
    )

    # --------------------------------------------------------
    # 6. Clustering coefficient
    # --------------------------------------------------------

    print("Calculating clustering coefficient...")

    clustering = nx.average_clustering(G)

    # --------------------------------------------------------
    # 7. Planarity
    # --------------------------------------------------------

    print("Checking planarity...")

    planar, embedding = nx.check_planarity(G)

    # --------------------------------------------------------
    # 8. Edges / vertex
    # --------------------------------------------------------

    edges_per_vertex = m / n

    # --------------------------------------------------------
    # 9. Planar bound
    # --------------------------------------------------------

    if n >= 3:

        planar_edge_bound = (
            3 * n - 6
        )

        planar_bound_ratio = (
            m / planar_edge_bound
        )

    else:

        planar_edge_bound = None
        planar_bound_ratio = None

    # --------------------------------------------------------
    # Store
    # --------------------------------------------------------

    metrics = {

        "n": n,

        "m": m,

        "average_degree": average_degree,

        "minimum_degree": minimum_degree,

        "maximum_degree": maximum_degree,

        "density": density,

        "connected": connected,

        "number_components": number_components,

        "largest_component_size":
            largest_component_size,

        "component_sizes":
            component_sizes,

        "clustering_coefficient":
            clustering,

        "planar":
            planar,

        "edges_per_vertex":
            edges_per_vertex,

        "planar_edge_bound":
            planar_edge_bound,

        "planar_bound_ratio":
            planar_bound_ratio
    }

    return metrics


# ============================================================
# SHORTEST PATH STATISTICS
# ============================================================

def get_largest_component(G):

    if nx.is_connected(G):

        return G

    largest_nodes = max(
        nx.connected_components(G),
        key=len
    )

    return G.subgraph(
        largest_nodes
    ).copy()


# ============================================================
# APPROXIMATE AVERAGE SHORTEST PATH
# ============================================================

def approximate_average_shortest_path(
    G,
    samples=100
):

    G = get_largest_component(G)

    nodes = list(G.nodes())

    sample_nodes = random.sample(
        nodes,
        min(samples, len(nodes))
    )

    print(
        f"Estimating average shortest-path "
        f"length using {len(sample_nodes)} sources..."
    )

    total_distance = 0
    total_pairs = 0

    start_time = time.time()

    for i, source in enumerate(sample_nodes):

        if (i + 1) % 10 == 0:

            print(
                f"Processed "
                f"{i + 1}/{len(sample_nodes)} sources"
            )

        distances = (
            nx.single_source_shortest_path_length(
                G,
                source
            )
        )

        for target, distance in distances.items():

            if target != source:

                total_distance += distance
                total_pairs += 1

    average = (
        total_distance / total_pairs
    )

    elapsed = time.time() - start_time

    print(
        f"Average shortest-path length: "
        f"{average:.4f}"
    )

    print(
        f"Calculation time: "
        f"{elapsed:.2f} seconds"
    )

    return average


# ============================================================
# APPROXIMATE DIAMETER
# ============================================================

def approximate_diameter(G,samples=100):
    G = get_largest_component(G)
    nodes = list(G.nodes())
    sample_nodes = random.sample(nodes,min(samples, len(nodes)))
    print(f"Estimating diameter using "f"{len(sample_nodes)} sampled sources...")

    maximum_distance = 0

    start_time = time.time()

    for i, source in enumerate(sample_nodes):

        distances = (nx.single_source_shortest_path_length(G,source))

        local_max = max(distances.values())

        if local_max > maximum_distance:
            maximum_distance = local_max

        if (i + 1) % 10 == 0:

            print(f"Processed "f"{i + 1}/{len(sample_nodes)} sources")

    elapsed = time.time() - start_time

    print(
        f"Estimated diameter: "
        f"{maximum_distance}"
    )

    print(
        f"Calculation time: "
        f"{elapsed:.2f} seconds"
    )

    return maximum_distance


# ============================================================
# ANALYSE CITY
# ============================================================

def analyse_city(city_name, bounds):

    print("\n\n")
    print("#" * 80)
    print(f"# {city_name}")
    print("#" * 80)

    total_start = time.time()

    # Load
    G = load_city_graph(
        city_name,
        bounds
    )

    # Basic metrics
    print("\nCalculating basic graph parameters...")

    metrics = calculate_basic_metrics(G)

    # Degree distribution
    degree_distribution = (
        calculate_degree_distribution(G)
    )

    # Shortest path statistics
    print("\nShortest-path analysis...")

    metrics["average_shortest_path"] = (
        approximate_average_shortest_path(
            G,
            N_SAMPLES
        )
    )

    metrics["estimated_diameter"] = (
        approximate_diameter(
            G,
            N_SAMPLES
        )
    )

    # Runtime
    metrics["analysis_time_seconds"] = (
        time.time() - total_start
    )

    return G, metrics, degree_distribution


# ============================================================
# RUN ANALYSIS
# ============================================================

city_results = {}

for city_name, bounds in CITIES.items():
    G, metrics, distribution = (analyse_city(city_name,bounds))

    city_results[city_name] = {

        "graph": G,

        "metrics": metrics,

        "degree_distribution":
            distribution
    }


# ============================================================
# SUMMARY
# ============================================================

print("\n\n")
print("=" * 100)
print("CITY GRAPH PARAMETERS")
print("=" * 100)

summary = []

for city_name, result in city_results.items():

    metrics = result["metrics"]

    print("\n")
    print("-" * 80)
    print(city_name)
    print("-" * 80)

    print(
        f"n (vertices): "
        f"{metrics['n']:,}"
    )

    print(
        f"m (edges): "
        f"{metrics['m']:,}"
    )

    print(
        f"Average degree: "
        f"{metrics['average_degree']:.4f}"
    )

    print(
        f"Minimum degree: "
        f"{metrics['minimum_degree']}"
    )

    print(
        f"Maximum degree: "
        f"{metrics['maximum_degree']}"
    )

    print(
        f"Density: "
        f"{metrics['density']:.10f}"
    )

    print(
        f"Connected: "
        f"{metrics['connected']}"
    )

    print(
        f"Number of components: "
        f"{metrics['number_components']:,}"
    )

    print(
        f"Largest component: "
        f"{metrics['largest_component_size']:,}"
    )

    print(
        f"Clustering coefficient: "
        f"{metrics['clustering_coefficient']:.6f}"
    )

    print(
        f"Planar: "
        f"{metrics['planar']}"
    )

    print(
        f"Edges per vertex: "
        f"{metrics['edges_per_vertex']:.4f}"
    )

    print(
        f"Estimated diameter: "
        f"{metrics['estimated_diameter']}"
    )

    print(
        f"Average shortest path: "
        f"{metrics['average_shortest_path']:.4f}"
    )

    summary.append({

        "city":
            city_name,

        "n":
            metrics["n"],

        "m":
            metrics["m"],

        "average_degree":
            metrics["average_degree"],

        "minimum_degree":
            metrics["minimum_degree"],

        "maximum_degree":
            metrics["maximum_degree"],

        "density":
            metrics["density"],

        "connected":
            metrics["connected"],

        "number_components":
            metrics["number_components"],

        "largest_component":
            metrics["largest_component_size"],

        "clustering_coefficient":
            metrics["clustering_coefficient"],

        "planar":
            metrics["planar"],

        "estimated_diameter":
            metrics["estimated_diameter"],

        "average_shortest_path":
            metrics["average_shortest_path"],

        "edges_per_vertex":
            metrics["edges_per_vertex"]
    })


# ============================================================
# DATAFRAME
# ============================================================

summary_df = pd.DataFrame(summary)

print("\n")
print("=" * 100)
print("SUMMARY TABLE")
print("=" * 100)

print(
    summary_df.to_string(
        index=False
    )
)


# ============================================================
# SAVE SUMMARY
# ============================================================

summary_df.to_csv(
    "city_graph_parameters.csv",
    index=False
)

print(
    "\nSaved: city_graph_parameters.csv"
)


# ============================================================
# SAVE DEGREE DISTRIBUTIONS
# ============================================================

for city_name, result in city_results.items():

    filename = (
        city_name
        .replace(" ", "_")
        .lower()
        + "_degree_distribution.csv"
    )

    result[
        "degree_distribution"
    ].to_csv(
        filename,
        index=False
    )

    print(
        f"Saved: {filename}"
    )


# ============================================================
# PLOT DEGREE DISTRIBUTIONS
# ============================================================

for city_name, result in city_results.items():

    distribution = result[
        "degree_distribution"
    ]

    plt.figure(
        figsize=(10, 6)
    )

    plt.bar(
        distribution["degree"],
        distribution["number_of_vertices"]
    )

    plt.xlabel(
        "Degree"
    )

    plt.ylabel(
        "Number of vertices"
    )

    plt.title(
        f"Degree Distribution - {city_name}"
    )

    plt.tight_layout()

    filename = (
        city_name
        .replace(" ", "_")
        .lower()
        + "_degree_distribution.png"
    )

    plt.savefig(
        filename,
        dpi=300
    )

    plt.show()

    print(
        f"Saved: {filename}"
    )


# ============================================================
# FINISHED
# ============================================================

print("\n")
print("=" * 100)
print("ANALYSIS COMPLETE")
print("=" * 100)