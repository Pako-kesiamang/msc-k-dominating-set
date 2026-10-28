import os
import random
import networkx as nx
import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

NUM_GRAPHS = 1000
NUM_NODES = 50

# Pareto distribution parameter
ALPHA = 1.5

MIN_DEGREE = 1
MAX_DEGREE = NUM_NODES -1

# Random seed for reproducibility
SEED = 42

# Output directory
OUTPUT_DIR = "generated_graphs"

# Metadata file
METADATA_FILE = "graph_metadata.csv"


# ============================================================
# RANDOM SEEDS
# ============================================================

random.seed(SEED)
np.random.seed(SEED)


# ============================================================
# CREATE OUTPUT DIRECTORY
# ============================================================

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# GENERATE DEGREE SEQUENCE
# ============================================================

def generate_degree_sequence(
    n,
    alpha=1.5,
    min_degree=1,
    max_degree=50
):
    """
    Generate a degree sequence using a truncated Pareto
    probability distribution.
    """

    degrees = []

    while len(degrees) < n:

        # Generate Pareto random variable
        d = int(random.paretovariate(alpha))

        # Bound the degree
        d = max(min_degree, min(d, max_degree))

        degrees.append(d)

    # The configuration model requires
    # the sum of degrees to be even.
    if sum(degrees) % 2 != 0:

        # Find vertices whose degree can still increase
        candidates = [
            i for i, d in enumerate(degrees)
            if d < max_degree
        ]

        if candidates:
            index = random.choice(candidates)
            degrees[index] += 1

    return degrees


# ============================================================
# GENERATE SIMPLE GRAPH
# ============================================================

def generate_simple_graph(n,alpha=1.5,min_degree=1,max_degree=50):
    """
    Generate a simple graph using the Configuration Model.

    Returns:
        G               - simple graph
        degree_sequence - original generated degree sequence
    """
    degree_sequence = generate_degree_sequence(n=n,alpha=alpha,min_degree=min_degree,max_degree=max_degree)
    # Configuration Model
    G_multi = nx.configuration_model(degree_sequence,seed=random.randint(0, 2**32 - 1))
    # Convert to simple graph
    G = nx.Graph(G_multi)
    # Remove self-loops
    G.remove_edges_from(nx.selfloop_edges(G))

    return G, degree_sequence


# ============================================================
# GENERATE DATASET
# ============================================================

metadata = []

accepted = 0
attempts = 0
discarded = 0

print("=" * 60)
print("GRAPH GENERATION")
print("=" * 60)

print(f"Target graphs : {NUM_GRAPHS:,}")
print(f"Nodes         : {NUM_NODES:,}")
print(f"Alpha         : {ALPHA}")
print(f"Degree range  : {MIN_DEGREE} - {MAX_DEGREE}")
print(f"Output        : {OUTPUT_DIR}")
print("=" * 60)


while accepted < NUM_GRAPHS:

    attempts += 1
   # Generate candidate graph
    # --------------------------------------------------------
    G, original_degree_sequence = generate_simple_graph(n=NUM_NODES,alpha=ALPHA,min_degree=MIN_DEGREE,max_degree=MAX_DEGREE)

    # --------------------------------------------------------
    # Check number of nodes
    # --------------------------------------------------------

    if G.number_of_nodes() != NUM_NODES:
        discarded += 1
        continue

    # --------------------------------------------------------
    # Check connectivity
    # --------------------------------------------------------

    if not nx.is_connected(G):

        discarded += 1
        continue

    # --------------------------------------------------------
    # Check that graph is simple
    # --------------------------------------------------------

    if nx.number_of_selfloops(G) > 0:

        discarded += 1
        continue

    degrees = np.array(
        [degree for _, degree in G.degree()]
    )

    accepted += 1

    graph_id = accepted

    # Save graph
    graph_path = os.path.join(
        OUTPUT_DIR,
        f"graph_{graph_id:06d}.edgelist"
    )

    nx.write_edgelist(
        G,
        graph_path,
        data=False
    )

    # --------------------------------------------------------
    # Calculate graph statistics
    # --------------------------------------------------------

    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()

    average_degree = degrees.mean()
    minimum_degree = degrees.min()
    maximum_degree = degrees.max()
    degree_std = degrees.std()

    density = nx.density(G)

    clustering = nx.average_clustering(G)

    # Diameter can be expensive for large graphs,
    # but connectedness guarantees it exists.
    diameter = nx.diameter(G)

    # --------------------------------------------------------
    # Store metadata
    # --------------------------------------------------------

    metadata.append({

        "graph_id": graph_id,

        "nodes": num_nodes,

        "edges": num_edges,

        "average_degree": average_degree,

        "minimum_degree": minimum_degree,

        "maximum_degree": maximum_degree,

        "degree_std": degree_std,

        "density": density,

        "clustering_coefficient": clustering,

        "diameter": diameter,

        "connected": True,

        "alpha": ALPHA,

        "min_degree_parameter": MIN_DEGREE,

        "max_degree_parameter": MAX_DEGREE,

        "file": graph_path
    })


    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if accepted % 100 == 0:

        print(
            f"Accepted: {accepted:,}/{NUM_GRAPHS:,} | "
            f"Attempts: {attempts:,} | "
            f"Discarded: {discarded:,}"
        )


# ============================================================
# SAVE METADATA
# ============================================================

metadata_df = pd.DataFrame(metadata)

metadata_df.to_csv(
    METADATA_FILE,
    index=False
)


# ============================================================
# FINAL SUMMARY
# ============================================================

print()
print("=" * 60)
print("GENERATION COMPLETE")
print("=" * 60)

print(f"Graphs accepted : {accepted:,}")
print(f"Attempts        : {attempts:,}")
print(f"Graphs discarded: {discarded:,}")
print(
    f"Acceptance rate : "
    f"{accepted / attempts * 100:.2f}%"
)

print()
print("Average graph statistics:")
print()
print(
    metadata_df[
        [
            "nodes",
            "edges",
            "average_degree",
            "minimum_degree",
            "maximum_degree",
            "degree_std",
            "density",
            "clustering_coefficient",
            "diameter"
        ]
    ].mean()
)

print()
print(f"Graphs saved to : {OUTPUT_DIR}/")
print(f"Metadata saved  : {METADATA_FILE}")