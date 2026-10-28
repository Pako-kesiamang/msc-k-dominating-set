import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import random
import math


# ============================================================
# DROPLET GRAPH GENERATOR — VERSION 1.1
# ============================================================

def droplet_graph(
    n_target=50,
    branching_factor=2.0,
    p_long=0.10,
    p_connect=0.05,
    alpha=0.0,
    gamma=0.8,
    beta=1.0,
    step_delay=0.10,
    seed=42
):

    random.seed(seed)
    np.random.seed(seed)

    # --------------------------------------------------------
    # GRAPH DATA STRUCTURES
    # --------------------------------------------------------

    G = nx.Graph()

    # Spatial position of each vertex
    positions = {}

    # Active vertices
    frontier = []

    # Create seed
    G.add_node(0)

    positions[0] = np.array([0.0, 0.0])

    frontier.append(0)

    next_vertex = 1


    # --------------------------------------------------------
    # LIVE VISUALISATION
    # --------------------------------------------------------

    plt.ion()

    fig, ax = plt.subplots(figsize=(9, 9))


    def draw_graph(stage):

        ax.clear()

        # -----------------------------------------------
        # Draw edges
        # -----------------------------------------------

        nx.draw_networkx_edges(
            G,
            positions,
            ax=ax,
            alpha=0.40,
            width=1.0
        )

        # -----------------------------------------------
        # Normal vertices
        # -----------------------------------------------

        normal_nodes = [
            v for v in G.nodes()
            if v not in frontier
        ]

        if normal_nodes:

            nx.draw_networkx_nodes(
                G,
                positions,
                nodelist=normal_nodes,
                node_size=80,
                ax=ax
            )

        # -----------------------------------------------
        # Frontier vertices
        # -----------------------------------------------

        if frontier:

            nx.draw_networkx_nodes(
                G,
                positions,
                nodelist=frontier,
                node_size=150,
                ax=ax
            )

        # -----------------------------------------------
        # Title
        # -----------------------------------------------

        ax.set_title(
            f"Droplet Graph Generator\n"
            f"{stage}\n"
            f"Vertices: {G.number_of_nodes()}   "
            f"Edges: {G.number_of_edges()}   "
            f"Frontier: {len(frontier)}"
        )

        ax.axis("equal")
        ax.axis("off")

        plt.tight_layout()

        fig.canvas.draw_idle()
        fig.canvas.flush_events()

        plt.pause(step_delay)


    # Initial state
    draw_graph("Initial seed")


    # ========================================================
    # PREFERENTIAL ATTACHMENT
    # ========================================================

    def choose_existing_vertex(current):

        candidates = [
            v for v in G.nodes()
            if v != current
        ]

        if not candidates:
            return None

        weights = []

        for u in candidates:

            # ---------------------------------------------
            # Distance
            # ---------------------------------------------

            distance = np.linalg.norm(
                positions[u] -
                positions[current]
            )

            # ---------------------------------------------
            # Locality
            # ---------------------------------------------

            locality = math.exp(
                -beta * distance
            )

            # ---------------------------------------------
            # Degree preference
            # ---------------------------------------------

            degree_weight = (
                G.degree[u] + 1
            ) ** alpha

            # ---------------------------------------------
            # Combined weight
            # ---------------------------------------------

            weight = (
                locality ** gamma
            ) * (
                degree_weight ** (1 - gamma)
            )

            weights.append(weight)

        total_weight = sum(weights)

        if total_weight <= 0:

            return random.choice(candidates)

        return random.choices(
            candidates,
            weights=weights,
            k=1
        )[0]


    # ========================================================
    # GROWTH PHASE
    # ========================================================

    while (
        G.number_of_nodes() < n_target
    ):

        # ----------------------------------------------------
        # SAFETY CHECK
        # ----------------------------------------------------

        if not frontier:

            # This should NEVER happen because we always
            # keep the newly created vertices in the frontier.

            raise RuntimeError(
                "Frontier became empty before reaching n_target."
            )


        # ----------------------------------------------------
        # SELECT ACTIVE VERTEX
        # ----------------------------------------------------

        current = random.choice(frontier)


        # ----------------------------------------------------
        # DETERMINE NUMBER OF CHILDREN
        # ----------------------------------------------------

        number_children = max(
            1,
            np.random.poisson(
                branching_factor
            )
        )


        for _ in range(number_children):

            if G.number_of_nodes() >= n_target:
                break


            # ------------------------------------------------
            # CREATE NEW VERTEX
            # ------------------------------------------------

            new_vertex = next_vertex

            next_vertex += 1

            G.add_node(new_vertex)


            # ------------------------------------------------
            # POSITION
            # ------------------------------------------------

            angle = random.uniform(
                0,
                2 * math.pi
            )

            radius = random.uniform(
                0.5,
                1.5
            )

            x = (
                positions[current][0]
                +
                radius * math.cos(angle)
            )

            y = (
                positions[current][1]
                +
                radius * math.sin(angle)
            )

            positions[new_vertex] = np.array(
                [x, y]
            )


            # =================================================
            # IMPORTANT:
            #
            # EVERY NEW VERTEX FIRST CONNECTS TO ITS PARENT.
            #
            # This guarantees that the graph remains connected.
            # =================================================

            G.add_edge(
                current,
                new_vertex
            )


            # ------------------------------------------------
            # OPTIONAL LONG-RANGE EDGE
            # ------------------------------------------------

            if (
                random.random() < p_long
                and G.number_of_nodes() > 2
            ):

                target = choose_existing_vertex(
                    current
                )

                if (
                    target is not None
                    and target != new_vertex
                    and not G.has_edge(
                        new_vertex,
                        target
                    )
                ):

                    G.add_edge(
                        new_vertex,
                        target
                    )


            # ------------------------------------------------
            # NEW VERTEX BECOMES ACTIVE
            # ------------------------------------------------

            frontier.append(
                new_vertex
            )


            # ------------------------------------------------
            # LIVE UPDATE
            # ------------------------------------------------

            draw_graph(
                f"Growing from vertex {current}"
            )


        # ----------------------------------------------------
        # REMOVE CURRENT FROM FRONTIER
        # ----------------------------------------------------

        if (
            current in frontier
            and len(frontier) > 1
        ):

            # 65% chance that the current location
            # becomes inactive.

            if random.random() < 0.65:

                frontier.remove(current)


    # ========================================================
    # GROWTH PHASE COMPLETE
    # ========================================================

    print()
    print("Growth phase complete.")
    print(
        f"Vertices: {G.number_of_nodes()}"
    )
    print(
        f"Edges: {G.number_of_edges()}"
    )

    print(
        f"Connected: {nx.is_connected(G)}"
    )


    # ========================================================
    # RECONNECTION PHASE
    # ========================================================

    print()
    print("Starting reconnection phase...")


    # Target average degree
    #
    # This is deliberately simple for V1.
    #
    # Later we should replace this with an explicit
    # user-specified target average degree.

    target_average_degree = (
        2.0 +
        6.0 * p_connect
    )


    target_edges = int(
        n_target *
        target_average_degree /
        2
    )


    max_attempts = (
        30 * n_target
    )

    attempts = 0


    while (
        G.number_of_edges()
        < target_edges
        and attempts < max_attempts
    ):

        attempts += 1


        # ----------------------------------------------------
        # RANDOM EXISTING PAIR
        # ----------------------------------------------------

        u, v = random.sample(
            list(G.nodes()),
            2
        )


        # Already connected?
        if G.has_edge(u, v):
            continue


        # ----------------------------------------------------
        # DISTANCE
        # ----------------------------------------------------

        distance = np.linalg.norm(
            positions[u] -
            positions[v]
        )


        # ----------------------------------------------------
        # LOCALITY
        # ----------------------------------------------------

        locality_score = math.exp(
            -beta * distance
        )


        # ----------------------------------------------------
        # DEGREE PREFERENCE
        # ----------------------------------------------------

        degree_u = (
            G.degree[u] + 1
        ) ** alpha

        degree_v = (
            G.degree[v] + 1
        ) ** alpha

        degree_score = (
            degree_u *
            degree_v
        )


        # ----------------------------------------------------
        # NORMALISE DEGREE SCORE
        # ----------------------------------------------------

        if alpha > 0:

            max_degree = max(
                G.degree[x] + 1
                for x in G.nodes()
            )

            max_score = (
                max_degree **
                (2 * alpha)
            )

            degree_score /= max_score

        else:

            degree_score = 1.0


        # ----------------------------------------------------
        # FINAL EDGE PROBABILITY
        # ----------------------------------------------------

        probability = (
            p_connect *
            (
                gamma *
                locality_score
                +
                (1 - gamma) *
                degree_score
            )
        )


        probability = min(
            max(probability, 0.0),
            1.0
        )


        # ----------------------------------------------------
        # ADD EDGE
        # ----------------------------------------------------

        if random.random() < probability:

            G.add_edge(
                u,
                v
            )

            draw_graph(
                "Reconnecting existing vertices"
            )


    # ========================================================
    # FINAL STATISTICS
    # ========================================================

    n = G.number_of_nodes()
    m = G.number_of_edges()

    density = nx.density(G)

    average_degree = (
        2 * m / n
    )

    maximum_degree = max(
        dict(G.degree()).values()
    )

    connected = nx.is_connected(G)


    if connected:

        diameter = nx.diameter(G)

        average_path = (
            nx.average_shortest_path_length(G)
        )

    else:

        diameter = None
        average_path = None


    clustering = (
        nx.average_clustering(G)
    )


    # ========================================================
    # PRINT RESULTS
    # ========================================================

    print()
    print("=" * 60)
    print(
        "DROPLET GRAPH GENERATOR — RESULTS"
    )
    print("=" * 60)

    print()
    print("Parameters")
    print("-" * 60)

    print(
        f"n_target          : {n_target}"
    )

    print(
        f"branching_factor  : {branching_factor}"
    )

    print(
        f"p_long            : {p_long}"
    )

    print(
        f"p_connect         : {p_connect}"
    )

    print(
        f"alpha             : {alpha}"
    )

    print(
        f"gamma             : {gamma}"
    )

    print(
        f"beta              : {beta}"
    )


    print()
    print("Graph statistics")
    print("-" * 60)

    print(
        f"Vertices          : {n}"
    )

    print(
        f"Edges             : {m}"
    )

    print(
        f"Density           : {density:.6f}"
    )

    print(
        f"Average degree    : {average_degree:.3f}"
    )

    print(
        f"Maximum degree    : {maximum_degree}"
    )

    print(
        f"Connected          : {connected}"
    )

    print(
        f"Diameter           : {diameter}"
    )

    print(
        f"Average path       : {average_path}"
    )

    print(
        f"Clustering         : {clustering:.6f}"
    )

    print("=" * 60)


    # ========================================================
    # SAVE GRAPH
    # ========================================================

    nx.write_graphml(
        G,
        "droplet_graph.graphml"
    )

    print()
    print(
        "Graph saved as: droplet_graph.graphml"
    )


    # ========================================================
    # KEEP WINDOW OPEN
    # ========================================================

    print()
    print(
        "Close the graph window to finish."
    )

    plt.ioff()

    plt.show()


    return G, positions


# ============================================================
# RUN
# ============================================================

if __name__ == "__main__":

    G, positions = droplet_graph(
        n_target=50,
        branching_factor=2.0,
        p_long=0.10,
        p_connect=0.05,
        alpha=0.0,
        gamma=0.8,
        beta=1.0,
        step_delay=0.10,
        seed=42
    )