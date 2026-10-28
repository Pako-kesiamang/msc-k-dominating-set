import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt
import time
import os


# OSMnx settings
# OSMnx settings
ox.settings.overpass_url = "https://overpass.kumi.systems/api"
ox.settings.http_user_agent = "MSc-k-domination-research/1.0 (academic; pakowalter76@gmail.com)"
ox.settings.requests_timeout = 180
ox.settings.use_cache = True
# Cities and bounding boxes  (~2.2 x 1.8 km city-centre squares)
cities = {

    "Buenos_Aires": {
        "north": -34.5937,
        "south": -34.6137,
        "east": -58.3716,
        "west": -58.3916
    },

    "New_York": {
        "north": 40.7680,
        "south": 40.7480,
        "east": -73.9755,
        "west": -73.9955
    },

    "Toronto": {
        "north": 43.6632,
        "south": 43.6432,
        "east": -79.3732,
        "west": -79.3932
    },

    "Sao_Paulo": {
        "north": -23.5405,
        "south": -23.5605,
        "east": -46.6233,
        "west": -46.6433
    },
}
# Create folder to save graphs
if not os.path.exists("city_graphs"):
    os.makedirs("city_graphs")


# Download and plot each city
for city_name, bounds in cities.items():

    print("\n")
    print("=" * 60)
    print(city_name)
    print("=" * 60)

    start_time = time.time()

    # Define bounding box
    bbox = (
        bounds["west"],
        bounds["south"],
        bounds["east"],
        bounds["north"]
    )

    print("Downloading road network...")

    try:

        G = ox.graph.graph_from_bbox(bbox=bbox,network_type="drive")

    except Exception as e:

        print("\nCould not download", city_name)
        print("Error:", e)
        print("Moving to the next city...")

        continue

    print("\nGraph downloaded")

    print("Number of nodes:", G.number_of_nodes())
    print("Number of edges:", G.number_of_edges())

    # Convert the graph to undirected
    G = ox.convert.to_undirected(G)

    print("Number of nodes after conversion:", G.number_of_nodes())
    print("Number of edges after conversion:", G.number_of_edges())

    # Plot the graph
    print("\nPlotting graph...")

    fig, ax = ox.plot_graph(
        G,
        figsize=(12, 12),
        node_size=0,
        edge_linewidth=0.5,
        show=False,
        close=False
    )

    ax.set_title(
        city_name.replace("_", " ") + " Road Network"
    )

    plt.tight_layout()

    # Save the image
    image_name = (
        "city_graphs/"
        + city_name.lower()
        + "_road_network.png"
    )

    plt.savefig(
        image_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    # Save the graph
    graph_name = (
        "city_graphs/"
        + city_name.lower()
        + "_road_network.graphml"
    )

    ox.io.save_graphml(
        G,
        graph_name
    )

    elapsed_time = time.time() - start_time

    print("\nSaved:", image_name)
    print("Saved:", graph_name)
    print("Time:", round(elapsed_time, 2), "seconds")


print("\n")
print("=" * 60)
print("CITY EXTRACTION COMPLETE")
print("=" * 60)