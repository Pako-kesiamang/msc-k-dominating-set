import osmnx as ox
import networkx as nx
import matplotlib
matplotlib.use("Agg")            # save figures without opening blocking windows
import matplotlib.pyplot as plt
import time
import os


# ─────────────────────────────────────────────────────────────
# OSMnx settings
# ─────────────────────────────────────────────────────────────
ox.settings.requests_timeout = 360    # SECONDS  (not 600000)
ox.settings.use_cache = True              # successful downloads are cached
ox.settings.http_user_agent = (
    "MSc-k-domination-research/1.0 (academic; pakowalter76@gmail.com)"
)



# If the French mirror fails, you can try this Russian one:
ox.settings.overpass_url = "https://kumi.systems"


# ─────────────────────────────────────────────────────────────
# Retry settings
# ─────────────────────────────────────────────────────────────
MAX_ATTEMPTS = 3       # tries per city before giving up
RETRY_DELAY = 30       # seconds to wait between attempts on the same city
CITY_PAUSE = 5         # seconds to wait between cities (be polite to the server)
SKIP_EXISTING = True   # skip a city whose .graphml is already saved


cities = {"Johannesburg": {
        "north": -25.65,
        "south": -26.35,
        "east": 28.25,
        "west": 27.75
    },

     "Cape_Town": {
    "north": -33.70   
    "south": -34.05,
    "east": 18.60,
    "west": 18.35
},

    "Madrid": {
        "north": 40.60,
        "south": 40.30,
        "east": -3.55,
        "west": -3.85
    },

    "Barcelona": {
        "north": 41.50,
        "south": 41.30,
        "east": 2.30,
        "west": 2.05
    },

    "Beijing": {
        "north": 40.05,
        "south": 39.70,
        "east": 116.60,
        "west": 116.15
    },

    "Shanghai": {
        "north": 31.40,
        "south": 30.95,
        "east": 121.80,
        "west": 121.15
    },

    "Sao_Paulo": {
        "north": -23.45,
        "south": -23.75,
        "east": -46.45,
        "west": -46.75
    },

        "Paris": {
        "north": 48.8816,
        "south": 48.8316,
        "east": 2.3772,
        "west": 2.3272
    },

    "Tokyo": {
        "north": 35.7012,
        "south": 35.6512,
        "east": 139.6753,
        "west": 139.6253
    },

    "Melbourne": {
        "north": -37.7886,
        "south": -37.8386,
        "east": 144.9881,
        "west": 144.9381
    },

    "Cairo": {
        "north": 30.0694,
        "south": 30.0194,
        "east": 31.2607,
        "west": 31.2107
    },
}

# Create folder to save graphs
if not os.path.exists("city_graphs"):
    os.makedirs("city_graphs")


# ─────────────────────────────────────────────────────────────
# Download one city, retrying on failure
# ─────────────────────────────────────────────────────────────
def download_with_retry(city_name, bbox):
    """Try to download a city up to MAX_ATTEMPTS times. Returns the graph or None."""
    for attempt in range(1, MAX_ATTEMPTS + 1):

        try:
            return ox.graph.graph_from_bbox(
                bbox=bbox,
                network_type="drive"
            )

        except Exception as e:
            print(f"  attempt {attempt}/{MAX_ATTEMPTS} failed: {type(e).__name__}: {str(e)[:90]}")

            if attempt < MAX_ATTEMPTS:
                print(f"  waiting {RETRY_DELAY}s before retrying {city_name}...")
                time.sleep(RETRY_DELAY)

    print(f"  gave up on {city_name} after {MAX_ATTEMPTS} attempts")
    return None


# ─────────────────────────────────────────────────────────────
# Download and plot each city
# ─────────────────────────────────────────────────────────────
succeeded = []
failed = []
skipped = []

for city_name, bounds in cities.items():

    print("\n")
    print("=" * 60)
    print(city_name)
    print("=" * 60)

    graph_name = "city_graphs/" + city_name.lower() + "_road_network.graphml"
    image_name = "city_graphs/" + city_name.lower() + "_road_network.png"

    # Already have it? Don't re-download.
    if SKIP_EXISTING and os.path.exists(graph_name):
        print("Already downloaded — skipping.")
        skipped.append(city_name)
        continue

    start_time = time.time()

    # Define bounding box
    bbox = (
        bounds["west"],
        bounds["south"],
        bounds["east"],
        bounds["north"]
    )

    print("Downloading road network...")

    G = download_with_retry(city_name, bbox)

    if G is None:
        print("Moving to the next city...")
        failed.append(city_name)
        time.sleep(CITY_PAUSE)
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
    plt.savefig(
        image_name,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)          # free memory; window is not shown (Agg backend)

    # Save the graph
    ox.io.save_graphml(
        G,
        graph_name
    )

    elapsed_time = time.time() - start_time

    print("\nSaved:", image_name)
    print("Saved:", graph_name)
    print("Time:", round(elapsed_time, 2), "seconds")

    succeeded.append(city_name)

    # Pause between cities so the server doesn't throttle us
    time.sleep(CITY_PAUSE)


# ─────────────────────────────────────────────────────────────
# Summary
# ─────────────────────────────────────────────────────────────
print("\n")
print("=" * 60)
print("CITY EXTRACTION COMPLETE")
print("=" * 60)
print(f"Succeeded ({len(succeeded)}): {', '.join(succeeded) if succeeded else '-'}")
print(f"Skipped   ({len(skipped)}): {', '.join(skipped) if skipped else '-'}")
print(f"Failed    ({len(failed)}): {', '.join(failed) if failed else '-'}")
if failed:
    print("\nRe-run the script to retry only the failed cities "
          "(succeeded ones are skipped automatically).")
