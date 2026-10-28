"""
Extract city road networks from local Geofabrik .osm.pbf files -- no Overpass.

Pipeline (validated end-to-end):

    <region>-latest.osm.pbf        (downloaded once from Geofabrik)
        |   pyosmium: keep drivable ways with >=1 node in the bbox,
        |            plus every node those ways reference (ways stay whole)
        v
    <city>.osm  (OSM XML)
        |   osmnx.graph_from_xml
        v
    <city>_road_network.graphml  +  .png

Why pyosmium instead of the `osmium` CLI: the CLI (osmium-tool) only ships via
conda on Windows, and this machine has no conda. PyOsmium (pip-installable,
works on Python 3.14) does the same bounding-box extract in pure Python.

The drivable-highway filter approximates osmnx's network_type="drive" (same
exclusion list), so these graphs are comparable to the Overpass-downloaded
cities.

    Run:  python LocalCityExtraction.py
    Only cities whose .graphml is missing AND whose .pbf is present are built.
"""

import os
import time
from pathlib import Path

import osmium
import networkx as nx
import osmnx as ox
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ══════════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════════

PBF_DIR = Path("osm_data")          # put the downloaded .osm.pbf files here
OSM_DIR = Path("osm_data")          # extracted per-city .osm XML goes here
OUT_DIR = Path("city_graphs")       # final graphml + png (same as before)

# city -> (Geofabrik pbf filename, bbox dict, download page)
CITIES = {
    "Tokyo": {
        "pbf": "japan-latest.osm.pbf.crdownload",
        "bbox": {"north": 35.7012, "south": 35.6512, "east": 139.6753, "west": 139.6253},
        "geofabrik": "https://download.geofabrik.de/asia/japan.html",
    },
    # Later cities reuse the SAME procedure -- just add entries, e.g.:
    # "Paris":     {"pbf": "ile-de-france-latest.osm.pbf", "bbox": {...},
    #               "geofabrik": "https://download.geofabrik.de/europe/france/ile-de-france.html"},
    # "Melbourne": {"pbf": "australia-latest.osm.pbf", "bbox": {...}, "geofabrik": ...},
    # "Cairo":     {"pbf": "egypt-latest.osm.pbf", "bbox": {...}, "geofabrik": ...},
    # "Sao_Paulo": {"pbf": "sudeste-latest.osm.pbf", "bbox": {...}, "geofabrik": ...},
}

# osmnx "drive" excludes these highway values; we keep any other highway=* way.
DRIVE_EXCLUDE = {
    "abandoned", "bridleway", "bus_guideway", "construction", "corridor",
    "cycleway", "elevator", "escalator", "footway", "no", "path", "pedestrian",
    "planned", "platform", "proposed", "raceway", "razed", "service", "steps",
    "track",
}


# ══════════════════════════════════════════════════════════════════════════════
# pyosmium bounding-box extract  (replaces the `osmium extract` CLI)
# ══════════════════════════════════════════════════════════════════════════════

def _drivable(tags):
    hw = tags.get("highway")
    if hw is None or hw in DRIVE_EXCLUDE:
        return False
    if tags.get("area") == "yes":
        return False
    if tags.get("motor_vehicle") == "no" or tags.get("motorcar") == "no":
        return False
    if tags.get("access") == "private":
        return False
    return True


def extract_drive_bbox(pbf_path, bbox, out_osm):
    """Write an OSM XML file with the drivable road network inside bbox."""
    west, south = bbox["west"], bbox["south"]
    east, north = bbox["east"], bbox["north"]

    def in_box(loc):
        return loc.valid() and west <= loc.lon <= east and south <= loc.lat <= north

    relevant_ways, needed_nodes = set(), set()

    # PASS 1 -- find drivable ways with a node in the box; collect their node ids
    class Pass1(osmium.SimpleHandler):
        def way(self, w):
            if not _drivable(w.tags):
                return
            if any(in_box(n.location) for n in w.nodes):
                relevant_ways.add(w.id)
                for n in w.nodes:
                    needed_nodes.add(n.ref)

    print("   pass 1/2: scanning ways...", flush=True)
    osmium.apply(osmium.io.Reader(str(pbf_path)),
                 osmium.NodeLocationsForWays(osmium.index.create_map("flex_mem")),
                 Pass1())
    print(f"      {len(relevant_ways)} drivable ways, "
          f"{len(needed_nodes)} nodes", flush=True)

    # PASS 2 -- write those nodes and ways to OSM XML (nodes precede ways in a pbf)
    Path(out_osm).parent.mkdir(parents=True, exist_ok=True)
    writer = osmium.SimpleWriter(str(out_osm), overwrite=True)

    class Pass2(osmium.SimpleHandler):
        def node(self, n):
            if n.id in needed_nodes:
                writer.add_node(n)
        def way(self, w):
            if w.id in relevant_ways:
                writer.add_way(w)

    print("   pass 2/2: writing extract...", flush=True)
    osmium.apply(osmium.io.Reader(str(pbf_path)), Pass2())
    writer.close()
    return out_osm


# ══════════════════════════════════════════════════════════════════════════════
# Build + save one city
# ══════════════════════════════════════════════════════════════════════════════

def build_city(name, spec):
    pbf_path = PBF_DIR / spec["pbf"]
    out_graphml = OUT_DIR / f"{name.lower()}_road_network.graphml"
    out_png = OUT_DIR / f"{name.lower()}_road_network.png"

    if out_graphml.exists():
        print("   already built -- skipping.")
        return "skipped"

    if not pbf_path.exists():
        print(f"   MISSING: {pbf_path}")
        print(f"   Download '{spec['pbf']}' from {spec['geofabrik']}")
        print(f"   and place it in {PBF_DIR}/  (one-time, ~large file).")
        return "no_pbf"

    t0 = time.time()
    out_osm = OSM_DIR / f"{name.lower()}.osm"
    extract_drive_bbox(pbf_path, spec["bbox"], out_osm)

    print("   building graph with osmnx...", flush=True)
    G = ox.graph.graph_from_xml(str(out_osm), bidirectional=True,
                                simplify=True, retain_all=False)
    G = ox.convert.to_undirected(G)

    print(f"   nodes={G.number_of_nodes()}  edges={G.number_of_edges()}  "
          f"connected={nx.is_connected(G)}")

    OUT_DIR.mkdir(exist_ok=True)
    ox.io.save_graphml(G, str(out_graphml))
    fig, ax = ox.plot_graph(G, figsize=(12, 12), node_size=0,
                            edge_linewidth=0.5, show=False, close=False)
    ax.set_title(name.replace("_", " ") + " Road Network")
    fig.savefig(str(out_png), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"   saved {out_graphml}")
    print(f"   saved {out_png}   ({time.time() - t0:.1f}s)")
    return "built"


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════

def main():
    PBF_DIR.mkdir(exist_ok=True)
    OUT_DIR.mkdir(exist_ok=True)

    results = {}
    for name, spec in CITIES.items():
        print("\n" + "=" * 60)
        print(name)
        print("=" * 60)
        try:
            results[name] = build_city(name, spec)
        except MemoryError:
            print("   MemoryError -- the region PBF is large. Edit "
                  "extract_drive_bbox to use a disk-backed index:\n"
                  "     osmium.index.create_map('sparse_file_array,locs.tmp')")
            results[name] = "memory_error"
        except Exception as e:
            print(f"   FAILED: {type(e).__name__}: {str(e)[:120]}")
            results[name] = "failed"

    print("\n" + "=" * 60)
    print("LOCAL CITY EXTRACTION COMPLETE")
    print("=" * 60)
    for name, status in results.items():
        print(f"  {name:<14} {status}")


if __name__ == "__main__":
    main()
