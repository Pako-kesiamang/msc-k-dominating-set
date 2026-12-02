"""
Extract 10 km x 10 km drive road networks centered on each city centre.
Uniform method for every city:
    ox.graph_from_point((lat, lon), dist=5000, dist_type="bbox", network_type="drive")
    -> 5000 m each way = a 10 km x 10 km square around the centre point.
No hand-typed bounding boxes (that is what produced the oversized graphs before).
Saves <city>_10km_drive.graphml + .png into city_graphs/, plus a summary CSV.
Re-running skips cities already done, so it resumes after any network hiccup.
    Run:  python extract_city_networks.py
"""

import time
import csv
from pathlib import Path

import osmnx as ox
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------- settings ----------------
ox.settings.use_cache = True
ox.settings.requests_timeout = 300
ox.settings.http_user_agent = "MSc-k-domination-research/1.0 (academic; pakowalter76@gmail.com)"

RADIUS_KM     = 10                      # radius from the centre point
HALF_METRES   = RADIUS_KM * 1000        # metres each way
BOX_KM        = 2 * RADIUS_KM           # => a BOX_KM x BOX_KM square
SUFFIX        = f"{BOX_KM}km_drive"      # used in output filenames
NETWORK_TYPE  = "drive"
OUT_DIR       = Path("city_graphs")
SKIP_EXISTING = True
MAX_ATTEMPTS  = 4
RETRY_DELAY   = 25            # seconds between retries on the same city
CITY_PAUSE    = 3            # seconds between cities (polite to the server)

# Overpass mirrors to rotate through on failure (the main one throttles after a while)
OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api",
    "https://overpass.kumi.systems/api",
    "https://overpass.private.coffee/api",
]

# city -> (centre latitude, centre longitude)
CITIES = {
    # --- the ones you asked for ---
    "San_Francisco": (37.7749, -122.4194),
    "Tokyo":         (35.6895,  139.6917),
    "Thessaloniki":  (40.6401,   22.9444),
    "Paris":         (48.8566,    2.3522),
    "Mexico_City":   (19.4326,  -99.1332),
    "Venice":        (45.4408,   12.3155),
    # --- re-do the ones that failed/were oversized, now as 10 km boxes ---
    "Cape_Town":     (-33.9249,  18.4241),
    "Johannesburg":  (-26.2041,  28.0473),
    # --- others that worked before ---
    "Buenos_Aires":  (-34.6037, -58.3816),
    "New_York":      (40.7128,  -74.0060),
    "Toronto":       (43.6532,  -79.3832),
    "Sao_Paulo":     (-23.5505, -46.6333),
    "Madrid":        (40.4168,   -3.7038),
    "Barcelona":     (41.3851,    2.1734),
    "Beijing":       (39.9042,  116.4074),
    "Shanghai":      (31.2304,  121.4737),
}


def extract_one(name, lat, lon):
    gpath = OUT_DIR / f"{name}_{SUFFIX}.graphml"
    if SKIP_EXISTING and gpath.exists():
        print(f"  [skip] {name} already saved", flush=True)
        return None

    last_err = None
    for attempt in range(1, MAX_ATTEMPTS + 1):
        ox.settings.overpass_url = OVERPASS_ENDPOINTS[(attempt - 1) % len(OVERPASS_ENDPOINTS)]
        try:
            G = ox.graph_from_point((lat, lon), dist=HALF_METRES,
                                    dist_type="bbox", network_type=NETWORK_TYPE)
            ox.save_graphml(G, gpath)

            fig, ax = ox.plot_graph(G, show=False, close=True,
                                    node_size=2, edge_linewidth=0.3, bgcolor="white",
                                    node_color="#E4572E", edge_color="#555555")
            fig.savefig(OUT_DIR / f"{name}_{SUFFIX}.png", dpi=150, bbox_inches="tight")
            plt.close(fig)

            n, m = G.number_of_nodes(), G.number_of_edges()
            print(f"  [ok]   {name}: {n} nodes, {m} edges", flush=True)
            return {"city": name, "lat": lat, "lon": lon, "box_km": BOX_KM,
                    "nodes": n, "edges": m, "file": gpath.name}
        except Exception as e:
            last_err = e
            ep = OVERPASS_ENDPOINTS[(attempt - 1) % len(OVERPASS_ENDPOINTS)]
            print(f"  [try {attempt}/{MAX_ATTEMPTS}] {name} failed on {ep}: "
                  f"{type(e).__name__}: {str(e)[:100]}", flush=True)
            if attempt < MAX_ATTEMPTS:
                time.sleep(RETRY_DELAY)
    print(f"  [FAIL] {name}: giving up ({type(last_err).__name__})", flush=True)
    return None


def main():
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Extracting {len(CITIES)} cities, {BOX_KM} km x {BOX_KM} km drive networks\n", flush=True)
    rows, failed = [], []
    t0 = time.time()
    for i, (name, (lat, lon)) in enumerate(CITIES.items(), 1):
        print(f"[{i}/{len(CITIES)}] {name}", flush=True)
        r = extract_one(name, lat, lon)
        if r:
            rows.append(r)
        elif not (OUT_DIR / f"{name}_{SUFFIX}.graphml").exists():
            failed.append(name)
        time.sleep(CITY_PAUSE)

    # (re)write summary from everything currently on disk
    summary = OUT_DIR / "city_networks_summary.csv"
    if rows:
        with open(summary, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["city", "lat", "lon", "box_km", "nodes", "edges", "file"])
            if f.tell() == 0:
                w.writeheader()
            w.writerows(rows)

    print(f"\nDone in {(time.time()-t0)/60:.1f} min. "
          f"Built {len(rows)} new, {len(failed)} failed: {failed if failed else 'none'}")
    print(f"Graphs + PNGs in {OUT_DIR}/ ; summary -> {summary}")


if __name__ == "__main__":
    main()
