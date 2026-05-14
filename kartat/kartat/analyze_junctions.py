#!/usr/bin/env python3
"""
analyze_junctions.py — find the highest-degree road-network nodes and report
which ancient city (if any) lies within a given radius.

Usage:
    python analyze_junctions.py                      # top 20 nodes, 10 km radius
    python analyze_junctions.py --top 50             # top 50 nodes
    python analyze_junctions.py --radius 5           # 5 km city-match radius
    python analyze_junctions.py --top 100 --radius 20
"""

import argparse
import json
import math
from pathlib import Path

import networkx as nx
import openpyxl
from pyproj import Transformer

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------

BASE        = Path(__file__).parent
DATA_PATH   = BASE / "data" / "itinere_roads.geojson"
CITIES_PATH = BASE / "data" / "Hanson2016_CitiesDatabase_OxREP.xlsx"

_to_wgs84 = Transformer.from_crs("EPSG:3395", "EPSG:4326", always_xy=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_graph(road_type: str | None = None) -> nx.Graph:
    label = f"{road_type!r}" if road_type else "all types"
    print(f"Loading road graph ({label}) …", flush=True)
    graph = nx.Graph()
    with open(DATA_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    for feat in raw["features"]:
        if road_type and feat["properties"].get("Type") != road_type:
            continue
        for line in feat["geometry"].get("coordinates", []):
            for i in range(len(line) - 1):
                lon_a, lat_a = _to_wgs84.transform(line[i][0],     line[i][1])
                lon_b, lat_b = _to_wgs84.transform(line[i + 1][0], line[i + 1][1])
                a = (round(lon_a, 5), round(lat_a, 5))
                b = (round(lon_b, 5), round(lat_b, 5))
                graph.add_edge(a, b,
                              road_type=feat["properties"].get("Type", ""),
                              cons_per=feat["properties"].get("Cons_per_e"))
    print(f"  {graph.number_of_nodes():,} nodes  |  {graph.number_of_edges():,} edges", flush=True)
    return graph


def load_cities() -> list:
    print("Loading cities …", flush=True)
    if not CITIES_PATH.exists():
        print(f"  WARNING: {CITIES_PATH} not found — city names will show as NA", flush=True)
        return []
    wb = openpyxl.load_workbook(CITIES_PATH, read_only=True, data_only=True)
    ws = wb.active
    headers = [str(c.value).strip() if c.value else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]
    col = {h: i for i, h in enumerate(headers)}
    cities = []
    lon_idx = col.get("Longitude (X)")
    lat_idx = col.get("Latitude (Y)")
    if lon_idx is None or lat_idx is None:
        print(f"  WARNING: required columns not found in {CITIES_PATH.name}", flush=True)
        wb.close()
        return []
    for row in ws.iter_rows(min_row=2, values_only=True):
        try:
            lon = float(row[lon_idx])
            lat = float(row[lat_idx])
        except (TypeError, ValueError):
            continue
        name = row[col["Ancient Toponym"]] if "Ancient Toponym" in col else None
        cities.append({"name": name or "(unnamed)", "lon": lon, "lat": lat})
    wb.close()
    print(f"  {len(cities):,} cities loaded", flush=True)
    return cities


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def nearest_city(node_lon: float, node_lat: float, cities: list, radius_km: float):
    """Return (city_name, distance_km) for the closest city within radius, else (None, None)."""
    best_name, best_dist = None, float("inf")
    for city in cities:
        d = haversine_km(node_lat, node_lon, city["lat"], city["lon"])
        if d <= radius_km and d < best_dist:
            best_dist = d
            best_name = city["name"]
    return (best_name, best_dist) if best_name else (None, None)


# ---------------------------------------------------------------------------
# Map drawing
# ---------------------------------------------------------------------------

def draw_map(rows: list, graph: nx.Graph, road_type_filter: str | None, output_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")  # non-interactive backend, no display needed
        import matplotlib.pyplot as plt
        import matplotlib.collections as mc
    except ImportError:
        print("matplotlib is required for --draw-map. Install with: pip install matplotlib")
        return

    ROAD_COLORS = {
        "Main Road":      "#b5421a",
        "Secondary Road": "#d4952a",
    }
    DEFAULT_COLOR = "#888888"

    print("Drawing map — collecting road geometries from graph …", flush=True)

    # Collect edges grouped by colour
    lines_by_color: dict[str, list] = {}
    for u, v, data in graph.edges(data=True):
        rtype = data.get("road_type", "")
        color = ROAD_COLORS.get(rtype, DEFAULT_COLOR)
        lines_by_color.setdefault(color, []).append([u, v])

    fig, ax = plt.subplots(figsize=(18, 11), facecolor="#f5f1eb")
    ax.set_facecolor("#f5f1eb")

    # Draw road lines
    for color, lines in lines_by_color.items():
        lw = 0.7 if color == ROAD_COLORS.get("Main Road") else 0.4
        lc = mc.LineCollection(lines, colors=color, linewidths=lw, alpha=0.75)
        ax.add_collection(lc)
    
    # Draw top-N junction nodes
    for row in rows:
        ax.plot(row["lon"], row["lat"], "o",
                color="#1a1a2e", markersize=5, zorder=5)
        ax.annotate(
            str(row["rank"]),
            xy=(row["lon"], row["lat"]),
            xytext=(0, 5), textcoords="offset points",
            fontsize=6, ha="center", color="#1a1a2e",
        )

    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude", fontsize=9)

    title = f"Roman Road Network" # — Top {len(rows)} Junction Nodes"
    if road_type_filter:
        title += f" ({road_type_filter})"
    ax.set_title(title, fontsize=13, pad=10)

    # Legend
    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color=ROAD_COLORS["Main Road"],      lw=1.5, label="Main Road"),
        Line2D([0], [0], color=ROAD_COLORS["Secondary Road"], lw=1.0, label="Secondary Road"),
        Line2D([0], [0], color=DEFAULT_COLOR,                 lw=0.8, label="Other"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#1a1a2e",
               markersize=6, label="Top junction node"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8, framealpha=0.8)

    plt.tight_layout()
    plt.savefig(output_path, format="jpeg", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Map saved → {output_path}", flush=True)


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

def print_table(rows: list) -> None:
    headers = ["#", "Longitude", "Latitude", "Degree", "Nearest City", "Dist (km)"]
    columns = [
        [str(r["rank"])                                        for r in rows],
        [f"{r['lon']:.5f}"                                     for r in rows],
        [f"{r['lat']:.5f}"                                     for r in rows],
        [str(r["degree"])                                      for r in rows],
        [r["city"] if r["city"] else "NA"                      for r in rows],
        [f"{r['dist_km']:.2f}" if r["dist_km"] is not None else "-" for r in rows],
    ]
    widths = [
        max(len(headers[i]), max((len(v) for v in columns[i]), default=0))
        for i in range(len(headers))
    ]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{{:<{w}}}" for w in widths) + " |"

    print(sep)
    print(fmt.format(*headers))
    print(sep)
    for i in range(len(rows)):
        print(fmt.format(*[columns[c][i] for c in range(len(headers))]))
    print(sep)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Top road-network junction nodes with nearest ancient city lookup.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--top", type=int, default=20, metavar="N",
        help="Number of highest-degree nodes to show",
    )
    parser.add_argument(
        "--radius", type=float, default=10.0, metavar="KM",
        help="Maximum distance in km to match a node to a city",
    )
    parser.add_argument(
        "--road-type", type=str, default=None, metavar="TYPE",
        help="Only include roads of this type, e.g. 'Main Road' or 'Secondary Road'. Omit to include all.",
    )
    parser.add_argument(
        "--draw-map", type=str.lower, default="no", metavar="yes|no",
        help="Save a JPG map of the road network with the top nodes marked (yes/no)",
    )
    args = parser.parse_args()

    graph  = load_graph(args.road_type)
    cities = load_cities()

    print(f"\nRanking top {args.top} nodes by degree …", flush=True)
    top_nodes = sorted(graph.degree(), key=lambda x: x[1], reverse=True)[: args.top]

    print(f"Matching nodes against cities within {args.radius} km …\n", flush=True)

    rows = []
    for rank, (node, degree) in enumerate(top_nodes, start=1):
        lon, lat = node
        city_name, dist_km = nearest_city(lon, lat, cities, args.radius)
        rows.append({
            "rank":    rank,
            "lon":     lon,
            "lat":     lat,
            "degree":  degree,
            "city":    city_name,
            "dist_km": dist_km,
        })

    print_table(rows)

    matched = sum(1 for r in rows if r["city"])
    print(f"\n{matched} of {len(rows)} nodes matched a city within {args.radius} km.\n")

    if args.draw_map in ("yes", "y"):
        stem = "junctions_map"
        if args.road_type:
            stem += "_" + args.road_type.lower().replace(" ", "_")
        output_path = BASE / f"{stem}.jpg"
        draw_map(rows, graph, args.road_type, output_path)


if __name__ == "__main__":
    main()
