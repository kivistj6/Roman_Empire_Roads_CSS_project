#!/usr/bin/env python3
"""
analyze_centrality.py — compute degree, betweenness, closeness and eigenvector
centrality for the Roman road network and match top nodes to ancient cities.

Usage:
    python analyze_centrality.py                        # all measures, top 20, 10 km radius
    python analyze_centrality.py --top 30 --radius 15
    python analyze_centrality.py --measure betweenness  # single measure
    python analyze_centrality.py --betweenness-k 1000   # betweenness sample size (speed vs accuracy)
    python analyze_centrality.py --draw-map yes
    python analyze_centrality.py --csv results.csv      # save results to CSV

Scoring strategy:
    Centrality is computed on individual road junctions (nodes). Results are then
    aggregated to city level: for each named city the MAX score across all junctions
    within --radius km is used, so every city appears exactly once. Unnamed junctions
    are spatially deduplicated (greedy NMS at --radius km) before being included.
"""

import argparse
import csv
import json
import math
from pathlib import Path

import networkx as nx
import openpyxl
from pyproj import Transformer

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BASE        = Path(__file__).parent
DATA_PATH   = BASE / "data" / "itinere_roads.geojson"
CITIES_PATH = BASE / "data" / "Hanson2016_CitiesDatabase_OxREP.xlsx"

_to_wgs84 = Transformer.from_crs("EPSG:3395", "EPSG:4326", always_xy=True)

MEASURES = ["degree", "betweenness", "closeness", "eigenvector"]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi    = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2)**2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2)**2
    return R * 2 * math.asin(math.sqrt(a))


def nearest_city(lon, lat, cities, radius_km):
    best_name, best_dist = None, float("inf")
    for city in cities:
        d = haversine_km(lat, lon, city["lat"], city["lon"])
        if d <= radius_km and d < best_dist:
            best_dist = d
            best_name = city["name"]
    return (best_name, best_dist) if best_name else (None, None)


def aggregate_scores_by_city(scores, cities, radius_km, unnamed_nms_km=30.0):
    """
    Aggregate node-level centrality scores to city level.

    For each named city, keeps only the single highest-scoring junction within
    radius_km (max aggregation).  This ensures every city appears exactly once
    regardless of how many road junctions happen to be near it.

    Unnamed junctions (outside all city radii) are spatially deduplicated via
    greedy NMS at unnamed_nms_km so each geographic cluster contributes at most
    one unnamed entry.

    Returns a list of dicts sorted by score descending:
        {"city", "score", "lon", "lat", "dist_km"}
    """
    city_best = {}   # city_name -> {score, lon, lat, dist_km}
    unnamed   = []   # {score, lon, lat}

    for node, score in scores.items():
        lon, lat = node
        city_name, dist_km = nearest_city(lon, lat, cities, radius_km)
        if city_name:
            prev = city_best.get(city_name)
            if prev is None or score > prev["score"]:
                city_best[city_name] = {"score": score, "lon": lon,
                                        "lat": lat, "dist_km": dist_km}
        else:
            unnamed.append({"score": score, "lon": lon, "lat": lat})

    # Spatially deduplicate unnamed nodes via greedy NMS
    unnamed.sort(key=lambda x: x["score"], reverse=True)
    kept_unnamed = []
    for node in unnamed:
        if not any(
            haversine_km(node["lat"], node["lon"], k["lat"], k["lon"]) <= unnamed_nms_km
            for k in kept_unnamed
        ):
            kept_unnamed.append(node)

    result = []
    for name, info in city_best.items():
        result.append({"city": name, "score": info["score"],
                        "lon": info["lon"], "lat": info["lat"],
                        "dist_km": info["dist_km"]})
    for n in kept_unnamed:
        result.append({"city": None, "score": n["score"],
                        "lon": n["lon"], "lat": n["lat"], "dist_km": None})

    result.sort(key=lambda x: x["score"], reverse=True)
    return result


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def load_graph(road_type=None):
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
                lon_b, lat_b = _to_wgs84.transform(line[i+1][0], line[i+1][1])
                a = (round(lon_a, 5), round(lat_a, 5))
                b = (round(lon_b, 5), round(lat_b, 5))
                graph.add_edge(a, b,
                               road_type=feat["properties"].get("Type", ""),
                               cons_per=feat["properties"].get("Cons_per_e"))
    print(f"  {graph.number_of_nodes():,} nodes  |  {graph.number_of_edges():,} edges", flush=True)
    return graph


def load_cities():
    print("Loading cities …", flush=True)
    if not CITIES_PATH.exists():
        print(f"  WARNING: {CITIES_PATH} not found", flush=True)
        return []
    wb = openpyxl.load_workbook(CITIES_PATH, read_only=True, data_only=True)
    ws = wb.active
    headers = [str(c.value).strip() if c.value else "" for c in next(ws.iter_rows(min_row=1, max_row=1))]
    col = {h: i for i, h in enumerate(headers)}
    cities = []
    lon_idx = col.get("Longitude (X)")
    lat_idx = col.get("Latitude (Y)")
    if lon_idx is None or lat_idx is None:
        print("  WARNING: coordinate columns not found", flush=True)
        wb.close()
        return []
    duplicates_skipped = 0
    for row in ws.iter_rows(min_row=2, values_only=True):
        try:
            lon = float(row[lon_idx])
            lat = float(row[lat_idx])
        except (TypeError, ValueError):
            continue
        name = row[col["Ancient Toponym"]] if "Ancient Toponym" in col else None
        name = name or "(unnamed)"
        # Skip if a city with the same name already exists within 30 km
        if any(c["name"] == name and haversine_km(lat, lon, c["lat"], c["lon"]) <= 30.0
               for c in cities):
            duplicates_skipped += 1
            continue
        cities.append({"name": name, "lon": lon, "lat": lat})
    wb.close()
    print(f"  {len(cities):,} cities loaded  ({duplicates_skipped} near-duplicate(s) skipped)", flush=True)
    return cities


# ---------------------------------------------------------------------------
# Centrality computation
# ---------------------------------------------------------------------------

def get_lcc(graph):
    """Return the largest connected component as a subgraph."""
    components = sorted(nx.connected_components(graph), key=len, reverse=True)
    lcc = graph.subgraph(components[0]).copy()
    print(f"  Largest connected component: {lcc.number_of_nodes():,} nodes "
          f"({100 * lcc.number_of_nodes() / graph.number_of_nodes():.0f}% of graph)", flush=True)
    return lcc


def compute_centrality(graph, measure, betweenness_k=500):
    """
    Compute one centrality measure. Returns dict {node: score}.

    Betweenness uses random sampling (k nodes) for speed — set betweenness_k
    higher for more accuracy, lower for speed. Full exact computation on large
    graphs can take hours; k=500 typically takes 1-5 minutes.
    """
    if measure == "degree":
        # Normalise by (n-1) so scores are comparable to other measures
        n = graph.number_of_nodes()
        return {node: deg / (n - 1) for node, deg in graph.degree()}

    elif measure == "betweenness":
        print(f"  Computing betweenness (k={betweenness_k} sample) — may take a few minutes …", flush=True)
        return nx.betweenness_centrality(graph, k=betweenness_k, normalized=True)

    elif measure == "closeness":
        print("  Computing closeness …", flush=True)
        # closeness_centrality handles disconnected graphs per component
        return nx.closeness_centrality(graph)

    elif measure == "eigenvector":
        print("  Computing eigenvector (max 1000 iterations) …", flush=True)
        try:
            return nx.eigenvector_centrality(graph, max_iter=1000, tol=1e-6)
        except nx.PowerIterationFailedConvergence:
            print("  WARNING: eigenvector did not converge — using degree as fallback", flush=True)
            n = graph.number_of_nodes()
            return {node: deg / (n - 1) for node, deg in graph.degree()}

    else:
        raise ValueError(f"Unknown measure: {measure}")


# ---------------------------------------------------------------------------
# Graph simplification
# ---------------------------------------------------------------------------

def simplify_graph(graph):
    """Remove degree-2 nodes by merging their edges (keep only junctions).
    Reduces node count dramatically, making betweenness feasible on large graphs."""
    print("Simplifying graph …", flush=True)
    g = graph.copy()
    to_remove = [n for n, d in g.degree() if d == 2]
    for node in to_remove:
        if node not in g:
            continue
        neighbors = list(g.neighbors(node))
        if len(neighbors) == 2:
            g.add_edge(neighbors[0], neighbors[1])
            g.remove_node(node)
    print(f"  {graph.number_of_nodes():,} → {g.number_of_nodes():,} nodes after simplification", flush=True)
    return g


# ---------------------------------------------------------------------------
# Map drawing
# ---------------------------------------------------------------------------

def draw_map(all_rows, graph, measure_filter, output_path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.collections as mc
    except ImportError:
        print("matplotlib required for --draw-map. pip install matplotlib")
        return

    ROAD_COLORS = {
        "Main Road":      "#b5421a",
        "Secondary Road": "#d4952a",
    }
    DEFAULT_COLOR = "#888888"

    print("Drawing map …", flush=True)

    # Collect road geometries by color
    lines_by_color = {}
    for u, v, data in graph.edges(data=True):
        rtype = data.get("road_type", "")
        color = ROAD_COLORS.get(rtype, DEFAULT_COLOR)
        lines_by_color.setdefault(color, []).append([u, v])

    fig, ax = plt.subplots(figsize=(18, 11), facecolor="#f5f1eb")
    ax.set_facecolor("#f5f1eb")

    for color, lines in lines_by_color.items():
        lw = 0.7 if color == ROAD_COLORS.get("Main Road") else 0.4
        lc = mc.LineCollection(lines, colors=color, linewidths=lw, alpha=0.6)
        ax.add_collection(lc)

    # Draw top nodes — size by rank (1st = biggest)
    cmap = plt.cm.YlOrRd
    n = len(all_rows)
    for row in all_rows:
        score_norm = row["score"] / max(r["score"] for r in all_rows)
        ax.plot(row["lon"], row["lat"], "o",
                color=cmap(0.3 + 0.7 * score_norm),
                markersize=4 + 6 * score_norm,
                zorder=5, markeredgecolor="#1a1a2e", markeredgewidth=0.4)
        if row["rank"] <= 10:
            label = row["city"] if row["city"] else f"#{row['rank']}"
            ax.annotate(label,
                        xy=(row["lon"], row["lat"]),
                        xytext=(4, 4), textcoords="offset points",
                        fontsize=6.5, color="#1a1a2e",
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", alpha=0.6, ec="none"))

    ax.autoscale()
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude", fontsize=9)
    ax.set_ylabel("Latitude", fontsize=9)

    measure_label = measure_filter.capitalize() if measure_filter != "all" else "All measures"
    ax.set_title(f"Roman Road Network — {measure_label} Centrality", fontsize=13, pad=10)

    from matplotlib.lines import Line2D
    legend_items = [
        Line2D([0], [0], color=ROAD_COLORS["Main Road"],      lw=1.5, label="Main Road"),
        Line2D([0], [0], color=ROAD_COLORS["Secondary Road"], lw=1.0, label="Secondary Road"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(0.9),
               markersize=8, label="High centrality node"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=cmap(0.4),
               markersize=5, label="Lower centrality node"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8, framealpha=0.8)

    plt.tight_layout()
    plt.savefig(output_path, format="jpeg", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Map saved → {output_path}", flush=True)


# ---------------------------------------------------------------------------
# Table printing
# ---------------------------------------------------------------------------

def print_table(rows, measure_name):
    print(f"\n{'='*70}")
    print(f"  TOP {len(rows)} NODES — {measure_name.upper()} CENTRALITY")
    print(f"{'='*70}")
    headers = ["#", "Score", "Longitude", "Latitude", "Nearest City", "Dist (km)"]
    columns = [
        [str(r["rank"])                                             for r in rows],
        [f"{r['score']:.6f}"                                        for r in rows],
        [f"{r['lon']:.5f}"                                          for r in rows],
        [f"{r['lat']:.5f}"                                          for r in rows],
        [r["city"] if r["city"] else "NA"                           for r in rows],
        [f"{r['dist_km']:.1f}" if r["dist_km"] is not None else "-" for r in rows],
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

    matched = sum(1 for r in rows if r["city"])
    print(f"\n  {matched}/{len(rows)} nodes matched a city within radius.\n")


# ---------------------------------------------------------------------------
# CSV export
# ---------------------------------------------------------------------------

def save_csv(all_results, path):
    """Save all measures to a single CSV (one row per node-measure combination)."""
    fieldnames = ["measure", "rank", "score", "lon", "lat", "city", "dist_km"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for measure, rows in all_results.items():
            for row in rows:
                writer.writerow({
                    "measure":  measure,
                    "rank":     row["rank"],
                    "score":    round(row["score"], 8),
                    "lon":      row["lon"],
                    "lat":      row["lat"],
                    "city":     row["city"] or "",
                    "dist_km":  round(row["dist_km"], 2) if row["dist_km"] is not None else "",
                })
    print(f"Results saved → {path}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Roman road network centrality analysis.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--top",            type=int,   default=20,           help="Top N nodes to show per measure")
    parser.add_argument("--radius",         type=float, default=10.0,         help="City match radius in km")
    parser.add_argument("--unnamed-nms",    type=float, default=30.0,         help="NMS radius in km for unnamed junction deduplication")
    parser.add_argument("--measure",        type=str,   default="all",        help="Measure to compute: all | degree | betweenness | closeness | eigenvector")
    parser.add_argument("--betweenness-k",  type=int,   default=500,          help="Sample size for betweenness approximation (higher = more accurate but slower)")
    parser.add_argument("--road-type",      type=str,   default=None,         help="'Main Road' | 'Secondary Road' | None for all")
    parser.add_argument("--draw-map",       type=str,   default="no",         help="yes | no")
    parser.add_argument("--csv",            type=str,   default=None,         help="Save results to this CSV file path")
    args = parser.parse_args()

    measures_to_run = MEASURES if args.measure == "all" else [args.measure]

    graph  = load_graph(args.road_type)
    cities = load_cities()

    # Use largest connected component for all measures that need connectivity
    lcc = get_lcc(graph)
    lcc = simplify_graph(lcc)

    all_results = {}

    for measure in measures_to_run:
        print(f"\n--- {measure.upper()} ---", flush=True)
        scores = compute_centrality(lcc, measure, betweenness_k=args.betweenness_k)

        print("  Aggregating scores by city (max per city) …", flush=True)
        city_entries = aggregate_scores_by_city(scores, cities, args.radius,
                                                unnamed_nms_km=args.unnamed_nms)
        named_count  = sum(1 for e in city_entries if e["city"])
        print(f"  {named_count} named cities  |  "
              f"{len(city_entries) - named_count} unnamed clusters", flush=True)
        top_entries = city_entries[: args.top]

        rows = []
        for rank, entry in enumerate(top_entries, start=1):
            rows.append({
                "rank":    rank,
                "score":   entry["score"],
                "lon":     entry["lon"],
                "lat":     entry["lat"],
                "city":    entry["city"],
                "dist_km": entry["dist_km"],
            })

        print_table(rows, measure)
        all_results[measure] = rows

        if args.draw_map in ("yes", "y"):
            stem = f"centrality_{measure}"
            if args.road_type:
                stem += "_" + args.road_type.lower().replace(" ", "_")
            draw_map(rows, graph, measure, BASE / f"{stem}.jpg")

    # Summary: where does Rome rank?
    print("\n" + "="*70)
    print("  ROME RANKING ACROSS MEASURES")
    print("="*70)
    rome_keywords = ["roma", "rome"]
    for measure, rows in all_results.items():
        rome_row = next(
            (r for r in rows if r["city"] and any(kw in r["city"].lower() for kw in rome_keywords)),
            None
        )
        if rome_row:
            print(f"  {measure:15s}  rank #{rome_row['rank']:>3}  score={rome_row['score']:.6f}  city={rome_row['city']}")
        else:
            print(f"  {measure:15s}  Rome not in top {args.top}")
    print()

    if args.csv:
        save_csv(all_results, Path(args.csv))


if __name__ == "__main__":
    main()