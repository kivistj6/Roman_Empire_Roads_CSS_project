import json
import math
import bisect
from io import BytesIO
from gzip import GzipFile
from pathlib import Path

import networkx as nx
import openpyxl
from pyproj import Transformer
from flask import Flask, jsonify, render_template, request, make_response

# Coordinate transformer: EPSG:3395 (World Mercator) → EPSG:4326 (WGS84)
_to_wgs84 = Transformer.from_crs("EPSG:3395", "EPSG:4326", always_xy=True)

app = Flask(__name__)

# ---------------------------------------------------------------------------
# Data loading & graph construction
# ---------------------------------------------------------------------------

DATA_PATH = Path(__file__).parent / "data" / "itinere_roads.geojson"
CITIES_PATH = Path(__file__).parent / "data" / "Hanson2016_CitiesDatabase_OxREP.xlsx"

# Simplified features ready for serving (lighter geometry, trimmed props)
FEATURES: list = []
# Per-feature bounding boxes for fast spatial filtering: [(min_lon, min_lat, max_lon, max_lat), ...]
FEATURE_BBOXES: list = []
# NetworkX graph: nodes are coordinate tuples, edges carry road properties
ROAD_GRAPH: nx.Graph = nx.Graph()

# Cities loaded from the Excel database
CITIES_DATA: list = []
# Graph nodes sorted by latitude for fast spatial pre-filtering
NODES_SORTED: list = []
# Parallel list of latitudes only, for bisect binary search
NODES_LATS: list = []
# In-memory cache: radius_km (rounded to 1 decimal) -> city list with road counts
_city_road_cache: dict = {}

# Distinct values for each filterable field (populated on load)
FILTER_OPTIONS: dict = {}

FILTERABLE_FIELDS = [
    "Name",
    "Type",
    "Bibliograp",
    "Cons_per_e",
    "Itinerary",
]

# Properties to keep in API responses (drop Shape_Leng, InLine_FID, etc.)
KEEP_PROPS = {
    "Name", "Type", "Route_Type", "Lower_Date", "Low_Date_E",
    "Upper_Date", "Up_Date_E", "Descriptio", "Citation",
    "Bibliograp", "Cons_per_e", "Itinerary", "Segment_s",
    "Avg_Slope", "passabilit",
}


# ---------------------------------------------------------------------------
# Spatial helpers
# ---------------------------------------------------------------------------


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Return great-circle distance in kilometres between two WGS84 points."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    return R * 2 * math.asin(math.sqrt(a))


def _safe_year(val) -> "int | None":
    """Convert an Excel cell value to an integer year, or None if not convertible."""
    if val is None:
        return None
    # datetime objects (Excel date-formatted cells) – take the year
    if hasattr(val, "year"):
        return int(val.year)
    try:
        return int(float(val))
    except (TypeError, ValueError):
        return None


# ---------------------------------------------------------------------------
# Geometry simplification (Ramer-Douglas-Peucker)
# ---------------------------------------------------------------------------

def _perp_distance(pt, line_start, line_end):
    """Perpendicular distance from pt to line segment (line_start→line_end)."""
    dx = line_end[0] - line_start[0]
    dy = line_end[1] - line_start[1]
    if dx == 0 and dy == 0:
        return math.hypot(pt[0] - line_start[0], pt[1] - line_start[1])
    t = ((pt[0] - line_start[0]) * dx + (pt[1] - line_start[1]) * dy) / (dx * dx + dy * dy)
    t = max(0, min(1, t))
    proj_x = line_start[0] + t * dx
    proj_y = line_start[1] + t * dy
    return math.hypot(pt[0] - proj_x, pt[1] - proj_y)


def _simplify_line(coords, epsilon=500):
    """Ramer-Douglas-Peucker line simplification. epsilon in source CRS units (meters)."""
    if len(coords) <= 2:
        return coords

    # Find the point with the maximum distance from the line start→end
    dmax = 0
    idx = 0
    for i in range(1, len(coords) - 1):
        d = _perp_distance(coords[i], coords[0], coords[-1])
        if d > dmax:
            dmax = d
            idx = i

    if dmax > epsilon:
        left = _simplify_line(coords[: idx + 1], epsilon)
        right = _simplify_line(coords[idx:], epsilon)
        return left[:-1] + right
    else:
        return [coords[0], coords[-1]]


def _reproject_coord(coord):
    """Transform from EPSG:3395 to WGS84 and round to 5 decimal places (~1m)."""
    lon, lat = _to_wgs84.transform(coord[0], coord[1])
    return [round(lon, 5), round(lat, 5)]


def _simplify_feature(feat):
    """Return a new feature with simplified geometry and trimmed properties."""
    new_coords = []
    min_lon = min_lat = float("inf")
    max_lon = max_lat = float("-inf")

    for line in feat["geometry"]["coordinates"]:
        simplified = _simplify_line(line, epsilon=500)
        reprojected = [_reproject_coord(c) for c in simplified]
        # Skip degenerate lines
        if len(reprojected) < 2:
            continue
        new_coords.append(reprojected)
        for c in reprojected:
            min_lon = min(min_lon, c[0])
            min_lat = min(min_lat, c[1])
            max_lon = max(max_lon, c[0])
            max_lat = max(max_lat, c[1])

    if not new_coords:
        return None, None

    props = {k: v for k, v in feat["properties"].items() if k in KEEP_PROPS}
    new_feat = {
        "type": "Feature",
        "geometry": {"type": "MultiLineString", "coordinates": new_coords},
        "properties": props,
    }
    bbox = (min_lon, min_lat, max_lon, max_lat)
    return new_feat, bbox


# ---------------------------------------------------------------------------
# Gzip helper
# ---------------------------------------------------------------------------

def _gzip_response(data):
    """Return a gzipped Flask response for the given dict/list."""
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    buf = BytesIO()
    with GzipFile(fileobj=buf, mode="wb") as gz:
        gz.write(content.encode("utf-8"))
    resp = make_response(buf.getvalue())
    resp.headers["Content-Encoding"] = "gzip"
    resp.headers["Content-Type"] = "application/json"
    resp.headers["Vary"] = "Accept-Encoding"
    return resp


def _load_data():
    """Load the GeoJSON file, populate FEATURES, ROAD_GRAPH and FILTER_OPTIONS."""

    with open(DATA_PATH, "r", encoding="utf-8") as f:
        raw = json.load(f)

    # Collect unique filter values
    field_sets = {field: set() for field in FILTERABLE_FIELDS}

    total_original_pts = 0
    total_simplified_pts = 0

    for feat in raw["features"]:
        props = feat["properties"]

        # --- build graph edges (reprojected to WGS84) -------------------
        coords = feat["geometry"].get("coordinates", [])
        for line in coords:
            total_original_pts += len(line)
            for i in range(len(line) - 1):
                lon_a, lat_a = _to_wgs84.transform(line[i][0], line[i][1])
                lon_b, lat_b = _to_wgs84.transform(line[i + 1][0], line[i + 1][1])
                a = (round(lon_a, 5), round(lat_a, 5))
                b = (round(lon_b, 5), round(lat_b, 5))
                ROAD_GRAPH.add_edge(
                    a,
                    b,
                    name=props.get("Name"),
                    road_type=props.get("Type"),
                    bibliograp=props.get("Bibliograp"),
                    cons_per=props.get("Cons_per_e"),
                    itinerary=props.get("Itinerary"),
                    lower_date=props.get("Lower_Date"),
                    upper_date=props.get("Upper_Date"),
                    avg_slope=props.get("Avg_Slope"),
                    segment=props.get("Segment_s"),
                )

        # --- simplify for serving --------------------------------------
        simplified, bbox = _simplify_feature(feat)
        if simplified is not None:
            FEATURES.append(simplified)
            FEATURE_BBOXES.append(bbox)
            for line in simplified["geometry"]["coordinates"]:
                total_simplified_pts += len(line)

        # --- collect filter options -------------------------------------
        for field in FILTERABLE_FIELDS:
            val = props.get(field)
            if val is not None:
                field_sets[field].add(val)

    FILTER_OPTIONS.update(
        {field: sorted(vals) for field, vals in field_sets.items()}
    )

    # Build lat-sorted node list for fast spatial lookups
    NODES_SORTED.extend(sorted(ROAD_GRAPH.nodes(), key=lambda n: n[1]))
    NODES_LATS.extend(n[1] for n in NODES_SORTED)

    # Load cities from Excel
    if CITIES_PATH.exists():
        wb = openpyxl.load_workbook(CITIES_PATH, read_only=True, data_only=True)
        ws = wb.active
        headers = [str(cell.value).strip() if cell.value is not None else "" for cell in next(ws.iter_rows(min_row=1, max_row=1))]
        col = {h: i for i, h in enumerate(headers)}
        print(f"Cities Excel headers: {headers}")

        # Validate required columns exist before iterating rows
        missing = [c for c in ("Longitude (X)", "Latitude (Y)") if c not in col]
        if missing:
            print(f"WARNING: cities file missing required columns {missing}; available: {list(col.keys())}")
        else:
            lon_idx = col["Longitude (X)"]
            lat_idx = col["Latitude (Y)"]
            for row in ws.iter_rows(min_row=2, values_only=True):
                try:
                    lon = float(row[lon_idx])
                    lat = float(row[lat_idx])
                except (TypeError, ValueError):
                    continue
                CITIES_DATA.append({
                    "ancient": row[col["Ancient Toponym"]] if "Ancient Toponym" in col else None,
                    "modern": row[col["Modern Toponym"]] if "Modern Toponym" in col else None,
                    "province": row[col["Province"]] if "Province" in col else None,
                    "country": row[col["Country"]] if "Country" in col else None,
                    "start_date": row[col["Start Date"]] if "Start Date" in col else None,
                    "end_date": row[col["End Date"]] if "End Date" in col else None,
                    "lon": lon,
                    "lat": lat,
                })
        wb.close()
        print(f"Loaded {len(CITIES_DATA)} cities from {CITIES_PATH.name}")
    else:
        print(f"Warning: cities file not found at {CITIES_PATH}")

    print(
        f"Loaded {len(FEATURES)} road features, "
        f"graph has {ROAD_GRAPH.number_of_nodes()} nodes and "
        f"{ROAD_GRAPH.number_of_edges()} edges. "
        f"Geometry: {total_original_pts} → {total_simplified_pts} points "
        f"({100 * total_simplified_pts / max(total_original_pts, 1):.0f}%)"
    )


# ---------------------------------------------------------------------------
# Filtering helpers
# ---------------------------------------------------------------------------


def _matches(props: dict, filters: dict) -> bool:
    """Return True if a feature's properties match all active filters."""
    name_q = filters.get("name")
    if name_q:
        val = props.get("Name") or ""
        if name_q.lower() not in val.lower():
            return False

    type_q = filters.get("type")
    if type_q:
        if props.get("Type") != type_q:
            return False

    bib_q = filters.get("bibliograp")
    if bib_q:
        val = props.get("Bibliograp") or ""
        if bib_q.lower() not in val.lower():
            return False

    cons_q = filters.get("cons_per")
    if cons_q:
        val = props.get("Cons_per_e") or ""
        if cons_q.lower() not in val.lower():
            return False

    itin_q = filters.get("itinerary")
    if itin_q:
        val = props.get("Itinerary") or ""
        if itin_q.lower() not in val.lower():
            return False

    date_from = filters.get("date_from")
    date_to = filters.get("date_to")
    if date_from is not None or date_to is not None:
        lower = props.get("Lower_Date")
        upper = props.get("Upper_Date")
        if lower is None or upper is None or lower == 9999 or upper == 9999:
            return False
        if date_from is not None and upper < date_from:
            return False
        if date_to is not None and lower > date_to:
            return False

    # Not-null filters
    not_null = filters.get("not_null", set())
    if "name" in not_null and not props.get("Name"):
        return False
    if "bibliograp" in not_null and not props.get("Bibliograp"):
        return False
    if "cons_per" in not_null and not props.get("Cons_per_e"):
        return False
    if "itinerary" in not_null and not props.get("Itinerary"):
        return False
    if "dates" in not_null:
        lower = props.get("Lower_Date")
        upper = props.get("Upper_Date")
        if lower is None or upper is None or lower == 9999 or upper == 9999:
            return False

    return True


def _bbox_overlaps(feat_bbox, view_bbox):
    """Check if feature bbox overlaps the viewport bbox."""
    # feat_bbox / view_bbox: (min_lon, min_lat, max_lon, max_lat)
    if feat_bbox[2] < view_bbox[0] or feat_bbox[0] > view_bbox[2]:
        return False
    if feat_bbox[3] < view_bbox[1] or feat_bbox[1] > view_bbox[3]:
        return False
    return True

# ---------------------------------------------------------------------------
# Centrality measures
# ---------------------------------------------------------------------------

def compute_betweenness():
    return nx.betweenness_centrality(ROAD_GRAPH, normalized=True)

def compute_closeness():
    return nx.closeness_centrality(ROAD_GRAPH)

def compute_eigenvector():
    return nx.eigenvector_centrality(ROAD_GRAPH, max_iter=1000)

# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/cities")
def cities():
    return render_template("cities.html")


@app.route("/api/filter-options")
def filter_options():
    """Return the distinct values available for each filterable field."""
    return jsonify(FILTER_OPTIONS)


@app.route("/api/roads")
def roads():
    """Return filtered GeoJSON. Supports bbox + attribute filters. Gzipped."""
    filters = {}

    if request.args.get("name"):
        filters["name"] = request.args["name"]
    if request.args.get("type"):
        filters["type"] = request.args["type"]
    if request.args.get("bibliograp"):
        filters["bibliograp"] = request.args["bibliograp"]
    if request.args.get("cons_per"):
        filters["cons_per"] = request.args["cons_per"]
    if request.args.get("itinerary"):
        filters["itinerary"] = request.args["itinerary"]
    if request.args.get("not_null"):
        filters["not_null"] = set(request.args["not_null"].split(","))
    if request.args.get("date_from"):
        try:
            filters["date_from"] = float(request.args["date_from"])
        except ValueError:
            pass
    if request.args.get("date_to"):
        try:
            filters["date_to"] = float(request.args["date_to"])
        except ValueError:
            pass

    # Bounding box: bbox=min_lon,min_lat,max_lon,max_lat
    view_bbox = None
    bbox_param = request.args.get("bbox")
    if bbox_param:
        try:
            parts = [float(x) for x in bbox_param.split(",")]
            if len(parts) == 4:
                view_bbox = tuple(parts)
        except ValueError:
            pass

    has_filters = bool(filters)
    result = []

    for i, feat in enumerate(FEATURES):
        # Spatial filter
        if view_bbox and not _bbox_overlaps(FEATURE_BBOXES[i], view_bbox):
            continue
        # Attribute filter
        if has_filters and not _matches(feat["properties"], filters):
            continue
        result.append(feat)

    geojson = {"type": "FeatureCollection", "features": result}

    # Use gzip for responses above a threshold
    accept = request.headers.get("Accept-Encoding", "")
    if "gzip" in accept:
        return _gzip_response(geojson)
    return jsonify(geojson)


@app.route("/api/cities")
def api_cities():
    """Return city list with road-branch counts for a given radius (km).

    A city's road count is the number of boundary-crossing graph edges:
    edges where exactly one endpoint lies within `radius` km of the city centre.
    Results are cached in memory per radius value.
    """
    try:
        radius_km = float(request.args.get("radius", 10.0))
    except ValueError:
        radius_km = 10.0
    radius_km = max(0.5, min(100.0, radius_km))
    return jsonify(_get_city_roads(radius_km))


def _get_city_roads(radius_km: float) -> list:
    """Compute (or return cached) city road counts for the given radius."""
    cache_key = round(radius_km, 1)
    if cache_key in _city_road_cache:
        return _city_road_cache[cache_key]

    result = []
    for city in CITIES_DATA:
        clat, clon = city["lat"], city["lon"]

        # Bounding box pre-filter: degrees per km
        dlat = radius_km / 111.0
        dlon = radius_km / (111.0 * max(math.cos(math.radians(clat)), 1e-6))
        lat_min, lat_max = clat - dlat, clat + dlat
        lon_min, lon_max = clon - dlon, clon + dlon

        # Binary search to first node within lat band, then scan forward
        nodes_inside = set()
        lo = bisect.bisect_left(NODES_LATS, lat_min)
        for node in NODES_SORTED[lo:]:
            nlat = node[1]  # NODES_SORTED stores (lon, lat)
            if nlat > lat_max:
                break
            nlon = node[0]
            if lon_min <= nlon <= lon_max:
                if _haversine_km(clat, clon, nlat, nlon) <= radius_km:
                    nodes_inside.add(node)

        # Count boundary-crossing edges (one end inside, one outside)
        road_count = 0
        for node in nodes_inside:
            for neighbor in ROAD_GRAPH.neighbors(node):
                if neighbor not in nodes_inside:
                    road_count += 1

        result.append({
            "ancient": city["ancient"],
            "modern": city["modern"],
            "province": city["province"],
            "country": city["country"],
            "start_date": _safe_year(city["start_date"]),
            "end_date": _safe_year(city["end_date"]),
            "lon": city["lon"],
            "lat": city["lat"],
            "road_count": road_count,
        })

    result.sort(key=lambda c: c["road_count"], reverse=True)
    _city_road_cache[cache_key] = result
    return result


@app.route("/api/graph/stats")
def graph_stats():
    """Basic statistics about the road network graph."""
    return jsonify(
        {
            "nodes": ROAD_GRAPH.number_of_nodes(),
            "edges": ROAD_GRAPH.number_of_edges(),
            "connected_components": nx.number_connected_components(ROAD_GRAPH),
        }
    )

@app.route("/api/graph/centrality")
def graph_centrality():
    sample_nodes = list(ROAD_GRAPH.nodes())[:20000]
    subgraph = ROAD_GRAPH.subgraph(sample_nodes)

    bet = nx.betweenness_centrality(subgraph)
    clo = nx.closeness_centrality(subgraph)
    eig = nx.eigenvector_centrality(subgraph, max_iter=500)

    def top_n(d):
        return sorted(d.items(), key=lambda x: x[1], reverse=True)[:20]

    return jsonify({
        "betweenness": top_n(bet),
        "closeness": top_n(clo),
        "eigenvector": top_n(eig),
    })

@app.route("/api/graph/degree")
def graph_degree():
    deg = dict(ROAD_GRAPH.degree())

    top = sorted(deg.items(), key=lambda x: x[1], reverse=True)[:20]

    return jsonify({
        "degree": top
    })


def _precompute_cities(radius_km: float) -> None:
    """Run city road-count computation at startup so the first request is instant."""
    if not CITIES_DATA:
        return
    print(f"Pre-computing city road counts for radius={radius_km} km …")
    _get_city_roads(radius_km)
    print(f"Pre-computation done ({len(_city_road_cache.get(round(radius_km, 1), []))} cities cached).")


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

_load_data()
_precompute_cities(10.0)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
