import geopandas as gpd

LAYERS = ["roads", "schools", "water", "hospitals"]
MODES = ["within", "beyond"]
_cache = {}
_zones = {}

def load(name):
    if name not in _cache:
        _cache[name] = gpd.read_file("osm.gpkg", layer=name)
    return _cache[name]

def get_zone(layer, d):
    key = (layer, d)
    if key not in _zones:
        _zones[key] = load(layer).geometry.buffer(d).union_all()
    return _zones[key]

def validate(spec):
    """Reject anything the LLM got wrong before it touches the data."""
    if spec.get("target") not in LAYERS:
        raise ValueError(f"Unknown target layer: {spec.get('target')}")
    if spec.get("near") is not None:
        if spec["near"] not in LAYERS:
            raise ValueError(f"Unknown 'near' layer: {spec['near']}")
        d = spec.get("distance_m")
        if not isinstance(d, (int, float)) or not (1 <= d <= 50000):
            raise ValueError(f"Bad distance: {d}")
        if spec.get("mode", "within") not in MODES:
            raise ValueError(f"Bad mode: {spec.get('mode')}")

def run_query(spec):
    validate(spec)
    target = load(spec["target"])
    if spec.get("near") is None:
        return target
    zone = get_zone(spec["near"], spec["distance_m"])
    inside = target.geometry.intersects(zone)
    return target[inside] if spec.get("mode", "within") == "within" else target[~inside]

if __name__ == "__main__":
    tests = [
        {"target": "schools"},
        {"target": "schools", "near": "roads", "distance_m": 100, "mode": "within"},
        {"target": "hospitals", "near": "water", "distance_m": 500, "mode": "within"},
        {"target": "schools", "near": "water", "distance_m": 300, "mode": "beyond"},
    ]
    for t in tests:
        print(t, "->", len(run_query(t)), "results")