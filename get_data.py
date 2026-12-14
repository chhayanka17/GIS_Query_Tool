import osmnx as ox

# Centre point between Bhilai and Durg, with a 9 km radius
center = (21.20, 81.33)   # (latitude, longitude)
radius_m = 9000

layers = {
    "roads":     {"highway": True},
    "schools":   {"amenity": "school"},
    "water":     {"natural": "water"},
    "hospitals": {"amenity": "hospital"},
}

for name, tags in layers.items():
    try:
        gdf = ox.features_from_point(center, tags=tags, dist=radius_m).reset_index(drop=True)
        cols = [c for c in ["name"] if c in gdf.columns]
        gdf = gdf[cols + ["geometry"]].to_crs(32644)   # metres, so "100 m" is real
        gdf.to_file("osm.gpkg", layer=name, driver="GPKG")
        print(name, len(gdf))
    except Exception as e:
        print(name, "FAILED:", e)