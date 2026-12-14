import folium
import osmnx as ox
import networkx as nx

# ---------- CHANGE THIS ----------
START_LAT = 48.946965       # Frame 0 latitude
START_LON = 8.413856        # Frame 0 longitude

END_LAT = 48.946364         # Frame 800 latitude
END_LON = 8.420795          # Frame 800 longitude

SEARCH_DISTANCE_M = 1500    # OSM road network search radius
OUTPUT_HTML = "trajectory_map_seq03.html"
# --------------------------------

# Download OSM driving network around the route
center_lat = (START_LAT + END_LAT) / 2
center_lon = (START_LON + END_LON) / 2

print("Downloading OSM road network...")

G = ox.graph.graph_from_point(
    (center_lat, center_lon),
    dist=SEARCH_DISTANCE_M,
    network_type="drive",
    simplify=True
)

# Find nearest OSM road nodes to the exact KITTI GPS start/end points
start_node, start_dist = ox.distance.nearest_nodes(
    G, X=START_LON, Y=START_LAT, return_dist=True
)

end_node, end_dist = ox.distance.nearest_nodes(
    G, X=END_LON, Y=END_LAT, return_dist=True
)

print(f"Nearest start road node distance: {start_dist:.1f} m")
print(f"Nearest end road node distance:   {end_dist:.1f} m")

# Find shortest driving route
route = nx.shortest_path(
    G, start_node, end_node, weight="length"
)

# Convert OSM route nodes to [latitude, longitude]
route_points = [
    (G.nodes[node]["y"], G.nodes[node]["x"])
    for node in route
]

# Create map
m = folium.Map(
    location=[START_LAT, START_LON],
    zoom_start=15,
    tiles="OpenStreetMap"
)

# Draw OSM route
folium.PolyLine(
    route_points,
    color="red",
    weight=5,
    opacity=0.9,
    popup="OSM shortest driving route"
).add_to(m)

# Mark exact KITTI GPS coordinates
folium.Marker(
    [START_LAT, START_LON],
    popup="KITTI Seq 03 - Frame 0",
    tooltip="Frame 0 - Start",
    icon=folium.Icon(color="green")
).add_to(m)

folium.Marker(
    [END_LAT, END_LON],
    popup="KITTI Seq 03 - Frame 800",
    tooltip="Frame 800 - End",
    icon=folium.Icon(color="blue")
).add_to(m)

# Fit map to start/end
m.fit_bounds([
    [START_LAT, START_LON],
    [END_LAT, END_LON]
])

m.save(OUTPUT_HTML)

print(f"Saved map to: {OUTPUT_HTML}")
print(f"OSM route contains {len(route_points)} road nodes.")
