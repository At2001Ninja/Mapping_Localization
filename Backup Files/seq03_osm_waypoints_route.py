import osmnx as ox
import networkx as nx
import matplotlib.pyplot as plt
import folium

# ============================================================
# KITTI Seq 03 GPS WAYPOINTS
# Frame 0 -> Frame 800
# ============================================================

WAYPOINTS = [
    (48.946965, 8.413856),  # Frame 0
    (48.947338, 8.414140),  # Point 2
    (48.947196, 8.414687),  # Point 3
    (48.947064, 8.415366),  # Point 4
    (48.947116, 8.416160),  # Point 5
    (48.947171, 8.417177),  # Point 6
    (48.946903, 8.418241),  # Point 7
    (48.946629, 8.419156),  # Point 8
    (48.946474, 8.420073),  # Point 9
    (48.946364, 8.420795),  # Frame 800
]

FRAME_LABELS = [
    "Frame 0",
    "Point 2",
    "Point 3",
    "Point 4",
    "Point 5",
    "Point 6",
    "Point 7",
    "Point 8",
    "Point 9",
    "Frame 800",
]

# Extra area around the GPS points, in metres
PADDING_M = 300

OUTPUT_PNG = "seq03_osm_route.png"
OUTPUT_HTML = "seq03_osm_route.html"


# ============================================================
# 1. DOWNLOAD OSM ROAD NETWORK
# ============================================================

lats = [p[0] for p in WAYPOINTS]
lons = [p[1] for p in WAYPOINTS]

center_lat = (min(lats) + max(lats)) / 2
center_lon = (min(lons) + max(lons)) / 2

print("Downloading OSM driving network...")
print(f"Center: {center_lat:.6f}, {center_lon:.6f}")

G = ox.graph.graph_from_point(
    (center_lat, center_lon),
    dist=PADDING_M + 500,
    network_type="drive",
    simplify=True,
    retain_all=True,
)

print(f"OSM graph: {len(G.nodes):,} nodes, {len(G.edges):,} edges")


# ============================================================
# 2. MATCH EACH KITTI GPS POINT TO THE NEAREST OSM NODE
# ============================================================

xs = [p[1] for p in WAYPOINTS]  # longitude
ys = [p[0] for p in WAYPOINTS]  # latitude

nearest_nodes, distances = ox.distance.nearest_nodes(
    G,
    X=xs,
    Y=ys,
    return_dist=True,
)

print("\nGPS -> nearest OSM node:")
for i, (point, node, distance) in enumerate(
    zip(WAYPOINTS, nearest_nodes, distances)
):
    print(
        f"{FRAME_LABELS[i]:>10}: "
        f"GPS=({point[0]:.6f}, {point[1]:.6f})  "
        f"OSM distance={distance:.1f} m"
    )


# ============================================================
# 3. CONNECT EACH CONSECUTIVE WAYPOINT
# ============================================================

full_route = []

print("\nCalculating route between consecutive GPS points...")

for i in range(len(nearest_nodes) - 1):

    start_node = int(nearest_nodes[i])
    end_node = int(nearest_nodes[i + 1])

    try:
        segment = nx.shortest_path(
            G,
            start_node,
            end_node,
            weight="length",
        )
    except nx.NetworkXNoPath:
        print(
            f"WARNING: No route found between "
            f"{FRAME_LABELS[i]} and {FRAME_LABELS[i + 1]}"
        )
        continue

    if i == 0:
        full_route.extend(segment)
    else:
        full_route.extend(segment[1:])

    print(
        f"{FRAME_LABELS[i]} -> {FRAME_LABELS[i + 1]}: "
        f"{len(segment)} OSM nodes"
    )


# Remove duplicate nodes while preserving order
clean_route = []
for node in full_route:
    if not clean_route or node != clean_route[-1]:
        clean_route.append(node)

print(f"\nFinal OSM route: {len(clean_route)} nodes")


# ============================================================
# 4. CALCULATE OSM ROUTE LENGTH
# ============================================================

route_length_m = 0.0

for u, v in zip(clean_route[:-1], clean_route[1:]):
    edge_data = G.get_edge_data(u, v)

    if edge_data:
        # Select the shortest parallel edge
        length = min(
            data.get("length", 0.0)
            for data in edge_data.values()
        )
        route_length_m += length

print(f"OSM route length: {route_length_m:.1f} m")


# ============================================================
# 5. CREATE STATIC OSM ROAD MAP
#    (NO OSM TILE SERVER, so no 403 tile problem)
# ============================================================

fig, ax = ox.plot_graph(
    G,
    figsize=(12, 10),
    node_size=0,
    edge_color="lightgray",
    edge_linewidth=1.2,
    show=False,
    close=False,
)

# Route coordinates
route_x = [G.nodes[n]["x"] for n in clean_route]
route_y = [G.nodes[n]["y"] for n in clean_route]

ax.plot(
    route_x,
    route_y,
    linewidth=4,
    color="red",
    label="Seq 03 OSM route",
    zorder=5,
)

# GPS waypoint markers
ax.scatter(
    xs,
    ys,
    s=45,
    color="blue",
    edgecolors="white",
    linewidths=1,
    zorder=6,
)

# Labels
for i, (lat, lon) in enumerate(WAYPOINTS):
    ax.text(
        lon,
        lat,
        f"  {FRAME_LABELS[i]}",
        fontsize=8,
        zorder=7,
    )

ax.set_title(
    f"KITTI Seq 03 — OSM Route from GPS Waypoints\n"
    f"OSM route length: {route_length_m:.1f} m"
)

ax.legend()
plt.tight_layout()
plt.savefig(OUTPUT_PNG, dpi=250, bbox_inches="tight")
plt.close()

print(f"\nSaved static OSM map: {OUTPUT_PNG}")


# ============================================================
# 6. CREATE HTML MAP WITHOUT OSM TILE SERVER
#    (avoids 403 tile errors)
# ============================================================

m = folium.Map(
    location=[WAYPOINTS[0][0], WAYPOINTS[0][1]],
    zoom_start=16,
    tiles=None,
)

# Route
folium.PolyLine(
    [(G.nodes[n]["y"], G.nodes[n]["x"]) for n in clean_route],
    color="red",
    weight=6,
    opacity=0.9,
    tooltip="Seq 03 OSM route",
).add_to(m)

# GPS waypoints
for i, (lat, lon) in enumerate(WAYPOINTS):
    color = "green" if i == 0 else "blue" if i == len(WAYPOINTS) - 1 else "orange"

    folium.Marker(
        [lat, lon],
        popup=FRAME_LABELS[i],
        tooltip=FRAME_LABELS[i],
        icon=folium.Icon(color=color),
    ).add_to(m)

m.fit_bounds([
    [min(lats), min(lons)],
    [max(lats), max(lons)],
])

m.save(OUTPUT_HTML)

print(f"Saved HTML route map: {OUTPUT_HTML}")
print("\nDONE.")
