import folium
import numpy as np

# ---------- CHANGE THIS ----------
OXTS_FOLDER = "/home/hs-coburg.de/nir6645s/dataset/2011_09_30_drive_0034_sync/2011_09_30/2011_09_30_drive_0034_sync/oxts/data"   # folder containing 000000.txt, 000001.txt, ...
OUTPUT_HTML = "trajectory_map_seq10.html"
# ----------------------------------

import glob

lats = []
lons = []

files = sorted(glob.glob(f"{OXTS_FOLDER}/*.txt"))

for f in files:
    vals = open(f).read().split()
    lat = float(vals[0])
    lon = float(vals[1])
    lats.append(lat)
    lons.append(lon)

# center map on first GPS point (starting location)
start_lat = lats[0]
start_lon = lons[0]

m = folium.Map(location=[start_lat, start_lon], zoom_start=17, tiles="OpenStreetMap")

# build list of [lat, lon] pairs for the line
points = list(zip(lats, lons))

folium.PolyLine(points, color="red", weight=3, opacity=0.9).add_to(m)

# mark start and end
folium.Marker([lats[0], lons[0]], popup="Start", icon=folium.Icon(color="green")).add_to(m)
folium.Marker([lats[-1], lons[-1]], popup="End", icon=folium.Icon(color="blue")).add_to(m)

m.save(OUTPUT_HTML)
print(f"Saved map to {OUTPUT_HTML}, open it in a browser.")
