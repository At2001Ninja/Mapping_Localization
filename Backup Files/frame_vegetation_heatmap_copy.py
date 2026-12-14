import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

OXTS_DIR = "/home/hs-coburg.de/nir6645s/dataset/2011_10_03_drive_0034_sync/2011_10_03/2011_10_03_drive_0034_sync/oxts/data"
LABEL_DIR = "/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/02/labels"
VEGETATION_LABEL = 70

veg_percent = []

frame_x = []
frame_y = []

for i in range(len(veg_percent)):
    oxts_file = f"{OXTS_DIR}/{i:010d}.txt"
    data = np.loadtxt(oxts_file)
    
    if i == 0:
        print("GPS:", data[0], data[1])

    frame_y.append(data[0])  # Latitude
    frame_x.append(data[1])  # Longitude

    label_file = f"{LABEL_DIR}/{i:06d}.label"

    labels = np.fromfile(label_file, dtype=np.uint32)
    labels = labels & 0xFFFF

    total_points = len(labels)
    veg_points = np.sum(labels == VEGETATION_LABEL)

    veg_percent.append((veg_points / total_points) * 100)

cmap = LinearSegmentedColormap.from_list(
    "veg",
    [
        (0.0, "#0033ff"),
        (0.5, "#90ee90"),
        (1.0, "#006400")
    ]
)

plt.figure(figsize=(10, 8))

sc = plt.scatter(
    frame_x,
    frame_y,
    c=veg_percent,
    cmap=cmap,
    marker="s",
    s=60,
    vmin=0,
    vmax=100,
    edgecolors="none"
)

plt.colorbar(sc, label="Vegetation Percentage (%)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.title("Vegetation Heatmap - Sequence 02")
plt.axis("equal")
plt.tight_layout()
plt.show()
