import numpy as np
import pandas as pd
import ast
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

POSE_FILE = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semanitc/03.csv"
LABEL_DIR = "/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/03/labels"
VEGETATION_LABEL = 70

veg_percent = []

df = pd.read_csv(POSE_FILE)

frame_x = []
frame_y = []

for i in range(len(df)):
    pose_str = df.loc[i, "pose"]
    rows = pose_str.replace("[", "").replace("]", "").strip().split("\n")
    pose = np.array([np.fromstring(row, sep=" ") for row in rows])

    frame_x.append(pose[0,3])
    frame_y.append(pose[1,3])
    label_file = f"{LABEL_DIR}/{i:06d}.label"

    labels = np.fromfile(label_file, dtype=np.uint32)
    labels = labels & 0xFFFF

    total_points = len(labels)
    veg_points = np.sum(labels == VEGETATION_LABEL)

    veg_percent.append((veg_points / total_points) * 100)
    
cmap = LinearSegmentedColormap.from_list(
    "veg",
    [
        (0.0, "#0033ff"),   # Blue
        (0.5, "#90ee90"),   # Light Green
        (1.0, "#006400")    # Dark Green
    ]
)

plt.figure(figsize=(10,8))

sc = plt.scatter(
    frame_x,
    frame_y,
    c=veg_percent,
    cmap=cmap,
    marker="s",
    s=60,
    vmin=0,
    vmax=100,
    edgecolors="none",
)

plt.colorbar(sc, label="Vegetation Percentage (%)")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("Vegetation Heatmap - Sequence 03")
plt.axis("equal")
plt.tight_layout()
plt.show()
