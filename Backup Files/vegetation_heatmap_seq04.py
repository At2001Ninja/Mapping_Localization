import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

POSE_FILE = "/home/hs-coburg.de/nir6645s/dataset/dataset/poses/04.txt"
LABEL_DIR = "/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/04/labels"
VEGETATION_LABEL = 70

veg_percent = []

# Read KITTI ground-truth poses
poses = np.loadtxt(POSE_FILE)

frame_x = []
frame_y = []

for i in range(len(poses)):

    pose = poses[i].reshape(3, 4)

    frame_x.append(pose[0, 3])
    frame_y.append(pose[2, 3])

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

plt.figure(figsize=(11, 7))

sc = plt.scatter(
    frame_x,
    frame_y,
    c=veg_percent,
    cmap=cmap,
    marker="s",
    s=45,
    vmin=0,
    vmax=100,
    edgecolors="none"
)

cbar = plt.colorbar(sc, label="Vegetation Percentage (%)", pad=0.02)

plt.xlabel("X (m)")
plt.ylabel("Z (m)")
plt.title("Vegetation Heatmap - Sequence 04")
plt.axis("equal")
plt.tight_layout()

plt.savefig(
    "vegetation_heatmap_seq04.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
