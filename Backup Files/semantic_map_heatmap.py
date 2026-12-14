\
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt

# ---------- Edit paths ----------
PCD_FILE   = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/semantic_map/pcd_semanitc_map_sequence-00_vc-100cm.pcd"
POSE_FILE  = "/home/hs-coburg.de/nir6645s/dataset/dataset/poses/00.txt"
BIN_FILE   = "/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/00/velodyne/000000.bin"
LABEL_FILE = "/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/00/labels/000000.label"

VEGETATION_LABEL = 70
GRID_SIZE = 1.0

# ---------- Read semantic map ----------
pcd = o3d.io.read_point_cloud(PCD_FILE)
map_pts = np.asarray(pcd.points)

# ---------- Read all poses ----------
poses = np.loadtxt(POSE_FILE).reshape(-1,12)

frame_x = []
frame_y = []
frame_density = []

# ---------- Process all frames ----------
for i in range(len(poses)):

    bin_file = f"/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/00/velodyne/{i:06d}.bin"
    label_file = f"/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/00/labels/{i:06d}.label"

    scan = np.fromfile(bin_file, dtype=np.float32).reshape(-1,4)[:,:3]

    labels = np.fromfile(label_file, dtype=np.uint32)
    labels = labels & 0xFFFF

    veg = scan[labels == VEGETATION_LABEL]

    if len(veg) == 0:
        continue

    T = np.eye(4)
    T[:3,:] = poses[i].reshape(3,4)

frame_x.append(T[0,3])
frame_y.append(T[1,3])
frame_density.append(len(veg))


# ---------- Plot ----------
plt.figure(figsize=(10,8))
sc = plt.scatter(
    frame_x,
    frame_y,
    c=frame_density,
    cmap="YlGn",
    marker="s",
    s=20
)

plt.colorbar(sc, label="Vegetation points per frame")
plt.xlabel("X (m)")
plt.ylabel("Y (m)")
plt.title("Vegetation Density Heatmap")
plt.tight_layout()
plt.savefig("vegetation_heatmap.png",dpi=300)
plt.show()

print("Saved vegetation_heatmap.png")
