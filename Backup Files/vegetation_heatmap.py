import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ==========================================================
# SETTINGS
# ==========================================================

SEQ = "00"

CSV_FILE = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semanitc/res_seq-00_vc-100cm.csv"
LABEL_FOLDER = "/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/00/labels"

# ----------- CHANGE THESE VALUES -----------------

xmin = 50
xmax = 150

ymin = -20
ymax = 40

# --------------------------------------------------

OUTPUT_IMAGE = "vegetation_heatmap_seq00.png"
OUTPUT_CSV = "vegetation_statistics_seq00.csv"


# ==========================================================
# READ TRAJECTORY
# ==========================================================

print("Loading trajectory...")

df = pd.read_csv(CSV_FILE)

poses = []

for txt in df["pose"]:

    nums = np.fromstring(
        txt.replace("[", " ").replace("]", " "),
        sep=" "
    )

    mat = nums.reshape(4,4)

    x = mat[0,3]
    y = mat[1,3]
    z = mat[2,3]

    poses.append([x,y,z])

poses = np.array(poses)

print("Frames :",len(poses))


# ==========================================================
# READ LABEL FILES
# ==========================================================

print("Reading vegetation labels...")

label_files = sorted([
    f for f in os.listdir(LABEL_FOLDER)
    if f.endswith(".label")
])

veg_counts = []

for f in label_files:

    labels = np.fromfile(
        os.path.join(LABEL_FOLDER,f),
        dtype=np.uint32
    )

    semantic = labels & 0xFFFF

    veg = np.sum(semantic==70)

    veg_counts.append(veg)

veg_counts = np.array(veg_counts)

print("Labels :",len(veg_counts))


# ==========================================================
# MATCH LENGTH
# ==========================================================

N = min(len(poses),len(veg_counts))

poses = poses[:N]
veg_counts = veg_counts[:N]


# ==========================================================
# ROI
# ==========================================================

mask = (

    (poses[:,0]>=xmin)&
    (poses[:,0]<=xmax)&

    (poses[:,1]>=ymin)&
    (poses[:,1]<=ymax)

)

roi_pose = poses[mask]
roi_veg = veg_counts[mask]

print("Frames inside ROI :",len(roi_pose))

if len(roi_pose)==0:
    print("No frames found.")
    quit()


# ==========================================================
# NORMALIZE
# ==========================================================

heat = 100*(roi_veg-roi_veg.min())/(roi_veg.max()-roi_veg.min()+1e-8)


# ==========================================================
# SAVE CSV
# ==========================================================

out = pd.DataFrame({

    "frame":np.where(mask)[0],
    "x":roi_pose[:,0],
    "y":roi_pose[:,1],
    "vegetation_points":roi_veg,
    "heat_0_100":heat

})

out.to_csv(OUTPUT_CSV,index=False)


# ==========================================================
# PLOT
# ==========================================================

plt.figure(figsize=(10,8))

sc = plt.scatter(

    roi_pose[:,0],
    roi_pose[:,1],

    c=heat,

    cmap="YlGn",      # Yellow -> Green

    s=25

)

plt.plot(
    roi_pose[:,0],
    roi_pose[:,1],
    color="gray",
    linewidth=0.5,
    alpha=0.4
)

plt.colorbar(sc,label="Vegetation (0-100)")

plt.xlabel("X (m)")
plt.ylabel("Y (m)")

plt.title("Sequence 00 Vegetation Heatmap")

plt.grid(True)

plt.savefig(
    OUTPUT_IMAGE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# ==========================================================
# STATISTICS
# ==========================================================

print("\n----------- Statistics -----------")

print("Frames :",len(roi_pose))
print("Minimum vegetation :",roi_veg.min())
print("Maximum vegetation :",roi_veg.max())
print("Average vegetation :",round(roi_veg.mean(),2))

print("\nSaved")

print(OUTPUT_IMAGE)
print(OUTPUT_CSV)
