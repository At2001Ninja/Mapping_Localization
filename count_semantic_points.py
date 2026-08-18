import os
import numpy as np

# -------- CHANGE THESE PATHS --------
BASE_DIR = "/home/hs-coburg.de/nir6645s/dataset/dataset"
SEQUENCE = "10"
# ------------------------------------

# SemanticKITTI labels
LABEL_FILE = os.path.join(
    BASE_DIR,
    "sequences",
    SEQUENCE,
    "labels"
)

# Semantic labels of interest
ROAD = 40
BUILDING = 50
VEGETATION = 70

total_points = 0
road_points = 0
building_points = 0
vegetation_points = 0

# Read all label files in the sequence
label_files = sorted(
    [f for f in os.listdir(LABEL_FILE) if f.endswith(".label")]
)

for file in label_files:

    labels = np.fromfile(
        os.path.join(LABEL_FILE, file),
        dtype=np.uint32
    )

    # Keep only semantic labels
    semantic = labels & 0xFFFF

    total_points += len(semantic)
    road_points += np.sum(semantic == ROAD)
    building_points += np.sum(semantic == BUILDING)
    vegetation_points += np.sum(semantic == VEGETATION)

other_points = total_points - (
    road_points +
    building_points +
    vegetation_points
)

print("\n========== Semantic Point Count ==========")
print(f"Sequence            : {SEQUENCE}")
print(f"Total Points        : {total_points:,}")
print(f"Vegetation Points   : {vegetation_points:,}")
print(f"Road Points         : {road_points:,}")
print(f"Building Points     : {building_points:,}")
print(f"Other Points        : {other_points:,}")
print("==========================================")
