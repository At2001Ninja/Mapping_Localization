import os
import numpy as np

# -------- CHANGE THESE PATHS --------
BASE_DIR = "/home/hs-coburg.de/nir6645s/dataset/dataset"
SEQUENCE = "00"
# ------------------------------------

LABEL_FILE = os.path.join(
    BASE_DIR, "sequences", SEQUENCE, "labels"
)

LABEL_NAMES = {
    0:"unlabeled", 1:"outlier", 10:"car", 11:"bicycle", 13:"bus",
    15:"motorcycle", 16:"on-rails", 18:"truck", 20:"other-vehicle",
    30:"person", 31:"bicyclist", 32:"motorcyclist", 40:"road",
    44:"parking", 48:"sidewalk", 49:"other-ground", 50:"building",
    51:"fence", 52:"other-structure", 60:"lane-marking",
    70:"vegetation", 71:"trunk", 72:"terrain", 80:"pole",
    81:"traffic-sign", 99:"other-object", 252:"moving-car",
    253:"moving-bicyclist", 254:"moving-person",
    255:"moving-motorcyclist", 256:"moving-on-rails",
    257:"moving-bus", 258:"moving-truck",
    259:"moving-other-vehicle"
}

total_points = 0
class_counts = {label_id: 0 for label_id in LABEL_NAMES}

label_files = sorted(
    f for f in os.listdir(LABEL_FILE)
    if f.endswith(".label")
)

for file in label_files:

    labels = np.fromfile(
        os.path.join(LABEL_FILE, file),
        dtype=np.uint32
    )

    semantic = labels & 0xFFFF

    total_points += len(semantic)

    for label_id in LABEL_NAMES:
        class_counts[label_id] += np.sum(semantic == label_id)

print("\n========== Semantic Point Count ==========")
print(f"Sequence     : {SEQUENCE}")
print(f"Total Points : {total_points:,}")
print("------------------------------------------")

for label_id, name in LABEL_NAMES.items():
    count = class_counts[label_id]
    percentage = (count / total_points) * 100
    print(f"{label_id:3d} {name:<20}: {count:>12,} ({percentage:6.2f}%)")

print("==========================================")
