import numpy as np
import pandas as pd
import os

# -----------------------------
# CHANGE ONLY THESE PATHS
# -----------------------------
LABEL_DIR = "/home/hs-coburg.de/nir6645s/dataset/dataset/sequences/00/labels"
OUTPUT_CSV = "sequence00_frame_vegetation_percentage.csv"

VEGETATION_LABEL = 70
THRESHOLD = 40.0

results = []

label_files = sorted(
    [f for f in os.listdir(LABEL_DIR) if f.endswith(".label")]
)

print("Total frames :", len(label_files))

for label_file in label_files:

    labels = np.fromfile(
        os.path.join(LABEL_DIR, label_file),
        dtype=np.uint32
    )

    labels = labels & 0xFFFF

    total_points = len(labels)
    vegetation_points = np.sum(labels == VEGETATION_LABEL)

    vegetation_percentage = (
        vegetation_points / total_points
    ) * 100

    frame_name = "F" + os.path.splitext(label_file)[0]

    environment = "Rural" if vegetation_percentage >= THRESHOLD else "Urban"

    results.append([
        frame_name,
        round(vegetation_percentage, 2),
        environment
    ])

df = pd.DataFrame(
    results,
    columns=[
        "Frame",
        "Vegetation_Percentage",
        "Environment"
    ]
)

df.to_csv(
    OUTPUT_CSV,
    index=False
)

print("--------------------------------")
print("CSV saved successfully")
print(OUTPUT_CSV)
print("--------------------------------")
