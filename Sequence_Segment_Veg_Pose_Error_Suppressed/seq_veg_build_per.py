
import os, glob
import numpy as np
from openpyxl import Workbook

LABEL_ROOT = "/home/hs-coburg.de/nir6645s/dataset/data_odometry_labels/dataset/sequences"
OUTPUT_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/Seq Veg Build Per Suppressed"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

for seq in [f"{i:02d}" for i in range(11)]:

    label_files = sorted(glob.glob(
        os.path.join(LABEL_ROOT, seq, "labels", "*.label")
    ))

    if not label_files:
        print(f"WARNING: No label files found for sequence {seq}")
        continue

    wb = Workbook()
    ws = wb.active
    ws.title = f"Seq {seq}"

    ws.append(["Frame Segment", "Vegetation %", "Building %"])

    for start in range(0, len(label_files), 100):
        end = min(start + 99, len(label_files) - 1)

        total = veg = building = 0

        for i in range(start, end + 1):
            labels = np.fromfile(label_files[i], dtype=np.uint32) & 0xFFFF

            total += len(labels)
            veg += np.count_nonzero(labels == 70)
            building += np.count_nonzero(labels == 50)

        veg_pct = veg / total * 100 if total else 0
        building_pct = building / total * 100 if total else 0

        ws.append([
            f"{start}-{end}",
            round(veg_pct, 2),
            round(building_pct, 2)
        ])

    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 16
    ws.column_dimensions["C"].width = 16

    output = os.path.join(
        OUTPUT_FOLDER, f"sequence{seq}_vegetation_building.xlsx"
    )
    wb.save(output)

    print(f"Created: {output}")

print("Finished processing all available sequences.")
