import os
import glob
import csv
import numpy as np

BASE = os.path.expanduser("~/dataset")
GT_FILE = f"{BASE}/dataset/poses/01.txt"

LABEL_DIRS = {
    "percentage_script": f"{BASE}/data_odometry_labels/dataset/sequences/01/labels",
    "heatmap_candidate": f"{BASE}/dataset/sequences/01/labels",
}

def analyse(folder):
    files = sorted(glob.glob(os.path.join(folder, "*.label")))
    if not files:
        print(f"\nNo label files found: {folder}")
        return None

    records = []
    totals = {"points": 0, "vegetation": 0, "building": 0, "road": 0}

    for frame, path in enumerate(files):
        labels = np.fromfile(path, dtype=np.uint32) & 0xFFFF
        total = len(labels)
        veg = int(np.count_nonzero(labels == 70))
        building = int(np.count_nonzero(labels == 50))
        road = int(np.count_nonzero(labels == 40))

        records.append({
            "Frame": frame,
            "Total": total,
            "Vegetation": veg,
            "Building": building,
            "Road": road,
            "Veg %": 100 * veg / total if total else 0,
            "Building %": 100 * building / total if total else 0,
        })

        totals["points"] += total
        totals["vegetation"] += veg
        totals["building"] += building
        totals["road"] += road

    print(f"\nSource: {folder}")
    print(f"Label frames: {len(files)}")
    print(f"Total points: {totals['points']:,}")

    for name in ("vegetation", "building", "road"):
        count = totals[name]
        print(f"{name.title()}: {count:,} ({100*count/totals['points']:.2f}%)")

    for metric in ("Veg %", "Building %"):
        values = np.array([r[metric] for r in records])
        print(f"{metric} per frame — min/mean/median/max: "
              f"{values.min():.2f} / {values.mean():.2f} / "
              f"{np.median(values):.2f} / {values.max():.2f}")

    return records

gt = np.loadtxt(GT_FILE)
print(f"GT pose frames: {len(gt)}")

results = {}
for name, folder in LABEL_DIRS.items():
    if os.path.isdir(folder):
        results[name] = analyse(folder)

# Use the same source as the 100-frame percentage Excel.
records = results.get("percentage_script")
if records:
    output = "seq01_100frame_semantic_audit.csv"
    with open(output, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Frame Segment", "Total Points", "Vegetation Points",
            "Building Points", "Road Points", "Vegetation %", "Building %"
        ])

        for start in range(0, len(records), 100):
            segment = records[start:start + 100]
            total = sum(r["Total"] for r in segment)
            veg = sum(r["Vegetation"] for r in segment)
            building = sum(r["Building"] for r in segment)
            road = sum(r["Road"] for r in segment)

            writer.writerow([
                f"{start}-{start + len(segment) - 1}",
                total, veg, building, road,
                round(100 * veg / total, 2) if total else 0,
                round(100 * building / total, 2) if total else 0,
            ])

    print(f"\nSaved: {output}")
