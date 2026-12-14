import os
import numpy as np
from openpyxl import Workbook

# Sequence 01 only
GT_FILE = (
    "/home/hs-coburg.de/nir6645s/dataset/"
    "dataset/poses/01.txt"
)
EST_FILE = (
    "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/"
    "results_semanitc/poses_seq_01.txt"
)
OUTPUT_FILE = (
    "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/"
    "sequence01_pose_error_verified.xlsx"
)

SEGMENT_SIZE = 100


def load_poses(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"File not found: {path}")

    poses = []
    with open(path, "r") as f:
        for line_number, line in enumerate(f, 1):
            values = line.replace(",", " ").split()
            if not values:
                continue

            # Accept optional leading timestamp/index
            if len(values) in (13, 17):
                values = values[1:]

            if len(values) == 12:
                T = np.eye(4)
                T[:3, :4] = np.asarray(
                    values, dtype=float
                ).reshape(3, 4)
            elif len(values) == 16:
                T = np.asarray(
                    values, dtype=float
                ).reshape(4, 4)
            else:
                raise ValueError(
                    f"Unexpected value count on line {line_number}: "
                    f"{len(values)} in {path}"
                )

            if not np.isfinite(T).all():
                raise ValueError(
                    f"Non-finite pose on line {line_number}: {path}"
                )

            poses.append(T)

    if not poses:
        raise ValueError(f"No poses loaded from {path}")

    return np.asarray(poses)


# Load and validate
gt = load_poses(GT_FILE)
est = load_poses(EST_FILE)

print("Ground-truth poses:", len(gt))
print("Estimated poses:", len(est))

if len(gt) != len(est):
    raise ValueError(
        "Pose counts differ. Check frame correspondence before "
        "calculating errors."
    )

# This script evaluates translational position error.
gt_pos = gt[:, :3, 3]
est_pos = est[:, :3, 3]
n = len(gt_pos)

# Rigid Umeyama alignment: rotation + translation, NO scale.
a = est_pos - est_pos.mean(axis=0)
b = gt_pos - gt_pos.mean(axis=0)

U, singular_values, Vt = np.linalg.svd(b.T @ a / n)

D = np.eye(3)
if np.linalg.det(U @ Vt) < 0:
    D[-1, -1] = -1

R = U @ D @ Vt
t = gt_pos.mean(axis=0) - R @ est_pos.mean(axis=0)

aligned = (R @ est_pos.T).T + t
errors = np.linalg.norm(gt_pos - aligned, axis=1)

# Summary statistics
ate_rmse = np.sqrt(np.mean(errors ** 2))

gt_distance = np.linalg.norm(np.diff(gt_pos, axis=0), axis=1).sum()
est_distance = np.linalg.norm(np.diff(est_pos, axis=0), axis=1).sum()

print(f"ATE RMSE after rigid alignment: {ate_rmse:.6f} m")
print(f"Mean frame error: {np.mean(errors):.6f} m")
print(f"Minimum frame error: {np.min(errors):.6f} m")
print(f"Maximum frame error: {np.max(errors):.6f} m")
print(f"GT travel distance: {gt_distance:.2f} m")
print(f"Estimated travel distance: {est_distance:.2f} m")

# Write a new Excel file
wb = Workbook()
ws = wb.active
ws.title = "Frame Pose Error"
ws.append(["Frame", "Pose Error (m)"])

for frame, error in enumerate(errors):
    ws.append([frame, float(error)])

segments = wb.create_sheet("100-Frame Segments")
segments.append([
    "Segment No.",
    "Frame Range",
    "Frame Count",
    "Sum Pose Error (m)",
    "Mean Pose Error (m)"
])

for segment_no, start in enumerate(
    range(0, n, SEGMENT_SIZE), start=1
):
    end = min(start + SEGMENT_SIZE, n)
    segment_errors = errors[start:end]

    segments.append([
        segment_no,
        f"{start}-{end - 1}",
        len(segment_errors),
        float(np.sum(segment_errors)),
        float(np.mean(segment_errors))
    ])

summary = wb.create_sheet("Validation")
summary.append(["Metric", "Value"])
summary.append(["GT pose count", len(gt)])
summary.append(["Estimated pose count", len(est)])
summary.append(["ATE RMSE after rigid alignment (m)", float(ate_rmse)])
summary.append(["Mean frame error (m)", float(np.mean(errors))])
summary.append(["Maximum frame error (m)", float(np.max(errors))])
summary.append(["GT travel distance (m)", float(gt_distance)])
summary.append(["Estimated travel distance (m)", float(est_distance)])
summary.append(["Alignment scale", "Not used; rigid alignment only"])

for sheet in wb.worksheets:
    for column in sheet.columns:
        width = max(
            len(str(cell.value)) if cell.value is not None else 0
            for cell in column
        )
        sheet.column_dimensions[column[0].column_letter].width = min(
            width + 3, 35
        )

wb.save(OUTPUT_FILE)
print(f"\nSaved verified results to:\n{OUTPUT_FILE}")

