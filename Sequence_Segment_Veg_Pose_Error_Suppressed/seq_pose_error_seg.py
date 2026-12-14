import os
import numpy as np
from openpyxl import Workbook

# Paths for WITHOUT-vegetation localization
GT_FOLDER = "/home/hs-coburg.de/nir6645s/dataset/dataset/poses"
EST_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semantic_suppressed"
OUTPUT_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/Sequence_Segment_Veg_Pose_Error_Suppressed"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


sequences = ["00", "01", "02", "03", "04", "05", "06", "07", "08", "09", "10"]


# Voxel size used for each sequence
# Seq01 and Seq08 were run with 50 cm
# All remaining sequences were run with 100 cm
voxel_size = {
    "00": "100cm",
    "01": "50cm",
    "02": "100cm",
    "03": "100cm",
    "04": "100cm",
    "05": "100cm",
    "06": "100cm",
    "07": "100cm",
    "08": "100cm",
    "09": "100cm",
    "10": "100cm"
}


def load_poses(path):
    poses = []

    with open(path) as f:
        for line in f:

            v = line.replace(",", " ").split()

            if len(v) in (13, 17):
                v = v[1:]

            if len(v) == 12:
                T = np.eye(4)
                T[:3, :4] = np.array(
                    v, float
                ).reshape(3, 4)

            elif len(v) == 16:
                T = np.array(
                    v, float
                ).reshape(4, 4)

            else:
                continue

            poses.append(T)

    return np.array(poses)


for seq in sequences:

    # -----------------------------------------------------
    # Ground truth pose file
    # -----------------------------------------------------
    gt = load_poses(
        os.path.join(
            GT_FOLDER,
            f"{seq}.txt"
        )
    )


    # -----------------------------------------------------
    # Estimated pose file
    #
    # Seq01 and Seq08 = 50 cm
    # Others = 100 cm
    # -----------------------------------------------------
    est = load_poses(
        os.path.join(
            EST_FOLDER,
            f"poses_seq_{seq}.txt"
        )
    )


    n = min(
        len(gt),
        len(est)
    )

    gt_pos = gt[:n, :3, 3]
    est_pos = est[:n, :3, 3]


    # =====================================================
    # Umeyama rigid alignment
    # =====================================================

    a = est_pos - est_pos.mean(axis=0)
    b = gt_pos - gt_pos.mean(axis=0)

    U, _, Vt = np.linalg.svd(
        b.T @ a / n
    )

    D = np.eye(3)

    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1

    R = U @ D @ Vt

    t = (
        gt_pos.mean(axis=0)
        - R @ est_pos.mean(axis=0)
    )

    aligned = (
        R @ est_pos.T
    ).T + t

    # Frame-by-frame pose error
    errors = np.linalg.norm(
        gt_pos - aligned,
        axis=1
    )


    # =====================================================
    # Excel
    # =====================================================

    wb = Workbook()

    ws1 = wb.active
    ws1.title = "Frame Pose Error"

    ws2 = wb.create_sheet(
        "100-Frame Sum"
    )

    ws1.append([
        "Frame",
        "Pose Error (m)"
    ])

    ws2.append([
        "Frame Segment",
        "Sum Pose Error (m)",
        "Mean Pose Error (m)"
    ])


    # Frame pose error
    for i, e in enumerate(errors):
        ws1.append([
            i,
            float(e)
        ])


    # 100-frame segment pose error
    for start in range(0, n, 100):

        end = min(
            start + 99,
            n - 1
        )

        segment_errors = errors[start:end + 1]

        segment_sum = np.sum(
            segment_errors
        )

        segment_mean = np.mean(
            segment_errors
        )

        ws2.append([
            f"{start}-{end}",
            float(segment_sum),
            float(segment_mean)
        ])


    # Column widths
    ws1.column_dimensions["A"].width = 12
    ws1.column_dimensions["B"].width = 20

    ws2.column_dimensions["A"].width = 18
    ws2.column_dimensions["B"].width = 24
    ws2.column_dimensions["C"].width = 24


    # Output filename
    output_file = os.path.join(
        OUTPUT_FOLDER,
        f"sequence{seq}_{voxel_size[seq]}_pose_error.xlsx"
    )

    wb.save(output_file)

    print(
        f"Created {output_file}"
    )
