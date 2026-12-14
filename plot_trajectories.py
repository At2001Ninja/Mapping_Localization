
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Paths
GT_FOLDER = "/home/hs-coburg.de/nir6645s/dataset/dataset/poses"
WITH_VEG_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semanitc"
WITHOUT_VEG_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/results_semanitc_suppressed"

OUTPUT_FOLDER = "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example/trajectory_plots"
SEQUENCES = [f"{i:02d}" for i in range(11)]

# Calibration used in your existing localization script
T_VELO_TO_CAM = np.array([
    [ 4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
    [-7.210626507497e-03,  8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
    [ 9.999738645903e-01,  4.859485810390e-04, -7.206933692422e-03, -2.921968648686e-01],
    [0, 0, 0, 1]
])
T_CAM_TO_VELO = np.linalg.inv(T_VELO_TO_CAM)


def load_poses(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Pose file not found: {path}")

    poses = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            values = line.replace(",", " ").split()
            if not values:
                continue

            values = [float(v) for v in values]

            if len(values) == 13:
                values = values[1:]  # optional frame index

            if len(values) == 12:
                T = np.eye(4)
                T[:3, :4] = np.array(values).reshape(3, 4)
            elif len(values) == 16:
                T = np.array(values).reshape(4, 4)
            else:
                raise ValueError(
                    f"Unexpected pose format in {path}, line {line_no}"
                )

            poses.append(T)

    return np.array(poses)


def convert_gt_to_lidar(gt_camera):
    return np.array([
        T_CAM_TO_VELO @ pose @ T_VELO_TO_CAM
        for pose in gt_camera
    ])


def align_to_first_pose(estimated, gt):
    # Align only the starting pose; no whole-trajectory fitting
    transform = gt[0] @ np.linalg.inv(estimated[0])
    return np.array([transform @ pose for pose in estimated])


os.makedirs(OUTPUT_FOLDER, exist_ok=True)
successful = []
failed = []

for seq in SEQUENCES:
    print(f"\nProcessing sequence {seq}...")

    gt_path = os.path.join(GT_FOLDER, f"{seq}.txt")
    with_path = os.path.join(WITH_VEG_FOLDER, f"poses_seq_{seq}.txt")
    without_path = os.path.join(WITHOUT_VEG_FOLDER, f"poses_seq_{seq}.txt")

    try:
        gt = convert_gt_to_lidar(load_poses(gt_path))
        with_veg = load_poses(with_path)
        without_veg = load_poses(without_path)

        # Compare only matching frame indices
        n = min(len(gt), len(with_veg), len(without_veg))
        if n < 2:
            raise ValueError("Fewer than two matching poses")

        if len({len(gt), len(with_veg), len(without_veg)}) != 1:
            print(
                f"WARNING Seq {seq}: pose counts differ "
                f"(GT={len(gt)}, with vegetation={len(with_veg)}, "
                f"without vegetation={len(without_veg)}). Using first {n} poses."
            )

        gt = gt[:n]
        with_veg = align_to_first_pose(with_veg[:n], gt)
        without_veg = align_to_first_pose(without_veg[:n], gt)

        fig, ax = plt.subplots(figsize=(9, 7))

        ax.plot(
            gt[:, 0, 3], gt[:, 1, 3],
            color="black", linewidth=2.2, label="Ground Truth"
        )
        ax.plot(
            with_veg[:, 0, 3], with_veg[:, 1, 3],
            color="royalblue", linewidth=1.6, label="With vegetation"
        )
        ax.plot(
            without_veg[:, 0, 3], without_veg[:, 1, 3],
            color="darkorange", linewidth=1.6, label="Without vegetation"
        )

        ax.scatter(
            gt[0, 0, 3], gt[0, 1, 3],
            color="green", s=45, zorder=5, label="Start"
        )
        ax.scatter(
            gt[-1, 0, 3], gt[-1, 1, 3],
            color="red", s=45, zorder=5, label="GT end"
        )

        ax.set_title(f"KISS-ICP Trajectory Comparison — Seq {seq}")
        ax.set_xlabel("X position (m)")
        ax.set_ylabel("Y position (m)")
        ax.set_aspect("equal", adjustable="datalim")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend()
        fig.tight_layout()

        output = os.path.join(
            OUTPUT_FOLDER, f"sequence_{seq}_trajectory.png"
        )
        fig.savefig(output, dpi=200, bbox_inches="tight")
        plt.close(fig)

        successful.append(seq)
        print(f"Saved: {output} ({n} frames)")

    except Exception as e:
        failed.append((seq, str(e)))
        print(f"FAILED Seq {seq}: {e}")

print("\n========== SUMMARY ==========")
print(f"Successful: {len(successful)}/11")
print("Sequences:", ", ".join(successful) if successful else "None")
print(f"Output folder: {OUTPUT_FOLDER}")

if failed:
    print("\nSequences needing attention:")
    for seq, error in failed:
        print(f"Seq {seq}: {error}")

