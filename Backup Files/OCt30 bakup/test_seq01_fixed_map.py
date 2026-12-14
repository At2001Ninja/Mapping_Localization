
import os
import time
import numpy as np
import pandas as pd
import pykitti
import open3d as o3d

from kiss_icp.kiss_icp import KissICP, KISSConfig
from kiss_icp.config.config import (
    DataConfig,
    RegistrationConfig,
    MappingConfig,
    AdaptiveThresholdConfig,
)
from kiss_icp.metrics import absolute_trajectory_error, sequence_error


# ---------- PATHS ----------
DATASET_ROOT = "/home/hs-coburg.de/nir6645s/dataset/dataset"
SEQUENCE = "01"

MAP_FILE = (
    "./semantic_map/"
    "pcd_semanitc_map_sequence-01_vc-100cm.pcd"
)

OUTPUT_DIR = "./results_semanitc"
os.makedirs(OUTPUT_DIR, exist_ok=True)

POSE_OUTPUT = os.path.join(
    OUTPUT_DIR, "poses_seq_01_rerun.txt"
)
CSV_OUTPUT = os.path.join(
    OUTPUT_DIR, "res_seq-01_fixed-map_rerun.csv"
)
METRICS_OUTPUT = os.path.join(
    OUTPUT_DIR, "metrics_seq-01_fixed-map_rerun.txt"
)


# ---------- CHECK INPUTS ----------
if not os.path.isdir(DATASET_ROOT):
    raise FileNotFoundError(
        f"Dataset directory not found: {DATASET_ROOT}"
    )

if not os.path.isfile(MAP_FILE):
    raise FileNotFoundError(
        f"Semantic map not found: {MAP_FILE}"
    )

data = pykitti.odometry(DATASET_ROOT, SEQUENCE)

map_pcd = o3d.io.read_point_cloud(MAP_FILE)
map_points = np.asarray(map_pcd.points, dtype=np.float64)

if len(map_points) == 0:
    raise ValueError("The semantic map contains no points.")

print("Sequence:", SEQUENCE)
print("Number of scans:", len(data))
print("Map points:", len(map_points))


# ---------- KITTI CALIBRATION ----------
# Velodyne -> camera
T_velo_cam = np.array([
    [4.276802385584e-04, -9.999672484946e-01,
     -8.084491683471e-03, -1.198459927713e-02],
    [-7.210626507497e-03, 8.081198471645e-03,
     -9.999413164504e-01, -5.403984729748e-02],
    [9.999738645903e-01, 4.859485810390e-04,
     -7.206933692422e-03, -2.921968648686e-01],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)

T_cam_velo = np.linalg.inv(T_velo_cam)

# Ground-truth LiDAR pose for the FIRST frame only.
P = T_cam_velo @ np.asarray(data.poses[0]) @ T_velo_cam
U, _, Vt = np.linalg.svd(P[:3, :3])
R = U @ Vt
if np.linalg.det(R) < 0:
    U[:, -1] *= -1
    R = U @ Vt

P[:3, :3] = R


# ---------- KISS-ICP CONFIGURATION ----------
config = KISSConfig(
    out_dir=OUTPUT_DIR,
    data=DataConfig(
        max_range=100.0,
        min_range=0.0,
        deskew=False,
    ),
    registration=RegistrationConfig(
        max_num_iterations=1000,
        convergence_criterion=0.000001,
        max_num_threads=8,
    ),
    mapping=MappingConfig(
        voxel_size=1.0,
        max_points_per_voxel=20,
    ),
    adaptive_threshold=AdaptiveThresholdConfig(),
)

kiss = KissICP(config)

# Preload the semantic map once.
# Do not update the reference map during localization.
kiss.local_map.add_points(map_points)

estimated_poses = []
ground_truth_poses = []
registration_times = []


# ---------- LOCALIZATION ----------
for i in range(len(data)):
    start_time = time.time()

    frame = np.asarray(
        data.get_velo(i)[:, :3],
        dtype=np.float64,
    )

    # Disable deskew because per-point timestamps are unavailable here.
    timestamps = np.zeros(len(frame), dtype=np.float64)

    frame = kiss.preprocessor.preprocess(
        frame,
        timestamps,
        kiss.last_delta,
    )

    source, frame_downsample = kiss.voxelize(frame)

    sigma = kiss.adaptive_threshold.get_threshold()

    # Diagnostic: use GT pose for frame 0 only.
    # Subsequent frames use the previous estimated motion.
    if i == 0:
        initial_guess = P.copy()
    else:
        initial_guess = kiss.last_pose @ kiss.last_delta

    new_pose = kiss.registration.align_points_to_map(
        points=source,
        voxel_map=kiss.local_map,
        initial_guess=initial_guess,
        max_correspondance_distance=3.0 * sigma,
        kernel=sigma,
    )

    model_deviation = np.linalg.inv(initial_guess) @ new_pose
    kiss.adaptive_threshold.update_model_deviation(
        model_deviation
    )

    kiss.last_delta = np.linalg.inv(kiss.last_pose) @ new_pose
    kiss.last_pose = new_pose.copy()

    estimated_poses.append(new_pose.copy())
    registration_times.append(time.time() - start_time)

    pose_camera = np.asarray(
        data.poses[i],
        dtype=np.float64,
    )
    pose_lidar = T_cam_velo @ pose_camera @ T_velo_cam
    ground_truth_poses.append(pose_lidar)

    if i % 50 == 0 or i == len(data) - 1:
        position = new_pose[:3, 3]
        print(
            f"Frame {i:04d}/{len(data)-1}: "
            f"position = {position}, "
            f"time = {registration_times[-1]:.3f}s"
        )


# ---------- SAVE ESTIMATED POSES ----------
np.savetxt(
    POSE_OUTPUT,
    np.array([
        pose[:3, :].reshape(-1)
        for pose in estimated_poses
    ]),
    fmt="%.9f",
)

rows = []

for i, (gt, est, elapsed) in enumerate(
    zip(
        ground_truth_poses,
        estimated_poses,
        registration_times,
    )
):
    rows.append({
        "frame": i,
        "gt_pose": gt.tolist(),
        "estimated_pose": est.tolist(),
        "registration_time_s": elapsed,
    })

pd.DataFrame(rows).to_csv(CSV_OUTPUT, index=False)

print("\nSaved estimated poses:", POSE_OUTPUT)
print("Saved frame results:", CSV_OUTPUT)
print("Frames processed:", len(estimated_poses))


# ---------- METRICS ----------
try:
    ate = absolute_trajectory_error(
        ground_truth_poses,
        estimated_poses,
    )
    rte = sequence_error(
        ground_truth_poses,
        estimated_poses,
    )

    with open(METRICS_OUTPUT, "w") as f:
        f.write(f"Sequence: {SEQUENCE}\n")
        f.write(f"Frames: {len(estimated_poses)}\n")
        f.write(f"ATE: {ate}\n")
        f.write(f"RTE: {rte}\n")
        f.write(
            "Mean registration time (s): "
            f"{np.mean(registration_times):.6f}\n"
        )

    print("\nATE:", ate)
    print("RTE:", rte)
    print("Saved metrics:", METRICS_OUTPUT)

except Exception as exc:
    print("\nPose files were saved, but metric calculation failed:")
    print(repr(exc))

