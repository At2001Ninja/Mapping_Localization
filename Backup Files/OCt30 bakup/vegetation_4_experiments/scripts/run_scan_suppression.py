
from pathlib import Path
import time
import numpy as np
import pandas as pd
import open3d as o3d
import pykitti as pk

import kiss_icp.kiss_icp as ki
import kiss_icp.config.config as kic
import kiss_icp.metrics as kicm


# ---------- PATHS ----------
ROOT = Path(
    "/home/hs-coburg.de/nir6645s/Mapping_Localization_Example"
)
DATASET = Path(
    "/home/hs-coburg.de/nir6645s/dataset/dataset"
)
LABELS = Path(
    "/home/hs-coburg.de/nir6645s/dataset/data_odometry_labels/"
    "dataset/sequences/01/labels"
)

MAP_WITH_VEG = ROOT / "semantic_map" / (
    "pcd_semanitc_map_sequence-01_vc-100cm.pcd"
)

# UPDATE this to the exact filename of your vegetation-removed map.
MAP_WITHOUT_VEG = ROOT / "semantic_map_suppressed" / (
    "pcd_semanitc_map_sequence-01_suppressed_vc-100cm.pcd"
)

OUT = ROOT / "vegetation_4_experiments" / "results"
OUT.mkdir(parents=True, exist_ok=True)

SEQ = "01"
VEGETATION_CLASS = 70

	
def remove_vegetation(scan, label_path):
    """Filter scan points using matching SemanticKITTI labels."""
    raw_labels = np.fromfile(label_path, dtype=np.uint32)

    if len(raw_labels) != len(scan):
        raise ValueError(
            f"Point/label mismatch: {len(scan)} points, "
            f"{len(raw_labels)} labels in {label_path}"
        )

    semantic_ids = raw_labels & 0xFFFF
    keep = semantic_ids != VEGETATION_CLASS

    return scan[keep], int((~keep).sum())


def run_experiment(map_path, experiment_name):
    if not map_path.is_file():
        raise FileNotFoundError(f"Map not found: {map_path}")

    data = pk.odometry(str(DATASET), SEQ)
    map_cloud = o3d.io.read_point_cloud(str(map_path))
    map_points = np.asarray(map_cloud.points)

    if len(map_points) == 0:
        raise ValueError(f"Map is empty: {map_path}")

    mapping = kic.MappingConfig()
    mapping.voxel_size = 1.0  # Match existing 100 cm configuration

    registration = kic.RegistrationConfig()
    registration.max_num_threads = 8
    registration.max_num_iterations = 1000
    registration.convergence_criterion = 0.000001

    config = ki.KISSConfig(
        out_dir=".",
        data=kic.DataConfig(),
        registration=registration,
        mapping=mapping,
        adaptive_threshold=kic.AdaptiveThresholdConfig(),
    )
    kiss = ki.KissICP(config)
    kiss.local_map.add_points(map_points)

    gt_poses = []
    estimated_poses = []
    frame_errors = []
    vegetation_removed = []
    runtimes = []

    # KITTI calibration: camera poses -> LiDAR poses
    Tr = np.array([
        [4.276802385584e-04, -9.999672484946e-01,
         -8.084491683471e-03, -1.198459927713e-02],
        [-7.210626507497e-03, 8.081198471645e-03,
         -9.999413164504e-01, -5.403984729748e-02],
        [9.999738645903e-01, 4.859485810390e-04,
         -7.206933692422e-03, -2.921968648686e-01],
        [0, 0, 0, 1],
    ])
    Tr_inv = np.linalg.inv(Tr)

    for i in range(len(data.poses)):
        start = time.time()

        scan = data.get_velo(i)[:, :3]
        label_file = LABELS / f"{i:06d}.label"

        # Remove vegetation BEFORE KISS-ICP preprocessing
        scan, removed_count = remove_vegetation(scan, label_file)
        vegetation_removed.append(removed_count)

        if len(scan) == 0:
            raise ValueError(f"No points remain in frame {i}")

        processed = kiss.preprocessor.preprocess(
            scan, np.array([]), kiss.last_delta
        )
        keypoints, _ = kiss.voxelize(processed)

        sigma = kiss.adaptive_threshold.get_threshold()
        initial_guess = kiss.last_pose @ kiss.last_delta

        new_pose = kiss.registration.align_points_to_map(
            keypoints,
            kiss.local_map,
            initial_guess,
            max_correspondance_distance=3 * sigma,
            kernel=sigma / 3,
        )

        model_deviation = np.linalg.inv(initial_guess) @ new_pose
        kiss.adaptive_threshold.update_model_deviation(model_deviation)
        kiss.last_delta = np.linalg.inv(kiss.last_pose) @ new_pose
        kiss.last_pose = new_pose

        estimated_poses.append(new_pose.copy())
        gt_poses.append(Tr_inv @ data.poses[i] @ Tr)
        runtimes.append(time.time() - start)

        print(
            f"\r{experiment_name}: {i + 1}/{len(data.poses)}",
            end="",
            flush=True,
        )

    print()

    # Evaluate using the same KISS-ICP metric functions as the old script
    ate = kicm.absolute_trajectory_error(gt_poses, estimated_poses)
    rte = kicm.sequence_error(gt_poses, estimated_poses)

    # Per-frame translation error, without trajectory alignment
    errors = []
    for gt, est in zip(gt_poses, estimated_poses):
        errors.append(np.linalg.norm(gt[:3, 3] - est[:3, 3]))

    result_csv = OUT / f"{experiment_name}_frames.csv"
    pd.DataFrame({
        "frame": np.arange(len(errors)),
        "pose_error_m_unaligned": errors,
        "vegetation_points_removed": vegetation_removed,
        "runtime_s": runtimes,
    }).to_csv(result_csv, index=False)

    np.savetxt(
        OUT / f"{experiment_name}_estimated_poses.txt",
        np.asarray(estimated_poses).reshape(-1, 16),
        fmt="%.9f",
    )

    with open(OUT / f"{experiment_name}_summary.txt", "w") as f:
        f.write(f"Experiment: {experiment_name}\n")
        f.write(f"Map: {map_path}\n")
        f.write("Input scans: vegetation class 70 removed\n")
        f.write(f"ATE: {ate}\n")
        f.write(f"RTE: {rte}\n")
        f.write(f"Frames: {len(errors)}\n")
        f.write(f"Mean unaligned position error (m): {np.mean(errors)}\n")
        f.write(f"Max unaligned position error (m): {np.max(errors)}\n")
        f.write(f"Mean vegetation points removed per frame: "
                f"{np.mean(vegetation_removed)}\n")

    print(f"{experiment_name}: ATE={ate}; RTE={rte}")
    print(f"Saved frame errors to {result_csv}")


if __name__ == "__main__":
    # E3: Map WITH vegetation + scans WITHOUT vegetation
    #run_experiment(MAP_WITH_VEG, "E3_map_with_veg_scan_without_veg")

    # E4: Map WITHOUT vegetation + scans WITHOUT vegetation
    run_experiment(MAP_WITHOUT_VEG, "E4_map_without_veg_scan_without_veg")

