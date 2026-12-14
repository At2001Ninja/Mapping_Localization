import os
import numpy as np
import matplotlib.pyplot as plt

BASE = os.path.expanduser("~/Mapping_Localization_Example")
GT_DIR = os.path.expanduser("~/dataset/dataset/poses")
WITH_DIR = os.path.join(BASE, "results_semanitc")
WITHOUT_DIR = os.path.join(BASE, "results_semanitc_suppressed")
OUT_DIR = os.path.join(BASE, "drift_diagnostics")

# Translational ATE values from your saved result files (metres)
REPORTED_ATE = {
    "01": (445.4819, 724.5843),
    "02": (217.4149, 305.4464),
    "08": (1.2207, 264.8877),
}

T_velo_cam = np.array([
    [ 4.276802385584e-4, -9.999672484946e-1, -8.084491683471e-3, -1.198459927713e-2],
    [-7.210626507497e-3,  8.081198471645e-3, -9.999413164504e-1, -5.403984729748e-2],
    [ 9.999738645903e-1,  4.859485810390e-4, -7.206933692422e-3, -2.921968648686e-1],
    [0, 0, 0, 1],
])
T_cam_velo = np.linalg.inv(T_velo_cam)


def load_poses(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing pose file: {path}")

    poses = []
    with open(path) as f:
        for line_no, line in enumerate(f, 1):
            values = line.replace(",", " ").split()
            if not values:
                continue

            values = list(map(float, values))
            if len(values) in (13, 17):
                values = values[1:]

            if len(values) == 12:
                pose = np.eye(4)
                pose[:3, :4] = np.array(values).reshape(3, 4)
            elif len(values) == 16:
                pose = np.array(values).reshape(4, 4)
            else:
                raise ValueError(f"Unexpected pose format: {path}, line {line_no}")

            poses.append(pose)

    return np.asarray(poses)


def umeyama_errors(gt_pos, est_pos):
    """Rigidly align the complete estimated trajectory; no scaling."""
    src = est_pos - est_pos.mean(axis=0)
    dst = gt_pos - gt_pos.mean(axis=0)

    U, _, Vt = np.linalg.svd(dst.T @ src / len(src))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1

    R = U @ D @ Vt
    t = gt_pos.mean(axis=0) - R @ est_pos.mean(axis=0)
    aligned = (R @ est_pos.T).T + t

    return np.linalg.norm(gt_pos - aligned, axis=1)


def start_aligned_errors(gt, est):
    """Align only the starting pose so subsequent drift remains visible."""
    transform = gt[0] @ np.linalg.inv(est[0])
    aligned = np.asarray([transform @ pose for pose in est])

    return np.linalg.norm(
        gt[:, :3, 3] - aligned[:, :3, 3], axis=1
    ), aligned


def first_sustained_crossing(errors, threshold, duration=10):
    # A practical indicator: first threshold crossing lasting 10 frames.
    for i in range(len(errors) - duration + 1):
        if np.all(errors[i:i + duration] >= threshold):
            return i
    return None


os.makedirs(OUT_DIR, exist_ok=True)

for seq in ["01", "02", "08"]:
    print(f"\n{'=' * 15} SEQUENCE {seq} {'=' * 15}")

    gt_camera = load_poses(os.path.join(GT_DIR, f"{seq}.txt"))
    gt = np.asarray([
        T_cam_velo @ pose @ T_velo_cam for pose in gt_camera
    ])

    with_veg = load_poses(
        os.path.join(WITH_DIR, f"poses_seq_{seq}.txt")
    )
    without_veg = load_poses(
        os.path.join(WITHOUT_DIR, f"poses_seq_{seq}.txt")
    )

    print(f"Pose counts — GT: {len(gt)}, with vegetation: {len(with_veg)}, "
          f"without vegetation: {len(without_veg)}")

    if len({len(gt), len(with_veg), len(without_veg)}) != 1:
        raise ValueError(
            f"Frame-count mismatch in Seq {seq}; check pose files before comparing."
        )

    gt_pos = gt[:, :3, 3]
    n = len(gt)

    results = {}
    for condition, est, reported_ate in [
        ("With vegetation", with_veg, REPORTED_ATE[seq][0]),
        ("Without vegetation", without_veg, REPORTED_ATE[seq][1]),
    ]:
        # Full trajectory ATE after global rigid alignment
        ate_errors = umeyama_errors(gt_pos, est[:, :3, 3])
        calculated_ate = np.sqrt(np.mean(ate_errors ** 2))

        # Drift profile after aligning the initial pose only
        drift_errors, aligned = start_aligned_errors(gt, est)

        difference_pct = (
            abs(calculated_ate - reported_ate) / max(abs(reported_ate), 1e-9) * 100
        )

        print(f"\n{condition}:")
        print(f"  Reported translational ATE: {reported_ate:.3f} m")
        print(f"  Recalculated translational ATE: {calculated_ate:.3f} m")
        print(f"  ATE difference: {difference_pct:.2f}%")
        print(f"  Start-aligned RMSE: "
              f"{np.sqrt(np.mean(drift_errors ** 2)):.3f} m")
        print(f"  Maximum start-aligned error: {drift_errors.max():.3f} m")
        print(f"  Final-frame start-aligned error: {drift_errors[-1]:.3f} m")

        for threshold in [5, 20]:
            frame = first_sustained_crossing(drift_errors, threshold)
            print(f"  First sustained error >= {threshold} m: "
                  f"{frame if frame is not None else 'Not reached'}")

        results[condition] = (aligned, drift_errors)

    # Two plots per sequence: trajectory and error by frame
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    axes[0].plot(gt_pos[:, 0], gt_pos[:, 1],
                 color="black", linewidth=2, label="Ground Truth")
    axes[0].plot(results["With vegetation"][0][:, 0, 3],
                 results["With vegetation"][0][:, 1, 3],
                 color="royalblue", label="With vegetation")
    axes[0].plot(results["Without vegetation"][0][:, 0, 3],
                 results["Without vegetation"][0][:, 1, 3],
                 color="darkorange", label="Without vegetation")
    axes[0].set_title(f"Seq {seq}: Trajectory (start-aligned)")
    axes[0].set_xlabel("X position (m)")
    axes[0].set_ylabel("Y position (m)")
    axes[0].axis("equal")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    frames = np.arange(n)
    axes[1].plot(frames, results["With vegetation"][1],
                 color="royalblue", label="With vegetation")
    axes[1].plot(frames, results["Without vegetation"][1],
                 color="darkorange", label="Without vegetation")
    axes[1].axhline(5, color="gray", linestyle="--", linewidth=1, label="5 m reference")
    axes[1].set_title(f"Seq {seq}: Position Error by Frame")
    axes[1].set_xlabel("Frame")
    axes[1].set_ylabel("Position error after start alignment (m)")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    output = os.path.join(OUT_DIR, f"seq{seq}_drift_diagnostic.png")
    fig.savefig(output, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved plot: {output}")

print(f"\nAll plots saved in: {OUT_DIR}")
