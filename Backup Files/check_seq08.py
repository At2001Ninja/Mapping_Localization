import os
import numpy as np
import matplotlib.pyplot as plt

BASE = os.path.expanduser("~/Mapping_Localization_Example")
GT_FILE = os.path.expanduser("~/dataset/dataset/poses/08.txt")
WITH_FILE = os.path.join(BASE, "results_semanitc/poses_seq_08.txt")
WITHOUT_FILE = os.path.join(BASE, "results_semanitc_suppressed/poses_seq_08.txt")


def load_poses(path):
    poses = []
    with open(path) as f:
        for line in f:
            v = line.replace(",", " ").split()
            if not v:
                continue
            v = list(map(float, v))
            if len(v) in (13, 17):
                v = v[1:]
            if len(v) == 12:
                T = np.eye(4)
                T[:3, :4] = np.array(v).reshape(3, 4)
            elif len(v) == 16:
                T = np.array(v).reshape(4, 4)
            else:
                raise ValueError(f"Unexpected pose format in {path}")
            poses.append(T)
    return np.array(poses)


# Use the same LiDAR-camera calibration as your localization pipeline
T_velo_cam = np.array([
    [4.276802385584e-4, -9.999672484946e-1, -8.084491683471e-3, -1.198459927713e-2],
    [-7.210626507497e-3, 8.081198471645e-3, -9.999413164504e-1, -5.403984729748e-2],
    [9.999738645903e-1, 4.859485810390e-4, -7.206933692422e-3, -2.921968648686e-1],
    [0, 0, 0, 1]
])
T_cam_velo = np.linalg.inv(T_velo_cam)

gt = load_poses(GT_FILE)
with_veg = load_poses(WITH_FILE)
without_veg = load_poses(WITHOUT_FILE)

gt = np.array([T_cam_velo @ p @ T_velo_cam for p in gt])

n = min(len(gt), len(with_veg), len(without_veg))
gt, with_veg, without_veg = gt[:n], with_veg[:n], without_veg[:n]

def align_start(est):
    transform = gt[0] @ np.linalg.inv(est[0])
    return np.array([transform @ p for p in est])

with_veg = align_start(with_veg)
without_veg = align_start(without_veg)

def positions(poses):
    return poses[:, :3, 3]

gt_p = positions(gt)
with_p = positions(with_veg)
without_p = positions(without_veg)

# Report 3D errors after aligning the starting pose
for name, est_p in [
    ("With vegetation", with_p),
    ("Without vegetation", without_p)
]:
    errors = np.linalg.norm(gt_p - est_p, axis=1)
    print(f"{name}: RMSE={np.sqrt(np.mean(errors**2)):.3f} m, "
          f"max={errors.max():.3f} m, endpoint={errors[-1]:.3f} m")

# Also calculate whole-trajectory translational ATE using rigid Umeyama alignment
def umeyama_ate(gt_pos, est_pos):
    a = est_pos - est_pos.mean(axis=0)
    b = gt_pos - gt_pos.mean(axis=0)
    U, _, Vt = np.linalg.svd(b.T @ a / len(a))
    D = np.eye(3)
    if np.linalg.det(U @ Vt) < 0:
        D[-1, -1] = -1
    R = U @ D @ Vt
    t = gt_pos.mean(axis=0) - R @ est_pos.mean(axis=0)
    aligned = (R @ est_pos.T).T + t
    e = np.linalg.norm(gt_pos - aligned, axis=1)
    return np.sqrt(np.mean(e**2))

print("Umeyama translational ATE:")
print(f"With vegetation:    {umeyama_ate(gt_p, with_p):.3f} m")
print(f"Without vegetation: {umeyama_ate(gt_p, without_p):.3f} m")

# Plot all 3 coordinate-plane views
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
views = [(0, 1, "X (m)", "Y (m)"),
         (0, 2, "X (m)", "Z (m)"),
         (1, 2, "Y (m)", "Z (m)")]

for ax, (i, j, xlabel, ylabel) in zip(axes, views):
    ax.plot(gt_p[:, i], gt_p[:, j], "k-", label="Ground Truth")
    ax.plot(with_p[:, i], with_p[:, j], color="royalblue",
            label="With vegetation")
    ax.plot(without_p[:, i], without_p[:, j], color="darkorange",
            label="Without vegetation")
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.set_aspect("equal", adjustable="datalim")

axes[0].legend()
fig.suptitle("Seq 08 — Trajectory Diagnostic")
plt.tight_layout()

out = os.path.join(BASE, "seq08_trajectory_diagnostic.png")
plt.savefig(out, dpi=250, bbox_inches="tight")
print(f"Plot saved: {out}")
plt.show()
