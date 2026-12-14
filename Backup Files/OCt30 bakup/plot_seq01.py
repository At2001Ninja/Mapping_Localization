import numpy as np
import matplotlib.pyplot as plt

GT_FILE = "/home/hs-coburg.de/nir6645s/dataset/dataset/poses/01.txt"
EST_FILE = "./results_semanitc/poses_seq_01_rerun.txt"

T = np.array([
    [4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
    [-7.210626507497e-03, 8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
    [9.999738645903e-01, 4.859485810390e-04, -7.206933692422e-03, -2.921968648686e-01],
    [0, 0, 0, 1]
], dtype=float)
T_inv = np.linalg.inv(T)

gt_camera = np.loadtxt(GT_FILE).reshape(-1, 3, 4)
est = np.loadtxt(EST_FILE).reshape(-1, 3, 4)

gt = []
for p in gt_camera:
    P = np.eye(4)
    P[:3, :] = p
    gt.append((T_inv @ P @ T)[:3, :])
gt = np.array(gt)

n = min(len(gt), len(est))
gt_xyz = gt[:n, :, 3]
est_xyz = est[:n, :, 3]

# Rigid Umeyama alignment: rotation + translation, no scale
gc, ec = gt_xyz.mean(axis=0), est_xyz.mean(axis=0)
X, Y = est_xyz - ec, gt_xyz - gc
U, _, Vt = np.linalg.svd(X.T @ Y)
D = np.eye(3)
D[2, 2] = np.linalg.det(U @ Vt)
R = U @ D @ Vt
aligned = (R @ est_xyz.T).T + gc - R @ ec

fig, axes = plt.subplots(1, 2, figsize=(14, 6))

axes[0].plot(gt_xyz[:, 0], gt_xyz[:, 1], label="Ground truth")
axes[0].plot(est_xyz[:, 0], est_xyz[:, 1], label="Estimated (raw)")
axes[0].set_title("Before alignment")
axes[0].set_xlabel("X (m)")
axes[0].set_ylabel("Y (m)")
axes[0].axis("equal")
axes[0].grid(True)
axes[0].legend()

axes[1].plot(gt_xyz[:, 0], gt_xyz[:, 1], label="Ground truth")
axes[1].plot(aligned[:, 0], aligned[:, 1], label="Estimated (aligned)")
axes[1].set_title("After Umeyama alignment")
axes[1].set_xlabel("X (m)")
axes[1].set_ylabel("Y (m)")
axes[1].axis("equal")
axes[1].grid(True)
axes[1].legend()

plt.tight_layout()
plt.savefig("./results_semanitc/seq01_trajectory_comparison.png", dpi=200)
plt.show()
