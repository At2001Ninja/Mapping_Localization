
import numpy as np
from kiss_icp.metrics import absolute_trajectory_error

GT_FILE = "/home/hs-coburg.de/nir6645s/dataset/dataset/poses/01.txt"
EST_FILE = "./results_semanitc/poses_seq_01_rerun.txt"

gt_camera = np.loadtxt(GT_FILE).reshape(-1, 3, 4)
est_lidar = np.loadtxt(EST_FILE).reshape(-1, 3, 4)

# KITTI Velodyne -> camera calibration
T = np.array([
    [4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
    [-7.210626507497e-03, 8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
    [9.999738645903e-01, 4.859485810390e-04, -7.206933692422e-03, -2.921968648686e-01],
    [0, 0, 0, 1]
], dtype=float)

T_inv = np.linalg.inv(T)

# Convert GT camera poses to LiDAR poses
gt = []
for pose in gt_camera:
    P = np.eye(4)
    P[:3, :] = pose
    lidar_pose = T_inv @ P @ T
    gt.append(lidar_pose[:3, :])

gt = np.array(gt)

n = min(len(gt), len(est_lidar))
gt = gt[:n]
est = est_lidar[:n]

gt_xyz = gt[:, :, 3]
est_xyz = est[:, :, 3]

def rmse(errors):
    return np.sqrt(np.mean(errors ** 2))

# 1. No Umeyama alignment
errors_raw = np.linalg.norm(est_xyz - gt_xyz, axis=1)

# 2. Rigid Umeyama alignment (rotation + translation, no scale)
gt_center = gt_xyz.mean(axis=0)
est_center = est_xyz.mean(axis=0)

X = est_xyz - est_center
Y = gt_xyz - gt_center

U, _, Vt = np.linalg.svd(X.T @ Y)
D = np.eye(3)
D[2, 2] = np.linalg.det(U @ Vt)
R = U @ D @ Vt
t = gt_center - R @ est_center

est_aligned = (R @ est_xyz.T).T + t
errors_aligned = np.linalg.norm(est_aligned - gt_xyz, axis=1)

print("Frames compared:", n)
print("\nATE RMSE WITHOUT ALIGNMENT:", rmse(errors_raw), "m")
print("Mean error WITHOUT ALIGNMENT:", errors_raw.mean(), "m")
print("\nATE RMSE WITH Umeyama:", rmse(errors_aligned), "m")
print("Mean error WITH Umeyama:", errors_aligned.mean(), "m")

np.savetxt(
    "./results_semanitc/seq01_pose_errors_alignment_comparison.csv",
    np.column_stack((np.arange(n), errors_raw, errors_aligned)),
    delimiter=",",
    header="frame,error_without_alignment_m,error_with_umeyama_m",
    comments=""
)
print("\nSaved per-frame errors to:")
print("./results_semanitc/seq01_pose_errors_alignment_comparison.csv")

