import kiss_icp.kiss_icp as ki
import kiss_icp.config.config as kic
import open3d as o3d
import numpy as np
import pykitti as pk
import pyvista as pv
import kiss_icp.metrics as kicm
import pandas as pd
import time


# Variable to control visualization
VISALIZATION = True


# Function to initialize the Open3D visualization
def initialize_visualization(map_pcd):
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    laser_scan_pcd = o3d.geometry.PointCloud()
    pose_pcd = o3d.geometry.PointCloud()

    vis.add_geometry(map_pcd)
    vis.add_geometry(laser_scan_pcd)
    vis.add_geometry(pose_pcd)

    return vis, laser_scan_pcd, pose_pcd


# Function to update the current visualization
def update_visualization(vis, laser_scan_pcd, pose_pcd, current_pose, laser_scan):

    laser_scan_pcd.points = o3d.utility.Vector3dVector(laser_scan)
    laser_scan_pcd.paint_uniform_color([0, 1, 0])
    laser_scan_pcd.transform(current_pose)

    pose_pcd.points = o3d.utility.Vector3dVector(
        np.array([
            [
                current_pose[0, 3],
                current_pose[1, 3],
                current_pose[2, 3]
            ]
        ])
    )
    pose_pcd.paint_uniform_color([1, 0, 0])

    vis.update_geometry(laser_scan_pcd)
    vis.update_geometry(pose_pcd)

    while vis.poll_events():
        vis.update_renderer()

    vis.update_renderer()


# Function to calculate the path using KISS-ICP
def calc_path(seq, vc_key):

    # Remove accidental whitespace or literal "\t" from sequence name
    secquence = str(seq).replace("\\t", "").strip()

    # Create the pykitti object
    data_odom = pk.odometry(basedir_odometry, secquence)


    # Transform camera pose to LiDAR coordinates
    def transform_camera_to_lidar(pose_camera, Tr_velo_to_cam):
        Tr_cam_to_velo = np.linalg.inv(Tr_velo_to_cam)
        pose_lidar = Tr_cam_to_velo @ pose_camera @ Tr_velo_to_cam
        return pose_lidar


    Tr = [
        [4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
        [-7.210626507497e-03, 8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
        [9.999738645903e-01, 4.859485810390e-04, -7.206933692422e-03, -2.921968648686e-01],
        [0, 0, 0, 1]
    ]


    # Create visualization
    pv_plotter = pv.Plotter()

    # Map filename
    filename = "pcd_semanitc_map_sequence-" + seq + "_" + list_of_vc[vc_key]

    print(
        f"\n##########################################\n"
        f"sequenz: {seq}\t\tpcd_map: {filename}"
    )

    # Load semantic map
    pcd_map = o3d.io.read_point_cloud(
        "./semantic_map/" + filename + ".pcd"
    )

    pcd_map_points = np.asarray(pcd_map.points)


    # Configure KISS-ICP
    mapping_ = kic.MappingConfig()
    mapping_.voxel_size = float(vc_key) / 100

    reg_conf = kic.RegistrationConfig()
    reg_conf.max_num_threads = 8
    reg_conf.max_num_iterations = 1000
    reg_conf.convergence_criterion = 0.000001

    data_conf = kic.DataConfig()
    adth_conf = kic.AdaptiveThresholdConfig()


    # Create KISS-ICP object
    con = ki.KISSConfig(
        out_dir=".",
        data=data_conf,
        registration=reg_conf,
        mapping=mapping_,
        adaptive_threshold=adth_conf
    )

    kicp = ki.KissICP(con)


    # Number of poses
    N = len(data_odom.poses)

    # Lists
    pose_list = []
    gt_poses = []
    time_list_reg = []
    time_list_full = []

    # Diagnostic lists
    frame_errors = []
    est_positions = []
    gt_positions = []


    # Add map to local map
    kicp.local_map.add_points(pcd_map_points)


    # Start visualization
    if VISALIZATION:
        vis, laser_scan_pcd, pose_pcd = initialize_visualization(pcd_map)


    print("\n\nEvaluation of the path\n------------------------\n")


    # Main frame loop
    for ii in range(N):

        tic_full = time.time()

        # Read LiDAR frame
        pcd_frame = data_odom.get_velo(ii)[:, 0:3]

        # Voxelize
        keypoints, frame_downsample = kicp.voxelize(pcd_frame)
        
        if 538 <= ii <= 542:
            debug_pcd = o3d.geometry.PointCloud()
            debug_pcd.points = o3d.utility.Vector3dVector(keypoints)
            o3d.io.write_point_cloud(f"./debug_frame_{ii}.pcd", debug_pcd)

        # Adaptive threshold
        sigma = kicp.adaptive_threshold.get_threshold()

        # Initial guess
        initial_guess = kicp.last_pose @ kicp.last_delta


        # Registration
        tic_reg = time.time()

        new_pose = kicp.registration.align_points_to_map(
            keypoints,
            kicp.local_map,
            initial_guess,
            max_correspondance_distance=3 * sigma,
            kernel=sigma / 3
        )

        toc_reg = time.time()


        # Update adaptive threshold
        model_deviation = np.linalg.inv(initial_guess) @ new_pose

        kicp.adaptive_threshold.update_model_deviation(
            model_deviation
        )


        # Update pose
        kicp.last_delta = np.linalg.inv(kicp.last_pose) @ new_pose
        kicp.last_pose = new_pose


        # Store estimated pose
        pose_list.append(kicp.last_pose)


        toc_full = time.time()

        delta_full = toc_full - tic_full
        delta_red = toc_reg - tic_reg


        # Ground truth pose
        gt_pose = transform_camera_to_lidar(
            data_odom.poses[ii],
            Tr
        )

        gt_poses.append(gt_pose)


        # -------------------------------
        # Diagnostic information
        # -------------------------------

        est_pos = kicp.last_pose[:3, 3]
        gt_pos = gt_pose[:3, 3]

        est_positions.append(est_pos)
        gt_positions.append(gt_pos)

        position_error = np.linalg.norm(
            est_pos - gt_pos
        )

        frame_errors.append(position_error)

        # Print frames 500-550 for diagnosis
        if 500 <= ii <= 550:
            print(
                f"Frame {ii} | "
                f"GT: {gt_pos} | "
                f"EST: {est_pos} | "
                f"Error: {position_error:.3f} m | "
                f"Sigma: {sigma:.3f}"
            )

        # Print possible divergence
        if position_error > 5.0:
            print(
                f"\n*** POSSIBLE DIVERGENCE: "
                f"Frame {ii}, "
                f"Position error = {position_error:.2f} m ***"
            )


        # Store timing
        time_list_full.append(delta_full)
        time_list_reg.append(delta_red)


        # Visualization
        if VISALIZATION:
            update_visualization(
                vis,
                laser_scan_pcd,
                pose_pcd,
                new_pose,
                keypoints
            )


        print(
            f"\t{round((ii + 1) / N * 100, 2)}% "
            + "#" * (round((ii + 1) / N * 10) + 1)
            + f"\t execution times "
              f"(full loop, only registration): "
              f"{delta_full}, {delta_red}",
            end="\r"
        )


    # Close visualization
    if VISALIZATION:
        vis.destroy_window()


    # -------------------------------
    # Diagnostic summary
    # -------------------------------

    max_error_idx = int(np.argmax(frame_errors))

    first_bad_frame = next(
        (
            i
            for i, e in enumerate(frame_errors)
            if e > 5.0
        ),
        None
    )

    print("\n")
    print("========== DIAGNOSTIC ==========")
    print(f"First error > 5 m: {first_bad_frame}")

    if max_error_idx >= 0:
        print(
            f"Maximum error: "
            f"{frame_errors[max_error_idx]:.2f} m"
        )
        print(
            f"Maximum error frame: "
            f"{max_error_idx}"
        )

    print("================================")


    # -------------------------------
    # Save results
    # -------------------------------

    filename = "res_seq-" + seq + "_" + list_of_vc[vc_key]

    results_dic = {
        "gt_pose": gt_poses,
        "pose": pose_list,
        "time_full": time_list_full,
        "time_reg": time_list_reg
    }

    df = pd.DataFrame(results_dic)

    df.to_csv(
        results_folder + filename + ".csv"
    )


    # Calculate ATE and RTE
    eval_abs_traj_error = kicm.absolute_trajectory_error(
        gt_poses,
        pose_list
    )

    eval_seq_error = kicm.sequence_error(
        gt_poses,
        pose_list
    )


    # Save TXT result
    with open(
        results_folder + filename + ".txt",
        "w"
    ) as f:

        f.write(
            "Settings and Kitti error evaluation\n"
            "--------------------------------------------\n\n"
            "Kitti error evaluation\n\n"
        )

        f.write(
            f"kiss_icp.metric.absolute_trajectory_error: "
            f"{eval_abs_traj_error}\n"
        )

        f.write(
            f"kiss_icp.metric.sequence_error: "
            f"{eval_seq_error}\n\n"
        )

        f.write("Settings\n\n")

        f.write(
            f"kiss_icp.config.config.DataConfig(): "
            f"{data_conf}\n"
        )

        f.write(
            f"kiss_icp.config.config.RegistrationConfig(): "
            f"{reg_conf}\n"
        )

        f.write(
            f"kiss_icp.config.config.MappingConfig(): "
            f"{mapping_}\n"
        )

        f.write(
            f"kiss_icp.config.config.AdaptiveThresholdConfig(): "
            f"{adth_conf}\n"
        )


    print("\n\n\nResults stored")
    print("----------------")
    print(eval_abs_traj_error)
    print(eval_seq_error)


# ---------------------------------------
# Main
# ---------------------------------------

list_of_seqenzes = ["01"]

list_of_vc = {
    100: "vc-100cm"
}

basedir_odometry = (
    "/home/hs-coburg.de/nir6645s/dataset/dataset"
)

results_folder = "./results_semanitc/"


for seq in list_of_seqenzes:
    for vc_key in list_of_vc:
        calc_path(seq, vc_key)
