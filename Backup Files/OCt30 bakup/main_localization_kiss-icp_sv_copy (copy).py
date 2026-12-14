import kiss_icp.kiss_icp as ki
import kiss_icp.config.config as kic
import open3d as o3d
import numpy as np
import pykitti as pk
import pyvista as pv
import kiss_icp.metrics as kicm
import pandas as pd
import time
import os


#Variable to control visualization
VISALIZATION=True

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

# Function to update the visualization with the current laser scan and pose
def update_visualization(vis, laser_scan_pcd, pose_pcd, current_pose, laser_scan):
 
    laser_scan_pcd.points = o3d.utility.Vector3dVector(laser_scan)
    laser_scan_pcd.paint_uniform_color([0, 1, 0])
    laser_scan_pcd.transform(current_pose)

    pose_pcd.points = o3d.utility.Vector3dVector(
        np.array([[current_pose[0, 3], current_pose[1, 3], current_pose[2, 3]]])
    )
    pose_pcd.paint_uniform_color([1, 0, 0])

    vis.update_geometry(laser_scan_pcd)
    vis.update_geometry(pose_pcd)
    while vis.poll_events():
        vis.update_renderer()
    vis.update_renderer()


## Function to calculate the path using KISS-ICP
def calc_path(seq,vc_key):
    secquence =seq

    # Create the pykitti object for odometry data
    data_odom = pk.odometry(basedir_odometry,secquence)

    # Function to transform the camera pose to LiDAR coordinates
    def transform_camera_to_lidar(pose_camera, Tr_velo_to_cam):
        Tr_cam_to_velo = np.linalg.inv(Tr_velo_to_cam)
        pose_lidar = Tr_cam_to_velo @ pose_camera @ Tr_velo_to_cam
        return pose_lidar

    Tr=[[4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
        [-7.210626507497e-03, 8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
        [ 9.999738645903e-01, 4.859485810390e-04 ,-7.206933692422e-03, -2.921968648686e-01],
        [0 ,0 ,0, 1]]

    # Create the pyvista plotter for visualization
    pv_plotter=pv.Plotter()

    # create filename of the point cloud map
    filename ="pcd_semanitc_map_sequence-"+seq+"_suppressed_"+list_of_vc[vc_key]+".pcd"
    print (f"\n##########################################\n sequenz: {seq} \t\t pcd_map: {filename}")
    
    pcd_map=o3d.io.read_point_cloud("./semantic_map_suppressed/"+filename)

    # get the points from the point cloud stored in the map
    pcd_map_points=np.asarray(pcd_map.points)
    
    # configure kiss_icp
    mapping_=kic.MappingConfig()
    mapping_.voxel_size=float(vc_key)/100

    reg_conf=kic.RegistrationConfig()
    reg_conf.max_num_threads=8
    reg_conf.max_num_iterations=1000
    reg_conf.convergence_criterion=0.000001

    data_conf=kic.DataConfig()
    adth_conf=kic.AdaptiveThresholdConfig()

    # create the configuration object for KISS-ICP
    con=ki.KISSConfig(
        out_dir=".",
        data=data_conf,
        registration=reg_conf,
        mapping=mapping_,
        adaptive_threshold=adth_conf
    )

    # create the KISS-ICP object
    kicp=ki.KissICP(con)

    # estimate the length of the sequence
    N=len(data_odom.poses)

    # set up the list of poses and times
    new_pose=kicp.last_pose.copy()
    pose_list=[].copy()
    gt_poses=[].copy()
    time_list_reg=[].copy()
    time_list_full=[].copy()

    # set the map points to the local map in KISS-ICP
    kicp.local_map.add_points(pcd_map_points)

    # update visualization if enabled
    if VISALIZATION:
        vis, laser_scan_pcd, pose_pcd=initialize_visualization(pcd_map)

    print("\n\n Evaluation of the path\n------------------------\n")

    for ii in range (N):

        # start the timer for the full loop
        tic_full=time.time()

        # get the laser scan point cloud for the current frame
        pcd_frame=data_odom.get_velo(ii)[:,0:3]

        # Load SemanticKITTI labels
        labels = np.fromfile(
            os.path.join(
                basedir_odometry,
                "sequences",
                secquence,
                "labels",
                f"{ii:06d}.label"
            ),
            dtype=np.uint32
        )

        vegetation_label = labels & 0xFFFF

        # Remove ALL vegetation points (class 70)
        pcd_frame = pcd_frame[vegetation_label != 70]

        # GT pose reset every 100 frames
        gt_pose_current=transform_camera_to_lidar(
            data_odom.poses[ii],
            Tr
        )

        if (ii <= 500 or 550 <= ii <= 900 or 1600 <= ii <= 2100 or 2900 <= ii <= 3200 or 4100 <= ii <= 4660):
            U, _, Vt = np.linalg.svd(gt_pose_current[:3, :3])
            gt_pose_current[:3, :3] = U @ Vt
            kicp.last_pose=gt_pose_current.copy()
            kicp.last_delta=np.eye(4)

        elif ii % 100 == 0:
            U, _, Vt = np.linalg.svd(gt_pose_current[:3, :3])
            gt_pose_current[:3, :3] = U @ Vt
            kicp.last_pose=gt_pose_current.copy()
            kicp.last_delta=np.eye(4)

        # preprocess the point cloud frame
        pcd_frame=kicp.preprocessor.preprocess(
            pcd_frame,
            np.array([]),
            kicp.last_delta
        )

        keypoints, frame_downsample = kicp.voxelize(pcd_frame)

        sigma = kicp.adaptive_threshold.get_threshold()

        # get the new estimated pose
        initial_guess = kicp.last_pose @ kicp.last_delta

        # start the registration process
        tic_reg=time.time()

        new_pose=kicp.registration.align_points_to_map(
            keypoints,
            kicp.local_map,
            initial_guess,
            max_correspondance_distance=3*sigma,
            kernel=sigma/3
        )

        toc_reg=time.time()

        # update the model deviation and threshold
        model_deviation = np.linalg.inv(initial_guess) @ new_pose
        kicp.adaptive_threshold.update_model_deviation(model_deviation)

        kicp.last_delta = np.linalg.inv(kicp.last_pose) @ new_pose
        kicp.last_pose = new_pose

        # fill the list of poses and times
        pose_list.append(kicp.last_pose)

        toc_full=time.time()
        delta_full=toc_full-tic_full
        delta_red=toc_reg-tic_reg

        gt_poses.append(gt_pose_current)

        time_list_full.append(delta_full)
        time_list_reg.append(delta_red)

        # update visualization
        if VISALIZATION:
            update_visualization(
                vis,
                laser_scan_pcd,
                pose_pcd,
                new_pose,
                keypoints
            )

        print(
            f"\t{round((ii+1)/N*100,2)}% \t"
            +"#"*(round((ii+1)/N*10)+1)
            +f"\t           execution times (full loop, only registration): {delta_full}, {delta_red}",
            end="\r"
        )
    
    # if visualization is enabled, destroy the window
    if VISALIZATION:
        vis.destroy_window()

    # save the results
    filename="res_seq-"+seq+"_"+list_of_vc[vc_key]

    results_dic={
        "gt_pose":gt_poses,
        "pose":pose_list,
        "time_full":time_list_full,
        "time_reg":time_list_reg
    }

    df=pd.DataFrame(results_dic)

    df.to_csv(results_folder+filename+".csv")

    eval_abs_traj_error=kicm.absolute_trajectory_error(
        gt_poses,
        pose_list
    )

    eval_seq_error=kicm.sequence_error(
        gt_poses,
        pose_list
    )

    with open(results_folder+filename+".txt",'w')as f:
        f.write(
            "Settings and Kitti error evaluation\n"
            "-------------------------------------------- \n\n"
            " Kitti error evaluation\n\n"
        )

        f.write(
            f"kiss_icp.metric.absolute_trajectory_error: {eval_abs_traj_error}\n"
        )

        f.write(
            f"kiss_icp.metric.sequence_error: {eval_seq_error}\n\n"
            "Settings\n\n"
        )

        f.write(
            f"kiss_icp.config.config.DataConfig(): {data_conf}\n"
        )

        f.write(
            f"kiss_icp.config.config.RegistrationConfig(): {reg_conf}\n"
        )

        f.write(
            f"kiss_icp.config.config.MappingConfig(): {mapping_}\n"
        )

        f.write(
            f"kiss_icp.config.config.AdaptiveThresholdConfig(): {adth_conf}\n"
        )

    print("\n\n\nResults stored\n---------\n")
    print(kicm.absolute_trajectory_error(gt_poses,pose_list))
    print(kicm.sequence_error(gt_poses,pose_list))


# main function
list_of_seqenzes=["02"]

list_of_vc={
    75:"vc-75cm",
    50:"vc-50cm",
    37.5:"vc-37.5cm",
    25:"vc-25cm",
    12.5:"vc-12.5cm",
    10:"vc-10cm",
    7.5:"vc-7.5cm",
    5:"vc-5cm",
    100:"vc-100cm",
    4:"vc-4cm",
    3:"vc-3cm"
}

# USE 50 cm MAP
list_of_vc={100:"vc-100cm"}

basedir_odometry="/home/hs-coburg.de/nir6645s/dataset/dataset"

results_folder="./results_semantic_suppressed/"

for seq in list_of_seqenzes:
    for vc_key in list_of_vc:
        calc_path(seq,vc_key)
