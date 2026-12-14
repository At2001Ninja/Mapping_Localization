import pykitti as pk
import open3d as o3d
import numpy as np
import os
from SKreader import Semantci_Kitti_Label_reader as SKr
from matplotlib import pyplot as plt


# set the path to the current working directory
PFAD=os.getcwd()
map_folder="semantic_map_suppressed"


# define the transformation matrix from Velodyne to camera
def transform_camera_to_lidar(pose_camera, Tr_velo_to_cam):
    Tr_cam_to_velo = np.linalg.inv(Tr_velo_to_cam)
    pose_lidar = Tr_cam_to_velo @ pose_camera @ Tr_velo_to_cam
    return pose_lidar


# Transformation matrix from Velodyne to camera
Tr=[[4.276802385584e-04, -9.999672484946e-01, -8.084491683471e-03, -1.198459927713e-02],
     [-7.210626507497e-03, 8.081198471645e-03, -9.999413164504e-01, -5.403984729748e-02],
     [ 9.999738645903e-01, 4.859485810390e-04 ,-7.206933692422e-03, -2.921968648686e-01],
     [0 ,0 ,0, 1]]


# writing function for point cloud data
def write_pcd(pcd,seq,voxel_size_cm):
    if voxel_size_cm==None:
        file_name="pcd_semanitc_map_sequence-"+str(seq)+"_alldata"
        pcd_downsampled=pcd
    else:
        file_name="pcd_semanitc_map_sequence-"+str(seq)+"_suppressed_vc-"+str(voxel_size_cm)+"cm"
        pcd_downsampled=pcd.voxel_down_sample(voxel_size=voxel_size_cm/100)

    o3d.io.write_point_cloud(
        os.path.join(PFAD,map_folder,file_name+".pcd"),
        pcd_downsampled,
        write_ascii=False
    )

    print(os.path.join(PFAD,map_folder,file_name))
    return pcd_downsampled


# Function to filter points based on a range and z-coordinate
def filter_points(points,range,z):
    range_filter=(points[:,0]**2+points[:,1]**2>range**2)
    z_filter=points[:,2]>z
    all_filter=range_filter&z_filter
    return points[all_filter],all_filter


# base directory for the odometry data
basedir_odometry="/home/hs-coburg.de/nir6645s/dataset/dataset"

# sequence to process
secquence ="02"

# create the pykitti object
data_odom = pk.odometry(basedir_odometry,secquence)

# create the semantic label reader object
semData=SKr(basedir_odometry)
semData.set_sequence(secquence)

# create the map point cloud object
target=o3d.geometry.PointCloud()

# get the length of the sequence
N=len(data_odom.poses)

# create the scan point cloud object
pcd_data= o3d.geometry.PointCloud()


# start processing the sequence
for index in range(N):

    # get the current pose and filter the semantic labels
    pose=np.array(data_odom.poses[index])

    label_filter=semData.filter_semantic_static(index)
    labels=semData.get_semantic_id()
    labels=labels[label_filter]

    # Remove ALL vegetation points (SemanticKITTI class 70)
    keep_idx = np.where(labels != 70)[0]

    labels = labels[keep_idx]

    # get the transformation matrix from Velodyne to camera and the current pose
    newpose=transform_camera_to_lidar(pose,Tr)

    # get the point cloud data
    pcd_numpy=data_odom.get_velo(index)[:,0:3]

    # apply semantic filtering
    pcd_numpy=pcd_numpy[label_filter,:]

    # remove all vegetation points
    pcd_numpy=pcd_numpy[keep_idx,:]

    # filter the points based on range and z-coordinate
    pcd_numpy,filter_idx=filter_points(pcd_numpy,3,-2)

    # filter the labels accordingly
    labels=labels[filter_idx]

    colors=semData.get_colors(labels)

    # create point cloud
    pcd_data.points=o3d.utility.Vector3dVector(pcd_numpy)
    pcd_data.colors=o3d.utility.Vector3dVector(colors)

    # transform point cloud to map coordinates
    pcd_data=pcd_data.transform(newpose)

    # downsample each frame
    pcd_data=pcd_data.voxel_down_sample(voxel_size=0.5)

    # add to map
    target+=pcd_data

    print(
        f"  {round((index+1)/N*100,1)}%    -    {index+1} / {N}",
        end="\r"
    )


# downsample and write the semantic map
os.makedirs(os.path.join(PFAD, map_folder), exist_ok=True)

write_pcd(target,secquence,50)


# visualization
coordinate_frame=o3d.geometry.TriangleMesh.create_coordinate_frame(5)

o3d.visualization.draw_geometries([coordinate_frame, target])

print("...finish")
