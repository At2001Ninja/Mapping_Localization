import open3d as o3d
import numpy as np

normal_path = "./semantic_map/pcd_semanitc_map_sequence-08_vc-100cm.pcd"

suppressed_path = "./semantic_map_suppressed/pcd_semanitc_map_sequence-08_suppressed_vc-100cm.pcd"

normal_map = o3d.io.read_point_cloud(normal_path)
suppressed_map = o3d.io.read_point_cloud(suppressed_path)

print("Normal map points:", len(normal_map.points))
print("Suppressed map points:", len(suppressed_map.points))

print("Normal map bounds:")
print(normal_map.get_min_bound(), normal_map.get_max_bound())

print("Suppressed map bounds:")
print(suppressed_map.get_min_bound(), suppressed_map.get_max_bound())

normal_map.paint_uniform_color([0, 0.7, 0])
suppressed_map.paint_uniform_color([1, 0, 0])

o3d.visualization.draw_geometries(
    [normal_map, suppressed_map],
    window_name="Seq08: Normal (Green) vs Suppressed (Red)"
)
