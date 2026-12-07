import open3d as o3d

# Load PLY file
ply_file1 = r"./room_right.ply"
ply_file2 = r"./ParkingDeckStraight_left.ply"
point_cloud1 = o3d.io.read_point_cloud(ply_file1)
#point_cloud2 = o3d.io.read_point_cloud(ply_file2)
# Print basic info
print(point_cloud1)
#print(point_cloud2)
# Visualize
o3d.visualization.draw_geometries([point_cloud1])
#o3d.visualization.draw_geometries([point_cloud2])