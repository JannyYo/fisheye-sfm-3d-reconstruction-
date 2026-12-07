import cv2
import numpy as np
#import open3d as o3d
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

K = np.array([[591.0412707624, 0.0, 929.1522869318215],
              [0.0, 594.439320988173, 535.87156962935],
              [0.0, 0.0, 1.0]])

def sift_and_matrix(img1_path, img2_path, num_matches=1000, use_flann=True):
    # 1. imread the image
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 2. SIFT (feature detection)
    sift = cv2.SIFT_create(contrastThreshold=0.04)

    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)  # detect the key point
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)


    green = (0, 250, 0)

    img1_keypoints = cv2.drawKeypoints(img1, keypoints1, None, color=green, flags=2)
    img2_keypoints = cv2.drawKeypoints(img2, keypoints2, None, color=green, flags=2)

    # 3. match the point(2 different ways)
    if use_flann:
        # FLANN
        index_params = dict(algorithm=1, trees=4)
        search_params = dict(checks=50)  # check number
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
    else:
        # BFMatcher
        matcher = cv2.BFMatcher(cv2.NORM_L2)

    matches = matcher.knnMatch(descriptors1, descriptors2, k=2)

    # 4. Lowe's ratio test
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)
    good_matches = good_matches[:num_matches]

    if len(good_matches) > 6:

        pts1 = np.asarray([keypoints1[m.queryIdx].pt for m in good_matches])
        pts2 = np.asarray([keypoints2[m.trainIdx].pt for m in good_matches])

        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.RANSAC, 2)

        matches_mask = mask.ravel().tolist()
        ransac_matches = [good_matches[i] for i in range(len(good_matches)) if
                          matches_mask[i]]

        pts1_correct = np.asarray([keypoints1[m.queryIdx].pt for m in ransac_matches])
        pts2_correct = np.asarray([keypoints2[m.trainIdx].pt for m in ransac_matches])

        # 5. calculate essential matrix
        E, mask = cv2.findEssentialMat(pts1_correct, pts2_correct, K, cv2.RANSAC, prob=0.99, threshold=100.0)

        # 6. calculate rotation and translation matrix
        retval, R, t, mask = cv2.recoverPose(E, pts1_correct, pts2_correct, K)

        proj1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
        proj2 = K @ np.hstack((R, t))

        points_4d = cv2.triangulatePoints(proj1, proj2, pts1_correct.T, pts2_correct.T)
        points_4d = points_4d[:3] / points_4d[3]


        return points_4d, R, t

points_4d, R, t = sift_and_matrix('LMS01-right-15/frame_25.jpg', 'LMS01-right-15/frame_26.jpg', num_matches=1000, use_flann=True)

depth = points_4d[2]
print("Recovered Depth:\n", depth)


fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
ax.scatter(points_4d[0], points_4d[1], points_4d[2], c='b', marker='o')
ax.set_xlabel('X Label')
ax.set_ylabel('Y Label')
ax.set_zlabel('Z Label')
plt.show()

'''
point_cloud_3OD = o3d.geometry.PointCloud()
point_cloud_3OD.points = o3d.utility.Vector3dVector(points_4d.T)

point_cloud_3OD.paint_uniform_color([0,0,1])

o3d.io.write_point_cloud("sparse_points.ply", point_cloud_3OD)
print("3D points was save in sparse_points.ply")
'''