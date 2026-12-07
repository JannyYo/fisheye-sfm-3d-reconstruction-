
#sift 
'''
Zehong Shi (26.11.2024)
'''
import cv2 as cv
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d

K = np.array([[591.0412707624, 0.0, 929.1522869318215],
              [0.0, 594.439320988173, 535.87156962935],
              [0.0, 0.0, 1.0]])

# define a function to detect the corner in image (SHI-TOMASI)
def detect_shi_corners(img, max_corners=5000, quality_level=0.01, min_distance=20):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    corners = cv.goodFeaturesToTrack(gray, maxCorners=max_corners, qualityLevel=quality_level, minDistance=min_distance)
    keypoints = [cv.KeyPoint(x=float(pt[0][0]), y=float(pt[0][1]), size=10) for pt in corners]
    return keypoints


def sift_with_corners(img1_path, img2_path, num_matches=500, use_flann=True):
    # 1. imread the image
    img1 = cv.imread(img1_path)
    img2 = cv.imread(img2_path)
    gray1 = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
    gray2 = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)

    # 2. Shi-Tomasi(corner detection)
    # corners1 =  detect_shi_corners(img1)
    # corners2 =  detect_shi_corners(img2)

    # 3. SIFT (feature detection)
    sift = cv.SIFT_create(contrastThreshold=0.04)
    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None) # detect the key point
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)
    # keypoints1, descriptors1 = sift.compute(gray1, corners1) # detect the key point
    # keypoints2, descriptors2 = sift.compute(gray2, corners2)

    print("the corner points number in image_1:", len(keypoints1))
    print("the corner points number in image_2:", len(keypoints2))

    green= (0,250,0)
    # img1_keypoints = cv.drawKeypoints(img1, keypoints1, None, color = green, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    # img2_keypoints = cv.drawKeypoints(img2, keypoints2, None, color = green, flags=cv.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)

    img1_keypoints = cv.drawKeypoints(img1, keypoints1, None, color = green, flags=2)
    img2_keypoints = cv.drawKeypoints(img2, keypoints2, None, color = green, flags=2)
    cv.imwrite("keypoints_img1.jpg", img1_keypoints)
    cv.imwrite("keypoints_img2.jpg", img2_keypoints)
    
    # 4. match the point(2 different ways)
    if use_flann:
        # FLANN 
        index_params = dict(algorithm=1, trees=5)  
        search_params = dict(checks=50)  # check number
        matcher = cv.FlannBasedMatcher(index_params, search_params)
    else:
        #BFMatcher
        matcher = cv.BFMatcher(cv.NORM_L2)
    
    matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    
    # 5. Lowe's ratio test
    good_matches = []
    for m, n in matches:
        if m.distance < 0.6 * n.distance:
            good_matches.append(m)
    good_matches = good_matches[:num_matches]

   
    if len(good_matches)>8:

        pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches])
        pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches])
        F, mask = cv.findFundamentalMat(pts1, pts2, cv.RANSAC, 1)  # use the fundamental matrix
        matches_mask = mask.ravel().tolist()
        ransac_matches = [good_matches[i] for i in range(len(good_matches)) if matches_mask[i]] #(not sure for the ransac algorithm)

        pts1_correct = np.float32([keypoints1[m.queryIdx].pt for m in ransac_matches])
        pts2_correct = np.float32([keypoints2[m.trainIdx].pt for m in ransac_matches])
        print(f"the number of successful match point with Ransac is :",{len(ransac_matches)})

        print("pts1_correct shape:", pts1_correct.shape)
        print("pts2_correct shape:", pts2_correct.shape)

        # E, mask = cv.findEssentialMat(pts1_correct, pts2_correct, K, cv.RANSAC, prob=0.99, threshold=1.0) # essential matrix
        
        E = K.T @ F @ K
        # matches_mask = mask.ravel().tolist()


        # inlier_ratio = np.sum(mask) / len(mask)
        # print("Inlier Ratio:", inlier_ratio)
        
        # 6. Rotation and Translation
        retval, R, t, mask_pose = cv.recoverPose(E, pts1_correct, pts2_correct, K)
        print("Recovered Rotation Matrix:\n", R)
        print("Recovered Translation Vector:\n", t)

        # 7. Constructing the camera projection matrix
        P1 = K @ np.hstack((np.eye(3), np.zeros((3, 1))))
        P2 = K @ np.hstack((R, t))

        # 8. Triangulate to obtain sparse 3D points
        points_4d_hom = cv.triangulatePoints(P1, P2, pts1_correct.T, pts2_correct.T)
        valid_idx = points_4d_hom[3] != 0  # Remove invalid points
        points_4d = points_4d_hom[:3, valid_idx] / points_4d_hom[3, valid_idx]

        print("Number of 3D points:", points_4d.shape[1])


        # Open 3D point
        point_cloud_3OD = o3d.geometry.PointCloud()
        point_cloud_3OD.points = o3d.utility.Vector3dVector(points_4d.T)

        point_cloud_3OD.paint_uniform_color([0,0,1])

        o3d.io.write_point_cloud("sparse_points.ply", point_cloud_3OD)
        print("3D points was save in sparse_points.ply")


        # 9. Visualizing sparse 3D point clouds
        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(points_4d[0], points_4d[1], points_4d[2], c='b', marker='o')
        ax.set_xlabel('X Label')
        ax.set_ylabel('Y Label')
        ax.set_zlabel('Z Label')
        plt.show()

        # 10. draw the result
        matched_image = cv.drawMatches(img1, keypoints1, img2, keypoints2, good_matches, None,matchColor=green, flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        ransac_matches_image = cv.drawMatches(img1, keypoints1, img2, keypoints2, ransac_matches, None, matchColor=green,flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

        # imshow and imwrite
        cv.imshow('SIFT with Corners(ransac)', ransac_matches_image)
        cv.waitKey(0)
        cv.imwrite("match_with_corners_no_ransac.jpg", matched_image)
        cv.imwrite("with ransac.jpg",ransac_matches_image)
        cv.destroyAllWindows()


# Function call
sift_with_corners('LMS01-right-undistorted/frame_27.jpg', 'LMS01-right-undistorted/frame_29.jpg', num_matches=500, use_flann=True)
# sift_with_corners('LMS01-right-1s/frame_12.jpg', 'LMS01-right-1s/frame_13.jpg', num_matches=500, use_flann=True)

