import cv2
import numpy as np
import os

K = np.array([[591.0412707624, 0.0, 929.1522869318215],
              [0.0, 594.439320988173, 535.87156962935],
              [0.0, 0.0, 1.0]])


def read_images(image_dir, image_names):
    selected_images = []
    for name in image_names:
        image_path = os.path.join(image_dir, name)
        if os.path.exists(image_path):
            img = cv2.imread(image_path)
            if img is not None:
                selected_images.append(img)
            else:
                print(f"无法读取图片: {name}")
        else:
            print(f"图片不存在: {name}")
    return selected_images

def sift_and_matrix(img1_path, img2_path, num_matches=500, use_flann=True, output_file = "Matrix.txt", output_dir = "mathch images"):
    # 1. imread the image
    img1 = cv2.imread(img1_path)
    img2 = cv2.imread(img2_path)
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 2. SIFT (feature detection)
    sift = cv2.SIFT_create(contrastThreshold=0.04)

    keypoints1, descriptors1 = sift.detectAndCompute(gray1) # detect the key point
    keypoints2, descriptors2 = sift.detectAndCompute(gray2)

    print("corner points number:", len(keypoints1), len(keypoints2))

    green= (0,250,0)

    img1_keypoints = cv2.drawKeypoints(img1, keypoints1, None, color = green, flags=2)
    img2_keypoints = cv2.drawKeypoints(img2, keypoints2, None, color = green, flags=2)
    cv2.imwrite("keypoints_img1.jpg", img1_keypoints)
    cv2.imwrite("keypoints_img2.jpg", img2_keypoints)

    # 3. match the point(2 different ways)
    if use_flann:
        # FLANN
        index_params = dict(algorithm=1, trees=4)
        search_params = dict(checks=50)  # check number
        matcher = cv2.FlannBasedMatcher(index_params, search_params)
    else:
        #BFMatcher
        matcher = cv2.BFMatcher(cv2.NORM_L2)

    matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    
    # 4. Lowe's ratio test
    good_matches = []
    for m, n in matches:
        if m.distance < 0.6 * n.distance:
            good_matches.append(m)
    good_matches = good_matches[:num_matches]

   
    if len(good_matches)>6:

        pts1 = np.asarray([keypoints1[m.queryIdx].pt for m in good_matches])
        pts2 = np.asarray([keypoints2[m.trainIdx].pt for m in good_matches])

        F, mask = cv2.findFundamentalMat(pts1, pts2,  cv2.RANSAC, 1.0)

        matches_mask = mask.ravel().tolist()
        ransac_matches = [good_matches[i] for i in range(len(good_matches)) if matches_mask[i]] #(not sure for the ransac algorithm)

        pts1_correct = np.float32([keypoints1[m.queryIdx].pt for m in ransac_matches]).reshape(-1, 1, 2)
        pts2_correct = np.float32([keypoints2[m.trainIdx].pt for m in ransac_matches]).reshape(-1, 1, 2)

        # 5. calculate fundamental matrix and  essential matrix
        F, mask = cv2.findFundamentalMat(pts1_correct, pts2_correct, cv2.RANSAC, 1.0)
        E, mask = cv2.findEssentialMat(pts1_correct, pts2_correct, K, cv2.RANSAC, prob=0.99, threshold=1.0)

        print(f"the number of successful match point with Ransac is :",{len(ransac_matches)})
        print("fundamental matrix : ",F) # fundamental matrix
        print("Essential matrix : ",E)

        inlier_ratio = np.sum(mask) / len(mask)
        print("Inlier Ratio:", inlier_ratio)

        # 6. calculate rotation and translation matrix
        retval, R, t, mask = cv2.recoverPose(E, pts1_correct, pts2_correct, K)
        print("rotation：", R)
        print("translation：", t)

        proj1 = np.hstack((np.eye(3), np.zeros((3, 1))))
        proj2 = np.hstack((R, t))
        points_4d = cv2.triangulatePoints(proj1, proj2, pts1, pts2)
        points_3d = points_4d[:3] / points_4d[3]

        # 可视化深度
        depth = points_3d[2]
        print("Recovered Depth:\n", depth)

        with open(output_file, "a") as f:
            f.write(f"images pair: {img1_path} 与 {img2_path}\n")
            f.write("Essential Matrix:\n")
            np.savetxt(f, E, fmt='%0.6f')
            f.write("Rotation Matrix:\n")
            np.savetxt(f, R, fmt='%0.6f')
            f.write("Translation Vector:\n")
            np.savetxt(f, t, fmt='%0.6f')
            f.write("\n" + "=" * 50 + "\n")

        # 7. save the result
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        ransac_matches_image = cv2.drawMatches(img1, keypoints1, img2, keypoints2, ransac_matches, None, matchColor=green,flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

        match_result_filename = os.path.join(output_dir,
                                             f"match_{os.path.basename(img1_path)}_{os.path.basename(img2_path)}")
        cv2.imwrite(match_result_filename + ".jpg", ransac_matches_image)
def process_image_pairs(image_directory, output_file):
    image_names = sorted(os.listdir(image_directory))  # 获取并排序图像文件名
    images = read_images(image_directory, image_names)  # 读取所有图像
    for i in range(len(images) - 1):  # 逐对处理相邻图像
        img1_path = os.path.join(image_directory, image_names[i])
        img2_path = os.path.join(image_directory, image_names[i + 1])
        sift_and_matrix(img1_path, img2_path, num_matches=500, use_flann=True, output_file=output_file)


image_directory = 'LMS01-right-15'
output_file = "Matrix.txt"
process_image_pairs(image_directory,  output_file=output_file)

