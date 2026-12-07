
#sift 
'''
Zehong Shi (18.11.2024)
'''
import cv2 as cv
import numpy as np
import os

K = np.array([[591.0412707624, 0.0, 929.1522869318215],
              [0.0, 594.439320988173, 535.87156962935],
              [0.0, 0.0, 1.0]])

# define a function to detect the corner in image (SHI-TOMASI)
def detect_shi_corners(img, max_corners=5000, quality_level=0.01, min_distance=20):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    corners = cv.goodFeaturesToTrack(gray, maxCorners=max_corners, qualityLevel=quality_level, minDistance=min_distance)
    keypoints = [cv.KeyPoint(x=float(pt[0][0]), y=float(pt[0][1]), size=10) for pt in corners]
    return keypoints


def sift_with_corners(img1_path, img2_path, num_matches=500, use_flann=True,save_path=None):
    # 1. imread the image
    img1 = cv.imread(img1_path)
    img2 = cv.imread(img2_path)
    gray1 = cv.cvtColor(img1, cv.COLOR_BGR2GRAY)
    gray2 = cv.cvtColor(img2, cv.COLOR_BGR2GRAY)

    # 2. Shi-Tomasi(corner detection)
    corners1 =  detect_shi_corners(img1)
    corners2 =  detect_shi_corners(img2)

    # 3. SIFT (feature detection)
    sift = cv.SIFT_create(contrastThreshold=0.04)

    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None) # detect the key point
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)

    print("the corner points number in image_1:", len(keypoints1))
    print("the corner points number in image_2:", len(keypoints2))

    green= (0,250,0)

    img1_keypoints = cv.drawKeypoints(img1, keypoints1, None, color = green, flags=2)
    img2_keypoints = cv.drawKeypoints(img2, keypoints2, None, color = green, flags=2)
    cv.imwrite("keypoints_img1.jpg", img1_keypoints)
    cv.imwrite("keypoints_img2.jpg", img2_keypoints)

    # 4. match the point(2 different ways)
    if use_flann:
        # FLANN
        index_params = dict(algorithm=1, trees=4)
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

        pts1 = np.float32([keypoints1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([keypoints2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        F, mask = cv.findFundamentalMat(pts1, pts2,  cv.RANSAC, 1.0)
        #E, mask = cv.findEssentialMat(pts1, pts2, K, cv.RANSAC, prob=0.99, threshold=1.0)  # use the fundamental matrix
        matches_mask = mask.ravel().tolist()
        ransac_matches = [good_matches[i] for i in range(len(good_matches)) if matches_mask[i]] #(not sure for the ransac algorithm)

        pts1_correct = np.float32([keypoints1[m.queryIdx].pt for m in ransac_matches]).reshape(-1, 1, 2)
        pts2_correct = np.float32([keypoints2[m.trainIdx].pt for m in ransac_matches]).reshape(-1, 1, 2)

        E, mask = cv.findEssentialMat(pts1_correct, pts2_correct, K, cv.RANSAC, prob=0.99, threshold=1.0)

        print(f"the number of successful match point with Ransac is :",{len(ransac_matches)})
        #print("fundamental matrix : ",F) # fundamental matrix
        print("Essential matrix : ",E)

        inlier_ratio = np.sum(mask) / len(mask)
        print("Inlier Ratio:", inlier_ratio)

        retval, R, T, mask_pose = cv.recoverPose(E, pts1_correct, pts2_correct, K)
        print("Recovered Rotation Matrix:\n", R)
        print("Recovered Translation Vector:\n", T)


        # 6. draw the result
        ransac_matches_image = cv.drawMatches(img1, keypoints1, img2, keypoints2, ransac_matches, None, matchColor=green,flags=cv.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

        # imshow and imwrite
        if save_path:
            cv.imwrite(save_path, ransac_matches_image)
            print(f"匹配结果保存至: {save_path}")

def sift_with_folder(input_folder, result_folder,num_matches=500, use_flann=True):
    # 获取文件夹中所有图片文件
    image_files = sorted([os.path.join(input_folder, f) for f in os.listdir(input_folder) 
                          if f.endswith('.jpg') and 23 <= int(f.split('_')[1].split('.')[0]) <= 39])

    if not os.path.exists(result_folder):
        os.makedirs(result_folder)


    # 遍历图片文件进行连续匹配
    for i in range(len(image_files) - 1):
        img1_path = image_files[i]
        img2_path = image_files[i + 1]

        # 保存路径
        match_result_path = os.path.join(result_folder, f"match_{os.path.basename(img1_path)}_{os.path.basename(img2_path)}.jpg")

        # 调用匹配函数
        sift_with_corners(img1_path, img2_path, num_matches=num_matches, use_flann=use_flann, save_path=match_result_path)


sift_with_folder(
    input_folder='LMS01-right-15',  # 替换为输入图片文件夹路径
    result_folder='result_folder',            # 替换为保存匹配结果的文件夹路径
    num_matches=500,                          # 匹配的特征点数量
    use_flann=True                            # 是否使用 FLANN 匹配器
)

