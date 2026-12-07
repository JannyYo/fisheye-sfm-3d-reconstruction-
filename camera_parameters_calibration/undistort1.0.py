import cv2
import numpy as np

# 图像路径
image_path = "/transfer_images/ParkingDeckStaight_left/frame_0.jpg"

# 加载图像
image = cv2.imread(image_path)

# 鱼眼相机的内参和失真参数
DIM = (1920, 1080)

K = np.array([[591.0412707624, 0.0, 929.1522869318215],
              [0.0, 594.439320988173, 535.87156962935],
              [0.0, 0.0, 1.0]])
D = np.array([[-0.005214816763725941],
              [-0.030490227834563968],
              [0.009805068492885203],
              [-0.00013176708616799765]])
'''
K = np.array([[587.2784812346408, 0.0, 960.7888154142224],
              [0.0, 588.9222899608678, 538.3407785893885],
              [0.0, 0.0, 1.0]])
D = np.array([[-0.023028876043468628],
              [-0.02991669486511369],
              [0.019572347581380954],
              [-0.004571237787535895]])
'''
# 校正函数定义
def undistort(image, balance=0.0, dim2=None, dim3=None, save_path=None):
    dim1 = image.shape[:2][::-1]  # dim1是输入图像的尺寸 (宽, 高)
    assert dim1[0] / dim1[1] == DIM[0] / DIM[1], "图像尺寸比例不匹配。"

    if not dim2:
        dim2 = dim1  # 如果未指定，则使用输入图像尺寸
    if not dim3:
        dim3 = dim1

    # 缩放K以适应新图像的尺寸
    scaled_K = K * dim1[0] / DIM[0]
    scaled_K[2][2] = 1.0  # 确保K[2][2]保持为1.0

    # 使用scaled_K、dim2和balance生成新的相机矩阵new_K
    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        scaled_K, D, dim2, np.eye(3), balance=balance, fov_scale=0.8
    )

    # 生成校正映射
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        scaled_K, D, np.eye(3), new_K, dim3, cv2.CV_16SC2
    )

    # 应用映射，生成校正后的图像
    undistorted_img = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    # 显示校正后的图像
    cv2.imshow("Undistorted Image", undistorted_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

    # 如果指定了保存路径，则保存校正后的图像
    if save_path:
        cv2.imwrite(save_path, undistorted_img)
        print(f"校正后的图像已保存至: {save_path}")


# 调用undistort函数进行图像矫正，并保存矫正后的图像
undistort(image, save_path='/transfer_images/images_corrected_left/frame_0.png')
