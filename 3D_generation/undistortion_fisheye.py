import cv2
import numpy as np
import os

# 输入和输出文件夹路径
input_dir = r"./ParkingDeckStraight/ParkingDeckStraight_images_left"
output_dir = r"D:\AT_Master\Team_Project\SFM\transfer_images\images_corrected_left"

# 确保输出目录存在
os.makedirs(output_dir, exist_ok=True)

# 鱼眼相机的内参和失真参数
DIM = (1920, 1080)

K = np.array([[591.0412707624, 0.0, 929.1522869318215],
              [0.0, 594.439320988173, 535.87156962935],
              [0.0, 0.0, 1.0]])
D = np.array([[-0.005214816763725941],
              [-0.030490227834563968],
              [0.009805068492885203],
              [-0.00013176708616799765]])


# 校正函数定义
def undistort(image, balance=0.0, dim2=None, dim3=None):
    dim1 = image.shape[:2][::-1]  # dim1是输入图像的尺寸 (宽, 高)

    # 确保图像尺寸与DIM比例一致
    if abs(dim1[0] / dim1[1] - DIM[0] / DIM[1]) > 0.01:
        raise ValueError(f"输入图像尺寸 {dim1} 与设定尺寸 {DIM} 的比例不匹配！")

    if not dim2:
        dim2 = dim1  # 默认使用输入图像尺寸
    if not dim3:
        dim3 = dim1

    # 缩放K以适应新图像的尺寸
    scaled_K = K * dim1[0] / DIM[0]
    scaled_K[2][2] = 1.0  # 确保K[2][2]保持为1.0

    # 生成新的相机矩阵
    new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
        scaled_K, D, dim2, np.eye(3), balance=balance, fov_scale=0.8
    )

    # 生成校正映射
    map1, map2 = cv2.fisheye.initUndistortRectifyMap(
        scaled_K, D, np.eye(3), new_K, dim3, cv2.CV_16SC2
    )

    # 应用映射，生成校正后的图像
    undistorted_img = cv2.remap(image, map1, map2, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)

    return undistorted_img


# 处理所有图像
for filename in os.listdir(input_dir):
    if filename.lower().endswith(('.jpg', '.png', '.jpeg')):  # 只处理图片文件
        input_path = os.path.join(input_dir, filename)
        output_path = os.path.join(output_dir, f"{os.path.splitext(filename)[0]}.jpg")

        # 读取图像
        image = cv2.imread(input_path)
        if image is None:
            print(f"警告: 无法加载图像 {input_path}")
            continue

        # 校正图像
        undistorted_img = undistort(image)

        # 保存校正后的图像
        cv2.imwrite(output_path, undistorted_img)
        print(f"校正完成: {output_path}")

print("所有图像处理完成！")
