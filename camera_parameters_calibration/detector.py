import cv2
import glob
import numpy as np

# 棋盘角点数量
chessboard_size = (3, 5)

# 读取图片路径
images = glob.glob('./images_calibration/calibrate01_RIGHT.png')


for img_path in images:
    img = cv2.imread(img_path)

    # 1. CLAHE增强对比度
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray_clahe = clahe.apply(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))

    # 2. 图像锐化
    kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
    img_sharpened = cv2.filter2D(img, -1, kernel)

    # 3. 角点检测
    ret, corners = cv2.findChessboardCorners(gray_clahe, (3, 5), None)

    if ret:
        cv2.drawChessboardCorners(img_sharpened, (3, 5), corners, ret)
        print("角点检测成功")
    else:
        print("角点检测失败")


    # 显示图像
    cv2.imshow('Chessboard Detection', img)
    cv2.waitKey(500)  # 每张图像显示 500 毫秒

cv2.destroyAllWindows()
