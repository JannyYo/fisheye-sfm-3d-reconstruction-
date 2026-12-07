import cv2

# 读取图片
image = cv2.imread('D:/AT_Master/Team Project/recording_images/LMS01-right/frame_0.jpg')

# 设置新的尺寸 (宽度, 高度)
new_width = 1920
new_height = 1080

# 改变图片尺寸
resized_image = cv2.resize(image, (new_width, new_height), interpolation=cv2.INTER_AREA)

# 保存或展示调整尺寸的图片
cv2.imwrite('./resized_images/frame_0.jpg', resized_image)

cv2.waitKey(0)
cv2.destroyAllWindows()
