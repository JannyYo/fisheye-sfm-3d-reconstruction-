import cv2 as cv
import os

def save_image(video_source, output_folder, interval):
    # 确保输出文件夹存在
    output_folder = os.path.join(os.path.dirname(video_source), output_folder)
    os.makedirs(output_folder, exist_ok=True)

    # 打开视频
    cap1 = cv.VideoCapture(video_source)
    if not cap1.isOpened():
        print(f"无法打开视频: {video_source}")
        return

    # 获取视频信息
    fps = int(cap1.get(cv.CAP_PROP_FPS))  # 获取帧率
    total_frames = int(cap1.get(cv.CAP_PROP_FRAME_COUNT))  # 获取总帧数
    print(f"视频信息: FPS={fps}, 总帧数={total_frames}")

    frame_count = 0
    save_count = 0

    while True:
        ret, frame = cap1.read()
        if not ret:
            print("视频读取完毕")
            break

        # 按间隔保存帧
        if frame_count % interval == 0:
            output_name = os.path.join(output_folder, f"frame_{save_count:02d}.jpg")
            cv.imwrite(output_name, frame)
            print(f"已保存: {output_name}")
            save_count += 1

        frame_count += 1

    cap1.release()
    print(f"提取完成，共保存 {save_count} 张图片")

# 设定输入视频和输出文件夹
video_source = r"D:\AT_Master\Team_Project\recording\ParkingDeckStraight\114_ParkingDeckStraight_left.mp4"
output_folder = "ParkingDeckStraight_images_left"  # 输出到 `video_source` 目录
interval = 10  # 每 20 帧保存一张

save_image(video_source, output_folder, interval)
