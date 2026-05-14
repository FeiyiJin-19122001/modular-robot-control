"""
vision_perception.py
第二步：结合 OpenCV 与 YOLOv8 的完整视觉感知流水线
"""

import pybullet as p
import numpy as np
import cv2
from ultralytics import YOLO
from environment import setup_environment

# 引入我们第一步写好的相机类
from vision_camera import TopDownCamera

# 预定义的四个收纳盒的 HSV 颜色范围 (需要根据实际光照微调)
COLOR_RANGES = {
    'red': [(0, 100, 100), (10, 255, 255)],  # PyBullet里的红通常在这个范围
    'green': [(40, 50, 50), (90, 255, 255)],
    'blue': [(110, 50, 50), (130, 255, 255)],
    'yellow': [(20, 100, 100), (35, 255, 255)]
}


def detect_boxes_opencv(bgr_img, depth_img, camera):
    """使用传统视觉(OpenCV)检测彩色收纳盒"""
    hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    box_positions = {}

    for color_name, (lower, upper) in COLOR_RANGES.items():
        lower = np.array(lower)
        upper = np.array(upper)
        mask = cv2.inRange(hsv_img, lower, upper)

        # 形态学操作去噪
        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        # 找轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            # 找到最大的轮廓（假设就是盒子）
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 500:  # 过滤太小的噪点
                # 计算像素中心
                M = cv2.moments(largest_contour)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])

                    # 转换为 3D 坐标
                    pos_3d = camera.pixel_to_3d(cx, cy, depth_img)
                    box_positions[color_name] = {
                        'pixel': (cx, cy),
                        '3d_pos': pos_3d,
                        'contour': largest_contour
                    }
    return box_positions


def detect_objects_yolo(bgr_img, depth_img, camera, yolo_model):
    """使用 YOLOv8 检测桌面日常物品"""
    # 让 YOLO 进行预测 (禁用打印干扰信息)
    results = yolo_model.predict(source=bgr_img, conf=0.25, verbose=False)

    detected_items = []

    for result in results:
        boxes = result.boxes
        for box in boxes:
            # 获取边界框坐标 [x1, y1, x2, y2]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            # 获取置信度
            conf = float(box.conf[0])
            # 获取类别名字
            cls_id = int(box.cls[0])
            class_name = yolo_model.names[cls_id]

            # 计算边界框中心点（抓取点）
            cx = int((x1 + x2) / 2)
            cy = int((y1 + y2) / 2)

            # 转换为 3D 坐标
            pos_3d = camera.pixel_to_3d(cx, cy, depth_img)

            # 如果 Z 坐标接近桌面 (1.25)，或者过高，可能识别到了桌面背景，做个简单过滤
            if pos_3d[2] > 1.26:
                detected_items.append({
                    'class_name': class_name,
                    'confidence': conf,
                    'pixel': (cx, cy),
                    'bbox': (x1, y1, x2, y2),
                    '3d_pos': pos_3d
                })

    return detected_items


def main():
    print("=> 正在初始化 YOLOv8 模型...")
    # 第一次运行会自动下载 yolov8n.pt，请保持网络通畅
    model = YOLO("yolov8n.pt")

    # 初始化环境
    panda_id, objects, box_ids, box_pos = setup_environment()

    TABLE_HEIGHT = 1.25
    center_pos = [0.5, 0.0, TABLE_HEIGHT]
    camera = TopDownCamera(target_pos=center_pos, camera_height=2.3, width=800, height=600)

    # 稳定一下环境
    for _ in range(100): p.stepSimulation()

    print("\n=> 开始视觉感知...")
    rgb, depth = camera.capture_image()
    bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    # 1. 识别收纳盒 (OpenCV)
    boxes_info = detect_boxes_opencv(bgr_img, depth, camera)

    # 2. 识别日常物品 (YOLOv8)
    items_info = detect_objects_yolo(bgr_img, depth, camera, model)

    # === 可视化结果 ===
    display_img = bgr_img.copy()

    print("\n📦 【检测到的收纳盒】:")
    for color, info in boxes_info.items():
        cx, cy = info['pixel']
        x, y, z = info['3d_pos']
        print(f"  - {color} 盒: 3D坐标 [X:{x:.3f}, Y:{y:.3f}, Z:{z:.3f}]")
        # 绘制
        cv2.drawContours(display_img, [info['contour']], -1, (255, 255, 255), 2)
        cv2.putText(display_img, f"{color} box", (cx - 20, cy - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    print("\n🍎 【YOLO检测到的物品】:")
    for item in items_info:
        cx, cy = item['pixel']
        x, y, z = item['3d_pos']
        x1, y1, x2, y2 = item['bbox']
        name = item['class_name']
        print(f"  - {name} ({item['confidence']:.2f}): 3D坐标 [X:{x:.3f}, Y:{y:.3f}, Z:{z:.3f}]")
        # 绘制
        cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(display_img, (cx, cy), 5, (0, 0, 255), -1)
        cv2.putText(display_img, f"{name} {item['confidence']:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 255, 0), 2)

    cv2.imshow("AI Vision Perception", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
    p.disconnect()


if __name__ == "__main__":
    main()