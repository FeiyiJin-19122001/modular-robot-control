"""
vision_camera.py
第一步：全局深度相机布置与像素-物理坐标转换测试 (精度升级版)
"""

import pybullet as p
import numpy as np
import cv2
import math
from environment import setup_environment


class TopDownCamera:
    # 【修改点 1】：将默认相机高度拉低至 1.8m，相当于“物理变焦”，让 YOLO 看到的物体更大
    def __init__(self, target_pos, camera_height=1.8, width=640, height=480, fov=60):
        """
        初始化全局俯视相机
        :param target_pos: 相机看向的目标中心点 (x, y, z)
        :param camera_height: 相机在空中的绝对高度
        """
        self.width = width
        self.height = height
        self.fov = fov

        # 【修改点 2】：大幅压缩近/远裁剪面。只关注相机(1.8m)到桌面(1.25m)之间的区域
        # 截断不必要的空间，将深度缓冲的比特位全部用于桌面区域，指数级提升 Z 轴计算精度
        self.near_val = 0.4
        self.far_val = 1.5

        self.camera_target = target_pos
        self.camera_pos = [target_pos[0], target_pos[1], camera_height]

        self.camera_up = [0, 1, 0]

        self.view_matrix = p.computeViewMatrix(
            cameraEyePosition=self.camera_pos,
            cameraTargetPosition=self.camera_target,
            cameraUpVector=self.camera_up
        )

        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=self.fov,
            aspect=self.width / self.height,
            nearVal=self.near_val,
            farVal=self.far_val
        )
        print(f"📷 相机初始化完成！分辨率: {self.width}x{self.height}, 高度: {camera_height}m")

    def capture_image(self):
        """拍摄一张照片，返回 RGB 图像和深度矩阵"""
        width, height, rgb_img, depth_img, seg_img = p.getCameraImage(
            width=self.width,
            height=self.height,
            viewMatrix=self.view_matrix,
            projectionMatrix=self.proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )

        rgb_array = np.reshape(rgb_img, (self.height, self.width, 4)).astype(np.uint8)
        rgb_array = rgb_array[:, :, :3]

        depth_array = np.reshape(depth_img, (self.height, self.width))
        return rgb_array, depth_array

    def pixel_to_3d(self, u, v, depth_buffer):
        """
        核心函数：将 2D 像素坐标 (u, v) 结合深度值转换回 PyBullet 的 3D 物理坐标
        """
        depth_val = depth_buffer[v, u]

        x_ndc = (2.0 * u) / self.width - 1.0
        y_ndc = 1.0 - (2.0 * v) / self.height
        z_ndc = 2.0 * depth_val - 1.0

        clip_pos = np.array([x_ndc, y_ndc, z_ndc, 1.0])

        view_mat = np.array(self.view_matrix).reshape(4, 4).T
        proj_mat = np.array(self.proj_matrix).reshape(4, 4).T
        inv_proj_view_mat = np.linalg.inv(proj_mat @ view_mat)

        world_pos = inv_proj_view_mat @ clip_pos
        world_pos /= world_pos[3]

        return world_pos[:3]


def main():
    # 【修改点 3】：解耦硬编码，直接接收 setup_environment 传来的真实物理高度
    panda_id, TABLE_HEIGHT, box_ids, box_positions = setup_environment()

    # 使用动态获取的桌子高度
    center_pos = [0.5, 0.0, TABLE_HEIGHT]

    # 2. 实例化并布置相机
    camera = TopDownCamera(
        target_pos=center_pos,
        camera_height=1.8,  # 与初始化保持一致的低空视野
        width=800,
        height=600
    )

    print("\n=> 正在拍摄照片...")
    rgb, depth = camera.capture_image()

    print("=> 测试开始：在弹出的图像上点击左键，控制台会输出该点的真实 3D 坐标！")
    print("=> 按 'q' 键退出程序。")

    bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    def mouse_callback(event, u, v, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            xyz_pos = camera.pixel_to_3d(u, v, depth)

            cv2.circle(bgr_img, (u, v), 5, (0, 0, 255), -1)
            cv2.imshow("Camera View (Click to test 3D coords, Press 'Q' to quit)", bgr_img)

            print(
                f"🎯 点击像素 [{u}, {v}] -> 计算出的物理 3D 坐标: X={xyz_pos[0]:.3f}, Y={xyz_pos[1]:.3f}, Z={xyz_pos[2]:.3f}")

    cv2.namedWindow("Camera View (Click to test 3D coords, Press 'Q' to quit)")
    cv2.setMouseCallback("Camera View (Click to test 3D coords, Press 'Q' to quit)", mouse_callback)

    while True:
        cv2.imshow("Camera View (Click to test 3D coords, Press 'Q' to quit)", bgr_img)
        p.stepSimulation()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cv2.imwrite("workspace_view.jpg", bgr_img)
    p.disconnect()


if __name__ == "__main__":
    main()