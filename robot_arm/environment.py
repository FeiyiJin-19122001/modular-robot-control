"""
PyBullet 真实日常物品抓取环境 (终极空间收缩版)
职责：提供基础物理环境，将收纳盒紧凑分布，确保不脱离相机视野
"""

import pybullet as p
import pybullet_data
import time
import math

def setup_environment():
    # 1. 初始化 PyBullet 引擎
    physicsClient = p.connect(p.GUI)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

    print("=> 正在加载基础环境...")
    p.loadURDF("plane.urdf")

    # 2倍大的桌子
    TABLE_SCALE = 2.0
    p.loadURDF("table/table.urdf", basePosition=[0.4, 0, 0.0], globalScaling=TABLE_SCALE)

    # 动态计算桌子高度
    TABLE_HEIGHT = 0.625 * TABLE_SCALE

    # 调整视角，俯视整个工作台
    p.resetDebugVisualizerCamera(cameraDistance=1.8, cameraYaw=50, cameraPitch=-45, cameraTargetPosition=[0.4, 0, TABLE_HEIGHT])

    # 2. 加载机械臂
    print("=> 正在加载机械臂...")
    panda_id = p.loadURDF("franka_panda/panda.urdf", basePosition=[0, 0, TABLE_HEIGHT], useFixedBase=True)

    initial_joint_positions = [0, -math.pi/4, 0, -3*math.pi/4, 0, math.pi/2, math.pi/4, 0.0, 0.0]
    for i in range(len(initial_joint_positions)):
        p.resetJointState(panda_id, i, initial_joint_positions[i])

    # 3. 双侧矩阵化紧凑加载彩色收纳盒
    print("=> 正在生成彩色收纳盒(紧凑防盲区布局)...")
    BOX_SCALE = 0.28

    # 【修复】：将盒子的 Y 轴从 ±0.55 收缩到 ±0.38，X 轴也稍微居中，确保它们牢牢待在相机视野内
    box_positions = [
        [0.40,  0.38, TABLE_HEIGHT],   # 红 - 左前
        [0.60,  0.38, TABLE_HEIGHT],   # 绿 - 左后
        [0.40, -0.38, TABLE_HEIGHT],   # 蓝 - 右前
        [0.60, -0.38, TABLE_HEIGHT]    # 黄 - 右后
    ]

    box_colors = [
        [1.0, 0.0, 0.0, 1.0],  # 红
        [0.0, 1.0, 0.0, 1.0],  # 绿
        [0.0, 0.0, 1.0, 1.0],  # 蓝
        [1.0, 1.0, 0.0, 1.0]   # 黄
    ]

    box_ids = []
    for i in range(4):
        # 强行加上 useFixedBase=True，将收纳盒焊死在空间中，彻底解决初始穿模导致的“物理爆炸”乱飞问题
        box_id = p.loadURDF("tray/traybox.urdf", basePosition=box_positions[i], globalScaling=BOX_SCALE, useFixedBase=True)
        p.changeVisualShape(box_id, -1, rgbaColor=box_colors[i])
        p.changeDynamics(box_id, -1, lateralFriction=1.0)
        box_ids.append(box_id)

    print("✅ 基础物理环境加载完毕！")

    return panda_id, TABLE_HEIGHT, box_ids, box_positions


def main():
    panda_id, TABLE_HEIGHT, box_ids, box_positions = setup_environment()
    try:
        while p.isConnected():
            p.stepSimulation()
            time.sleep(1.0 / 240.0)
    except KeyboardInterrupt:
        pass

if __name__ == "__main__":
    main()