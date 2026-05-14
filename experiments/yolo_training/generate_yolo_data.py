"""
generate_yolo_data.py (终极稳定版)
使用“对象池 (Object Pooling)”技术，解决物理爆炸和内存泄漏问题，生成速度提升 5 倍。
"""
import pybullet as p
import numpy as np
import cv2
import os
import random
import yaml
from pybullet_object_models import ycb_objects
from environment import setup_environment
from vision_camera import TopDownCamera

# 1. 初始化数据集目录
DATASET_DIR = "yolo_dataset"
IMAGES_DIR = os.path.join(DATASET_DIR, "images/train")
LABELS_DIR = os.path.join(DATASET_DIR, "labels/train")
os.makedirs(IMAGES_DIR, exist_ok=True)
os.makedirs(LABELS_DIR, exist_ok=True)

# 2. 全量物体池
YCB_ROOT = ycb_objects.getDataPath()
OBJECT_POOL = {
    'banana': os.path.join(YCB_ROOT, "YcbBanana", "model.urdf"),
    'pear': os.path.join(YCB_ROOT, "YcbPear", "model.urdf"),
    'mustard': os.path.join(YCB_ROOT, "YcbMustardBottle", "model.urdf"),
    'master_chef_can': os.path.join(YCB_ROOT, "YcbMasterChefCan", "model.urdf"),
    'tomato_soup_can': os.path.join(YCB_ROOT, "YcbTomatoSoupCan", "model.urdf"),
    'gelatin_box': os.path.join(YCB_ROOT, "YcbGelatinBox", "model.urdf"),
    'tennis_ball': os.path.join(YCB_ROOT, "YcbTennisBall", "model.urdf"),
    'strawberry': os.path.join(YCB_ROOT, "YcbStrawberry", "model.urdf"),
    'meat_can': os.path.join(YCB_ROOT, "YcbPottedMeatCan", "model.urdf"),
    'foam_brick': os.path.join(YCB_ROOT, "YcbFoamBrick", "model.urdf")
}

CLASS_NAMES = list(OBJECT_POOL.keys())

def generate_dataset(num_images=300):
    panda_id, initial_objects, box_ids, box_pos = setup_environment()

    # 清理 environment.py 默认生成的物品
    for obj_name, obj_id in initial_objects.items():
        p.removeBody(obj_id)

    print(f"\n📦 已注册到 YOLO 的所有类别 ({len(CLASS_NAMES)} 个): {CLASS_NAMES}")

    # 自动生成 data.yaml
    yaml_content = {
        'train': os.path.abspath(IMAGES_DIR),
        'val': os.path.abspath(IMAGES_DIR),
        'nc': len(CLASS_NAMES),
        'names': CLASS_NAMES
    }
    with open(os.path.join(DATASET_DIR, 'data.yaml'), 'w', encoding='utf-8') as f:
        yaml.dump(yaml_content, f, allow_unicode=True)

    camera = TopDownCamera(target_pos=[0.5, 0.0, 1.25], camera_height=2.3, width=640, height=640)

    print("\n🛠️ 正在初始化对象池 (将所有物体加载到地下隐藏)...")
    loaded_objects = {}
    for i, (name, urdf_path) in enumerate(OBJECT_POOL.items()):
        try:
            # 将所有物体加载到 Z=-10 的地下，且互相隔开防止碰撞
            obj_id = p.loadURDF(urdf_path, basePosition=[10 + i*2, 10, -10])
            loaded_objects[name] = obj_id
        except Exception as e:
            print(f"⚠️ 加载 {name} 失败: {e}")

    print(f"🚀 开始极速自动生成 {num_images} 张动态训练数据...")

    for i in range(num_images):
        # A. 确保所有物体都在地下，并且【清空它们的速度】（极其重要）
        for obj_id in loaded_objects.values():
            p.resetBasePositionAndOrientation(obj_id, [10 + obj_id, 10, -10], [0, 0, 0, 1])
            p.resetBaseVelocity(obj_id, linearVelocity=[0,0,0], angularVelocity=[0,0,0])

        # B. 随机挑选本轮上桌的物体
        num_objects_to_spawn = random.randint(2, 5)
        selected_names = random.sample(list(loaded_objects.keys()), num_objects_to_spawn)

        # C. 将选中的物体传送到桌面上空
        for name in selected_names:
            obj_id = loaded_objects[name]
            rx = random.uniform(0.35, 0.65)
            ry = random.uniform(-0.25, 0.25)
            # 增加高度随机范围，减少初始重叠爆炸的概率
            rz = random.uniform(1.35, 1.8)
            orn = p.getQuaternionFromEuler([
                random.uniform(0, 3.14), random.uniform(0, 3.14), random.uniform(0, 3.14)
            ])
            # 瞬间传送！
            p.resetBasePositionAndOrientation(obj_id, [rx, ry, rz], orn)

        # D. 等待物理引擎稳定
        for _ in range(150):
            p.stepSimulation()

        # E. 拍摄照片和掩码
        width, height, rgb_img, depth_img, seg_img = p.getCameraImage(
            width=camera.width, height=camera.height,
            viewMatrix=camera.view_matrix, projectionMatrix=camera.proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        bgr_img = cv2.cvtColor(np.reshape(rgb_img, (height, width, 4)).astype(np.uint8)[:,:,:3], cv2.COLOR_RGB2BGR)
        seg_img = np.reshape(seg_img, (height, width))

        # F. 生成 YOLO 标注信息
        label_lines = []
        for name in selected_names:
            obj_id = loaded_objects[name]
            cls_idx = CLASS_NAMES.index(name)

            y_indices, x_indices = np.where(seg_img == obj_id)
            if len(x_indices) > 30:
                xmin, xmax = np.min(x_indices), np.max(x_indices)
                ymin, ymax = np.min(y_indices), np.max(y_indices)

                # 限制边界框不要超出画面外
                xmin = max(0, xmin); xmax = min(width-1, xmax)
                ymin = max(0, ymin); ymax = min(height-1, ymax)

                x_center = ((xmin + xmax) / 2.0) / width
                y_center = ((ymin + ymax) / 2.0) / height
                box_w = (xmax - xmin) / width
                box_h = (ymax - ymin) / height

                label_lines.append(f"{cls_idx} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}")
                cv2.rectangle(bgr_img, (xmin, ymin), (xmax, ymax), (0, 255, 0), 1)

        # G. 保存数据
        img_name = f"frame_{i:04d}.jpg"
        txt_name = f"frame_{i:04d}.txt"
        cv2.imwrite(os.path.join(IMAGES_DIR, img_name), bgr_img)
        with open(os.path.join(LABELS_DIR, txt_name), 'w') as f:
            f.write("\n".join(label_lines))

        cv2.imshow("Auto Annotating...", bgr_img)
        cv2.waitKey(1) # 降低等待时间，让生成速度起飞

        if (i+1) % 50 == 0:
            print(f"已生成 {i+1} / {num_images} 张图片...")

    cv2.destroyAllWindows()
    p.disconnect()
    print(f"\n✅ 极速数据集生成完毕！保存在 {os.path.abspath(DATASET_DIR)} 目录下。")

if __name__ == "__main__":
    generate_dataset(num_images=1000)