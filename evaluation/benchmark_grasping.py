import pybullet as p
import cv2
import numpy as np
import random
import time
import json
from collections import defaultdict
from ultralytics import YOLO

# 导入你原有的模块 (确保这些文件在同级目录)
from environment import setup_environment
from vision_camera import TopDownCamera
from vision_perception import detect_boxes_opencv
from run_advanced_embodied import (
    SimplePandaArm,
    CLASS_NAMES,
    OBJECT_POOL,
    OBJECT_SCALE,
    ITEM_GRASP_OFFSETS,
    ITEM_GRASP_SIZES,
    wait_for_stability,
    detect_objects_yolo_custom,
    ask_robot_brain
)


# ================= 1. 自动化指令生成器 =================
def generate_auto_command(available_items, available_colors):
    """根据当前桌面的物体和盒子，随机生成自然语言指令"""
    if not available_items or not available_colors:
        return None, 0

    # 随机决定在这个指令中要抓取几个物体 (1 到 3个，但不超过桌面总数)
    num_targets = random.randint(1, min(3, len(available_items)))
    target_items = random.sample(available_items, num_targets)
    target_box = random.choice(available_colors)

    if num_targets == 1:
        command = f"Put the {target_items[0]} in the {target_box} box."
    elif num_targets == 2:
        command = f"Put the {target_items[0]} and the {target_items[1]} in the {target_box} box."
    else:
        items_str = ", ".join(target_items[:-1]) + f", and the {target_items[-1]}"
        command = f"Put the {items_str} in the {target_box} box."

    return command, num_targets


# ================= 2. 自动化评估主逻辑 =================
def run_evaluation(num_scenarios=100):
    print(f"🚀 开始执行自动化评测，共计 {num_scenarios} 个场景...\n")

    # 加载YOLO模型
    yolo_model = YOLO(r"runs\detect\yolo_robotarm\train_v1\weights\best.pt")

    # 统计数据结构
    stats = {
        'total_tasks': 0,
        'success_tasks': 0,
        'scene_3_objs': {'total': 0, 'success': 0},
        'scene_4_objs': {'total': 0, 'success': 0},
        'single_target_cmd': {'total': 0, 'success': 0},
        'multi_target_cmd': {'total': 0, 'success': 0},
        'objects': defaultdict(lambda: {'total': 0, 'success': 0}),
        'llm_planning_errors': 0
    }

    for scenario_idx in range(1, num_scenarios + 1):
        print(f"\n" + "=" * 60)
        print(f"🎬 [Scenario {scenario_idx}/{num_scenarios}] 初始化环境...")

        # 1. 初始化环境
        panda_id, table_height, box_ids, box_positions = setup_environment()
        arm = SimplePandaArm(robot_id=panda_id, table_height=table_height)
        safe_z_min = table_height + 0.005

        # 2. 随机生成 3 或 4 个物体
        num_objects = random.choice([3, 4])
        selected_names = random.sample(CLASS_NAMES, num_objects)
        spawned_item_ids = []

        for name in selected_names:
            urdf_path = OBJECT_POOL[name]
            scale = OBJECT_SCALE[name]
            rx, ry, rz = random.uniform(0.42, 0.58), random.uniform(-0.15, 0.15), random.uniform(table_height + 0.1,
                                                                                                 table_height + 0.3)
            orn = p.getQuaternionFromEuler([random.uniform(0, 3.14), random.uniform(0, 3.14), random.uniform(0, 3.14)])
            obj_id = p.loadURDF(urdf_path, basePosition=[rx, ry, rz], baseOrientation=orn, globalScaling=scale)
            p.changeDynamics(obj_id, -1, lateralFriction=2.0)
            spawned_item_ids.append(obj_id)

        wait_for_stability(spawned_item_ids)
        arm.reset_to_home(duration=1.0)

        # 3. 视觉感知
        camera = TopDownCamera(target_pos=[0.5, 0.0, table_height], camera_height=2.0, width=640, height=640, fov=75)
        rgb, depth = camera.capture_image()
        bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        boxes_info = detect_boxes_opencv(bgr_img, depth, camera)
        items_info = detect_objects_yolo_custom(bgr_img, depth, camera, yolo_model, boxes_info, conf_thresh=0.35)

        detected_names = [item['class_name'] for item in items_info]
        available_colors = list(boxes_info.keys())

        print(f"📦 当前场景物品 ({num_objects}个): {detected_names}")

        # 随机决定在这个场景中发出1-3个独立指令 (只要桌上还有东西)
        num_commands = random.randint(1, 3)

        for cmd_idx in range(num_commands):
            if not detected_names:
                break  # 桌上没东西了

            command_text, num_targets = generate_auto_command(detected_names, available_colors)
            if not command_text:
                continue

            print(f"\n🗣️ [Command {cmd_idx + 1}] 自动生成指令: '{command_text}'")

            # 4. LLM 规划
            decision = ask_robot_brain(command_text, items_info, boxes_info)
            if not decision or "tasks" not in decision or not decision["tasks"]:
                print("❌ [Brain] 规划失败或无可用任务。")
                stats['llm_planning_errors'] += 1
                continue

            tasks = decision["tasks"]
            is_multi_target = len(tasks) > 1

            # 5. 执行任务并统计
            for task in tasks:
                target_obj_name = task.get("target_object")
                target_box_color = task.get("target_box")

                stats['total_tasks'] += 1
                stats['objects'][target_obj_name]['total'] += 1

                if num_objects == 3:
                    stats['scene_3_objs']['total'] += 1
                else:
                    stats['scene_4_objs']['total'] += 1

                if is_multi_target:
                    stats['multi_target_cmd']['total'] += 1
                else:
                    stats['single_target_cmd']['total'] += 1

                # 重新扫描获取最新坐标 (关键步骤)
                wait_for_stability(spawned_item_ids, max_steps=200)
                rgb, depth = camera.capture_image()
                bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
                current_items_info = detect_objects_yolo_custom(bgr_img, depth, camera, yolo_model, boxes_info,
                                                                conf_thresh=0.30)

                target_item = next((item for item in current_items_info if item['class_name'] == target_obj_name), None)
                if not target_item:
                    print(f"[!] 目标 '{target_obj_name}' 未找到，可能已被遮挡或掉落。")
                    continue

                obstacles_3d_pos = [item['3d_pos'] for item in current_items_info if
                                    item['class_name'] != target_obj_name]

                surface_pos = target_item['3d_pos']
                yaw_angle = target_item['yaw']
                target_pos = boxes_info[target_box_color]['3d_pos']
                scale = OBJECT_SCALE[target_obj_name]

                grasp_pos = surface_pos.copy()
                grasp_pos[2] -= (ITEM_GRASP_OFFSETS.get(target_obj_name, 0.02) * scale)
                grasp_pos[2] = max(grasp_pos[2], safe_z_min)
                grasp_size = ITEM_GRASP_SIZES.get(target_obj_name, 0.04) * scale

                closest_id, min_dist = None, float('inf')
                for obj_id in spawned_item_ids:
                    pos, _ = p.getBasePositionAndOrientation(obj_id)
                    dist = np.linalg.norm(np.array(pos) - surface_pos)
                    if dist < min_dist:
                        min_dist = dist
                        closest_id = obj_id

                if closest_id is not None and min_dist <= 0.1:
                    # 调用执行抓取
                    success = arm.execute_pick_and_place(
                        object_id=closest_id, grab_pos=grasp_pos, place_pos=target_pos,
                        yaw=yaw_angle, grab_width=grasp_size, obstacles=obstacles_3d_pos
                    )

                    if success:
                        print(f"✅ 抓取成功: {target_obj_name}")
                        stats['success_tasks'] += 1
                        stats['objects'][target_obj_name]['success'] += 1
                        if num_objects == 3:
                            stats['scene_3_objs']['success'] += 1
                        else:
                            stats['scene_4_objs']['success'] += 1
                        if is_multi_target:
                            stats['multi_target_cmd']['success'] += 1
                        else:
                            stats['single_target_cmd']['success'] += 1

                        # 成功抓取后，从 detected_names 中移除该物品，避免后续指令重复生成
                        if target_obj_name in detected_names:
                            detected_names.remove(target_obj_name)
                    else:
                        print(f"❌ 抓取失败: {target_obj_name}")

        # 6. 关闭当前仿真环境，准备下一次循环
        p.disconnect()
        print(f"🛑 场景 {scenario_idx} 测试结束，环境已重置。")

    # ================= 3. 打印统计报告 =================
    print("\n" + "=" * 20 + " 📊 综合评测报告 " + "=" * 20)
    print(f"总测试场景数: {num_scenarios}")
    print(f"总分配任务数: {stats['total_tasks']}")
    print(
        f"总体抓取成功率: {stats['success_tasks']}/{stats['total_tasks']} ({(stats['success_tasks'] / max(1, stats['total_tasks'])) * 100:.2f}%)")
    print(f"LLM规划异常次数: {stats['llm_planning_errors']}")

    print("\n--- 按场景复杂度分类 ---")
    sr_3 = stats['scene_3_objs']['success'] / max(1, stats['scene_3_objs']['total'])
    print(f"3个物体场景成功率: {sr_3 * 100:.2f}% ({stats['scene_3_objs']['success']}/{stats['scene_3_objs']['total']})")
    sr_4 = stats['scene_4_objs']['success'] / max(1, stats['scene_4_objs']['total'])
    print(f"4个物体场景成功率: {sr_4 * 100:.2f}% ({stats['scene_4_objs']['success']}/{stats['scene_4_objs']['total']})")

    print("\n--- 按指令类型分类 ---")
    sr_single = stats['single_target_cmd']['success'] / max(1, stats['single_target_cmd']['total'])
    print(
        f"单目标抓取指令成功率: {sr_single * 100:.2f}% ({stats['single_target_cmd']['success']}/{stats['single_target_cmd']['total']})")
    sr_multi = stats['multi_target_cmd']['success'] / max(1, stats['multi_target_cmd']['total'])
    print(
        f"多目标连续抓取成功率: {sr_multi * 100:.2f}% ({stats['multi_target_cmd']['success']}/{stats['multi_target_cmd']['total']})")

    print("\n--- 各类别物体抓取成功率 ---")
    for obj, data in sorted(stats['objects'].items(), key=lambda x: x[1]['success'] / max(1, x[1]['total']),
                            reverse=True):
        sr = data['success'] / max(1, data['total'])
        print(f"- {obj.ljust(15)}: {sr * 100:6.2f}% ({data['success']}/{data['total']})")
    print("=" * 60)


if __name__ == "__main__":
    # 可以先设为 5 或者 10 跑一下测试，确认没问题后再设为 100
    run_evaluation(num_scenarios=100)