"""
run_embodied_v4.py
Embodied Intelligence Basic Version: LLM Brain Intervention + Visual Perception + Robotic Arm Physical Execution
Realize direct natural language control of grasping, support common sense Q&A, feature reasoning and hallucination interception!
"""

import pybullet as p
import cv2
import numpy as np
import os
import random
import math
import time
import json
import requests
from ultralytics import YOLO
from pybullet_object_models import ycb_objects

from environment import setup_environment
from vision_camera import TopDownCamera
from vision_perception import detect_boxes_opencv

# ================= 1. Object Pool and Parameter Configuration =================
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

OBJECT_SCALE = {
    'banana': 0.7, 'pear': 0.7, 'mustard': 0.7, 'master_chef_can': 0.7,
    'tomato_soup_can': 0.7, 'gelatin_box': 0.7, 'tennis_ball': 1.0,
    'strawberry': 1.0, 'meat_can': 0.7, 'foam_brick': 0.7
}

ITEM_GRASP_OFFSETS = {
    'mustard': 0.04, 'master_chef_can': 0.04, 'tomato_soup_can': 0.03,
    'meat_can': 0.03, 'pear': 0.035, 'tennis_ball': 0.038,
    'foam_brick': 0.02, 'gelatin_box': 0.02, 'banana': 0.02, 'strawberry': 0.022
}

ITEM_GRASP_SIZES = {
    'master_chef_can': 0.07, 'mustard': 0.05, 'tomato_soup_can': 0.05,
    'meat_can': 0.05, 'tennis_ball': 0.065, 'pear': 0.05,
    'foam_brick': 0.04, 'gelatin_box': 0.04, 'banana': 0.03, 'strawberry': 0.035
}

SPHERICAL_OBJECTS = ['strawberry', 'tennis_ball']


# ================= 2. Enhanced Robotic Arm Controller =================
class SimplePandaArm:
    def __init__(self, robot_id, table_height):
        self.robot_id = robot_id
        self.table_height = table_height
        self.arm_joints = [0, 1, 2, 3, 4, 5, 6]
        self.gripper_joints = [9, 10]
        self.end_effector_link = 8
        self.TCP_OFFSET = 0.105

        self.durations = {
            'approach': 2.0, 'descent': 2.5, 'lift': 2.0,
            'transit': 2.5, 'place': 2.0, 'gripper': 1.5
        }
        self.max_velocity = 0.8
        self.grasp_force = 200
        self._set_high_friction()

        self.ll = [-2.897, -1.762, -2.897, -3.071, -2.897, -0.017, -2.897]
        self.ul = [2.897, 1.762, 2.897, -0.069, 2.897, 3.752, 2.897]
        self.jr = [5.794, 3.524, 5.794, 3.002, 5.794, 3.769, 5.794]
        self.rp = [0.0, -math.pi / 4, 0.0, -3 * math.pi / 4, 0.0, math.pi / 2, math.pi / 4]

    def _set_high_friction(self):
        p.changeDynamics(self.robot_id, 9, lateralFriction=2.0, spinningFriction=0.1)
        p.changeDynamics(self.robot_id, 10, lateralFriction=2.0, spinningFriction=0.1)

    def _set_low_friction(self):
        p.changeDynamics(self.robot_id, 9, lateralFriction=0.1, spinningFriction=0.01)
        p.changeDynamics(self.robot_id, 10, lateralFriction=0.1, spinningFriction=0.01)

    def _easing_function(self, t):
        return (1 - math.cos(t * math.pi)) / 2

    def reset_to_home(self, duration=2.0):
        target_joints = self.rp
        current_joints = [p.getJointState(self.robot_id, i)[0] for i in self.arm_joints]
        steps = max(1, int(duration * 240.0))
        for step in range(steps):
            t = (step + 1) / float(steps)
            for i, joint_idx in enumerate(self.arm_joints):
                interp_angle = current_joints[i] + (target_joints[i] - current_joints[i]) * t
                p.setJointMotorControl2(
                    self.robot_id, joint_idx, p.POSITION_CONTROL,
                    targetPosition=interp_angle, force=150, maxVelocity=self.max_velocity
                )
            p.stepSimulation()
        self.set_gripper(0.08, wait_steps=150)

    def set_gripper(self, width, wait_steps=150):
        finger_angle = width / 2.0
        for joint in self.gripper_joints:
            p.setJointMotorControl2(
                self.robot_id, joint, p.POSITION_CONTROL,
                targetPosition=finger_angle, force=self.grasp_force
            )
        for _ in range(wait_steps):
            p.stepSimulation()

    def _move_to_position_direct(self, target_pos, target_orn, duration, motion_type='linear'):
        state = p.getLinkState(self.robot_id, self.end_effector_link)
        current_pos = np.array(state[4])
        target_flange_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + self.TCP_OFFSET])

        steps = max(1, int(duration * 240.0))
        for step in range(steps):
            t = (step + 1) / float(steps)
            if motion_type == 'linear':
                interp_pos = current_pos + (target_flange_pos - current_pos) * self._easing_function(t)
            else:
                interp_pos = target_flange_pos

            joint_poses = p.calculateInverseKinematics(
                self.robot_id, self.end_effector_link, interp_pos.tolist(), target_orn,
                lowerLimits=self.ll, upperLimits=self.ul,
                jointRanges=self.jr, restPoses=self.rp,
                maxNumIterations=20, residualThreshold=1e-4
            )
            for i, joint_idx in enumerate(self.arm_joints):
                p.setJointMotorControl2(
                    self.robot_id, joint_idx, p.POSITION_CONTROL,
                    targetPosition=joint_poses[i], force=150, maxVelocity=self.max_velocity
                )
            p.stepSimulation()

    def move_to_position(self, target_pos, yaw=0.0, duration=None, motion_type='linear'):
        if duration is None:
            duration = self.durations['transit']
        target_orn = p.getQuaternionFromEuler([math.pi, 0, yaw])
        self._move_to_position_direct(target_pos, target_orn, duration, motion_type)

    def verify_grasp(self, object_id, lift_height=0.03):
        obj_pos_before, _ = p.getBasePositionAndOrientation(object_id)
        current_pos = self.get_end_effector_position()
        lift_pos = current_pos.copy()
        lift_pos[2] += lift_height
        self.move_to_position(lift_pos, duration=1.0, motion_type='linear')
        obj_pos_after, _ = p.getBasePositionAndOrientation(object_id)

        obj_displacement = np.linalg.norm(np.array(obj_pos_after) - np.array(obj_pos_before))
        if obj_displacement > 0.8 * lift_height:
            return True
        return False

    def get_end_effector_position(self):
        state = p.getLinkState(self.robot_id, self.end_effector_link)
        return np.array(state[4]) - np.array([0, 0, self.TCP_OFFSET])

    def nudge_object(self, target_pos, yaw):
        print("   👉 Robotic arm activated, attempting to blindly nudge the object in the target area to break the distorted posture...")
        safe_z = self.table_height + 0.2

        self.set_gripper(0.0, wait_steps=100)
        nudge_start = [target_pos[0] - 0.05, target_pos[1], target_pos[2] + 0.03]
        nudge_end = [target_pos[0] + 0.05, target_pos[1], target_pos[2] + 0.03]

        self.move_to_position([nudge_start[0], nudge_start[1], safe_z], yaw=yaw, duration=1.0)
        self.move_to_position(nudge_start, yaw=yaw, duration=1.0)
        self.move_to_position(nudge_end, yaw=yaw, duration=1.0)
        self.move_to_position([nudge_end[0], nudge_end[1], safe_z], yaw=yaw, duration=1.0)
        self.reset_to_home(duration=1.5)

    def execute_pick_and_place(self, object_id, grab_pos, place_pos, yaw, grab_width):
        safe_z = self.table_height + 0.4
        approach_pos = [grab_pos[0], grab_pos[1], safe_z]
        MAX_OPEN_WIDTH = 0.08

        print("   -> 1. Fully open gripper, move to above the grasping point...")
        self._set_high_friction()
        self.set_gripper(MAX_OPEN_WIDTH, wait_steps=150)
        self.move_to_position(approach_pos, yaw=yaw, duration=self.durations['approach'])

        print("   -> 2. Slowly descend vertically...")
        self.move_to_position(grab_pos, yaw=yaw, duration=self.durations['descent'])

        actual_close_width = grab_width * 0.75
        print(f"   -> 3. Close gripper (gentle closing width: {actual_close_width:.3f}m)...")
        self.set_gripper(actual_close_width, wait_steps=250)

        print("   -> 4. Verify grasp...")
        if not self.verify_grasp(object_id, lift_height=0.03):
            print("   ❌ Grasp failed, object slipped")
            self.set_gripper(MAX_OPEN_WIDTH, wait_steps=150)
            self.move_to_position(approach_pos, yaw=yaw, duration=self.durations['lift'])
            return False

        print("   ✅ Grasped firmly, preparing for transportation")
        self.move_to_position(approach_pos, yaw=yaw, duration=self.durations['lift'])

        box_approach_pos = [place_pos[0], place_pos[1], safe_z]
        self.move_to_position(box_approach_pos, yaw=0.0, duration=self.durations['transit'])

        drop_pos = [place_pos[0], place_pos[1], self.table_height + 0.15]
        self.move_to_position(drop_pos, yaw=0.0, duration=self.durations['descent'])

        print("   -> 8. Release object (release friction adhesion)...")
        self._set_low_friction()
        self.set_gripper(0.08, wait_steps=100)

        shake_up = [drop_pos[0], drop_pos[1], drop_pos[2] + 0.05]
        self.move_to_position(shake_up, yaw=0.0, duration=0.5)

        print("   -> 9. Return to home position.")
        self.reset_to_home(duration=self.durations['transit'])
        return True


# ================= 3. Vision and Algorithms =================
def wait_for_stability(object_ids, max_steps=1500, velocity_threshold=0.005):
    for step in range(max_steps):
        p.stepSimulation()
        is_stable = True
        for obj_id in object_ids:
            linear_vel, angular_vel = p.getBaseVelocity(obj_id)
            if np.linalg.norm(linear_vel) + np.linalg.norm(angular_vel) > velocity_threshold:
                is_stable = False
                break
        if is_stable and step > 50:
            return

def get_optimal_yaw(bgr_img, x1, y1, x2, y2, class_name):
    if class_name in SPHERICAL_OBJECTS: return 0.0
    pad = 10
    h_img, w_img = bgr_img.shape[:2]
    roi = bgr_img[max(0, y1 - pad):min(h_img, y2 + pad), max(0, x1 - pad):min(w_img, x2 + pad)]
    if roi.size == 0: return 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours: return 0.0
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 20: return 0.0

    rect = cv2.minAreaRect(largest)
    box = np.int32(cv2.boxPoints(rect))
    d1, d2 = np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])

    if d1 > d2:
        pt1, pt2 = box[0], box[1]
    else:
        pt1, pt2 = box[1], box[2]

    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    longest_edge_yaw = math.atan2(-dy, dx)
    optimal_yaw = longest_edge_yaw

    while optimal_yaw > math.pi / 2: optimal_yaw -= math.pi
    while optimal_yaw < -math.pi / 2: optimal_yaw += math.pi

    return optimal_yaw

def detect_objects_yolo_custom(bgr_img, depth_img, camera, yolo_model, boxes_info=None, conf_thresh=0.30):
    yolo_input = bgr_img.copy()
    if boxes_info:
        for color, info in boxes_info.items():
            cv2.drawContours(yolo_input, [info['contour']], -1, (0, 0, 0), cv2.FILLED)

    results = yolo_model.predict(source=yolo_input, conf=conf_thresh, verbose=False)
    detected_items = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf, cls_id = float(box.conf[0]), int(box.cls[0])
            class_name = yolo_model.names[cls_id]

            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            pos_3d = camera.pixel_to_3d(cx, cy, depth_img)

            if abs(pos_3d[1]) > 0.35:
                continue

            yaw_angle = get_optimal_yaw(bgr_img, x1, y1, x2, y2, class_name)
            detected_items.append({
                'class_name': class_name, 'confidence': conf,
                '3d_pos': pos_3d, 'bbox': (x1, y1, x2, y2), 'yaw': yaw_angle
            })
    return detected_items


# ================= 4. LLM Brain Module (Ported and Upgraded) =================
def build_embodied_prompt(items_info, boxes_info):
    detected_objects = [item['class_name'] for item in items_info]
    available_boxes = list(boxes_info.keys())

    system_prompt = f"""You are an embodied intelligence brain with rich world knowledge and the ability to control industrial robotic arms.

    [Current Environmental Perception Status]
    The God's eye camera tells you:
    - The physical entities that can be grasped on the current desktop are: {detected_objects}
    - The colors of the available storage boxes are: {available_boxes}

    [Behavior Norms and Output Format]
    Important Note: No matter what the user inputs, you must output only a pure JSON object. Please strictly select one of the following three scenarios to output the format according to the user's input intention:

    1. Scenario A: General Q&A or casual chat (e.g., asking world knowledge, calculation problems, daily greetings, etc., unrelated to desktop grasping)
    {{
      "intent": "chat",
      "reply": "A friendly, informative answer to the user's question using your world knowledge.",
      "action": null
    }}

    2. Scenario B: Illegal physical operation instructions (e.g., the item the user requests to grasp/move is not in the [Current graspable objects on desktop] list at all)
    {{
      "intent": "chat",
      "reply": "Politely refuse and truthfully inform the user what is on the current desktop. For example: Sorry, I didn't see an apple on the desktop, only strawberries and bananas are available now.",
      "action": null
    }}

    3. Scenario C: Legal physical operation instructions (e.g., the item requested by the user clearly exists on the desktop, or is an existing item that can be inferred through feature reasoning)
    {{
      "intent": "command",
      "reply": "Okay, I will execute the action immediately...",
      "action": {{
        "target_object": "Must be the English name of the object existing in the perception state (e.g., banana)",
        "target_box": "Must be the English name of the box color existing in the perception state (e.g., yellow)"
      }}
    }}

    [Severe Warning]
    If the user asks to grasp something by name (e.g., apple) but it is not on the desktop, it is strictly forbidden to force output of command or substitute with other items! Must follow Scenario B.

    [Important]
    For Scenario A, you MUST generate a real answer to the user's question using your knowledge. Do not copy the placeholder text shown above.
    """
    return system_prompt

def ask_robot_brain(user_input, items_info, boxes_info):
    system_prompt = build_embodied_prompt(items_info, boxes_info)
    payload = {
        "model": "gemma3:4b",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_input}
        ],
        "format": "json",
        "stream": False,
        "options": {
            "temperature": 0.1
        }
    }

    try:
        response = requests.post("http://localhost:11434/api/chat", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        content = result['message']['content']
        return json.loads(content)
    except Exception as e:
        print(f"❌ Brain connection exception: {e}")
        return None


# ================= 5. Main Program =================
def main():
    print("🤖 Starting Embodied Intelligence Sorting System (LLM Brain Control Version)...")

    panda_id, table_height, box_ids, box_positions = setup_environment()
    arm = SimplePandaArm(robot_id=panda_id, table_height=table_height)
    safe_z_min = table_height + 0.005

    print("\n📦 Generating items in the exclusive central area...")
    selected_names = random.sample(CLASS_NAMES, 4)
    spawned_item_ids = []

    for name in selected_names:
        urdf_path = OBJECT_POOL[name]
        scale = OBJECT_SCALE[name]

        rx = random.uniform(0.42, 0.58)
        ry = random.uniform(-0.15, 0.15)
        rz = random.uniform(table_height + 0.1, table_height + 0.3)
        orn = p.getQuaternionFromEuler([random.uniform(0, 3.14), random.uniform(0, 3.14), random.uniform(0, 3.14)])

        obj_id = p.loadURDF(urdf_path, basePosition=[rx, ry, rz], baseOrientation=orn, globalScaling=scale)
        p.changeDynamics(obj_id, -1, lateralFriction=2.0)
        spawned_item_ids.append(obj_id)

    wait_for_stability(spawned_item_ids)

    camera = TopDownCamera(
        target_pos=[0.5, 0.0, table_height],
        camera_height=2.0,
        width=640,
        height=640,
        fov=75
    )
    yolo_model = YOLO(r"runs\detect\yolo_robotarm\train_v1\weights\best.pt")

    arm.reset_to_home(duration=1.0)
    rgb, depth = camera.capture_image()
    bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    boxes_info = detect_boxes_opencv(bgr_img, depth, camera)
    if not boxes_info:
        print("⚠️ No storage boxes detected, program exited.")
        return

    round_num = 1
    total_success = 0
    failure_tracker = []
    MAX_RETRIES = 3
    global_memory = []

    while True:
        print(f"\n--- 🔄 Starting Round {round_num} Global Scan ---")
        arm.reset_to_home(duration=1.0)
        wait_for_stability(spawned_item_ids, max_steps=400)

        rgb, depth = camera.capture_image()
        bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        items_info = detect_objects_yolo_custom(bgr_img, depth, camera, yolo_model, boxes_info, conf_thresh=0.35)

        # Global memory maintenance (retain your original excellent memory fallback mechanism here)
        alive_memories = [m for m in global_memory if m['nudge_count'] < 2]
        if not items_info and alive_memories:
            items_info = detect_objects_yolo_custom(bgr_img, depth, camera, yolo_model, boxes_info, conf_thresh=0.15)

        for mem in global_memory:
            mem['seen_this_round'] = False

        for item in items_info:
            pos = item['3d_pos']
            cls_name = item['class_name']
            matched = False
            for mem in global_memory:
                if np.linalg.norm(np.array(mem['pos']) - np.array(pos)) < 0.15:
                    mem['pos'] = pos
                    mem['class_name'] = cls_name
                    mem['seen_this_round'] = True
                    mem['nudge_count'] = 0
                    matched = True
                    break
            if not matched:
                global_memory.append({'pos': pos, 'class_name': cls_name, 'nudge_count': 0, 'seen_this_round': True})

        valid_items = []
        for item in items_info:
            pos = item['3d_pos']
            fail_count = 0
            for track in failure_tracker:
                if np.linalg.norm(track['pos'] - pos) < 0.05:
                    fail_count = track['count']
                    break
            if fail_count >= MAX_RETRIES: continue
            valid_items.append(item)

        items_info = valid_items

        # Visual rendering
        display_img = bgr_img.copy()
        for color, info in boxes_info.items():
            cv2.drawContours(display_img, [info['contour']], -1, (0, 0, 0), cv2.FILLED)

        for item in items_info:
            x1, y1, x2, y2 = item['bbox']
            yaw = item['yaw']
            cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
            cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(display_img, item['class_name'], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
            end_x = int(cx + 35 * math.cos(yaw))
            end_y = int(cy - 35 * math.sin(yaw))
            cv2.line(display_img, (cx, cy), (end_x, end_y), (0, 0, 255), 3)

        cv2.imshow("Industrial Vision Pipeline", display_img)
        cv2.waitKey(1)

        if not items_info:
            lost_items = [m for m in global_memory if not m['seen_this_round'] and m['nudge_count'] < 2]
            if lost_items:
                target_lost = lost_items[0]
                arm.nudge_object(target_lost['pos'], yaw=0.0)
                target_lost['nudge_count'] += 1
                round_num += 1
                continue
            else:
                print("\n🎉 Desktop has been cleared or remaining items are ungraspable, task ended!")
                break

        # ==================== Embodied Intelligence Core Brain Takeover ====================
        available_colors = list(boxes_info.keys())
        detected_names = [item['class_name'] for item in items_info]

        print("\n" + "=" * 45)
        print("👀 Visual detection completed, brain ready!")
        print(f"📦 Visible items on desktop: {detected_names}")
        print(f"🎨 Available storage boxes: {available_colors}")
        print("=" * 45)

        # Receive natural language input
        user_input = input("\n🗣️ Please enter natural language command (or enter 'q' to exit): ").strip()

        if user_input.lower() == 'q':
            print("\n🛑 Exit command received, terminating task.")
            break
        if not user_input:
            continue

        print("🧠 Thinking, please wait...")
        decision = ask_robot_brain(user_input, items_info, boxes_info)

        if not decision:
            continue

        # Parse brain intent
        intent = decision.get("intent")

        if intent == "chat":
            print(f"\n💡 Brain reply: {decision.get('reply')}")
            # If it's chat or refuse to grasp, directly enter the next loop, robotic arm does not move
            continue

        elif intent == "command":
            action = decision.get("action", {})
            target_obj_name = action.get("target_object")
            target_box_color = action.get("target_box")

            print(f"\n⚡ Brain command: Target locked on [{target_obj_name}] -> Place into [{target_box_color} box]")
            print(f"💡 Additional message: {decision.get('reply')}")

            # 1. Try to find the target object in the current visual list
            target_item = None
            for item in items_info:
                if item['class_name'] == target_obj_name:
                    target_item = item
                    break

            if not target_item:
                print(f"⚠️ Visual system did not lock onto the entity named '{target_obj_name}' currently, command terminated.")
                continue

            # 2. Check if the target box exists
            if target_box_color not in boxes_info:
                print(f"⚠️ Cannot find box with color '{target_box_color}', command terminated.")
                continue

            # Extract grasping coordinates and yaw angle
            name = target_item['class_name']
            surface_pos = target_item['3d_pos']
            yaw_angle = target_item['yaw']
            target_color = target_box_color
        # ==========================================================

        target_pos = boxes_info[target_color]['3d_pos']
        scale = OBJECT_SCALE[name]

        downward_offset = ITEM_GRASP_OFFSETS.get(name, 0.02) * scale
        grasp_size = ITEM_GRASP_SIZES.get(name, 0.04) * scale

        grasp_pos = surface_pos.copy()
        grasp_pos[2] -= downward_offset
        if grasp_pos[2] < safe_z_min:
            grasp_pos[2] = safe_z_min

        print(f"👉 Execution parameters: Surface height={surface_pos[2]:.3f}m | Descent height={grasp_pos[2]:.3f}m")

        closest_id = None
        min_dist = float('inf')
        for obj_id in spawned_item_ids:
            pos, _ = p.getBasePositionAndOrientation(obj_id)
            dist = np.linalg.norm(np.array(pos) - surface_pos)
            if dist < min_dist:
                min_dist = dist
                closest_id = obj_id

        if closest_id is None or min_dist > 0.1:
            failure_tracker.append({'pos': surface_pos, 'count': MAX_RETRIES})
            round_num += 1
            continue

        # Trigger underlying physical execution
        is_success = arm.execute_pick_and_place(
            object_id=closest_id, grab_pos=grasp_pos, place_pos=target_pos,
            yaw=yaw_angle, grab_width=grasp_size
        )

        if is_success:
            total_success += 1
            # Basic version of feedback mechanism: directly print success in terminal
            print("\n🎉 Brain broadcast: Grasp and place successful!")
            global_memory = [m for m in global_memory if
                             np.linalg.norm(np.array(m['pos']) - np.array(surface_pos)) > 0.15]
        else:
            print("\n🚨 Brain broadcast: Grasp failed, triggering retry or rescan mechanism.")
            tracker_idx = -1
            for i, track in enumerate(failure_tracker):
                if np.linalg.norm(track['pos'] - surface_pos) < 0.05:
                    tracker_idx = i
                    break

            if tracker_idx != -1:
                failure_tracker[tracker_idx]['count'] += 1
                failure_tracker[tracker_idx]['pos'] = surface_pos
            else:
                failure_tracker.append({'pos': surface_pos, 'count': 1})

            arm.nudge_object(surface_pos, yaw_angle)

        round_num += 1

    print(f"\n📊 Task ended! Successful transfers: {total_success}")
    cv2.destroyAllWindows()
    p.disconnect()

if __name__ == "__main__":
    main()