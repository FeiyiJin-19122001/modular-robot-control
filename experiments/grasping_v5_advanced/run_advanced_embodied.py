"""
run_embodied_v5_cognitive_apf.py
Embodied Intelligence V5: Cognitive Multi-step Planning + APF Dynamic Collision Avoidance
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


# ================= 2. Enhanced Robotic Arm Controller with APF =================
class SimplePandaArm:
    def __init__(self, robot_id, table_height):
        self.robot_id = robot_id
        self.table_height = table_height
        self.arm_joints = [0, 1, 2, 3, 4, 5, 6]
        self.gripper_joints = [9, 10]
        self.end_effector_link = 8
        self.TCP_OFFSET = 0.105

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

    def get_end_effector_position(self):
        state = p.getLinkState(self.robot_id, self.end_effector_link)
        return np.array(state[4])

    def _calculate_ik(self, target_pos, yaw):
        target_orn = p.getQuaternionFromEuler([math.pi, 0, yaw])
        joint_poses = p.calculateInverseKinematics(
            self.robot_id, self.end_effector_link, target_pos, target_orn,
            lowerLimits=self.ll, upperLimits=self.ul,
            jointRanges=self.jr, restPoses=self.rp,
            maxNumIterations=20, residualThreshold=1e-4
        )
        return joint_poses

    def move_linear(self, target_pos, yaw=0.0, duration=2.0):
        """Standard straight-line movement (Linear Interpolation)"""
        current_pos = self.get_end_effector_position()
        target_flange_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + self.TCP_OFFSET])

        steps = max(1, int(duration * 240.0))
        for step in range(steps):
            t = (step + 1) / float(steps)
            interp_pos = current_pos + (target_flange_pos - current_pos) * ((1 - math.cos(t * math.pi)) / 2) # Easing

            joint_poses = self._calculate_ik(interp_pos.tolist(), yaw)
            for i, joint_idx in enumerate(self.arm_joints):
                p.setJointMotorControl2(
                    self.robot_id, joint_idx, p.POSITION_CONTROL,
                    targetPosition=joint_poses[i], force=150, maxVelocity=self.max_velocity
                )
            p.stepSimulation()

    def move_with_apf(self, target_pos, yaw=0.0, obstacles=[]):
        """
        Artificial Potential Field (APF) Path Planning.
        Avoids obstacles by generating repulsive forces from them.
        """
        target_flange_pos = np.array([target_pos[0], target_pos[1], target_pos[2] + self.TCP_OFFSET])
        current_pos = self.get_end_effector_position()

        ATTRACTIVE_GAIN = 1.5
        REPULSIVE_GAIN = 0.05
        OBSTACLE_RADIUS = 0.15 # 15cm threshold for repulsive force
        STEP_SIZE = 0.01

        max_iterations = 500
        iteration = 0

        while np.linalg.norm(target_flange_pos - current_pos) > 0.02 and iteration < max_iterations:
            # 1. Attractive Force (Pull towards target)
            direction_to_target = target_flange_pos - current_pos
            distance_to_target = np.linalg.norm(direction_to_target)
            f_att = ATTRACTIVE_GAIN * (direction_to_target / distance_to_target)

            # 2. Repulsive Force (Push away from obstacles)
            f_rep = np.zeros(3)
            for obs_pos in obstacles:
                # Treat obstacle as a cylinder/sphere extending upwards
                obs_eff_pos = np.array([obs_pos[0], obs_pos[1], current_pos[2]])
                vector_from_obs = current_pos - obs_eff_pos
                dist_to_obs = np.linalg.norm(vector_from_obs)

                if dist_to_obs < OBSTACLE_RADIUS and dist_to_obs > 0.01:
                    # Formula: k * (1/d - 1/d0) * (1/d^2) * unit_vector
                    rep_magnitude = REPULSIVE_GAIN * (1.0/dist_to_obs - 1.0/OBSTACLE_RADIUS) * (1.0/(dist_to_obs**2))
                    f_rep += rep_magnitude * (vector_from_obs / dist_to_obs)

            # 3. Calculate Resultant Velocity Vector
            total_force = f_att + f_rep

            # Normalize step to maintain consistent speed
            step_vector = (total_force / np.linalg.norm(total_force)) * STEP_SIZE
            next_pos = current_pos + step_vector

            # Prevent going below table surface during transit
            if next_pos[2] < self.table_height + 0.1:
                next_pos[2] = self.table_height + 0.1

            # 4. Execute micro-step using IK
            joint_poses = self._calculate_ik(next_pos.tolist(), yaw)
            for i, joint_idx in enumerate(self.arm_joints):
                p.setJointMotorControl2(
                    self.robot_id, joint_idx, p.POSITION_CONTROL,
                    targetPosition=joint_poses[i], force=150, maxVelocity=self.max_velocity
                )
            for _ in range(5): p.stepSimulation() # smooth out the step

            current_pos = self.get_end_effector_position()
            iteration += 1

    def verify_grasp(self, object_id, lift_height=0.03):
        obj_pos_before, _ = p.getBasePositionAndOrientation(object_id)
        current_pos = self.get_end_effector_position()
        lift_pos = current_pos.copy()
        lift_pos[2] += lift_height
        self.move_linear([lift_pos[0], lift_pos[1], lift_pos[2] - self.TCP_OFFSET], duration=1.0)
        obj_pos_after, _ = p.getBasePositionAndOrientation(object_id)
        if np.linalg.norm(np.array(obj_pos_after) - np.array(obj_pos_before)) > 0.8 * lift_height:
            return True
        return False

    def execute_pick_and_place(self, object_id, grab_pos, place_pos, yaw, grab_width, obstacles):
        safe_z = self.table_height + 0.35
        approach_pos = [grab_pos[0], grab_pos[1], safe_z]
        MAX_OPEN_WIDTH = 0.08

        print("   -> [Action] Approaching target with APF Collision Avoidance...")
        self._set_high_friction()
        self.set_gripper(MAX_OPEN_WIDTH, wait_steps=100)

        # Use APF for horizontal transit above the table to avoid tall objects
        self.move_with_apf(approach_pos, yaw=yaw, obstacles=obstacles)

        print("   -> [Action] Descending vertically...")
        # Linear descent to avoid swaying near the object
        self.move_linear(grab_pos, yaw=yaw, duration=2.0)

        actual_close_width = grab_width * 0.75
        self.set_gripper(actual_close_width, wait_steps=200)

        print("   -> [Check] Verifying grasp stability...")
        if not self.verify_grasp(object_id, lift_height=0.03):
            print("   [!] Grasp failed or object slipped.")
            self.set_gripper(MAX_OPEN_WIDTH, wait_steps=100)
            self.move_linear(approach_pos, yaw=yaw, duration=1.5)
            return False

        print("   -> [Action] Grasp successful, lifting...")
        self.move_linear(approach_pos, yaw=yaw, duration=1.5)

        box_approach_pos = [place_pos[0], place_pos[1], safe_z]
        print("   -> [Action] Transporting to box (APF active)...")
        # Use APF again to carry the object safely over other items
        self.move_with_apf(box_approach_pos, yaw=0.0, obstacles=obstacles)

        drop_pos = [place_pos[0], place_pos[1], self.table_height + 0.15]
        self.move_linear(drop_pos, yaw=0.0, duration=1.5)

        print("   -> [Action] Releasing object...")
        self._set_low_friction()
        self.set_gripper(0.08, wait_steps=100)

        shake_up = [drop_pos[0], drop_pos[1], drop_pos[2] + 0.05]
        self.move_linear(shake_up, yaw=0.0, duration=0.5)

        print("   -> [Action] Returning to home position.")
        self.reset_to_home(duration=1.5)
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
        if is_stable and step > 50: return

def get_optimal_yaw(bgr_img, x1, y1, x2, y2, class_name):
    if class_name in SPHERICAL_OBJECTS: return 0.0
    pad = 10
    h_img, w_img = bgr_img.shape[:2]
    roi = bgr_img[max(0, y1-pad):min(h_img, y2+pad), max(0, x1-pad):min(w_img, x2+pad)]
    if roi.size == 0: return 0.0
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return 0.0
    largest = max(contours, key=cv2.contourArea)
    rect = cv2.minAreaRect(largest)
    box = np.int32(cv2.boxPoints(rect))
    d1, d2 = np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[1] - box[2])
    pt1, pt2 = (box[0], box[1]) if d1 > d2 else (box[1], box[2])
    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    optimal_yaw = math.atan2(-dy, dx)
    while optimal_yaw > math.pi / 2: optimal_yaw -= math.pi
    while optimal_yaw < -math.pi / 2: optimal_yaw += math.pi
    return optimal_yaw

def detect_objects_yolo_custom(bgr_img, depth_img, camera, yolo_model, boxes_info, conf_thresh=0.30):
    yolo_input = bgr_img.copy()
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
            if abs(pos_3d[1]) > 0.35: continue
            yaw_angle = get_optimal_yaw(bgr_img, x1, y1, x2, y2, class_name)
            detected_items.append({
                'class_name': class_name, 'confidence': conf,
                '3d_pos': pos_3d, 'bbox': (x1, y1, x2, y2), 'yaw': yaw_angle
            })
    return detected_items


# ================= 4. Cognitive LLM Brain Module (Multi-step Planner) =================
def build_embodied_prompt(items_info, boxes_info):
    """
    新版 prompt 明确三态输出:
        A. chat             (闲聊/问答)
        B. command + 可执行 (感知齐全)
        C. command + 不可执行 (物体或盒子缺失)
    """
    detected_objects = [item["class_name"] for item in items_info]
    available_boxes = list(boxes_info.keys())

    system_prompt = f"""You are the cognitive brain of an industrial pick-and-place robot arm.

[Current Perception]
Graspable objects on table: {detected_objects}
Available storage boxes (by color): {available_boxes}

[Your Two-Stage Reasoning]

STAGE 1 - Classify the user's intent:
  - "command" : The user is giving a directive / imperative asking the robot
                to PERFORM a pick-and-place action (e.g. "put X in Y box",
                "clear the desk", "move all fruits to the red box").
  - "chat"    : Greetings, questions, small talk, or anything that is NOT
                a directive to manipulate objects on the table
                (e.g. "hello", "who are you", "what's the weather",
                "tell me a joke").

STAGE 2 - If intent is "command", decide EXECUTABILITY:
  A command is EXECUTABLE only when BOTH conditions are met:
    (a) EVERY target object referenced by the user appears in
        "Graspable objects on table".
    (b) EVERY target box color referenced by the user appears in
        "Available storage boxes".
  If ANY referenced object or color is missing from the perception,
  the command is NOT executable. In that case you MUST:
    - Still set intent = "command" (the user DID give a command).
    - Return an EMPTY tasks array [].
    - In "reply", clearly state WHICH object(s) and/or color(s) are missing.

[Output Format - Output ONLY a single pure JSON object, no other text]

Case A: intent = "chat"
{{
  "intent": "chat",
  "reply": "<friendly natural-language response>",
  "tasks": []
}}

Case B: intent = "command", executable (all referenced items & colors exist)
{{
  "intent": "command",
  "reply": "<short confirmation of what will be done>",
  "tasks": [
    {{"target_object": "<name from perception>", "target_box": "<color from perception>"}},
    ...
  ]
}}

Case C: intent = "command", NOT executable (missing object or color)
{{
  "intent": "command",
  "reply": "<explicitly name WHICH object(s) or color(s) are missing from the current perception>",
  "tasks": []
}}

[Examples] (perception in examples may differ from the current one above)

Example 1 (chat):
  User: "Hello, how are you?"
  -> {{"intent": "chat", "reply": "Hi! I'm ready to help with pick-and-place tasks.", "tasks": []}}

Example 2 (executable command, perception: objects=[banana, tennis_ball], boxes=[red, green]):
  User: "Put the banana in the red box"
  -> {{"intent": "command", "reply": "Moving the banana into the red box.",
       "tasks": [{{"target_object": "banana", "target_box": "red"}}]}}

Example 3 (non-executable, object missing, perception: objects=[banana, tennis_ball], boxes=[red, green]):
  User: "Put the apple in the red box"
  -> {{"intent": "command",
       "reply": "I cannot execute this: there is no apple on the table. Available objects: banana, tennis_ball.",
       "tasks": []}}

Example 4 (non-executable, color missing, perception: objects=[banana], boxes=[red, green]):
  User: "Put the banana in the purple box"
  -> {{"intent": "command",
       "reply": "I cannot execute this: there is no purple box. Available box colors: red, green.",
       "tasks": []}}

[Hard Rules]
1. NEVER invent object names that are not in "Graspable objects on table".
2. NEVER invent box colors that are not in "Available storage boxes".
3. NEVER substitute a missing item with a similar one (do NOT treat "apple" as "strawberry").
4. For collective phrases like "clear the desk" / "put all fruits in X",
   generate tasks for EVERY valid matching item currently on the table.
5. Output ONLY the JSON object. No markdown fences, no explanatory prose.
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
        "options": {"temperature": 0.1}
    }
    try:
        response = requests.post("http://localhost:11434/api/chat", json=payload, timeout=30)
        response.raise_for_status()
        return json.loads(response.json()['message']['content'])
    except Exception as e:
        print(f"[Brain Error] Connection exception: {e}")
        return None

def render_vision(bgr_img, boxes_info, items_info):
    display_img = bgr_img.copy()
    for color, info in boxes_info.items():
        cv2.drawContours(display_img, [info['contour']], -1, (0, 0, 0), cv2.FILLED)
    for item in items_info:
        x1, y1, x2, y2 = item['bbox']
        yaw = item['yaw']
        cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
        cv2.rectangle(display_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(display_img, item['class_name'], (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.line(display_img, (cx, cy), (int(cx + 35 * math.cos(yaw)), int(cy - 35 * math.sin(yaw))), (0, 0, 255), 3)
    cv2.imshow("Industrial Vision Pipeline", display_img)
    cv2.waitKey(1)

# ================= 5. Main Closed-Loop Execution =================
def main():
    print("[System] Initializing Cognitive Embodied Agent...")
    panda_id, table_height, box_ids, box_positions = setup_environment()
    arm = SimplePandaArm(robot_id=panda_id, table_height=table_height)
    safe_z_min = table_height + 0.005

    print("[System] Spawning random objects...")
    selected_names = random.sample(CLASS_NAMES, 4)
    spawned_item_ids = []
    for name in selected_names:
        urdf_path = OBJECT_POOL[name]
        scale = OBJECT_SCALE[name]
        rx, ry, rz = random.uniform(0.42, 0.58), random.uniform(-0.15, 0.15), random.uniform(table_height+0.1, table_height+0.3)
        orn = p.getQuaternionFromEuler([random.uniform(0, 3.14), random.uniform(0, 3.14), random.uniform(0, 3.14)])
        obj_id = p.loadURDF(urdf_path, basePosition=[rx, ry, rz], baseOrientation=orn, globalScaling=scale)
        p.changeDynamics(obj_id, -1, lateralFriction=2.0)
        spawned_item_ids.append(obj_id)

    wait_for_stability(spawned_item_ids)

    camera = TopDownCamera(target_pos=[0.5, 0.0, table_height], camera_height=2.0, width=640, height=640, fov=75)
    yolo_model = YOLO(r"runs\detect\yolo_robotarm\train_v1\weights\best.pt")

    arm.reset_to_home(duration=1.0)

    # Initial Base Perception
    rgb, depth = camera.capture_image()
    bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    boxes_info = detect_boxes_opencv(bgr_img, depth, camera)

    while True:
        wait_for_stability(spawned_item_ids, max_steps=400)

        # 1. Global Scan before asking user
        rgb, depth = camera.capture_image()
        bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        items_info = detect_objects_yolo_custom(bgr_img, depth, camera, yolo_model, boxes_info, conf_thresh=0.35)
        render_vision(bgr_img, boxes_info, items_info)

        detected_names = [item['class_name'] for item in items_info]
        available_colors = list(boxes_info.keys())

        print("\n" + "=" * 50)
        print("[Perception Status]")
        print(f"📦 Visible items: {detected_names}")
        print(f"🎨 Available boxes: {available_colors}")
        print("=" * 50)

        user_input = input("\n🗣️ Command (e.g., 'clear the desk', 'put banana in yellow box') or 'q' to quit: ").strip()
        if user_input.lower() == 'q': break
        if not user_input: continue

        print("[Brain] Decomposing tasks...")
        decision = ask_robot_brain(user_input, items_info, boxes_info)
        if not decision: continue

        intent = decision.get("intent")
        if intent == "chat":
            print(f"\n💡 [Brain Reply]: {decision.get('reply')}")
            continue

        tasks = decision.get("tasks", [])
        if not tasks:
            print("[Warning] Intent was 'command' but no tasks were generated.")
            continue

        print(f"\n🧠 [Brain Plan]: {decision.get('reply')}")
        print(f"📋 Generated Task Queue: {tasks}")

        # ================= Closed-Loop Execution Phase =================
        for step_idx, task in enumerate(tasks):
            print(f"\n--- 🚀 Executing Task {step_idx + 1}/{len(tasks)}: {task} ---")

            # [CRITICAL UPGRADE] Re-scan environment BEFORE executing current step
            # This ensures if the previous step knocked an object, we use the updated coordinates.
            print("[Perception] Re-scanning desktop to update positions...")
            wait_for_stability(spawned_item_ids, max_steps=200)
            rgb, depth = camera.capture_image()
            bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            current_items_info = detect_objects_yolo_custom(bgr_img, depth, camera, yolo_model, boxes_info, conf_thresh=0.30)
            render_vision(bgr_img, boxes_info, current_items_info)

            target_obj_name = task.get("target_object")
            target_box_color = task.get("target_box")

            # Validate target exists in LATEST scan
            target_item = next((item for item in current_items_info if item['class_name'] == target_obj_name), None)

            if not target_item:
                print(f"[!] Target '{target_obj_name}' not found in current scan. It may have fallen or been obstructed. Skipping to next task.")
                continue

            if target_box_color not in boxes_info:
                print(f"[!] Box '{target_box_color}' not found. Skipping.")
                continue

            # Identify Obstacles (All objects except the target)
            obstacles_3d_pos = [item['3d_pos'] for item in current_items_info if item['class_name'] != target_obj_name]

            # Extract target parameters
            name = target_item['class_name']
            surface_pos = target_item['3d_pos']
            yaw_angle = target_item['yaw']
            target_pos = boxes_info[target_box_color]['3d_pos']
            scale = OBJECT_SCALE[name]

            grasp_pos = surface_pos.copy()
            grasp_pos[2] -= (ITEM_GRASP_OFFSETS.get(name, 0.02) * scale)
            grasp_pos[2] = max(grasp_pos[2], safe_z_min)
            grasp_size = ITEM_GRASP_SIZES.get(name, 0.04) * scale

            # Find matching PyBullet ID for verification
            closest_id, min_dist = None, float('inf')
            for obj_id in spawned_item_ids:
                pos, _ = p.getBasePositionAndOrientation(obj_id)
                dist = np.linalg.norm(np.array(pos) - surface_pos)
                if dist < min_dist:
                    min_dist = dist
                    closest_id = obj_id

            if closest_id is None or min_dist > 0.1:
                print(f"[!] Target moved unexpectedly before grasp. Skipping.")
                continue

            # Execute with APF Collision Avoidance
            arm.execute_pick_and_place(
                object_id=closest_id, grab_pos=grasp_pos, place_pos=target_pos,
                yaw=yaw_angle, grab_width=grasp_size, obstacles=obstacles_3d_pos
            )

    print("\n🛑 System shutdown. Disconnecting PyBullet.")
    cv2.destroyAllWindows()
    p.disconnect()

if __name__ == "__main__":
    main()