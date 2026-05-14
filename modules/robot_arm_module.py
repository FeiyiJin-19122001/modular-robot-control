"""
Robot Arm Module - Encapsulates embodied intelligent grasping system
Provides standardized interface that can be integrated into intelligent voice interaction system
"""

import os
import sys
import math
import time
import json
import random
import threading
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any, Union
from dataclasses import dataclass, asdict
import logging
from paths import YOLO_MODEL_PATH, PYBULLET_OBJECTS_DIR

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Third-party library imports (with error handling)
try:
    import pybullet as p
    import pybullet_data
    PYBULLET_AVAILABLE = True
except ImportError:
    PYBULLET_AVAILABLE = False
    logger.error("pybullet not installed, robot arm module cannot run")

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False
    logger.error("OpenCV not installed")

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False
    logger.error("requests not installed, LLM functionality unavailable")

try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    YOLO_AVAILABLE = False
    logger.error("ultralytics not installed, YOLO detection unavailable")

# Optional YCB object model path
try:
    from pybullet_object_models import ycb_objects
    YCB_ROOT = ycb_objects.getDataPath()
    YCB_AVAILABLE = True
except ImportError:
    YCB_AVAILABLE = False
    YCB_ROOT = ""
    logger.warning("pybullet_object_models not installed, default path may fail")


# ==================== Configuration Data Class ====================
@dataclass
class RobotArmConfig:
    """Robot arm module configuration"""
    # YOLO model path
    yolo_model_path: str = str(YOLO_MODEL_PATH)
    # Number of objects initially generated
    object_count: int = 4
    # Maximum retries for grasping failure
    max_retries: int = 3
    # LLM model name (Ollama)
    llm_model: str = "gemma3:4b"
    # Ollama service URL
    ollama_url: str = "http://localhost:11434"
    # Whether to show OpenCV vision window
    show_vision_window: bool = False
    # Whether to show PyBullet GUI
    physics_gui: bool = True
    # Camera height
    camera_height: float = 2.2
    # Camera resolution
    camera_width: int = 640
    camera_height_px: int = 480
    # ===== New: Whether to use LLM for command parsing =====
    use_llm: bool = True               # True uses LLM, False uses regex


# ==================== Constants Definition ====================
YCB_ROOT = YCB_ROOT if YCB_AVAILABLE else "E:/pybullet-object-models"  # Adjust according to actual situation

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

# Storage box color range (HSV)
COLOR_RANGES = {
    'red': [(0, 100, 100), (10, 255, 255)],
    'green': [(40, 50, 50), (90, 255, 255)],
    'blue': [(110, 50, 50), (130, 255, 255)],
    'yellow': [(20, 100, 100), (35, 255, 255)]
}

# ===== New: Name mapping table (for regex parsing) =====
OBJECT_NAME_MAP = {
    'banana': ['banana', '香蕉'],
    'pear': ['pear', '梨'],
    'mustard': ['mustard', '芥末'],
    'master_chef_can': ['master_chef_can', '厨师罐'],
    'tomato_soup_can': ['tomato_soup_can', '番茄汤罐'],
    'gelatin_box': ['gelatin_box', '果冻盒'],
    'tennis_ball': ['tennis_ball', '网球'],
    'strawberry': ['strawberry', '草莓'],
    'meat_can': ['meat_can', '肉罐'],
    'foam_brick': ['foam_brick', '泡沫砖']
}

COLOR_NAME_MAP = {
    'red': ['red', '红色'],
    'green': ['green', '绿色'],
    'blue': ['blue', '蓝色'],
    'yellow': ['yellow', '黄色']
}


# ==================== Environment Setup Function (from environment.py) ====================
def setup_environment(use_gui: bool = True) -> Tuple[int, float, List[int], List[List[float]]]:
    """
    Initialize PyBullet physics environment
    Returns: (panda_id, table_height, box_ids, box_positions)
    """
    if not PYBULLET_AVAILABLE:
        raise ImportError("pybullet not available")

    physicsClient = p.connect(p.GUI if use_gui else p.DIRECT)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.setGravity(0, 0, -9.81)
    p.configureDebugVisualizer(p.COV_ENABLE_GUI, 0)

    logger.info("Loading basic environment...")
    p.loadURDF("plane.urdf")

    TABLE_SCALE = 2.0
    p.loadURDF("table/table.urdf", basePosition=[0.4, 0, 0.0], globalScaling=TABLE_SCALE)

    TABLE_HEIGHT = 0.625 * TABLE_SCALE

    # Set camera view
    p.resetDebugVisualizerCamera(cameraDistance=1.8, cameraYaw=50, cameraPitch=-45,
                                 cameraTargetPosition=[0.4, 0, TABLE_HEIGHT])

    # Load robot arm
    logger.info("Loading robot arm...")
    panda_id = p.loadURDF("franka_panda/panda.urdf", basePosition=[0, 0, TABLE_HEIGHT],
                          useFixedBase=True)

    initial_joint_positions = [0, -math.pi/4, 0, -3*math.pi/4, 0, math.pi/2, math.pi/4, 0.0, 0.0]
    for i in range(len(initial_joint_positions)):
        p.resetJointState(panda_id, i, initial_joint_positions[i])

    # Load storage boxes (compact layout)
    logger.info("Generating colored storage boxes...")
    BOX_SCALE = 0.28
    box_positions = [
        [0.40,  0.38, TABLE_HEIGHT],
        [0.60,  0.38, TABLE_HEIGHT],
        [0.40, -0.38, TABLE_HEIGHT],
        [0.60, -0.38, TABLE_HEIGHT]
    ]
    box_colors = [
        [1.0, 0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0, 1.0],
        [0.0, 0.0, 1.0, 1.0],
        [1.0, 1.0, 0.0, 1.0]
    ]
    box_ids = []
    for i in range(4):
        box_id = p.loadURDF("tray/traybox.urdf", basePosition=box_positions[i],
                            globalScaling=BOX_SCALE, useFixedBase=True)
        p.changeVisualShape(box_id, -1, rgbaColor=box_colors[i])
        p.changeDynamics(box_id, -1, lateralFriction=1.0)
        box_ids.append(box_id)

    logger.info("Environment initialization complete")
    return panda_id, TABLE_HEIGHT, box_ids, box_positions


# ==================== Camera Class (from vision_camera.py) ====================
class TopDownCamera:
    """Top-down camera, supports pixel to 3D coordinate conversion"""
    def __init__(self, target_pos: List[float], camera_height: float = 1.8,
                 width: int = 640, height: int = 480, fov: int = 60):
        self.width = width
        self.height = height
        self.fov = fov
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
        logger.debug(f"Camera initialized, height: {camera_height}m, resolution: {self.width}x{self.height}")

    def capture_image(self) -> Tuple[np.ndarray, np.ndarray]:
        """Capture RGB and depth images"""
        width, height, rgb_img, depth_img, _ = p.getCameraImage(
            width=self.width,
            height=self.height,
            viewMatrix=self.view_matrix,
            projectionMatrix=self.proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        rgb_array = np.reshape(rgb_img, (self.height, self.width, 4)).astype(np.uint8)[:, :, :3]
        depth_array = np.reshape(depth_img, (self.height, self.width))
        return rgb_array, depth_array

    def pixel_to_3d(self, u: int, v: int, depth_buffer: np.ndarray) -> np.ndarray:
        """Convert pixel coordinates to world coordinates"""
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


# ==================== Vision Perception Functions (from vision_perception.py) ====================
def detect_boxes_opencv(bgr_img: np.ndarray, depth_img: np.ndarray,
                        camera: TopDownCamera) -> Dict[str, Dict]:
    """Detect colored storage boxes, return position information"""
    hsv_img = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2HSV)
    box_positions = {}

    for color_name, (lower, upper) in COLOR_RANGES.items():
        lower = np.array(lower)
        upper = np.array(upper)
        mask = cv2.inRange(hsv_img, lower, upper)

        kernel = np.ones((5, 5), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            largest = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest) > 500:
                M = cv2.moments(largest)
                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                    pos_3d = camera.pixel_to_3d(cx, cy, depth_img)
                    box_positions[color_name] = {
                        'pixel': (cx, cy),
                        '3d_pos': pos_3d.tolist(),
                        'contour': largest
                    }
    return box_positions


def detect_objects_yolo_custom(bgr_img: np.ndarray, depth_img: np.ndarray,
                               camera: TopDownCamera, yolo_model,
                               boxes_info: Dict = None,
                               conf_thresh: float = 0.30) -> List[Dict]:
    """YOLO object detection, masking box areas"""
    if boxes_info is None:
        boxes_info = {}

    yolo_input = bgr_img.copy()
    for color, info in boxes_info.items():
        cv2.drawContours(yolo_input, [info['contour']], -1, (0, 0, 0), cv2.FILLED)

    results = yolo_model.predict(source=yolo_input, conf=conf_thresh, verbose=False)
    detected = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf, cls_id = float(box.conf[0]), int(box.cls[0])
            class_name = yolo_model.names[cls_id]

            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            pos_3d = camera.pixel_to_3d(cx, cy, depth_img)

            # Simple filter for Y direction out of range
            if abs(pos_3d[1]) > 0.35:
                continue

            yaw = get_optimal_yaw(bgr_img, x1, y1, x2, y2, class_name)
            detected.append({
                'class_name': class_name,
                'confidence': conf,
                '3d_pos': pos_3d.tolist(),
                'bbox': (x1, y1, x2, y2),
                'yaw': yaw
            })
    return detected


def get_optimal_yaw(bgr_img: np.ndarray, x1: int, y1: int, x2: int, y2: int,
                    class_name: str) -> float:
    """Calculate optimal grasp yaw angle for object"""
    if class_name in SPHERICAL_OBJECTS:
        return 0.0

    pad = 10
    h, w = bgr_img.shape[:2]
    roi = bgr_img[max(0, y1-pad):min(h, y2+pad), max(0, x1-pad):min(w, x2+pad)]
    if roi.size == 0:
        return 0.0

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 100)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return 0.0
    largest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(largest) < 20:
        return 0.0

    rect = cv2.minAreaRect(largest)
    box = np.int32(cv2.boxPoints(rect))
    d1 = np.linalg.norm(box[0] - box[1])
    d2 = np.linalg.norm(box[1] - box[2])

    if d1 > d2:
        pt1, pt2 = box[0], box[1]
    else:
        pt1, pt2 = box[1], box[2]

    dx, dy = pt2[0] - pt1[0], pt2[1] - pt1[1]
    yaw = math.atan2(-dy, dx)

    # Normalize to [-pi/2, pi/2]
    while yaw > math.pi/2:
        yaw -= math.pi
    while yaw < -math.pi/2:
        yaw += math.pi
    return yaw


def wait_for_stability(object_ids: List[int], max_steps: int = 1500,
                       velocity_threshold: float = 0.005):
    """Wait for objects to become stationary"""
    for _ in range(max_steps):
        p.stepSimulation()
        is_stable = True
        for obj_id in object_ids:
            linear_vel, angular_vel = p.getBaseVelocity(obj_id)
            if np.linalg.norm(linear_vel) + np.linalg.norm(angular_vel) > velocity_threshold:
                is_stable = False
                break
        if is_stable:
            return


# ==================== Robot Arm Control Class ====================
class SimplePandaArm:
    """Franka Panda robot arm controller"""
    def __init__(self, robot_id: int, table_height: float):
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

        # Joint limits
        self.ll = [-2.897, -1.762, -2.897, -3.071, -2.897, -0.017, -2.897]
        self.ul = [2.897, 1.762, 2.897, -0.069, 2.897, 3.752, 2.897]
        self.jr = [5.794, 3.524, 5.794, 3.002, 5.794, 3.769, 5.794]
        self.rp = [0.0, -math.pi/4, 0.0, -3*math.pi/4, 0.0, math.pi/2, math.pi/4]

    def _set_high_friction(self):
        p.changeDynamics(self.robot_id, 9, lateralFriction=2.0, spinningFriction=0.1)
        p.changeDynamics(self.robot_id, 10, lateralFriction=2.0, spinningFriction=0.1)

    def _set_low_friction(self):
        p.changeDynamics(self.robot_id, 9, lateralFriction=0.1, spinningFriction=0.01)
        p.changeDynamics(self.robot_id, 10, lateralFriction=0.1, spinningFriction=0.01)

    def _easing_function(self, t: float) -> float:
        return (1 - math.cos(t * math.pi)) / 2

    def reset_to_home(self, duration: float = 2.0):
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

    def set_gripper(self, width: float, wait_steps: int = 150):
        finger_angle = width / 2.0
        for joint in self.gripper_joints:
            p.setJointMotorControl2(
                self.robot_id, joint, p.POSITION_CONTROL,
                targetPosition=finger_angle, force=self.grasp_force
            )
        for _ in range(wait_steps):
            p.stepSimulation()

    def _move_to_position_direct(self, target_pos: List[float], target_orn: Tuple[float, ...],
                                 duration: float, motion_type: str = 'linear'):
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

    def move_to_position(self, target_pos: List[float], yaw: float = 0.0,
                         duration: Optional[float] = None, motion_type: str = 'linear'):
        if duration is None:
            duration = self.durations['transit']
        target_orn = p.getQuaternionFromEuler([math.pi, 0, yaw])
        self._move_to_position_direct(target_pos, target_orn, duration, motion_type)

    def verify_grasp(self, object_id: int, lift_height: float = 0.03) -> bool:
        obj_pos_before, _ = p.getBasePositionAndOrientation(object_id)
        current_pos = self.get_end_effector_position()
        lift_pos = current_pos.copy()
        lift_pos[2] += lift_height
        self.move_to_position(lift_pos, duration=1.0, motion_type='linear')
        obj_pos_after, _ = p.getBasePositionAndOrientation(object_id)
        displacement = np.linalg.norm(np.array(obj_pos_after) - np.array(obj_pos_before))
        return displacement > 0.8 * lift_height

    def get_end_effector_position(self) -> np.ndarray:
        state = p.getLinkState(self.robot_id, self.end_effector_link)
        return np.array(state[4]) - np.array([0, 0, self.TCP_OFFSET])

    def nudge_object(self, target_pos: List[float], yaw: float):
        logger.info("   👉 Robot arm dispatched, attempting to blindly nudge object in target area...")
        safe_z = self.table_height + 0.2
        self.set_gripper(0.0, wait_steps=100)
        nudge_start = [target_pos[0] - 0.05, target_pos[1], target_pos[2] + 0.03]
        nudge_end = [target_pos[0] + 0.05, target_pos[1], target_pos[2] + 0.03]

        self.move_to_position([nudge_start[0], nudge_start[1], safe_z], yaw=yaw, duration=1.0)
        self.move_to_position(nudge_start, yaw=yaw, duration=1.0)
        self.move_to_position(nudge_end, yaw=yaw, duration=1.0)
        self.move_to_position([nudge_end[0], nudge_end[1], safe_z], yaw=yaw, duration=1.0)
        self.reset_to_home(duration=1.5)

    def execute_pick_and_place(self, object_id: int, grab_pos: List[float],
                               place_pos: List[float], yaw: float,
                               grab_width: float) -> bool:
        safe_z = self.table_height + 0.4
        approach_pos = [grab_pos[0], grab_pos[1], safe_z]
        MAX_OPEN_WIDTH = 0.08

        logger.debug("   1. Opening gripper, moving to above grasp point...")
        self._set_high_friction()
        self.set_gripper(MAX_OPEN_WIDTH, wait_steps=150)
        self.move_to_position(approach_pos, yaw=yaw, duration=self.durations['approach'])

        logger.debug("   2. Slowly descending vertically...")
        self.move_to_position(grab_pos, yaw=yaw, duration=self.durations['descent'])

        actual_close_width = grab_width * 0.75
        logger.debug(f"   3. Closing gripper (width: {actual_close_width:.3f}m)...")
        self.set_gripper(actual_close_width, wait_steps=250)

        logger.debug("   4. Grasp verification...")
        if not self.verify_grasp(object_id, lift_height=0.03):
            logger.warning("   ❌ Grasp failed, object slipped")
            self.set_gripper(MAX_OPEN_WIDTH, wait_steps=150)
            self.move_to_position(approach_pos, yaw=yaw, duration=self.durations['lift'])
            return False

        logger.debug("   ✅ Grasped firmly, preparing to transport")
        self.move_to_position(approach_pos, yaw=yaw, duration=self.durations['lift'])

        box_approach = [place_pos[0], place_pos[1], safe_z]
        self.move_to_position(box_approach, yaw=0.0, duration=self.durations['transit'])

        drop_pos = [place_pos[0], place_pos[1], self.table_height + 0.15]
        self.move_to_position(drop_pos, yaw=0.0, duration=self.durations['descent'])

        logger.debug("   8. Releasing object...")
        self._set_low_friction()
        self.set_gripper(0.08, wait_steps=100)

        shake_up = [drop_pos[0], drop_pos[1], drop_pos[2] + 0.05]
        self.move_to_position(shake_up, yaw=0.0, duration=0.5)

        logger.debug("   9. Returning to home position.")
        self.reset_to_home(duration=self.durations['transit'])
        return True


# ==================== LLM Prompt Functions ====================
def build_english_embodied_prompt(items_info: List[Dict], boxes_info: Dict) -> str:
    """Build English system prompt for LLM"""
    detected_objects = [item['class_name'] for item in items_info]
    available_boxes = list(boxes_info.keys())

    system_prompt = f"""You are an embodied intelligence brain with rich world knowledge and the ability to control an industrial robot arm.

[Current environment perception state]
The bird's-eye view camera tells you:
- The physical entities currently graspable on the table are: {detected_objects}
- The available storage box colors are: {available_boxes}

[Behavioral norms and output format]
Important: No matter what the user inputs, you must output only a pure JSON object. Strictly select one of the following three scenarios based on the user's intention, and fill in the fields with your own generated content.

1. Scenario A: General Q&A or casual conversation (e.g., asking about world knowledge, calculation problems, daily greetings, etc., unrelated to tabletop grasping)
   In this case, you must answer the user's question using your world knowledge. The "reply" field should contain your answer. Answer in the same language as the user's input.
   Output format:
   {{
     "intent": "chat",
     "reply": "your answer to the user's question here",
     "action": null
   }}

2. Scenario B: Illegal physical operation instruction (e.g., the user requests to grasp/move an item that is not in the [current graspable objects on the table] list)
   In this case, you should politely refuse and explain that the requested object is not present, optionally listing the available objects. The "reply" field should contain your refusal message, in the same language as the user.
   Output format:
   {{
     "intent": "chat",
     "reply": "your polite refusal message here",
     "action": null
   }}

3. Scenario C: Legal physical operation instruction (e.g., the user's requested item clearly exists on the table, or can be inferred from features)
   You must output an action. The "target_object" and "target_box" must be exactly as listed in the perception state (English names). Even if the user mentions an object in another language, you must map it to the corresponding English name from the list. The "reply" field should contain a brief confirmation in the same language as the user.
   Output format:
   {{
     "intent": "command",
     "reply": "your confirmation message",
     "action": {{
       "target_object": "target object name (exact English name from the current perception list)",
       "target_box": "target box color (exact English color from the current perception list)"
     }}
   }}

[Severe warning]
If the user explicitly asks to grasp something (e.g., apple) but it is not on the table, it is strictly forbidden to forcibly output a command or use another item as a substitute! Must follow Scenario B.
"""
    return system_prompt


def build_chinese_embodied_prompt(items_info: List[Dict], boxes_info: Dict) -> str:
    """构建中文系统提示，要求输出英文物体/颜色名称"""
    detected_objects = [item['class_name'] for item in items_info]
    available_boxes = list(boxes_info.keys())

    system_prompt = f"""你是一个具身智能大脑，拥有丰富的世界知识和控制工业机器臂的能力。

[当前环境感知状态]
俯视摄像头告诉你：
- 当前桌面上可抓取的实体物品有：{detected_objects}
- 可用的储物盒颜色有：{available_boxes}

[行为规范与输出格式]
重要：无论用户输入什么，你都必须只输出一个纯粹的 JSON 对象。根据用户意图严格选择以下三种场景之一，并用你自己的内容填充字段。

1. 场景A：一般问答或闲聊（例如询问世界知识、计算题、日常问候等，与桌面抓取无关）
   此时，你必须用你的世界知识回答用户的问题。"reply" 字段应包含你的回答。请使用与用户输入相同的语言回答。
   输出格式：
   {{
     "intent": "chat",
     "reply": "你对用户问题的回答",
     "action": null
   }}

2. 场景B：非法的物理操作指令（例如用户要求抓取/移动一个不在 [当前桌面上可抓取物品] 列表中的物体）
   此时，你应该礼貌地拒绝，并解释所请求的物体不存在，可选地列出可用物体。"reply" 字段应包含你的拒绝信息，使用与用户相同的语言。
   输出格式：
   {{
     "intent": "chat",
     "reply": "你的礼貌拒绝信息",
     "action": null
   }}

3. 场景C：合法的物理操作指令（例如用户请求的物体明确存在于桌面上，或可以从特征推断出来）
   你必须输出一个动作。**注意：`target_object` 和 `target_box` 必须严格使用感知状态中列出的英文名称**。即使用户用中文提到物体（例如“草莓”），你也必须将其映射为对应的英文名称（例如 `strawberry`）；颜色也必须映射为英文（例如“绿色”对应 `green`）。"reply" 字段应包含简短的确认语，使用与用户相同的语言。
   输出格式：
   {{
     "intent": "command",
     "reply": "你的确认信息",
     "action": {{
       "target_object": "目标物体名称（必须为当前感知列表中的确切英文名称）",
       "target_box": "目标盒子颜色（必须为当前感知列表中的确切英文颜色名称）"
     }}
   }}

[严重警告]
如果用户明确要求抓取某物（例如苹果）但该物体不在桌面上，严禁强行输出指令或用其他物品替代！必须遵循场景B。
"""
    return system_prompt


def ask_robot_brain(user_input: str, items_info: List[Dict],
                    boxes_info: Dict, config: RobotArmConfig) -> Optional[Dict]:
    """调用本地 Ollama，根据用户输入语言自动选择提示词模板"""
    if not REQUESTS_AVAILABLE:
        logger.error("requests not available, cannot call LLM")
        return None

    # 检测语言：如果包含中文字符，则视为中文
    def contains_chinese(text):
        return bool(re.search(r'[\u4e00-\u9fff]', text))

    if contains_chinese(user_input):
        system_prompt = build_chinese_embodied_prompt(items_info, boxes_info)
    else:
        system_prompt = build_english_embodied_prompt(items_info, boxes_info)

    payload = {
        "model": config.llm_model,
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
        response = requests.post(f"{config.ollama_url}/api/chat", json=payload, timeout=30)
        response.raise_for_status()
        result = response.json()
        content = result['message']['content']
        return json.loads(content)
    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        return None


# ==================== Main Module Class ====================
class RobotArmModule:
    """Robot arm module, provides embodied intelligent grasping functionality"""

    def __init__(self, config: Optional[Union[Dict, RobotArmConfig]] = None):
        """
        Initialize robot arm module
        Args:
            config: Configuration dictionary or RobotArmConfig object
        """
        if isinstance(config, dict):
            self.config = RobotArmConfig(**config)
        elif isinstance(config, RobotArmConfig):
            self.config = config
        else:
            self.config = RobotArmConfig()

        # State variables
        self._started = False
        self.panda_id = None
        self.table_height = None
        self.box_ids = None
        self.box_positions = None
        self.arm = None
        self.camera = None
        self.yolo_model = None
        self.spawned_item_ids = []      # Currently existing object IDs
        self.global_memory = []          # Object memory [{'pos': [x,y,z], 'class_name': str, 'nudge_count': int, 'seen_this_round': bool}]
        self.failure_tracker = []         # Failure tracking [{'pos': [x,y,z], 'count': int}]
        self._ready = False
        self._initialized = False

        logger.info("Robot arm module instance created, config: %s", self.config)

    def _check_dependencies(self):
        """Check required dependencies"""
        missing = []
        if not PYBULLET_AVAILABLE:
            missing.append("pybullet")
        if not CV2_AVAILABLE:
            missing.append("opencv-python")
        if not REQUESTS_AVAILABLE:
            missing.append("requests")
        if not YOLO_AVAILABLE:
            missing.append("ultralytics")
        if missing:
            raise ImportError(f"Missing dependencies: {', '.join(missing)}")

    def _spawn_objects(self):
        """Randomly spawn objects on the table"""
        selected_names = random.sample(CLASS_NAMES, self.config.object_count)
        self.spawned_item_ids = []
        for name in selected_names:
            urdf_path = OBJECT_POOL.get(name)
            if not urdf_path or not os.path.exists(urdf_path):
                logger.warning(f"URDF for object {name} does not exist: {urdf_path}")
                continue
            scale = OBJECT_SCALE.get(name, 0.7)
            rx = random.uniform(0.42, 0.58)
            ry = random.uniform(-0.15, 0.15)
            rz = random.uniform(self.table_height + 0.1, self.table_height + 0.3)
            orn = p.getQuaternionFromEuler([
                random.uniform(0, 3.14),
                random.uniform(0, 3.14),
                random.uniform(0, 3.14)
            ])
            obj_id = p.loadURDF(urdf_path, basePosition=[rx, ry, rz],
                                baseOrientation=orn, globalScaling=scale)
            p.changeDynamics(obj_id, -1, lateralFriction=2.0)
            self.spawned_item_ids.append(obj_id)
        wait_for_stability(self.spawned_item_ids)
        logger.info(f"Spawned {len(self.spawned_item_ids)} objects")

    def start(self):
        """Start the module (initialize physics environment, robot arm, vision, etc.)"""
        if self._initialized:
            logger.info("Robot arm module already initialized, skipping restart")
            return True

        if self._started:
            logger.warning("Module already started")
            return

        self._check_dependencies()

        logger.info("Starting robot arm module...")
        # Initialize environment
        self.panda_id, self.table_height, self.box_ids, self.box_positions = setup_environment(
            use_gui=self.config.physics_gui
        )
        # Initialize robot arm controller
        self.arm = SimplePandaArm(self.panda_id, self.table_height)
        self.arm.reset_to_home(duration=1.0)

        # Initialize camera
        center_pos = [0.5, 0.0, self.table_height]
        self.camera = TopDownCamera(
            target_pos=center_pos,
            camera_height=self.config.camera_height,
            width=self.config.camera_width,
            height=self.config.camera_height_px
        )

        # Load YOLO model
        if not os.path.exists(self.config.yolo_model_path):
            logger.error(f"YOLO model path does not exist: {self.config.yolo_model_path}")
            raise FileNotFoundError(f"YOLO model not found: {self.config.yolo_model_path}")
        self.yolo_model = YOLO(self.config.yolo_model_path)

        # Spawn initial objects
        self._spawn_objects()

        self._started = True
        self._ready = True
        self._initialized = True
        logger.info("Robot arm module started successfully")

    def stop(self):
        """Stop the module, release resources"""
        if not self._started:
            return
        logger.info("Stopping robot arm module...")
        if PYBULLET_AVAILABLE and p.isConnected():
            p.disconnect()
        if self.config.show_vision_window:
            cv2.destroyAllWindows()
        self._started = False
        self._ready = False
        self.spawned_item_ids.clear()
        self.global_memory.clear()
        self.failure_tracker.clear()
        logger.info("Robot arm module stopped")

    def cleanup(self):
        """Clean up resources (same as stop)"""
        self.stop()

    def _update_global_memory(self, items_info: List[Dict]):
        """Update global memory"""
        # First mark all memories as unseen
        for mem in self.global_memory:
            mem['seen_this_round'] = False

        # Update or add newly seen objects
        for item in items_info:
            pos = item['3d_pos']
            cls_name = item['class_name']
            matched = False
            for mem in self.global_memory:
                if np.linalg.norm(np.array(mem['pos']) - np.array(pos)) < 0.15:
                    mem['pos'] = pos
                    mem['class_name'] = cls_name
                    mem['seen_this_round'] = True
                    mem['nudge_count'] = 0
                    matched = True
                    break
            if not matched:
                self.global_memory.append({
                    'pos': pos,
                    'class_name': cls_name,
                    'nudge_count': 0,
                    'seen_this_round': True
                })

    def _filter_items_by_failures(self, items_info: List[Dict]) -> List[Dict]:
        """Filter out objects that have failed too many times"""
        valid = []
        for item in items_info:
            pos = np.array(item['3d_pos'])
            fail_count = 0
            for track in self.failure_tracker:
                if np.linalg.norm(track['pos'] - pos) < 0.05:
                    fail_count = track['count']
                    break
            if fail_count < self.config.max_retries:
                valid.append(item)
        return valid

    def _get_closest_object_id(self, pos: List[float]) -> Optional[int]:
        """Find the closest object ID based on position"""
        closest_id = None
        min_dist = float('inf')
        for obj_id in self.spawned_item_ids:
            p_pos, _ = p.getBasePositionAndOrientation(obj_id)
            dist = np.linalg.norm(np.array(p_pos) - np.array(pos))
            if dist < min_dist:
                min_dist = dist
                closest_id = obj_id
        if closest_id is not None and min_dist < 0.1:
            return closest_id
        return None

    def _remove_grabbed_object(self, obj_id: int):
        """Remove grabbed object ID"""
        if obj_id in self.spawned_item_ids:
            self.spawned_item_ids.remove(obj_id)

    # ===== New: Regular expression command parsing =====
    def _parse_command_regex(self, text: str, valid_items: List[Dict], boxes_info: Dict) -> Tuple[Optional[Dict], Optional[str]]:
        """
        Parse command using regular expressions, return (target object info, target color)
        Returns (None, None) if parsing fails
        """
        patterns = [
            # Chinese: 将/把 X 放到 Y 盒子
            r'(?:将|把)(.+?)(?:放|丢)到(.+?)盒子',
            r'(?:将|把)(.+?)(?:放进|放入)(.+?)盒子',
            # English: put/place/move X into/in/to Y box
            r'put (.+?) into (.+?) box',
            r'place (.+?) in (.+?) box',
            r'move (.+?) to (.+?) box',
        ]

        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                obj_str = match.group(1).strip().lower()
                color_str = match.group(2).strip().lower()

                # 1. Match color
                target_color = None
                for eng, aliases in COLOR_NAME_MAP.items():
                    if color_str in [a.lower() for a in aliases]:
                        target_color = eng
                        break
                if not target_color:
                    continue  # Color not in known list

                # 2. Match object
                target_item = None
                for item in valid_items:
                    cls = item['class_name'].lower()
                    # If user input directly matches class name
                    if obj_str == cls:
                        target_item = item
                        break
                    # Check alias mapping
                    aliases = OBJECT_NAME_MAP.get(item['class_name'], [])
                    if any(obj_str == a.lower() for a in aliases):
                        target_item = item
                        break

                if target_item:
                    return target_item, target_color
        return None, None

    # ===== New: Grasp execution encapsulation =====
    def _execute_grasp(self, target_item: Dict, target_color: str, boxes_info: Dict) -> Tuple[bool, str]:
        """Execute grasp, return (success, reply message)"""
        name = target_item['class_name']
        surface_pos = target_item['3d_pos']
        yaw = target_item['yaw']
        box_pos = boxes_info[target_color]['3d_pos']

        scale = OBJECT_SCALE.get(name, 0.7)
        offset = ITEM_GRASP_OFFSETS.get(name, 0.02) * scale
        grasp_size = ITEM_GRASP_SIZES.get(name, 0.04) * scale

        grasp_pos = surface_pos.copy()
        grasp_pos[2] -= offset
        if grasp_pos[2] < self.table_height + 0.005:
            grasp_pos[2] = self.table_height + 0.005

        obj_id = self._get_closest_object_id(surface_pos)
        if obj_id is None:
            return False, "Cannot associate visual object with physical object"

        success = self.arm.execute_pick_and_place(
            object_id=obj_id,
            grab_pos=grasp_pos,
            place_pos=box_pos,
            yaw=yaw,
            grab_width=grasp_size
        )

        if success:
            self._remove_grabbed_object(obj_id)
            # Remove from memory
            self.global_memory = [m for m in self.global_memory
                                  if np.linalg.norm(np.array(m['pos']) - np.array(surface_pos)) > 0.15]
            return True, f"Successfully placed {name} into {target_color} box."
        else:
            # Update failure tracker
            found = False
            for track in self.failure_tracker:
                if np.linalg.norm(track['pos'] - np.array(surface_pos)) < 0.05:
                    track['count'] += 1
                    found = True
                    break
            if not found:
                self.failure_tracker.append({'pos': np.array(surface_pos), 'count': 1})
            return False, f"Grasp of {name} failed, will attempt to reposition."

    def process(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Process input data
        Supported commands:
          - {"command": "init"} : Initialize (idempotent)
          - {"text": "user instruction"} : Execute grasp task

        Args:
            input_data: Input dictionary

        Returns:
            Result dictionary containing status, reply, action_result, etc.
        """
        command = input_data.get("command")
        if command == "init":
            # Handle initialization command (idempotent)
            if self._initialized:
                return {
                    "status": "success",
                    "reply": "already initialized",
                    "action_result": ""
                }
            else:
                self.start()
                # Wait for readiness (simple wait)
                timeout = 10
                start_wait = time.time()
                while not self.is_ready and time.time() - start_wait < timeout:
                    time.sleep(0.1)
                if not self.is_ready:
                    return {
                        "status": "error",
                        "reply": "initialization failed",
                        "action_result": ""
                    }
                return {
                    "status": "success",
                    "reply": "initialized",
                    "action_result": ""
                }

        # Otherwise process as text instruction
        text = input_data.get("text", "").strip()
        if not text:
            return {
                "status": "error",
                "reply": "empty instruction",
                "action_result": ""
            }

        # 1. Visual detection
        rgb, depth = self.camera.capture_image()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        boxes_info = detect_boxes_opencv(bgr, depth, self.camera)
        items_info = detect_objects_yolo_custom(
            bgr, depth, self.camera, self.yolo_model,
            boxes_info=boxes_info, conf_thresh=0.35
        )

        # 2. Update memory and filter
        self._update_global_memory(items_info)

        # If no objects detected, try lower threshold or recover from memory
        if not items_info:
            # Try re-detection with lower threshold
            items_info = detect_objects_yolo_custom(
                bgr, depth, self.camera, self.yolo_model,
                boxes_info=boxes_info, conf_thresh=0.15
            )
            self._update_global_memory(items_info)

            # If still no detection, try to recover from memory and nudge objects
            lost_items = [m for m in self.global_memory if not m.get('seen_this_round', False) and m['nudge_count'] < 2]
            if lost_items:
                target = lost_items[0]
                # Execute nudge
                self.arm.nudge_object(target['pos'], yaw=0.0)
                target['nudge_count'] += 1
                return {
                    "status": "success",
                    "reply": "Attempting to reposition object, please try again later.",
                    "action_result": "nudge"
                }
            else:
                # Table is empty
                return {
                    "status": "success",
                    "reply": "There are no more graspable objects on the table.",
                    "action_result": "done"
                }

        # Filter objects that have failed too many times
        valid_items = self._filter_items_by_failures(items_info)

        # Choose parsing method based on configuration
        if self.config.use_llm:
            # LLM decision branch with language detection
            decision = ask_robot_brain(text, valid_items, boxes_info, self.config)
            if not decision:
                return {
                    "status": "error",
                    "reply": "Brain temporarily unavailable, please check Ollama service.",
                    "action_result": None
                }

            intent = decision.get("intent")
            if intent == "chat":
                return {
                    "status": "success",
                    "reply": decision.get("reply", ""),
                    "action_result": "chat"
                }

            elif intent == "command":
                action = decision.get("action", {})
                target_obj = action.get("target_object")
                target_box = action.get("target_box")

                # Verify target object exists (must be exact English name)
                target_item = None
                for item in valid_items:
                    if item['class_name'] == target_obj:
                        target_item = item
                        break
                if not target_item:
                    return {
                        "status": "error",
                        "reply": f"Currently there is no {target_obj} on the table, please rephrase.",
                        "action_result": None
                    }

                # Verify target box (must be exact English color)
                if target_box not in boxes_info:
                    return {
                        "status": "error",
                        "reply": f"Cannot find box of color {target_box}, please rephrase.",
                        "action_result": None
                    }

                # Execute grasp
                success, reply = self._execute_grasp(target_item, target_box, boxes_info)
                return {
                    "status": "success" if success else "error",
                    "reply": reply,
                    "action_result": "grasp" if success else "fail"
                }

            else:
                return {
                    "status": "error",
                    "reply": "Brain returned unknown intent.",
                    "action_result": None
                }
        else:
            # Regex parsing branch
            target_item, target_color = self._parse_command_regex(text, valid_items, boxes_info)
            if target_item is None or target_color is None:
                return {
                    "status": "error",
                    "reply": "Cannot understand your instruction, please include object and color (e.g., 'put the banana into the red box' or '将香蕉放到红色盒子')",
                    "action_result": None
                }

            # Check if target color box exists
            if target_color not in boxes_info:
                return {
                    "status": "error",
                    "reply": f"Cannot find box of color {target_color}",
                    "action_result": None
                }

            # Execute grasp
            success, reply = self._execute_grasp(target_item, target_color, boxes_info)
            return {
                "status": "success" if success else "error",
                "reply": reply,
                "action_result": "grasp" if success else "fail"
            }

    def get_info(self) -> Dict[str, Any]:
        """Return module information"""
        return {
            "module_name": "robot_arm_v1",
            "version": "1.0.0",
            "description": "Embodied intelligent robot arm grasping module",
            "started": self._started,
            "objects_remaining": len(self.spawned_item_ids),
            "config": asdict(self.config)
        }

    @property
    def is_ready(self):
        """Return whether module is ready"""
        return self._ready