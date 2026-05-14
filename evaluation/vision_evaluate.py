"""
vision_evaluation.py
================================================================
YOLO 视觉检测性能评估脚本 (完善版)

在 200 个随机场景中对 YOLO 视觉模块进行评估：
  - 修复了机械臂物理坍塌导致破坏场景的问题
  - 采用更符合具身闭环逻辑的物体级检出率 (Recall/Precision)
  - 增加按拥挤度 (3个/4个/5个物体) 的分组统计
================================================================
"""

import os
import time
import json
import random
from datetime import datetime
from collections import defaultdict, Counter

import numpy as np
import cv2
import pybullet as p
from ultralytics import YOLO

# 复用原工程的模块 (新增了 SimplePandaArm 的导入)
from environment import setup_environment
from vision_camera import TopDownCamera
from vision_perception import detect_boxes_opencv
from run_vision_grasping_v4_LLM import (
    OBJECT_POOL,
    CLASS_NAMES,
    OBJECT_SCALE,
    wait_for_stability,
    detect_objects_yolo_custom,
    SimplePandaArm
)

# ================================================================
# 评估配置（按需修改）
# ================================================================
CONFIG = {
    "num_scenes":       200,        # 总场景数
    "min_objects":      3,          # 每场景最少物体
    "max_objects":      5,          # 每场景最多物体
    "conf_thresh":      0.35,       # YOLO 置信度阈值（与主程序一致）
    "yolo_model_path":  r"runs\detect\yolo_robotarm\train_v1\weights\best.pt",
    "output_dir":       f"vision_eval_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
    "save_all_scenes":  False,      # True 则连正确场景也保存图像
    "random_seed":      42,         # 便于复现
    "camera": {
        "camera_height": 2.0,
        "width":         640,
        "height":        640,
        "fov":           75,
    },
}


# ================================================================
# 1) 场景生成 / 清理 (修改版：防爆炸生成)
# ================================================================
def spawn_random_objects(table_height, min_n, max_n):
    """随机生成物体，防重叠爆炸处理"""
    num = random.randint(min_n, max_n)
    selected = random.sample(CLASS_NAMES, num)
    spawned_ids = []

    for i, name in enumerate(selected):
        urdf_path = OBJECT_POOL[name]
        scale = OBJECT_SCALE[name]
        rx = random.uniform(0.42, 0.58)
        ry = random.uniform(-0.15, 0.15)
        # 【技巧1】高度错开：后生成的物体在更高的地方
        rz = table_height + 0.15 + (i * 0.05)

        orn = p.getQuaternionFromEuler([
            random.uniform(0, 3.14),
            random.uniform(0, 3.14),
            random.uniform(0, 3.14),
        ])

        obj_id = p.loadURDF(
            urdf_path,
            basePosition=[rx, ry, rz],
            baseOrientation=orn,
            globalScaling=scale,
        )
        p.changeDynamics(obj_id, -1, lateralFriction=2.0)
        spawned_ids.append(obj_id)

        # 【技巧2】每生成一个物体，让物理引擎走几步，让它们错开身位，杜绝穿模爆炸
        for _ in range(20):
            p.stepSimulation()

    return spawned_ids, selected


def cleanup_objects(object_ids):
    # 现在每次都会重启环境，其实不调 removeBody 也没事了，但保留着更规范
    for oid in object_ids:
        try:
            p.removeBody(oid)
        except Exception:
            pass

# ================================================================
# 2) 场景级评估（基于类别 multiset 匹配）
# ================================================================
def evaluate_scene(gt_classes, det_classes):
    """对一个场景做集合匹配"""
    gt_counter = Counter(gt_classes)
    det_counter = Counter(det_classes)
    per_class = {}
    for cls in set(gt_counter) | set(det_counter):
        g = gt_counter.get(cls, 0)
        d = det_counter.get(cls, 0)
        per_class[cls] = {
            "gt":  g,
            "det": d,
            "tp":  min(g, d),
            "fp":  max(0, d - g),
            "fn":  max(0, g - d),
        }
    return per_class

def aggregate_metrics(all_scenes):
    """汇总所有场景，计算整体 / 每类 / 分组（拥挤度）指标"""
    tp_sum = fp_sum = fn_sum = gt_sum = det_sum = 0
    per_class = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "det": 0})

    # 新增：按场景物体数量分组统计 (3个，4个，5个)
    group_stats = defaultdict(lambda: {"tp": 0, "fp": 0, "fn": 0, "gt": 0, "det": 0, "scene_count": 0})

    for sc in all_scenes:
        s_tp = s_fp = s_fn = s_gt = s_det = 0
        num_gt = sc["num_gt"]

        for cls, st in sc["per_class_stats"].items():
            s_tp += st["tp"]
            s_fp += st["fp"]
            s_fn += st["fn"]
            s_gt += st["gt"]
            s_det += st["det"]

            per_class[cls]["tp"] += st["tp"]
            per_class[cls]["fp"] += st["fp"]
            per_class[cls]["fn"] += st["fn"]
            per_class[cls]["gt"] += st["gt"]
            per_class[cls]["det"] += st["det"]

        tp_sum += s_tp
        fp_sum += s_fp
        fn_sum += s_fn
        gt_sum += s_gt
        det_sum += s_det

        # 计入分组统计
        group_stats[num_gt]["tp"] += s_tp
        group_stats[num_gt]["fp"] += s_fp
        group_stats[num_gt]["fn"] += s_fn
        group_stats[num_gt]["gt"] += s_gt
        group_stats[num_gt]["det"] += s_det
        group_stats[num_gt]["scene_count"] += 1

    # 整体指标
    overall_recall = tp_sum / gt_sum if gt_sum else 0.0
    overall_precision = tp_sum / det_sum if det_sum else 0.0

    # 每类指标
    per_class_out = {}
    for cls, v in per_class.items():
        r_ = v["tp"] / v["gt"] if v["gt"] else 0.0
        p_ = v["tp"] / v["det"] if v["det"] else 0.0
        per_class_out[cls] = {"gt_count": v["gt"], "tp": v["tp"], "recall": r_, "precision": p_}

    # 分组指标计算
    group_out = {}
    for num_gt, v in sorted(group_stats.items()):
        r_ = v["tp"] / v["gt"] if v["gt"] else 0.0
        p_ = v["tp"] / v["det"] if v["det"] else 0.0
        group_out[num_gt] = {
            "scene_count": v["scene_count"],
            "gt_count": v["gt"],
            "tp": v["tp"],
            "recall": r_,
            "precision": p_
        }

    return {
        "num_scenes":        len(all_scenes),
        "total_gt":          gt_sum,
        "total_det":         det_sum,
        "total_tp":          tp_sum,
        "overall_recall":    overall_recall,
        "overall_precision": overall_precision,
        "per_class":         per_class_out,
        "group_stats":       group_out
    }

# ================================================================
# 3) 可视化 & 报告
# ================================================================
def save_scene_visualization(bgr_img, items_info, gt_classes, det_classes, per_class_stats, save_path):
    vis = bgr_img.copy()
    gt_set = set(gt_classes)

    for item in items_info:
        x1, y1, x2, y2 = item["bbox"]
        cls = item["class_name"]
        conf = item.get("confidence", 0.0)
        color = (0, 255, 0) if cls in gt_set else (0, 0, 255)
        cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
        cv2.putText(vis, f"{cls} {conf:.2f}", (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

    h, w = vis.shape[:2]
    bar = np.full((130, w, 3), 40, dtype=np.uint8)
    miss = [c for c, s in per_class_stats.items() if s["fn"] > 0]
    false_det = [c for c, s in per_class_stats.items() if s["fp"] > 0 and s["gt"] == 0]

    cv2.putText(bar, f"GT  ({len(gt_classes)}): {sorted(gt_classes)}", (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 255, 180), 1)
    cv2.putText(bar, f"DET ({len(det_classes)}): {sorted(det_classes)}", (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 255), 1)

    err_text = []
    if miss: err_text.append(f"MISS={miss}")
    if false_det: err_text.append(f"FALSE={false_det}")
    cv2.putText(bar, "ERR: " + (" | ".join(err_text) if err_text else "OK"), (10, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 180, 255), 1)

    out = np.vstack([vis, bar])
    cv2.imwrite(save_path, out)

def write_report(metrics, output_dir):
    L = []
    L.append("=" * 70)
    L.append("YOLO Vision Detection Evaluation Report (Recall & Precision Focus)")
    L.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    L.append("=" * 70)
    L.append(f"Total Scenes Evaluated : {metrics['num_scenes']}")
    L.append(f"Total Objects Spawend  : {metrics['total_gt']}")
    L.append(f"Total Objects Detected : {metrics['total_det']}")
    L.append(f"Total Correct (TP)     : {metrics['total_tp']}")
    L.append("")
    L.append("--- Overall Performance ---")
    L.append(f"Overall Recall (检出率)    : {metrics['overall_recall']:.2%}")
    L.append(f"Overall Precision (准确率) : {metrics['overall_precision']:.2%}")
    L.append("")

    L.append("--- Grouped by Crowdness (拥挤度统计) ---")
    L.append(f"{'Objects':<10}{'Scenes':<10}{'Total GT':<10}{'TP':<10}{'Recall':<12}{'Precision':<12}")
    L.append("-" * 70)
    for num_gt, m in metrics["group_stats"].items():
        L.append(f"{num_gt:<10}{m['scene_count']:<10}{m['gt_count']:<10}{m['tp']:<10}{m['recall']:<12.2%}{m['precision']:<12.2%}")
    L.append("")

    L.append("--- Per-Class Performance ---")
    L.append(f"{'Class Name':<22}{'GT Count':<10}{'Recall':<12}{'Precision':<12}")
    L.append("-" * 70)
    for cls in sorted(metrics["per_class"].keys()):
        m = metrics["per_class"][cls]
        L.append(f"{cls:<22}{m['gt_count']:<10}{m['recall']:<12.2%}{m['precision']:<12.2%}")
    L.append("=" * 70)

    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(output_dir, "report.txt"), "w", encoding="utf-8") as f:
        f.write(txt)


# ================================================================
# 4) 主流程 (修改版：回合级环境隔离)
# ================================================================
def main():
    random.seed(CONFIG["random_seed"])
    np.random.seed(CONFIG["random_seed"])

    out_dir = CONFIG["output_dir"]
    err_dir = os.path.join(out_dir, "error_scenes")
    os.makedirs(err_dir, exist_ok=True)

    # 模型加载非常吃显存和时间，必须放在循环外只加载一次！
    print(f"📦 加载 YOLO 模型: {CONFIG['yolo_model_path']}")
    yolo_model = YOLO(CONFIG["yolo_model_path"])

    all_scenes = []
    t0 = time.time()
    print(f"\n🎬 开始评估 {CONFIG['num_scenes']} 个场景 (启用完全回合隔离) ...\n")

    for sid in range(CONFIG["num_scenes"]):
        t_scene = time.time()

        # ------------------------------------------------------------
        # 1. 每次循环都启动一个【完全纯净】的全新物理环境
        # ------------------------------------------------------------
        panda_id, table_height, _, _ = setup_environment()

        arm = SimplePandaArm(robot_id=panda_id, table_height=table_height)
        arm.reset_to_home(duration=0.1)  # 快速把机械臂抬上去

        camera = TopDownCamera(
            target_pos=[0.5, 0.0, table_height],
            **CONFIG["camera"],
        )

        # 每次环境重启，储物盒也可能轻微刷新，所以重新扫一次
        rgb, depth = camera.capture_image()
        bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        boxes_info = detect_boxes_opencv(bgr_img, depth, camera)

        try:
            # --------------------------------------------------------
            # 2. 跑业务逻辑
            # --------------------------------------------------------
            obj_ids, gt_classes = spawn_random_objects(
                table_height, CONFIG["min_objects"], CONFIG["max_objects"]
            )
            wait_for_stability(obj_ids, max_steps=1500)

            rgb, depth = camera.capture_image()
            bgr_img = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            items_info = detect_objects_yolo_custom(
                bgr_img, depth, camera, yolo_model,
                boxes_info, conf_thresh=CONFIG["conf_thresh"],
            )
            det_classes = [it["class_name"] for it in items_info]

            per_class_stats = evaluate_scene(gt_classes, det_classes)
            s_tp = sum(s["tp"] for s in per_class_stats.values())

            # 判断是否有错误并保存截图
            has_error = (s_tp < len(gt_classes) or len(det_classes) > s_tp)
            if has_error:
                save_path = os.path.join(err_dir, f"scene_{sid:04d}.png")
                save_scene_visualization(bgr_img, items_info, gt_classes, det_classes, per_class_stats, save_path)

            all_scenes.append({
                "scene_id": sid,
                "gt_classes": gt_classes,
                "det_classes": det_classes,
                "per_class_stats": per_class_stats,
                "num_gt": len(gt_classes),
                "num_det": len(det_classes),
            })

            recall_rate = s_tp / len(gt_classes) if len(gt_classes) > 0 else 0.0
            print(f"[{sid + 1:3d}/{CONFIG['num_scenes']}] 物体数={len(gt_classes)} | "
                  f"检出率: {recall_rate:.0%} (TP={s_tp}) | "
                  f"GT={gt_classes} DET={det_classes} ({time.time() - t_scene:.1f}s)")

        except Exception as e:
            print(f"[场景 {sid}] 异常: {e}")
        finally:
            # --------------------------------------------------------
            # 3. 干净利落地断开连接，毁灭当前世界
            # --------------------------------------------------------
            try:
                p.disconnect()
            except:
                pass

    print(f"\n⏱️  总耗时: {(time.time() - t0) / 60:.1f} 分钟")

    print("\n📊 计算指标 ...")
    metrics = aggregate_metrics(all_scenes)

    json_path = os.path.join(out_dir, "raw_results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump({"config": CONFIG, "metrics": metrics, "scenes": all_scenes}, f, ensure_ascii=False, indent=2)

    write_report(metrics, out_dir)
    print(f"\n✅ 评估完成，所有结果已保存到: {out_dir}")


if __name__ == "__main__":
    main()