"""
train_yolo.py
完整完善的 YOLOv8 微调训练脚本
"""
import os
import torch
from ultralytics import YOLO


def main():
    print("=" * 50)
    print("🚀 启动 YOLOv8 训练流程...")
    print("=" * 50)

    # 1. 硬件检测 (自动选择最佳计算设备)
    if torch.cuda.is_available():
        device = "0"
        gpu_name = torch.cuda.get_device_name(0)
        print(f"🖥️ 检测到可用 GPU: {gpu_name}，将使用显卡进行飞速训练！")
    else:
        device = "cpu"
        print("🖥️ 未检测到 GPU，将使用 CPU 进行训练 (速度较慢)。")
        print("💡 提示: 如果你使用的是 NVIDIA 显卡，请确保安装了 CUDA 版本的 PyTorch。")

    # 2. 确定数据集配置文件路径
    yaml_path = os.path.abspath(os.path.join("yolo_dataset", "data.yaml"))
    if not os.path.exists(yaml_path):
        print(f"❌ 错误: 找不到配置文件 {yaml_path}")
        return
    print(f"📄 加载数据集配置: {yaml_path}")

    # 3. 加载预训练模型
    # n (Nano) 版本体积最小、速度极快，适合机器臂实时抓取。
    # 如果你对精度要求极高且不在乎多消耗一点点算力，可以换成 "yolov8s.pt" (Small)
    model_name = "yolov8n.pt"
    print(f"🧠 正在加载预训练基础模型: {model_name}...")
    model = YOLO(model_name)

    # 4. 开始模型训练
    print("\n🔥 开始训练！你可以随时按 Ctrl+C 中断，系统会自动保存最新进度。")

    # 核心训练参数配置
    results = model.train(
        data=yaml_path,  # 数据集配置文件路径
        epochs=50,  # 训练轮数。1000张图，50轮通常能达到极高精度
        imgsz=640,  # 图像分辨率 (需与生成数据时保持一致)
        batch=16,  # 批次大小 (如果显存或内存不足报错，可以调小为 8 或 4)
        device=device,  # 运行设备
        workers=4,  # 数据加载线程数 (Windows下设为4或8较为稳定)
        project="yolo_robotarm",  # 训练结果保存的主文件夹名
        name="train_v1",  # 本次训练的实验名称
        patience=15,  # 早停机制：如果连续 15 轮效果没提升，则自动提前结束训练
        save=True,  # 保存训练模型
        verbose=True  # 打印详细训练日志
    )

    # 5. 训练结束总结
    print("\n" + "=" * 50)
    print("✅ 训练完美结束！")

    # 提取最佳模型路径并展示
    best_weight_path = os.path.abspath(os.path.join("yolo_robotarm", "train_v1", "weights", "best.pt"))
    print(f"🎯 你的专属最强模型已生成并保存在:\n   👉 {best_weight_path}")
    print("\n下一步: 请将 vision_perception.py 中的模型替换为这个 best.pt 的路径即可！")


if __name__ == "__main__":
    # Windows 环境下，使用多进程 (workers>0) 必须将训练启动代码放在 __main__ 块中
    main()