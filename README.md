# Modular Robot Control System
### *An Event-Driven, Free-Topology High-Level Control Framework for Robotics Labs*

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)]()
[![License](https://img.shields.io/badge/License-MIT-green)]()
[![PyQt5](https://img.shields.io/badge/GUI-PyQt5-orange)]()
[![PyBullet](https://img.shields.io/badge/Physics-PyBullet-red)]()

A modular, plug-and-play high-level control system for robotics laboratories. The system decomposes a full embodied-AI pipeline — voice input, language understanding, large-language-model reasoning, computer-vision perception, and physical grasping — into six independent modules connected through a visual node editor. Researchers can rewire the pipeline at runtime without touching the core scheduler.

> This project was developed as a course project. The accompanying technical report (`docs/report.pdf`) provides full design rationale, ablations, and evaluation results.

---

## ✨ Key Features

- **Free-topology data flow** — drag-and-drop visual editor for arbitrary module connections
- **Standardized data contracts** (`AUDIO`, `LANGUAGE`, `TEXT`, structured JSON) with automatic port-type checking
- **Kahn topological scheduler** over `ThreadPoolExecutor` async runtime — deterministic execution + non-blocking GUI
- **Six production modules**: event-driven recording, language ID, offline STT (Vosk), LLM cognition (gemma3:4b via Ollama), online TTS (Edge-TTS), and vision-based grasping (YOLOv8 + PyBullet)
- **Four-level fault recovery** at the perception–execution boundary (confidence relaxation → memory rollback → physical nudge → permanent skip)
- **Self-trained YOLOv8 detector** on 1000 PyBullet-synthesized images with automatic pixel-level annotation
- **Cognitive-level safety**: prompt engineering enforces strict intent gating (`chat` / `illegal` / `command`) with explicit anti-substitution rules

---

## 📊 Evaluation Highlights

| Module | Metric | Value |
|---|---|---|
| Language Identification (Google API) | Accuracy / Latency | **94.26 %** / 1.58 s |
| Speech-to-Text — Chinese (AIShell-1) | CER / RTF | **2.95 %** / 0.18 |
| Speech-to-Text — English (LibriSpeech) | WER / RTF | **5.45 %** / 0.25 |
| Text-to-Speech (Edge-TTS) | Mean synth time | 1.87 s |
| LLM Brain (gemma3:4b, 72 trials) | Overall correctness | **100 %** |
| YOLOv8 Detection (200 scenes / 804 GT) | Recall / Precision | 81.22 % / **98.64 %** |
| **End-to-End Pipeline (100 scenes)** | **Task success rate** | **81.36 %** |

A cross-module analysis revealed a *bottleneck shift*: once the rescan loop pushes cumulative visual recall above 99 %, the residual failures concentrate on the physical-grasping layer with a ceiling of ~85 %.

---

## 🗂 Repository Structure

```
modular-robot-control/
├── main_GUI_integrated.py      # Main entry point (PyQt5 visual editor)
├── module_manager.py
│
├── modules/                    # Six core production modules
│   ├── speech_recorder_modified.py
│   ├── language_detection_module.py
│   ├── speech_recognition_module.py
│   ├── language_model_module.py
│   ├── text_to_speech_module.py
│   └── robot_arm_module.py
│
├── robot_arm/                  # Robotic arm support code
│   ├── environment.py          # PyBullet scene setup
│   ├── vision_camera.py        # Top-down camera + 3D back-projection
│   └── vision_perception.py    # OpenCV HSV box detection
│
├── experiments/                # Exploratory scripts (not in main pipeline)
│   ├── lid/                    # Self-trained language identification
│   ├── tts_offline/            # Coqui Tacotron2 baseline
│   ├── grasping_v4/            # Nudge + global memory prototype
│   ├── grasping_v5_advanced/   # APF obstacle avoidance + multi-step planning
│   └── yolo_training/          # Synthetic data + YOLOv8 fine-tuning
│
├── evaluation/                 # Reproducible benchmark scripts
│   ├── evaluate_llm_brain.py
│   ├── vision_evaluate.py
│   ├── language_classification_model_test.py
│   ├── benchmark_grasping.py
│   ├── benchmark_stt.py
│   └── tts_benchmark.py
│   └── vosk_evaluate
│
├── docs/
│   ├── Design and Implementation of a Modular High-Level Control System for Robots Based on Event-Driven and Free Topology.pdf              # Full technical report
│   └── figures/
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 🚀 Quick Start

### 1. Prerequisites

- Python **3.10+**
- Windows 10/11, Ubuntu 20.04+, or macOS (audio I/O has been most thoroughly tested on Windows)
- 8 GB RAM minimum; an NVIDIA GPU is optional but recommended for YOLO inference
- Microphone for voice interaction
- A working network connection (only required for Google language-ID API and Edge-TTS)

### 2. Install Dependencies

```bash
git clone https://github.com/FeiyiJin-19122001/modular-robot-control.git
cd modular-robot-control

# (Recommended) Create a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

# Install Python packages
pip install -r requirements.txt
```

### 3. Download Required Models

Three external assets are not stored in this repository:

| Asset | Where to put | Source |
|---|---|---|
| **Vosk Chinese model** | `models/vosk-model-cn-0.22/` | [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) |
| **Vosk English model** | `models/vosk-model-en-us-0.22/` | same |
| **YOLOv8 weights (`best.pt`)** | `models/yolo/best.pt` | Releases tab of this repo (or regenerate, see below) |

### 4. Set Up the LLM Backend

Install [Ollama](https://ollama.com), then pull the model:

```bash
ollama pull gemma3:4b
ollama serve   # leave running in a separate terminal
```

### 5. Launch the System

```bash
python main_GUI_integrated.py
```

The PyQt5 node editor will open. Drag modules from the left panel, wire ports of compatible types, then press **Run** to execute the pipeline. **Hold the spacebar** to record voice; release to trigger the downstream pipeline.

---

## 🧪 Reproducing the Evaluation

All evaluation scripts are self-contained and reproducible.

```bash
# STT benchmark on LibriSpeech / AIShell-1
python evaluation/benchmark_stt.py

# TTS A/B benchmark (online vs offline)
python evaluation/benchmark_tts.py

# LLM intent classification + anti-substitution test (72 trials)
python evaluation/evaluate_llm_brain.py

# YOLOv8 detection on 200 random scenes
python evaluation/vision_evaluate.py

# End-to-end grasping benchmark (100 random scenarios)
python evaluation/benchmark_grasping.py
```

Each script saves a JSON / CSV report plus per-sample logs to its own output directory.

---

## 🛠 Regenerating the YOLO Dataset

To re-synthesize the 1000-image training set from scratch:

```bash
python experiments/yolo_training/generate_yolo_data.py
python experiments/yolo_training/train_yolo.py
```

The first script auto-labels images by reading PyBullet's semantic-segmentation buffer — no manual annotation required. Training takes ~30 min on a single RTX 3060.

---

## 🧩 Adding a New Module

1. Create a new file in `modules/` following the `ModuleIO` contract:

```python
   class MyModule(BaseModule):
       module_io = ModuleIO(
           requires = {ConnectionType.AUDIO},
           provides = {ConnectionType.TEXT}
       )

       async def process_async(self, input_data):
           # Your logic here
           return {"text": result}
```

2. Register the module in `main_GUI_integrated.py`'s `ModuleManager`.
3. Restart the GUI — the new module appears in the left panel and can be wired into any compatible pipeline immediately.

---

## 📁 Hardware Limitations (Sim-to-Real)

All physical-grasping evaluations were carried out in **PyBullet simulation** with a Franka Panda + two-finger gripper. Real-world deployment requires:

- Re-calibration of `OBJECT_SCALE`, `ITEM_GRASP_OFFSETS`, and `ITEM_GRASP_SIZES` for your physical objects
- A real RGB-D camera (Intel RealSense D435, Azure Kinect, etc.) replacing the simulated top-down camera
- An adapter layer in `robot_arm_module.py` to switch between PyBullet IK and your hardware's controller

---

## 📚 Citation

If you find this work useful for your research, please consider citing:

```bibtex
@misc{modular-robot-control,
  title  = {Design and Implementation of a Modular High-Level Control System 
            for Robots Based on Event-Driven and Free Topology},
  author = {Jin Feiyi},
  year   = {2026},
  note   = {Course project, National University of Singapore (ME5400)}
}
```

---

## 📄 License

Released under the **MIT License** — see [LICENSE](LICENSE).

External components retain their own licenses:
- YCB Object Models — BSD
- Vosk — Apache 2.0
- Ultralytics YOLOv8 — AGPL-3.0
- PyBullet — Zlib

---

## 🙏 Acknowledgements

- **YCB Object and Model Set** for the 3D mesh data
- **Vosk** for the offline speech-recognition engine
- **Ultralytics** for the YOLOv8 framework
- **Ollama** + **Gemma** team for the local LLM stack
- **Microsoft Edge-TTS** for natural neural voices

---

## 📬 Contact

Issues and pull requests are welcome. For research collaboration, please reach out via GitHub Issues.