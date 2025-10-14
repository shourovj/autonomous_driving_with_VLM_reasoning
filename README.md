# Enhanced Autonomous Vehicle Path Planning with Vision-Language Models

A comprehensive autonomous driving system that uses Vision-Language Models (VLMs) for intelligent path planning, object detection, and scene analysis in real-world driving scenarios.

## 🚗 Overview

This project implements a 3-stage AI processing pipeline that combines computer vision with natural language understanding to generate safe driving trajectories:

1. **Object Detection** - Identifies critical safety objects (vehicles, pedestrians, traffic lights, signs)
2. **Scene Analysis** - Analyzes driving environment, traffic conditions, and collision risks
3. **Path Planning** - Generates safe driving trajectories with meta-actions and waypoints

## 🖼️ Visual Results

### Predicted Trajectories

The system generates safe driving trajectories that adapt to real-world driving scenarios:

![Predicted Trajectory Example 1](predicted_trajectory_snaps/image.png)
*Example 1: AI-generated trajectory (green line) avoiding obstacles and following safe driving patterns*

![Predicted Trajectory Example 2](predicted_trajectory_snaps/Screenshot%20from%202025-10-15%2005-29-26.png)
*Example 2: Complex urban scenario with multiple objects and dynamic trajectory planning*

![Predicted Trajectory Example 3](predicted_trajectory_snaps/Screenshot%20from%202025-10-15%2005-30-01.png)
*Example 3: Nighttime driving scenario with traffic lights and safe path generation*

### Video Output Features

- **🔴 Red Bounding Boxes**: Critical objects detected by AI (vehicles, pedestrians, traffic lights, signs)
- **🟢 Green Trajectories**: AI-generated safe driving paths with waypoints
- **📊 Frame Annotations**: Processing information and frame numbers
- **🎯 Real-time Adaptation**: Trajectories adapt to each frame's specific content

## 🛠️ Installation

### Prerequisites

- Python 3.8+
- CUDA-compatible GPU (recommended)
- 8GB+ RAM

### Setup

1. **Clone the repository**
```bash
git clone https://github.com/shourovj/autonomous_driving_with_VLM_reasoning.git
cd autonomous_driving_with_VLM_reasoning
```

2. **Create virtual environment**
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
pip install -r requirements_enhanced.txt
```

4. **Download dataset** (optional)
```bash
python scripts/download_nexar_videofolder.py
```

## 🚀 Quick Start

### Basic Usage

```bash
python enhanced_path_planning.py --split test --max-samples 5 --save-path-videos
```

### Advanced Usage

```bash
python enhanced_path_planning.py \
    --split test \
    --max-samples 10 \
    --quantize-4bit \
    --individual-frames \
    --save-path-videos \
    --num-frames 6 \
    --frame-interval 30
```

## 📋 Command Line Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--split` | Dataset split (train/validation/test) | test |
| `--max-samples` | Number of samples to process | 5 |
| `--output-file` | Output JSON results file | enhanced_path_results.jsonl |
| `--quantize-4bit` | Enable 4-bit quantization | False |
| `--num-frames` | Number of frames per video | 6 |
| `--frame-interval` | Frame sampling interval | 30 |
| `--save-path-videos` | Enable video saving | True |
| `--individual-frames` | Process frames individually | False |
| `--disable-semantic-validation` | Disable object validation | False |

## 🏗️ Architecture

### 3-Stage Processing Pipeline

```
Input Video Frames
       ↓
┌─────────────────┐
│ Stage 1: Object │ → Critical Objects with Bounding Boxes
│ Detection       │
└─────────────────┘
       ↓
┌─────────────────┐
│ Stage 2: Scene  │ → Environment Analysis & Risk Assessment
│ Analysis        │
└─────────────────┘
       ↓
┌─────────────────┐
│ Stage 3: Path   │ → Safe Trajectories & Meta Actions
│ Planning        │
└─────────────────┘
       ↓
   Output Video with Annotations
```

### Key Components

- **`AIStagedProcessor`**: Handles the 3-stage AI processing pipeline
- **`VideoPathVisualizer`**: Creates annotated videos with trajectories and bounding boxes
- **`QwenVLModel`**: Vision-language model integration
- **`nexar_loader`**: Dataset loading utilities

## 📊 Output Format

### JSON Results (`enhanced_path_results.jsonl`)

Each line contains analysis results for one video sample:

```json
{
  "sample_idx": 0,
  "label": 1,
  "weather": "Unknown",
  "scene": "Unknown",
  "critical_objects": [
    {
      "object_type": "traffic_light",
      "bounding_box": [650, 459, 667, 477],
      "risk_level": "high",
      "description": "Red traffic light ahead"
    }
  ],
  "scene_analysis": {
    "environment": "Nighttime urban road",
    "traffic_conditions": "Moderate traffic flow",
    "collision_risks": "Medium risk",
    "safe_zones": "Maintain safe following distance"
  },
  "path_planning": {
    "meta_actions": ["Go straight at a constant speed", "Maintain safe distance"],
    "trajectory_waypoints": [[640, 500], [650, 520], [660, 540]],
    "reasoning": "Safe path avoiding obstacles"
  }
}
```

### Video Output (`path_visualizations/`)
**⭐ If you find this project helpful, please give it a star!**