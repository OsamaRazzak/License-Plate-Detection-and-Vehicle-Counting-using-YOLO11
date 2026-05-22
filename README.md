# License Plate Detection and Vehicle Counting using YOLO11

A computer vision project that detects vehicle license plates in images and video using a fine-tuned **YOLO11** model (Ultralytics).

## Overview

This project fine-tunes Ultralytics **YOLO11n** on a custom license plate dataset (exported from Roboflow in YOLOv11 format) to detect license plates in images and video streams.

The training notebook, fine-tuned weights, and run results are included in this repo. The dataset (~2 GB) is hosted on Roboflow and is **not** stored here — download instructions are below.

## Repo Structure

```
.
├── license_plate_recognization.ipynb   # Training + inference notebook
├── yolo11n.pt                           # YOLO11n base pretrained weights
├── yolo26n.pt                           # (additional base weights)
├── runs/                                # Training & prediction outputs
│   └── detect/train/weights/
│       ├── best.pt                      # Fine-tuned model (best epoch)
│       └── last.pt                      # Fine-tuned model (last epoch)
├── test_video/                          # Sample test footage (e.g. 003.mp4)
├── README.md
└── .gitignore                           # Excludes the dataset folder
```

> **Note:** The dataset (`LiscensePlateDataset/`, ~2 GB) is not in this repo. Download it from Roboflow before training (see below).

## Setup

```bash
pip install ultralytics roboflow
```

## Download the Dataset (Roboflow)

The dataset is the **License Plate Recognition** project (v4, resized 640, aug 3x), exported in **YOLOv11** format.

### Option A — Roboflow API (recommended for reproducing)

1. Create a free account at [roboflow.com](https://roboflow.com) and copy your API key from **Account → Settings → API Key**.
2. On the dataset page, click **Download Dataset → Format: YOLOv11 → show download code** to get the exact snippet, then run:

```python
from roboflow import Roboflow

rf = Roboflow(api_key="YOUR_API_KEY")
project = rf.workspace("YOUR_WORKSPACE").project("YOUR_PROJECT")
version = project.version(4)
dataset = version.download("yolov11")
```

This downloads `train/`, `valid/`, `test/`, and `data.yaml` in YOLO format.

### Option B — Pre-exported zip (the method used in the notebook)

The notebook loads a Roboflow export zip from Google Drive and unzips it:

```python
# Mount Drive
from google.colab import drive
drive.mount('/content/drive')

# Copy + unzip the Roboflow export
!mkdir -p /content/LiscensePlateDataset
!cp "/content/drive/MyDrive/License Plate Recognition.v4-resized640_aug3x-accurate.yolov11.zip" /content/LiscensePlateDataset/
!unzip -q "/content/LiscensePlateDataset/License Plate Recognition.v4-resized640_aug3x-accurate.yolov11.zip" -d /content/LiscensePlateDataset
```

Either way, you should end up with a `data.yaml` at `/content/LiscensePlateDataset/data.yaml`.

## Training

```python
from ultralytics import YOLO

model = YOLO("yolo11n.pt")          # start from the pretrained base
train_results = model.train(
    data="/content/LiscensePlateDataset/data.yaml",
    epochs=5,
    imgsz=640,
    device=0,
)
```

Fine-tuned weights are saved to `runs/detect/train/weights/best.pt`.

## Inference

```python
from ultralytics import YOLO

model = YOLO("runs/detect/train/weights/best.pt")

# Single image
results = model("path/to/image.jpg", save=True)
results[0].show()

# Video
model("test_video/003.mp4", save=True)
```

Predictions are saved to `runs/detect/predict/`.

## Model

- **Base model:** YOLO11n (nano)
- **Task:** License plate detection
- **Dataset format:** YOLOv11 (Roboflow export)
- **Framework:** [Ultralytics](https://docs.ultralytics.com/)

## License

Specify your license here (e.g., MIT).