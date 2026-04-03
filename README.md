# 🚗 AURA — Automated Urban Road Accident Detection System

> **AI-powered real-time accident detection, severity prediction, and emergency alert system.**

## 🔗 Pipeline

```
Camera/Video → YOLOv8 Detection → DeepSORT Tracking → Accident Detection → Risk Prediction → Alert System
```

## ✨ Features

| Module | Technology | Description |
|--------|-----------|-------------|
| **Detection** | YOLOv8 (Ultralytics) | Detects cars, trucks, buses, motorcycles in real-time |
| **Tracking** | DeepSORT | Assigns persistent IDs to vehicles across frames |
| **Accident Detection** | Heuristic rules | Detects collisions via speed drops + box overlap + direction changes |
| **Risk Prediction** | XGBoost | Classifies severity as LOW / MEDIUM / HIGH |
| **Alert System** | Console + Twilio + SMTP | Sends notifications on accident detection |
| **Visualization** | OpenCV | Live dashboard with bounding boxes, trails, and alert overlays |

## 📁 Project Structure

```
AURA/
├── data/                    # Test videos
├── models/                  # Trained ML models
├── detection/
│   └── detector.py          # YOLOv8 vehicle detection
├── tracking/
│   └── tracker.py           # DeepSORT vehicle tracking
├── accident/
│   └── accident_detector.py # Collision detection logic
├── risk/
│   ├── feature_extractor.py # Feature extraction
│   ├── train_model.py       # Model training
│   └── predictor.py         # Severity prediction
├── alert/
│   └── alert_system.py      # Multi-channel alerts
├── utils/
│   └── visualization.py     # Drawing & HUD overlay
├── config.py                # Central configuration
├── main.py                  # Main pipeline
└── requirements.txt         # Dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Risk Model
```bash
python risk/train_model.py
```

### 3. Run AURA
```bash
# With a video file
python main.py --source data/test_video.mp4

# With webcam
python main.py --source 0

# Headless mode (no display window)
python main.py --source data/test_video.mp4 --no-display

# Save annotated output video
python main.py --source data/test_video.mp4 --save-output
```

### 4. Controls
- **`q`** — Quit
- **`s`** — Save screenshot

## ⚙️ Configuration

All settings are in `config.py`:

| Setting | Default | Description |
|---------|---------|-------------|
| `YOLO_MODEL` | `yolov8n.pt` | YOLO model variant |
| `DETECTION_CONFIDENCE` | `0.5` | Minimum detection confidence |
| `SPEED_DROP_THRESHOLD` | `0.7` | Speed drop ratio for accident signal |
| `OVERLAP_IOU_THRESHOLD` | `0.15` | Bounding box overlap threshold |
| `DIRECTION_CHANGE_THRESHOLD` | `90` | Degrees of direction change |

## 📱 Optional: SMS Alerts (Twilio)

Set environment variables:
```bash
set TWILIO_ACCOUNT_SID=your_sid
set TWILIO_AUTH_TOKEN=your_token
set TWILIO_FROM_NUMBER=+1234567890
set TWILIO_TO_NUMBER=+0987654321
```

## 📊 Risk Model

The risk model uses **9 features** extracted from each accident:
- Speed before impact, max speed, speed differential
- Number of vehicles, overlap area, overlap IoU
- Impact angle, vehicle size ratio, deceleration rate

Training uses synthetic data with realistic feature distributions. Retrain with real data for better accuracy.

## 🎥 Test Videos

Download a test video from one of these sources:
1. [Car Crash Dataset (GitHub)](https://github.com/Cogito2012/CarCrashDataset)
2. [CADP Dataset](https://ankitshah009.github.io/CADP/)
3. Any traffic/dashcam footage from YouTube (for testing only)

Place the video in the `data/` folder as `test_video.mp4`.

## 🛠 Tech Stack

- **Python 3.10+**
- **OpenCV** — Video I/O and visualization
- **Ultralytics YOLOv8** — Object detection
- **DeepSORT** — Multi-object tracking
- **XGBoost** — Risk severity classification
- **Scikit-learn** — Model evaluation

---

*Built as part of the AURA project — Automated Urban Road Accident Detection*
