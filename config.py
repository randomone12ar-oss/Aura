"""
AURA — Central Configuration
All tunable parameters in one place.
"""

import os

# ──────────────────────────────────────────────
# Detection (YOLOv8)
# ──────────────────────────────────────────────
YOLO_MODEL = "yolov8n.pt"  # nano model — fast, good accuracy
DETECTION_CONFIDENCE = 0.5
# COCO class IDs for vehicles
VEHICLE_CLASSES = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

# ──────────────────────────────────────────────
# Tracking (DeepSORT)
# ──────────────────────────────────────────────
TRACK_MAX_AGE = 30          # Frames to keep a lost track alive
TRACK_MIN_HITS = 3          # Min detections before confirming a track
TRACK_IOU_THRESHOLD = 0.3   # IoU threshold for association
TRACK_HISTORY_LENGTH = 30   # Number of past positions to store per track

# ──────────────────────────────────────────────
# Accident Detection
# ──────────────────────────────────────────────
SPEED_DROP_THRESHOLD = 0.5      # 50% speed drop → suspicious
OVERLAP_IOU_THRESHOLD = 0.45    # IoU between two vehicles → collision candidate
DIRECTION_CHANGE_THRESHOLD = 140 # Degrees of direction change → abnormal
ACCIDENT_COOLDOWN_FRAMES = 200  # Ignore re-triggers for N frames after an accident
GLOBAL_ACCIDENT_COOLDOWN = 250  # (8s at 30fps) Prevents double-counting, but allows 2nd distinct crash
MIN_SPEED_FOR_ACCIDENT = 40.0   # At least one vehicle must be moving this fast (px/s)
MIN_SIGNALS_REQUIRED = 2        # Need at least 2 of 3 signals (overlap + speed_drop + dir_change)

# ──────────────────────────────────────────────
# Risk Prediction
# ──────────────────────────────────────────────
RISK_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "risk_model.pkl")
RISK_LABELS = {0: "LOW", 1: "MEDIUM", 2: "HIGH"}

# ──────────────────────────────────────────────
# Alert System
# ──────────────────────────────────────────────
# Twilio (optional — set env vars to enable)
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID", "")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN", "")
TWILIO_FROM_NUMBER = os.getenv("TWILIO_FROM_NUMBER", "")
TWILIO_TO_NUMBER = os.getenv("TWILIO_TO_NUMBER", "")

# Email (optional — set env vars to enable)
EMAIL_SMTP_SERVER = os.getenv("EMAIL_SMTP_SERVER", "smtp.gmail.com")
EMAIL_SMTP_PORT = int(os.getenv("EMAIL_SMTP_PORT", "587"))
EMAIL_USERNAME = os.getenv("EMAIL_USERNAME", "")
EMAIL_PASSWORD = os.getenv("EMAIL_PASSWORD", "")
EMAIL_TO = os.getenv("EMAIL_TO", "")

# ──────────────────────────────────────────────
# Video / Display
# ──────────────────────────────────────────────
DEFAULT_VIDEO_SOURCE = os.path.join(os.path.dirname(__file__), "data", "test_video.mp4")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 720
