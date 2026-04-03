"""
AURA — Vehicle Detection Module
Uses YOLOv8 (Ultralytics) to detect vehicles in video frames.
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ultralytics import YOLO
import numpy as np
import config


class VehicleDetector:
    """Detects vehicles in video frames using YOLOv8."""

    def __init__(self, model_name=None, confidence=None):
        """
        Initialize the detector.

        Args:
            model_name: YOLO model file (e.g., 'yolov8n.pt'). Auto-downloads if needed.
            confidence: Minimum confidence threshold for detections.
        """
        self.model_name = model_name or config.YOLO_MODEL
        self.confidence = confidence or config.DETECTION_CONFIDENCE
        self.vehicle_classes = config.VEHICLE_CLASSES

        print(f"[DETECTOR] Loading YOLO model: {self.model_name}")
        self.model = YOLO(self.model_name)
        print(f"[DETECTOR] Model loaded successfully. Device: {self.model.device}")

    def detect(self, frame):
        """
        Detect vehicles in a single frame.

        Args:
            frame: BGR image (numpy array from OpenCV).

        Returns:
            List of detections, each as:
            (x1, y1, x2, y2, confidence, class_id, class_name)
        """
        results = self.model(frame, conf=self.confidence, verbose=False)
        detections = []

        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue

            for box in boxes:
                class_id = int(box.cls[0])

                # Only keep vehicle classes
                if class_id not in self.vehicle_classes:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0])
                class_name = self.vehicle_classes[class_id]

                detections.append((
                    float(x1), float(y1),
                    float(x2), float(y2),
                    conf,
                    class_id,
                    class_name
                ))

        return detections

    def detect_batch(self, frames):
        """Detect vehicles in multiple frames (batch inference)."""
        all_detections = []
        results = self.model(frames, conf=self.confidence, verbose=False)

        for result in results:
            frame_detections = []
            boxes = result.boxes
            if boxes is not None:
                for box in boxes:
                    class_id = int(box.cls[0])
                    if class_id not in self.vehicle_classes:
                        continue
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    conf = float(box.conf[0])
                    class_name = self.vehicle_classes[class_id]
                    frame_detections.append((
                        float(x1), float(y1),
                        float(x2), float(y2),
                        conf, class_id, class_name
                    ))
            all_detections.append(frame_detections)

        return all_detections


# ── Quick test ──────────────────────────────────
if __name__ == "__main__":
    import cv2

    detector = VehicleDetector()

    # Test with webcam or a video file
    source = config.DEFAULT_VIDEO_SOURCE
    if not os.path.exists(source):
        print(f"[TEST] Video not found at {source}, using webcam (0)")
        source = 0

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("[TEST] Could not open video source!")
        sys.exit(1)

    print("[TEST] Press 'q' to quit")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        print(f"[TEST] Detected {len(detections)} vehicles")

        # Draw boxes
        for (x1, y1, x2, y2, conf, cls_id, cls_name) in detections:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
            label = f"{cls_name} {conf:.2f}"
            cv2.putText(frame, label, (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("AURA - Detection Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
