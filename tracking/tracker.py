"""
AURA — Vehicle Tracking Module
Uses DeepSORT to track vehicles across frames with persistent IDs.
Maintains per-track history for speed and direction computation.
"""

import sys
import os
import time
import math
from collections import defaultdict, deque

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort
import config


class VehicleTracker:
    """Tracks vehicles across frames using DeepSORT, maintains motion history."""

    def __init__(self):
        """Initialize the DeepSORT tracker and history buffers."""
        self.tracker = DeepSort(
            max_age=config.TRACK_MAX_AGE,
            n_init=config.TRACK_MIN_HITS,
            max_iou_distance=1 - config.TRACK_IOU_THRESHOLD,
        )

        # Per-track history: {track_id: deque of (centroid_x, centroid_y, timestamp)}
        self.history = defaultdict(
            lambda: deque(maxlen=config.TRACK_HISTORY_LENGTH)
        )

        # Track class names: {track_id: class_name}
        self.track_classes = {}

        # Frame counter
        self.frame_count = 0

        print("[TRACKER] DeepSORT tracker initialized")

    def update(self, detections, frame):
        """
        Update tracker with new detections.

        Args:
            detections: List of (x1, y1, x2, y2, confidence, class_id, class_name)
            frame: Current video frame (used for appearance features)

        Returns:
            List of tracked objects: (track_id, x1, y1, x2, y2, class_name)
        """
        self.frame_count += 1
        current_time = time.time()

        if not detections:
            # Still update tracker to age out old tracks
            self.tracker.update_tracks([], frame=frame)
            return []

        # Format detections for DeepSORT: ([x1, y1, w, h], confidence, class_name)
        deepsort_detections = []
        for (x1, y1, x2, y2, conf, cls_id, cls_name) in detections:
            w = x2 - x1
            h = y2 - y1
            deepsort_detections.append(
                ([x1, y1, w, h], conf, cls_name)
            )

        # Update tracker
        tracks = self.tracker.update_tracks(deepsort_detections, frame=frame)

        # Collect confirmed tracks
        tracked_vehicles = []
        for track in tracks:
            if not track.is_confirmed():
                continue

            track_id = track.track_id
            ltrb = track.to_ltrb()  # [left, top, right, bottom]
            x1, y1, x2, y2 = ltrb

            # Get class from detection info
            det_class = track.det_class if hasattr(track, 'det_class') and track.det_class else "vehicle"
            self.track_classes[track_id] = det_class

            # Update history with centroid
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            self.history[track_id].append((cx, cy, current_time))

            tracked_vehicles.append((
                track_id,
                float(x1), float(y1),
                float(x2), float(y2),
                det_class
            ))

        return tracked_vehicles

    def get_speed(self, track_id, n_frames=15):
        """
        Calculate pixel-space speed for a tracked vehicle.

        Args:
            track_id: The track ID
            n_frames: Number of recent frames to average over

        Returns:
            Speed in pixels/second, or 0.0 if not enough history
        """
        history = self.history.get(track_id)
        if not history or len(history) < 2:
            return 0.0

        # Use last n_frames entries
        recent = list(history)[-n_frames:]
        if len(recent) < 2:
            return 0.0

        # Total displacement over time
        total_dist = 0.0
        for i in range(1, len(recent)):
            dx = recent[i][0] - recent[i - 1][0]
            dy = recent[i][1] - recent[i - 1][1]
            total_dist += math.sqrt(dx * dx + dy * dy)

        time_span = recent[-1][2] - recent[0][2]
        if time_span <= 0:
            return 0.0

        return total_dist / time_span

    def get_direction(self, track_id, n_frames=5):
        """
        Calculate movement direction angle for a tracked vehicle.

        Args:
            track_id: The track ID
            n_frames: Number of recent frames to compute direction over

        Returns:
            Direction angle in degrees (0-360), or None if not enough history
        """
        history = self.history.get(track_id)
        if not history or len(history) < 2:
            return None

        recent = list(history)[-n_frames:]
        if len(recent) < 2:
            return None

        # Average direction vector
        dx = recent[-1][0] - recent[0][0]
        dy = recent[-1][1] - recent[0][1]

        if abs(dx) < 1e-6 and abs(dy) < 1e-6:
            return None

        angle = math.degrees(math.atan2(dy, dx)) % 360
        return angle

    def get_direction_change(self, track_id, n_frames=20):
        """
        Calculate how much the direction has changed recently.

        Returns:
            Angle change in degrees (0-180), or None
        """
        history = self.history.get(track_id)
        if not history or len(history) < n_frames:
            return None

        recent = list(history)[-n_frames:]
        mid = len(recent) // 2

        # Direction in first half
        dx1 = recent[mid][0] - recent[0][0]
        dy1 = recent[mid][1] - recent[0][1]

        # Direction in second half
        dx2 = recent[-1][0] - recent[mid][0]
        dy2 = recent[-1][1] - recent[mid][1]

        # Require minimum displacement to avoid noise-driven angles
        min_disp = 5.0  # pixels
        disp1 = math.sqrt(dx1 * dx1 + dy1 * dy1)
        disp2 = math.sqrt(dx2 * dx2 + dy2 * dy2)
        if disp1 < min_disp or disp2 < min_disp:
            return None

        angle1 = math.degrees(math.atan2(dy1, dx1))
        angle2 = math.degrees(math.atan2(dy2, dx2))

        change = abs(angle2 - angle1)
        if change > 180:
            change = 360 - change

        return change

    def get_centroid(self, track_id):
        """Get the latest centroid for a track."""
        history = self.history.get(track_id)
        if not history:
            return None
        return (history[-1][0], history[-1][1])

    def get_trajectory(self, track_id, n_points=None):
        """Get list of past centroids for drawing trails."""
        history = self.history.get(track_id)
        if not history:
            return []
        points = [(h[0], h[1]) for h in history]
        if n_points:
            points = points[-n_points:]
        return points


# ── Quick test ──────────────────────────────────
if __name__ == "__main__":
    import cv2
    from detection.detector import VehicleDetector

    detector = VehicleDetector()
    tracker = VehicleTracker()

    source = config.DEFAULT_VIDEO_SOURCE
    if not os.path.exists(source):
        source = 0

    cap = cv2.VideoCapture(source)
    print("[TEST] Press 'q' to quit")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        detections = detector.detect(frame)
        tracks = tracker.update(detections, frame)

        for (tid, x1, y1, x2, y2, cls) in tracks:
            speed = tracker.get_speed(tid)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
            label = f"ID:{tid} {cls} Spd:{speed:.0f}"
            cv2.putText(frame, label, (int(x1), int(y1) - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 2)

        cv2.imshow("AURA - Tracking Test", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
