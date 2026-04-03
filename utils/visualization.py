"""
AURA — Visualization Module
Draws bounding boxes, tracking trails, accident alerts, and a live dashboard HUD.
"""

import cv2
import numpy as np
import time


# ── Color scheme ──
COLORS = {
    "car":        (0, 255, 127),    # Spring green
    "motorcycle": (255, 165, 0),    # Orange
    "bus":        (255, 255, 0),    # Yellow
    "truck":      (0, 191, 255),    # Deep sky blue
    "vehicle":    (200, 200, 200),  # Gray fallback
}

SEVERITY_COLORS = {
    "LOW":    (0, 200, 255),    # Yellow-ish
    "MEDIUM": (0, 100, 255),   # Orange-ish
    "HIGH":   (0, 0, 255),     # Red
}

TRAIL_COLOR = (255, 200, 100)  # Light blue trail


def draw_detections(frame, detections):
    """
    Draw detection bounding boxes and labels.

    Args:
        frame: BGR image
        detections: List of (x1, y1, x2, y2, confidence, class_id, class_name)
    """
    for (x1, y1, x2, y2, conf, cls_id, cls_name) in detections:
        color = COLORS.get(cls_name, COLORS["vehicle"])
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)

        # Draw box
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), color, 2)

        # Draw label background
        label = f"{cls_name} {conf:.0%}"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (ix1, iy1 - lh - 8), (ix1 + lw + 4, iy1), color, -1)
        cv2.putText(frame, label, (ix1 + 2, iy1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def draw_tracks(frame, tracked_vehicles, tracker):
    """
    Draw tracked vehicles with IDs, speeds, and trajectory trails.

    Args:
        frame: BGR image
        tracked_vehicles: List of (track_id, x1, y1, x2, y2, class_name)
        tracker: VehicleTracker instance (for trajectory data)
    """
    for (tid, x1, y1, x2, y2, cls_name) in tracked_vehicles:
        color = COLORS.get(cls_name, COLORS["vehicle"])
        ix1, iy1, ix2, iy2 = int(x1), int(y1), int(x2), int(y2)

        # Draw bounding box
        cv2.rectangle(frame, (ix1, iy1), (ix2, iy2), color, 2)

        # Draw ID label
        speed = tracker.get_speed(tid)
        label = f"ID:{tid} {cls_name} | {speed:.0f}px/s"
        (lw, lh), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (ix1, iy1 - lh - 8), (ix1 + lw + 4, iy1), color, -1)
        cv2.putText(frame, label, (ix1 + 2, iy1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)

        # Draw trajectory trail
        trail = tracker.get_trajectory(tid, n_points=20)
        if len(trail) > 1:
            for i in range(1, len(trail)):
                alpha = i / len(trail)  # Fade in
                thickness = max(1, int(alpha * 3))
                pt1 = (int(trail[i - 1][0]), int(trail[i - 1][1]))
                pt2 = (int(trail[i][0]), int(trail[i][1]))
                trail_col = tuple(int(c * alpha) for c in TRAIL_COLOR)
                cv2.line(frame, pt1, pt2, trail_col, thickness, cv2.LINE_AA)


def draw_accident_alert(frame, accident_event, severity):
    """
    Draw a prominent accident alert overlay.

    Args:
        frame: BGR image
        accident_event: AccidentEvent object
        severity: "LOW", "MEDIUM", or "HIGH"
    """
    h, w = frame.shape[:2]
    color = SEVERITY_COLORS.get(severity, (0, 0, 255))

    # Draw red-tinted semi-transparent overlay around accident area
    overlay = frame.copy()
    for box in accident_event.bounding_boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        # Expand box slightly for visibility
        pad = 20
        ex1 = max(0, x1 - pad)
        ey1 = max(0, y1 - pad)
        ex2 = min(w, x2 + pad)
        ey2 = min(h, y2 + pad)
        cv2.rectangle(overlay, (ex1, ey1), (ex2, ey2), color, -1)

    cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)

    # Draw thick border around accident zone
    for box in accident_event.bounding_boxes:
        x1, y1, x2, y2 = [int(v) for v in box]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

    # Draw top banner
    banner_h = 60
    cv2.rectangle(frame, (0, 0), (w, banner_h), color, -1)

    # Banner text
    text = f"ACCIDENT DETECTED — Severity: {severity}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2)
    tx = (w - tw) // 2
    ty = (banner_h + th) // 2
    cv2.putText(frame, text, (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)

    # Flashing border effect (alternates with frame count)
    if int(time.time() * 4) % 2 == 0:
        cv2.rectangle(frame, (0, 0), (w - 1, h - 1), color, 4)


def draw_dashboard(frame, stats):
    """
    Draw a semi-transparent HUD overlay with live stats.

    Args:
        frame: BGR image
        stats: dict with keys:
            - vehicle_count (int)
            - active_tracks (int)
            - fps (float)
            - accidents_total (int)
            - current_alert (str or None)
    """
    h, w = frame.shape[:2]

    # Dashboard panel (bottom-left)
    panel_w = 280
    panel_h = 160
    panel_x = 10
    panel_y = h - panel_h - 10

    # Semi-transparent background
    overlay = frame.copy()
    cv2.rectangle(overlay, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h),
                  (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    # Border
    cv2.rectangle(frame, (panel_x, panel_y),
                  (panel_x + panel_w, panel_y + panel_h),
                  (100, 100, 100), 1)

    # Title
    cv2.putText(frame, "AURA Dashboard", (panel_x + 10, panel_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1, cv2.LINE_AA)

    # Stats
    y_offset = panel_y + 48
    line_height = 26

    stats_lines = [
        (f"Vehicles Detected : {stats.get('vehicle_count', 0)}", (200, 200, 200)),
        (f"Active Tracks     : {stats.get('active_tracks', 0)}", (200, 200, 200)),
        (f"FPS               : {stats.get('fps', 0):.1f}", (200, 200, 200)),
        (f"Total Accidents   : {stats.get('accidents_total', 0)}", (100, 100, 255)),
    ]

    for text, color in stats_lines:
        cv2.putText(frame, text, (panel_x + 12, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        y_offset += line_height

    # Current alert status
    alert = stats.get("current_alert")
    if alert:
        cv2.putText(frame, f"ALERT: {alert}", (panel_x + 12, y_offset),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 1, cv2.LINE_AA)
