"""
AURA — Feature Extraction for Risk Prediction
Extracts numerical features from an AccidentEvent for severity classification.
"""

import math
from accident.accident_detector import AccidentEvent, compute_overlap_area


def extract_features(accident_event, tracker=None):
    """
    Extract features from an accident event for risk prediction.

    Args:
        accident_event: AccidentEvent object
        tracker: VehicleTracker instance (optional, for extra features)

    Returns:
        dict of feature_name → float
    """
    boxes = accident_event.bounding_boxes
    speeds = accident_event.speeds_before

    # ── Basic features ──
    num_vehicles = len(accident_event.vehicle_ids)
    avg_speed = sum(speeds) / max(len(speeds), 1)
    max_speed = max(speeds) if speeds else 0
    speed_diff = abs(speeds[0] - speeds[1]) if len(speeds) >= 2 else 0

    # ── Overlap features ──
    overlap_iou = accident_event.overlap_iou
    overlap_area = 0
    if len(boxes) >= 2:
        overlap_area = compute_overlap_area(boxes[0], boxes[1])

    # ── Vehicle size features ──
    areas = []
    for (x1, y1, x2, y2) in boxes:
        areas.append((x2 - x1) * (y2 - y1))

    vehicle_size_ratio = max(areas) / max(min(areas), 1) if areas else 1.0

    # ── Impact angle ──
    dir_changes = accident_event.direction_changes
    impact_angle = 0
    if dir_changes:
        valid_changes = [d for d in dir_changes if d is not None]
        if valid_changes:
            impact_angle = max(valid_changes)

    # ── Deceleration rate ──
    # Approximate: how fast vehicles lost speed
    deceleration = avg_speed * 0.8  # Approximation since we don't have exact time of impact

    if tracker and len(accident_event.vehicle_ids) >= 2:
        current_speeds = []
        for vid in accident_event.vehicle_ids:
            current_speeds.append(tracker.get_speed(vid))
        avg_current = sum(current_speeds) / max(len(current_speeds), 1)
        deceleration = avg_speed - avg_current

    features = {
        "speed_before_impact": avg_speed,
        "max_speed": max_speed,
        "speed_differential": speed_diff,
        "num_vehicles": float(num_vehicles),
        "overlap_area": overlap_area,
        "overlap_iou": overlap_iou,
        "impact_angle": impact_angle,
        "vehicle_size_ratio": vehicle_size_ratio,
        "deceleration_rate": deceleration,
    }

    return features


# Feature order for model training/prediction (must be consistent)
FEATURE_NAMES = [
    "speed_before_impact",
    "max_speed",
    "speed_differential",
    "num_vehicles",
    "overlap_area",
    "overlap_iou",
    "impact_angle",
    "vehicle_size_ratio",
    "deceleration_rate",
]
