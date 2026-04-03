"""
AURA — Accident Detection Module
Detects crash situations using heuristic rules:
  1. Sudden speed drop
  2. Bounding box overlap (IoU)
  3. Abnormal direction change
"""

import sys
import os
import time
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
from itertools import combinations

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config


@dataclass
class AccidentEvent:
    """Represents a detected accident."""
    vehicle_ids: List[int]
    frame_number: int
    timestamp: float
    bounding_boxes: List[Tuple[float, float, float, float]]
    class_names: List[str]
    speeds_before: List[float]
    overlap_iou: float
    direction_changes: List[Optional[float]]
    severity: Optional[str] = None
    confidence: Optional[float] = None

    def __str__(self):
        vehicles = ", ".join(
            [f"ID:{vid}({cls})" for vid, cls in zip(self.vehicle_ids, self.class_names)]
        )
        return (
            f"[!] ACCIDENT DETECTED | Frame: {self.frame_number} | "
            f"Vehicles: [{vehicles}] | "
            f"IoU: {self.overlap_iou:.2f} | "
            f"Speeds: {[f'{s:.1f}' for s in self.speeds_before]}"
        )


def compute_iou(box1, box2):
    """
    Compute Intersection over Union between two bounding boxes.

    Args:
        box1, box2: (x1, y1, x2, y2)

    Returns:
        IoU score (0.0 to 1.0)
    """
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])

    intersection = max(0, x2 - x1) * max(0, y2 - y1)
    if intersection == 0:
        return 0.0

    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - intersection

    if union == 0:
        return 0.0

    return intersection / union


def compute_overlap_area(box1, box2):
    """Compute the pixel area of intersection."""
    x1 = max(box1[0], box2[0])
    y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2])
    y2 = min(box1[3], box2[3])
    return max(0, x2 - x1) * max(0, y2 - y1)


class AccidentDetector:
    """Detects accidents based on vehicle behavior analysis."""

    def __init__(
        self,
        speed_drop_thresh=None,
        iou_thresh=None,
        angle_change_thresh=None,
        cooldown_frames=None,
        min_speed=None,
        min_signals=None,
    ):
        self.speed_drop_thresh = speed_drop_thresh or config.SPEED_DROP_THRESHOLD
        self.iou_thresh = iou_thresh or config.OVERLAP_IOU_THRESHOLD
        self.angle_change_thresh = angle_change_thresh or config.DIRECTION_CHANGE_THRESHOLD
        self.cooldown_frames = cooldown_frames or config.ACCIDENT_COOLDOWN_FRAMES
        self.global_cooldown = getattr(config, "GLOBAL_ACCIDENT_COOLDOWN", 300)
        self.min_speed = min_speed if min_speed is not None else getattr(config, "MIN_SPEED_FOR_ACCIDENT", 40.0)
        self.min_signals = min_signals if min_signals is not None else getattr(config, "MIN_SIGNALS_REQUIRED", 2)

        # Track which vehicle pairs recently triggered, to avoid re-triggers
        # Key: frozenset({id1, id2}), Value: frame_number of last trigger
        self._recent_accidents = {}
        self._last_global_accident_frame = -9999

        # Track previous speeds per vehicle for speed-drop detection
        self._prev_speeds = {}

        self.frame_count = 0

        print("[ACCIDENT] Accident detector initialized")
        print(f"  Speed drop threshold : {self.speed_drop_thresh:.0%}")
        print(f"  Overlap IoU threshold: {self.iou_thresh}")
        print(f"  Direction change     : {self.angle_change_thresh} deg")
        print(f"  Minimum speed gate   : {self.min_speed} px/s")
        print(f"  Signals required     : {self.min_signals} of 3")

    def detect(self, tracked_vehicles, tracker):
        """
        Check for accidents among tracked vehicles.

        Args:
            tracked_vehicles: List of (track_id, x1, y1, x2, y2, class_name)
            tracker: VehicleTracker instance (for speed/direction queries)

        Returns:
            List of AccidentEvent objects
        """
        self.frame_count += 1
        accidents = []

        if len(tracked_vehicles) < 2:
            return accidents
            
        # Global cooldown to prevent ID-loss double counting
        if self.frame_count - self._last_global_accident_frame < self.global_cooldown:
            # Still update previous speeds for next frame even if skipping
            for (tid, *_, cls) in tracked_vehicles:
                self._prev_speeds[tid] = tracker.get_speed(tid)
            return accidents

        # Clean up old cooldowns
        expired = [
            key for key, frame in self._recent_accidents.items()
            if self.frame_count - frame > self.cooldown_frames
        ]
        for key in expired:
            del self._recent_accidents[key]

        # Check all pairs of tracked vehicles
        for v1, v2 in combinations(tracked_vehicles, 2):
            tid1, x1_1, y1_1, x2_1, y2_1, cls1 = v1
            tid2, x1_2, y1_2, x2_2, y2_2, cls2 = v2

            pair_key = frozenset({tid1, tid2})

            # Skip if this pair recently triggered
            if pair_key in self._recent_accidents:
                continue

            box1 = (x1_1, y1_1, x2_1, y2_1)
            box2 = (x1_2, y1_2, x2_2, y2_2)

            # Get speeds
            speed1 = tracker.get_speed(tid1)
            speed2 = tracker.get_speed(tid2)
            
            prev_speed1 = self._prev_speeds.get(tid1, speed1)
            prev_speed2 = self._prev_speeds.get(tid2, speed2)

            # ── Pre-filter: Was at least one moving fast prior to overlap? ──
            max_prev = max(prev_speed1, prev_speed2)
            if max_prev < self.min_speed:
                continue  # Neither was moving fast enough before

            # ── Pre-filter: Ignore impossible speeds (Tracking ID swaps) ──
            max_current = max(speed1, speed2)
            if max_current > 150.0 or max_prev > 150.0:
                continue  # Speed too high to be real (centroid jumped due to ID swap)

            # ── Signal 1: Bounding box overlap ──
            iou = compute_iou(box1, box2)
            has_overlap = iou > self.iou_thresh

            # ── Signal 2: Sudden speed drop ──
            speed_drop1 = (
                prev_speed1 > self.min_speed and  # Was moving fast
                speed1 < prev_speed1 * (1 - self.speed_drop_thresh)
            )
            speed_drop2 = (
                prev_speed2 > self.min_speed and
                speed2 < prev_speed2 * (1 - self.speed_drop_thresh)
            )
            has_speed_drop = speed_drop1 or speed_drop2

            # ── Signal 3: Abnormal direction change ──
            dir_change1 = tracker.get_direction_change(tid1)
            dir_change2 = tracker.get_direction_change(tid2)

            has_dir_change = (
                (dir_change1 is not None and dir_change1 > self.angle_change_thresh) or
                (dir_change2 is not None and dir_change2 > self.angle_change_thresh)
            )

            # ── Decision: Count how many signals fired ──
            signal_count = sum([has_overlap, has_speed_drop, has_dir_change])

            if signal_count >= self.min_signals and has_overlap:
                # Overlap MUST be one of the signals (can't have accident without proximity)
                event = AccidentEvent(
                    vehicle_ids=[tid1, tid2],
                    frame_number=self.frame_count,
                    timestamp=time.time(),
                    bounding_boxes=[box1, box2],
                    class_names=[cls1, cls2],
                    speeds_before=[prev_speed1, prev_speed2],
                    overlap_iou=iou,
                    direction_changes=[dir_change1, dir_change2],
                )
                accidents.append(event)
                self._recent_accidents[pair_key] = self.frame_count
                self._last_global_accident_frame = self.frame_count
                print(f"\n{event}\n")

        # Update previous speeds for next frame
        for (tid, *_, cls) in tracked_vehicles:
            self._prev_speeds[tid] = tracker.get_speed(tid)

        return accidents


# ── Quick test ──────────────────────────────────
if __name__ == "__main__":
    # Simulate an accident scenario
    print("[TEST] Testing AccidentDetector with synthetic data...")

    from tracking.tracker import VehicleTracker
    import numpy as np

    detector = AccidentDetector()

    # Create mock tracked_vehicles — two cars overlapping with speed drop
    mock_vehicles = [
        (1, 100, 100, 200, 200, "car"),
        (2, 150, 120, 250, 220, "car"),  # Overlapping with car 1
    ]

    class MockTracker:
        def get_speed(self, tid):
            return {1: 5.0, 2: 3.0}.get(tid, 0)  # Low speed after "crash"

        def get_direction_change(self, tid):
            return {1: 120.0, 2: 95.0}.get(tid, 0)  # Abnormal direction changes

    detector._prev_speeds = {1: 150.0, 2: 120.0}  # High speeds before "crash"

    accidents = detector.detect(mock_vehicles, MockTracker())

    if accidents:
        print(f"\n[PASS] Test passed! Detected {len(accidents)} accident(s)")
        for a in accidents:
            print(f"   {a}")
    else:
        print("[FAIL] Test failed -- no accident detected")
