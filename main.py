"""
AURA - Automated Urban Road Accident Detection System
Main pipeline: Camera -> Detection -> Tracking -> Accident -> Risk -> Alert

Usage:
    python main.py                                  # Default video file
    python main.py --source data/test_video.mp4     # Specific video
    python main.py --source 0                       # Webcam
    python main.py --no-display                     # Headless mode
    python main.py --save-output                    # Save annotated video
"""

import sys
import os
import argparse
import time

import cv2
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from detection.detector import VehicleDetector
from tracking.tracker import VehicleTracker
from accident.accident_detector import AccidentDetector
from risk.feature_extractor import extract_features
from risk.predictor import RiskPredictor
from alert.alert_system import AlertSystem
from utils.visualization import (
    draw_detections, draw_tracks,
    draw_accident_alert, draw_dashboard,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="AURA - Accident Detection & Risk Prediction System"
    )
    parser.add_argument(
        "--source", type=str, default=None,
        help="Video source: path to file, or '0' for webcam"
    )
    parser.add_argument(
        "--model", type=str, default=config.YOLO_MODEL,
        help=f"YOLO model to use (default: {config.YOLO_MODEL})"
    )
    parser.add_argument(
        "--confidence", type=float, default=config.DETECTION_CONFIDENCE,
        help=f"Detection confidence threshold (default: {config.DETECTION_CONFIDENCE})"
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Run without display window (headless mode)"
    )
    parser.add_argument(
        "--save-output", action="store_true",
        help="Save annotated video to output directory"
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  AURA - Automated Urban Road Accident Detection")
    print("  Pipeline: Camera -> Detection -> Tracking -> Accident -> Risk -> Alert")
    print("=" * 60)

    # ── Determine video source ──
    source = args.source
    if source is None:
        source = config.DEFAULT_VIDEO_SOURCE
    if source == "0" or source == "webcam":
        source = 0
        print(f"\n[MAIN] Source: Webcam")
    else:
        print(f"\n[MAIN] Source: {source}")
        if not os.path.exists(source):
            print(f"[MAIN] [ERROR] Video file not found: {source}")
            print("[MAIN] Download a test video or use --source 0 for webcam")
            sys.exit(1)

    # ── Initialize all modules ──
    print("\n--- Initializing Modules ---")
    detector = VehicleDetector(model_name=args.model, confidence=args.confidence)
    tracker = VehicleTracker()
    accident_detector = AccidentDetector()
    risk_predictor = RiskPredictor()
    alert_system = AlertSystem()

    # ── Open video ──
    print(f"\n--- Opening Video Source ---")
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[MAIN] [ERROR] Could not open video source: {source}")
        sys.exit(1)

    frame_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"  Resolution: {frame_w}x{frame_h}")
    print(f"  FPS: {video_fps:.1f}")
    if total_frames > 0:
        print(f"  Total frames: {total_frames}")
        print(f"  Duration: {total_frames/video_fps:.1f}s")

    # ── Setup output video writer ──
    writer = None
    if args.save_output:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        out_path = os.path.join(config.OUTPUT_DIR, "aura_output.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, video_fps, (frame_w, frame_h))
        print(f"  Saving output to: {out_path}")

    # ── Main loop ──
    print(f"\n{'=' * 60}")
    print("  AURA is running! Press 'q' to quit, 's' to screenshot")
    print(f"{'=' * 60}\n")

    frame_count = 0
    total_accidents = 0
    fps_timer = time.time()
    fps = 0.0
    current_alert = None
    alert_display_frames = 0

    try:
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                if isinstance(source, int):
                    continue  # webcam might skip frames
                print("\n[MAIN] End of video reached.")
                break

            frame_count += 1

            # ── Step 1: Detect vehicles ──
            detections = detector.detect(frame)

            # ── Step 2: Track vehicles ──
            tracks = tracker.update(detections, frame)

            # ── Step 3: Check for accidents ──
            accidents = accident_detector.detect(tracks, tracker)

            # ── Step 4 & 5: Risk prediction + Alert ──
            for accident in accidents:
                features = extract_features(accident, tracker)
                severity, confidence = risk_predictor.predict(features)

                # Send alert
                alert_system.send_alert(accident, severity, confidence)

                total_accidents += 1
                current_alert = f"{severity} ({confidence:.0%})"
                alert_display_frames = int(video_fps * 3)  # Show for 3 seconds

            # ── Visualization ──
            if not args.no_display or writer:
                # Draw detection boxes
                draw_detections(frame, detections)

                # Draw tracking info
                draw_tracks(frame, tracks, tracker)

                # Draw accident alert overlay
                if alert_display_frames > 0 and accidents:
                    draw_accident_alert(frame, accidents[-1], severity)
                    alert_display_frames -= 1
                elif alert_display_frames <= 0:
                    current_alert = None

                # Calculate FPS
                elapsed = time.time() - fps_timer
                if elapsed > 0.5:
                    fps = frame_count / elapsed if elapsed > 0 else 0
                    # Reset periodically
                    if elapsed > 2.0:
                        fps_timer = time.time()
                        frame_count_for_fps = 0

                # Draw dashboard HUD
                draw_dashboard(frame, {
                    "vehicle_count": len(detections),
                    "active_tracks": len(tracks),
                    "fps": fps,
                    "accidents_total": total_accidents,
                    "current_alert": current_alert,
                })

                # Progress indicator
                if total_frames > 0 and frame_count % 30 == 0:
                    progress = frame_count / total_frames * 100
                    print(
                        f"\r  [{'#' * int(progress / 5)}{'-' * (20 - int(progress / 5))}] "
                        f"{progress:.0f}% | Frame {frame_count}/{total_frames} | "
                        f"Vehicles: {len(tracks)} | FPS: {fps:.1f} | "
                        f"Accidents: {total_accidents}",
                        end="", flush=True,
                    )

            # ── Display ──
            if not args.no_display:
                # Resize for display if needed
                display_frame = frame
                if frame_w > config.DISPLAY_WIDTH or frame_h > config.DISPLAY_HEIGHT:
                    scale = min(
                        config.DISPLAY_WIDTH / frame_w,
                        config.DISPLAY_HEIGHT / frame_h
                    )
                    new_w = int(frame_w * scale)
                    new_h = int(frame_h * scale)
                    display_frame = cv2.resize(frame, (new_w, new_h))

                cv2.imshow("AURA - Accident Detection System", display_frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n\n[MAIN] User quit.")
                    break
                elif key == ord('s'):
                    screenshot_path = os.path.join(
                        config.OUTPUT_DIR if os.path.exists(config.OUTPUT_DIR) else ".",
                        f"aura_screenshot_{frame_count}.png"
                    )
                    os.makedirs(os.path.dirname(screenshot_path), exist_ok=True)
                    cv2.imwrite(screenshot_path, frame)
                    print(f"\n[MAIN] Screenshot saved: {screenshot_path}")

            # ── Save output ──
            if writer:
                writer.write(frame)

    except KeyboardInterrupt:
        print("\n\n[MAIN] Interrupted by user.")

    finally:
        # ── Cleanup ──
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

        # ── Summary ──
        print(f"\n{'=' * 60}")
        print("  AURA Session Summary")
        print(f"{'=' * 60}")
        print(f"  Total frames processed : {frame_count}")
        print(f"  Total accidents detected: {total_accidents}")
        duration = frame_count / max(video_fps, 1)
        print(f"  Video duration processed: {duration:.1f}s")
        avg_fps = frame_count / max(time.time() - fps_timer, 0.001)
        print(f"  Average processing FPS  : {avg_fps:.1f}")
        print(f"{'=' * 60}")


if __name__ == "__main__":
    main()
