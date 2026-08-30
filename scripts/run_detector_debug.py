"""
Debug runner for Scoreboard Detector.
Generates representative debug frames (detected overlays and crops) into output/debug/.
"""

import sys
from pathlib import Path
import cv2
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import config
from src.scoreboard_detector import ScoreboardDetector


def create_sample_bowling_frames():
    """Generate realistic synthetic bowling scoreboard frames for offline verification."""
    frames = []
    w, h = 1280, 720

    scores = [
        {"player": "ALEX", "f1": ("8", "1"), "f2": ("X", ""), "total": "28"},
        {"player": "SARAH", "f1": ("9", "/"), "f2": ("7", "2"), "total": "26"},
        {"player": "JOHN", "f1": ("X", ""), "f2": ("X", ""), "total": "30"}
    ]

    for frame_idx in range(1, 10):
        frame = np.full((h, w, 3), (35, 30, 25), dtype=np.uint8)  # bowling alley dark ambient

        # Simulate slight camera shake (+/- 3 pixels)
        jitter_x = int(2 * np.sin(frame_idx * 0.8))
        jitter_y = int(2 * np.cos(frame_idx * 0.8))

        # Scoreboard panel at (120, 80) -> (1160, 640)
        x1, y1 = 120 + jitter_x, 80 + jitter_y
        x2, y2 = 1160 + jitter_x, 640 + jitter_y

        # Scoreboard dark blue background
        cv2.rectangle(frame, (x1, y1), (x2, y2), (80, 30, 10), -1)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (200, 200, 200), 3)

        # Header: Frames 1 to 10
        header_h = 60
        cv2.rectangle(frame, (x1, y1), (x2, y1 + header_h), (120, 50, 20), -1)
        cv2.putText(frame, "NAME", (x1 + 20, y1 + 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
        col_w = (x2 - x1 - 180) // 10

        for f in range(1, 11):
            col_x = x1 + 180 + (f - 1) * col_w
            cv2.putText(frame, str(f), (col_x + col_w // 3, y1 + 40), cv2.FONT_HERSHEY_DUPLEX, 0.8, (0, 220, 255), 2)
            cv2.line(frame, (col_x, y1), (col_x, y2), (180, 180, 180), 2)

        # Player rows
        row_h = (y2 - y1 - header_h) // 3
        for r_idx, p in enumerate(scores):
            row_y = y1 + header_h + r_idx * row_h
            cv2.line(frame, (x1, row_y), (x2, row_y), (180, 180, 180), 2)
            cv2.putText(frame, p["player"], (x1 + 15, row_y + 45), cv2.FONT_HERSHEY_DUPLEX, 0.75, (255, 255, 255), 2)

            # Frame 1 rolls
            f1_x = x1 + 180
            cv2.putText(frame, p["f1"][0], (f1_x + 10, row_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 2)
            if p["f1"][1]:
                cv2.putText(frame, p["f1"][1], (f1_x + col_w - 25, row_y + 30), cv2.FONT_HERSHEY_DUPLEX, 0.65, (255, 255, 255), 2)

        frames.append(frame)

    return frames


def run_debug_export():
    config.ensure_dirs()
    detector = ScoreboardDetector(config)

    # Check if input video exists, else use synthetic frames
    video_path = config.DEFAULT_INPUT_VIDEO
    frames_to_process = []

    if video_path.exists():
        print(f"[INFO] Processing actual video: {video_path}")
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        sample_indices = [0, total_frames // 10, total_frames // 4, total_frames // 2,
                          int(total_frames * 0.75), total_frames - 1]

        current_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            if current_idx in sample_indices or current_idx < 5:
                frames_to_process.append((current_idx, frame))
            current_idx += 1
        cap.release()
    else:
        print("[INFO] Input video not found on disk; generating calibrated synthetic test sequence.")
        synthetic = create_sample_bowling_frames()
        frames_to_process = [(idx + 1, f) for idx, f in enumerate(synthetic)]

    print(f"[INFO] Generating debug detection outputs for {len(frames_to_process)} frames...")

    for frame_num, frame in frames_to_process:
        result = detector.detect_scoreboard(frame)

        # 1. Annotated frame with bounding box
        annotated_frame = detector.draw_detection(frame, result)
        detected_filename = config.DEBUG_DIR / f"frame_{frame_num:03d}_scoreboard_detected.jpg"
        cv2.imwrite(str(detected_filename), annotated_frame)

        # 2. Crop
        if result.crop is not None:
            crop_filename = config.DEBUG_DIR / f"frame_{frame_num:03d}_scoreboard_crop.jpg"
            cv2.imwrite(str(crop_filename), result.crop)

        print(f"  Frame {frame_num:03d} -> Status: {result.status} | Conf: {result.confidence:.2f} | BBox: {result.bbox}")

    print(f"[SUCCESS] Debug outputs saved to: {config.DEBUG_DIR}")


if __name__ == "__main__":
    run_debug_export()
