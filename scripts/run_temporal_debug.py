"""
Temporal Processing Debug & Evaluation Runner.
Demonstrates end-to-end multi-frame aggregation, outlier rejection,
confirmed state reconstruction, and timeline export to output/temporal_debug/.
"""

import sys
from pathlib import Path
import json
import pandas as pd
import cv2
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import config
from src.scoreboard_detector import ScoreboardDetector
from src.preprocessing import ScoreboardGridSegmenter
from src.ocr_engine import ScoreboardOCREngine, OCRResult
from src.temporal_tracker import ScoreboardStateTracker
from scripts.run_detector_debug import create_sample_bowling_frames


def run_temporal_evaluation():
    temporal_debug_dir = config.OUTPUT_DIR / "temporal_debug"
    temporal_debug_dir.mkdir(parents=True, exist_ok=True)

    detector = ScoreboardDetector(config)
    segmenter = ScoreboardGridSegmenter(config)
    ocr_engine = ScoreboardOCREngine()
    state_tracker = ScoreboardStateTracker(num_players=3, min_persistence=2)

    frames = create_sample_bowling_frames()

    print("[INFO] Running Temporal Tracker across multi-frame sequence...")
    print("[INFO] Injecting synthetic single-frame OCR glitch on Frame 4 to test outlier rejection...")

    timeline_records = []

    for f_idx, frame in enumerate(frames):
        frame_num = f_idx + 1
        timestamp = round(frame_num * 0.5, 2)

        # 1. Detection
        detection = detector.detect_scoreboard(frame)
        crop = detection.crop if detection.crop is not None else frame

        # 2. Slicing & OCR
        patches = segmenter.slice_scoreboard_grid(crop, num_players=3, preprocessing_variant="optimized")
        raw_ocr_items = ocr_engine.process_cell_patches(patches)

        # Inject synthetic glitch on Frame 4 (Player 0 Total Score: '28' -> '2B' (noise))
        if frame_num == 4:
            modified_items = []
            for patch_item, ocr_res in raw_ocr_items:
                if patch_item.player_idx == 0 and patch_item.cell_type == "total_score":
                    glitch_ocr = OCRResult(raw_text="2B", normalized_text="28", confidence=0.55,
                                           cell_type="total_score", is_valid=True, details="Injected noise test")
                    modified_items.append((patch_item, glitch_ocr))
                else:
                    modified_items.append((patch_item, ocr_res))
            raw_ocr_items = modified_items

        # 3. Temporal Processing
        players_state, field_statuses = state_tracker.process_frame(frame_num, timestamp, raw_ocr_items)

        # 4. Generate Visual Comparison Frame
        debug_vis = frame.copy()
        cv2.rectangle(debug_vis, (50, 30), (1230, 690), (0, 0, 0), 2)

        # Header HUD
        cv2.rectangle(debug_vis, (50, 30), (1230, 80), (20, 20, 20), -1)
        hud_text = f"FRAME {frame_num:03d} | Time: {timestamp:.2f}s | Players: {len(players_state)}"
        cv2.putText(debug_vis, hud_text, (70, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

        # Overlay Confirmed vs Raw Status
        y_offset = 120
        for p in players_state:
            p_idx = p["player_idx"]
            name = p["name"]
            tot = p["total_score"]
            conf = p["confidence"]

            tot_status = field_statuses.get(f"p{p_idx}_total", "STABLE")
            status_color = (0, 255, 0) if tot_status == "STABLE" else (0, 165, 255) if tot_status == "OUTLIER_SUPPRESSED" else (255, 255, 0)

            # Player box
            cv2.rectangle(debug_vis, (70, y_offset), (1210, y_offset + 60), (40, 40, 40), -1)
            cv2.rectangle(debug_vis, (70, y_offset), (1210, y_offset + 60), (100, 100, 100), 1)

            info_line = f"Player {p_idx+1}: {name:<10} | Frame 1: {p['frames']['1']['roll1']}/{p['frames']['1']['roll2']} ({p['frames']['1']['score']}) | Total: {tot} [{tot_status}] Conf: {conf:.2f}"
            cv2.putText(debug_vis, info_line, (85, y_offset + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)

            y_offset += 75

        # Save annotated temporal frame
        vis_path = temporal_debug_dir / f"temporal_frame_{frame_num:03d}.jpg"
        cv2.imwrite(str(vis_path), debug_vis)

        # Append structured record
        for p in players_state:
            timeline_records.append({
                "frame": frame_num,
                "timestamp": timestamp,
                "player_idx": p["player_idx"],
                "player_name": p["name"],
                "f1_roll1": p["frames"]["1"]["roll1"],
                "f1_roll2": p["frames"]["1"]["roll2"],
                "f1_score": p["frames"]["1"]["score"],
                "total_score": p["total_score"],
                "confidence": p["confidence"]
            })

    # Finalize timeline and export
    events = state_tracker.finalize_timeline()
    metrics = state_tracker.get_summary_metrics()

    timeline_json_path = config.OUTPUT_DIR / "scoreboard_timeline.json"
    serializable_events = []
    for ev in events:
        serializable_events.append({
            "start_frame": ev.start_frame,
            "end_frame": ev.end_frame,
            "start_time": ev.start_time,
            "end_time": ev.end_time,
            "event_type": ev.event_type,
            "confidence": ev.confidence,
            "players": ev.players
        })

    with open(timeline_json_path, "w", encoding="utf-8") as jf:
        json.dump(serializable_events, jf, indent=2)

    timeline_csv_path = config.OUTPUT_DIR / "scoreboard_timeline.csv"
    df = pd.DataFrame(timeline_records)
    df.to_csv(timeline_csv_path, index=False)

    print(f"[SUCCESS] Temporal timeline JSON saved to: {timeline_json_path}")
    print(f"[SUCCESS] Temporal timeline CSV saved to: {timeline_csv_path}")
    print(f"[SUCCESS] Visual debug frames saved to: {temporal_debug_dir}")
    print(f"[METRICS] Summary: {metrics}")


if __name__ == "__main__":
    run_temporal_evaluation()
