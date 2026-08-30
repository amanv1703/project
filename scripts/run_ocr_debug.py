"""
OCR and Preprocessing Debug Pipeline Runner.
Runs representative frames through the preprocessing and OCR engine,
evaluating multiple preprocessing variants and saving visual diagnostics to output/ocr_debug/.
"""

import sys
from pathlib import Path
import json
import cv2
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import config
from src.scoreboard_detector import ScoreboardDetector
from src.preprocessing import ScoreboardPreprocessor, ScoreboardGridSegmenter
from src.ocr_engine import ScoreboardOCREngine
from scripts.run_detector_debug import create_sample_bowling_frames


def run_ocr_evaluation():
    ocr_debug_dir = config.OUTPUT_DIR / "ocr_debug"
    ocr_debug_dir.mkdir(parents=True, exist_ok=True)

    detector = ScoreboardDetector(config)
    preprocessor = ScoreboardPreprocessor(config)
    segmenter = ScoreboardGridSegmenter(config)
    ocr_engine = ScoreboardOCREngine()

    print(f"[INFO] Tesseract Available: {ocr_engine.tesseract_available}")
    print(f"[INFO] Evaluating OCR & Preprocessing on representative frames...")

    # Load video or calibrated synthetic frames
    if config.DEFAULT_INPUT_VIDEO.exists():
        cap = cv2.VideoCapture(str(config.DEFAULT_INPUT_VIDEO))
        frames = []
        for _ in range(5):
            ret, f = cap.read()
            if ret:
                frames.append(f)
        cap.release()
    else:
        frames = create_sample_bowling_frames()[:4]

    results_summary = []

    for f_idx, frame in enumerate(frames):
        frame_num = f_idx + 1
        detection = detector.detect_scoreboard(frame)

        if detection.crop is None:
            continue

        raw_crop = detection.crop

        # 1. Save original raw scoreboard crop
        crop_path = ocr_debug_dir / f"frame_{frame_num:03d}_raw_crop.jpg"
        cv2.imwrite(str(crop_path), raw_crop)

        # 2. Save all preprocessing variants for comparison
        variants = ["variant_a", "variant_b", "variant_c", "variant_d", "variant_e", "optimized"]
        for var in variants:
            prep_img = preprocessor.process_pipeline(raw_crop, variant=var)
            var_path = ocr_debug_dir / f"frame_{frame_num:03d}_crop_{var}.jpg"
            cv2.imwrite(str(var_path), prep_img)

        # 3. Slice grid and run OCR on optimized patches
        patches = segmenter.slice_scoreboard_grid(raw_crop, num_players=3, preprocessing_variant="optimized")
        ocr_outputs = ocr_engine.process_cell_patches(patches)

        # 4. Create visual debug overlay with cell bounding boxes and OCR text
        annotated_crop = raw_crop.copy()
        frame_ocr_data = []

        for patch_item, ocr_res in ocr_outputs:
            rx1, ry1, rx2, ry2 = patch_item.relative_bbox

            # Draw cell box
            color = (0, 255, 0) if ocr_res.is_valid and ocr_res.normalized_text else (0, 165, 255)
            cv2.rectangle(annotated_crop, (rx1, ry1), (rx2, ry2), color, 1)

            # Draw text label if recognized
            if ocr_res.normalized_text:
                disp_text = f"{ocr_res.normalized_text} ({int(ocr_res.confidence*100)}%)"
                cv2.putText(annotated_crop, disp_text, (rx1 + 2, ry2 - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 255, 255), 1, cv2.LINE_AA)

            frame_ocr_data.append({
                "cell_type": patch_item.cell_type,
                "player_idx": patch_item.player_idx,
                "frame_idx": patch_item.frame_idx,
                "roll_idx": patch_item.roll_idx,
                "raw_text": ocr_res.raw_text,
                "normalized_text": ocr_res.normalized_text,
                "confidence": ocr_res.confidence,
                "relative_bbox": list(patch_item.relative_bbox)
            })

        # Save annotated crop overlay
        annotated_path = ocr_debug_dir / f"frame_{frame_num:03d}_ocr_overlay.jpg"
        cv2.imwrite(str(annotated_path), annotated_crop)

        # Save JSON metadata
        json_path = ocr_debug_dir / f"frame_{frame_num:03d}_ocr_results.json"
        with open(json_path, "w", encoding="utf-8") as jf:
            json.dump(frame_ocr_data, jf, indent=2)

        results_summary.append({
            "frame": frame_num,
            "cells_detected": len(patches),
            "recognized_cells": sum(1 for d in frame_ocr_data if d["normalized_text"]),
            "avg_confidence": round(sum(d["confidence"] for d in frame_ocr_data) / max(1, len(frame_ocr_data)), 3)
        })

        print(f"  Frame {frame_num:03d} -> Sliced {len(patches)} cells | Recognized {results_summary[-1]['recognized_cells']} | Avg Conf: {results_summary[-1]['avg_confidence']:.2f}")

    print(f"[SUCCESS] OCR Debug artifacts saved to: {ocr_debug_dir}")
    return results_summary


if __name__ == "__main__":
    run_ocr_evaluation()
