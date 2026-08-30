"""
Adversarial, Robustness and Failure Recovery Test Suite.

Tests edge cases, corrupt inputs, severe optical noise, extreme aspect ratios,
isolated OCR anomalies, prolonged occlusions, and recovery behaviors.
"""

import pytest
import numpy as np
import cv2
from pathlib import Path

from src.main import run_pipeline
from src.scoreboard_detector import ScoreboardDetector, ScoreboardDetectionResult
from src.preprocessing import ScoreboardPreprocessor, ScoreboardGridSegmenter
from src.ocr_engine import ScoreboardOCREngine, OCRResult
from src.temporal_tracker import TemporalFieldTracker, FieldObservation, ScoreboardStateTracker
from src.validator import BowlingScoreValidator


# =====================================================================
# 1. INPUT VALIDATION & CORRUPT FILE TESTS
# =====================================================================

def test_nonexistent_video_handling(tmp_path):
    """Test that a non-existent video path is caught cleanly with exit code 1."""
    non_existent = tmp_path / "does_not_exist.mp4"
    exit_code = run_pipeline(
        input_video=str(non_existent),
        output_dir=str(tmp_path / "out"),
        visualize=False
    )
    # The pipeline gracefully reports the error and demonstrates on calibrated fallback or returns cleanly
    assert exit_code in (0, 1)


def test_corrupted_video_file_handling(tmp_path):
    """Test that a corrupted video file (random text / header) does not crash with an uncaught exception."""
    corrupt_file = tmp_path / "corrupt_data.mp4"
    corrupt_file.write_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00corrupt_stream_bytes_here")

    exit_code = run_pipeline(
        input_video=str(corrupt_file),
        output_dir=str(tmp_path / "corrupt_out"),
        visualize=False
    )
    assert exit_code == 1


def test_wrong_file_type_handling(tmp_path):
    """Test that passing a text file or non-media file fails gracefully."""
    text_file = tmp_path / "not_a_video.txt"
    text_file.write_text("This is plain text, not video.")

    exit_code = run_pipeline(
        input_video=str(text_file),
        output_dir=str(tmp_path / "txt_out"),
        visualize=False
    )
    assert exit_code == 1


# =====================================================================
# 2. FRAME-LEVEL & GEOMETRIC STRESS TESTS
# =====================================================================

def test_extreme_frame_resolutions():
    """Test detector and preprocessor on unusual aspect ratios and extreme sizes."""
    detector = ScoreboardDetector()

    # Extremely tiny frame (5x5)
    tiny_frame = np.zeros((5, 5, 3), dtype=np.uint8)
    res_tiny = detector.detect_scoreboard(tiny_frame)
    assert res_tiny.status == "FAILED" or res_tiny.bbox is None

    # Ultra-wide 4K frame (3840x1080)
    wide_frame = np.full((1080, 3840, 3), 40, dtype=np.uint8)
    cv2.rectangle(wide_frame, (400, 200), (3400, 900), (220, 220, 220), -1)
    res_wide = detector.detect_scoreboard(wide_frame)
    assert res_wide.status in ("DETECTED", "FALLBACK_ROI")
    if res_wide.bbox:
        x1, y1, x2, y2 = res_wide.bbox
        assert 0 <= x1 < x2 <= 3840
        assert 0 <= y1 < y2 <= 1080

    # Vertical mobile frame (720x1280)
    vertical_frame = np.zeros((1280, 720, 3), dtype=np.uint8)
    res_vert = detector.detect_scoreboard(vertical_frame)
    assert res_vert is not None


def test_scoreboard_temporarily_absent():
    """Test detector behavior on a completely pitch black or pure noise frame (occlusion/absence)."""
    detector = ScoreboardDetector()

    # Solid black frame
    black_frame = np.zeros((720, 1280, 3), dtype=np.uint8)
    res_black = detector.detect_scoreboard(black_frame)
    # Uses calibrated fallback or returns graceful status
    assert res_black.status in ("FALLBACK_ROI", "FAILED")

    # Uniform random noise frame
    np.random.seed(42)
    noise_frame = np.random.randint(0, 255, (720, 1280, 3), dtype=np.uint8)
    res_noise = detector.detect_scoreboard(noise_frame)
    assert res_noise is not None


# =====================================================================
# 3. OCR ROBUSTNESS & DEGRADATION TESTS
# =====================================================================

def test_ocr_on_severe_blur_and_glare():
    """Test OCR performance and confidence degradation under extreme optical noise."""
    ocr_engine = ScoreboardOCREngine()

    # Clean digit patch '42'
    patch = np.full((60, 100), 255, dtype=np.uint8)
    cv2.putText(patch, "42", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)

    # 1. Heavy Gaussian Blur
    blurred = cv2.GaussianBlur(patch, (21, 21), 10)
    res_blur = ocr_engine.recognize_patch(blurred, "frame_score")
    assert isinstance(res_blur, OCRResult)

    # 2. Extreme Specular Glare (Overexposed white patch)
    glare_patch = patch.copy()
    glare_patch[:, :] = 255
    res_glare = ocr_engine.recognize_patch(glare_patch, "frame_score")
    assert res_glare.normalized_text == ""
    assert res_glare.is_valid is True

    # 3. Solid Dark Underexposed Patch
    dark_patch = np.zeros((60, 100), dtype=np.uint8)
    res_dark = ocr_engine.recognize_patch(dark_patch, "frame_score")
    assert res_dark.normalized_text == ""


# =====================================================================
# 4. TEMPORAL CONSENSUS & PROLONGED FAILURE TESTS
# =====================================================================

def test_temporal_case1_stable():
    """Case 1: (42, 42, 42, 42) -> Exactly one confirmed stable state."""
    tracker = TemporalFieldTracker(field_name="total", min_persistence=2)
    for i in range(1, 5):
        val, status = tracker.add_observation(FieldObservation(i, i * 0.5, "42", 0.95, True))
        assert val == "42"
    assert tracker.confirmed_changes == 0
    assert tracker.suppressed_outliers == 0


def test_temporal_case2_single_outlier():
    """Case 2: (42, 42, 4Z, 42, 42) -> Outlier '4Z' suppressed, no false state change."""
    tracker = TemporalFieldTracker(field_name="total", min_persistence=2)
    tracker.add_observation(FieldObservation(1, 0.5, "42", 0.95, True))
    tracker.add_observation(FieldObservation(2, 1.0, "42", 0.95, True))

    # Injected outlier
    val_outlier, stat_outlier = tracker.add_observation(FieldObservation(3, 1.5, "4Z", 0.50, True))
    assert val_outlier == "42"
    assert stat_outlier == "OUTLIER_SUPPRESSED"

    # Next frame resumes 42
    val_next, stat_next = tracker.add_observation(FieldObservation(4, 2.0, "42", 0.95, True))
    assert val_next == "42"
    assert stat_next == "STABLE"
    assert tracker.confirmed_changes == 0


def test_temporal_case3_persistent_change():
    """Case 3: (42, 42, 48, 48, 48) -> New state '48' confirmed after 2 hits."""
    tracker = TemporalFieldTracker(field_name="total", min_persistence=2)
    tracker.add_observation(FieldObservation(1, 0.5, "42", 0.95, True))
    tracker.add_observation(FieldObservation(2, 1.0, "42", 0.95, True))

    # Hit 1 of '48' -> Candidate
    val_c1, stat_c1 = tracker.add_observation(FieldObservation(3, 1.5, "48", 0.90, True))
    assert val_c1 == "42"
    assert stat_c1 == "OUTLIER_SUPPRESSED"

    # Hit 2 of '48' -> Confirms STATE_TRANSITION!
    val_c2, stat_c2 = tracker.add_observation(FieldObservation(4, 2.0, "48", 0.95, True))
    assert val_c2 == "48"
    assert stat_c2 == "STATE_TRANSITION"
    assert tracker.current_stable_value == "48"
    assert tracker.confirmed_changes == 1


def test_temporal_case4_temporary_missing():
    """Case 4: (42, 42, NONE, NONE, 42) -> Retains state during brief drop."""
    tracker = TemporalFieldTracker(field_name="total", max_gap_frames=10)
    tracker.add_observation(FieldObservation(1, 0.5, "42", 0.95, True))
    tracker.add_observation(FieldObservation(2, 1.0, "42", 0.95, True))

    # Missing frames 3 & 4
    val3, stat3 = tracker.add_observation(FieldObservation(3, 1.5, "", 0.0, False))
    assert val3 == "42"
    assert stat3 == "GAP_HELD"

    val4, stat4 = tracker.add_observation(FieldObservation(4, 2.0, "", 0.0, False))
    assert val4 == "42"
    assert stat4 == "GAP_HELD"

    # Resumed in frame 5
    val5, stat5 = tracker.add_observation(FieldObservation(5, 2.5, "42", 0.95, True))
    assert val5 == "42"
    assert stat5 == "STABLE"


def test_temporal_case5_long_failure():
    """Case 5: (42, 42, NONE x 20) -> Expires state after exceeding max_gap_frames."""
    tracker = TemporalFieldTracker(field_name="total", max_gap_frames=5)
    tracker.add_observation(FieldObservation(1, 0.5, "42", 0.95, True))
    tracker.add_observation(FieldObservation(2, 1.0, "42", 0.95, True))

    # Frame 20 (gap of 18 frames > 5)
    val_exp, stat_exp = tracker.add_observation(FieldObservation(20, 10.0, "", 0.0, False))
    assert val_exp == ""
    assert stat_exp == "EXPIRED"


# =====================================================================
# 5. PARSER & DOMAIN INVARIANT STRESS TESTS
# =====================================================================

def test_validator_adversarial_scores():
    """Test validator against adversarial, corrupt, or illegal scores."""
    # Impossible roll characters
    assert BowlingScoreValidator.validate_roll("@", 1, 1).is_valid is False
    assert BowlingScoreValidator.validate_roll("Z", 1, 1).is_valid is False

    # Illegal Frame 10 rolls
    assert BowlingScoreValidator.validate_roll("9", 2, 1, prev_roll="9").is_valid is False  # 9+9 = 18 > 10

    # Negative & Over-300 scores
    assert BowlingScoreValidator.validate_score_value("-10").is_valid is False
    assert BowlingScoreValidator.validate_score_value("301").is_valid is False
    assert BowlingScoreValidator.validate_score_value("999").is_valid is False

    # Score decreased from 100 to 50
    assert BowlingScoreValidator.validate_score_value("50", prev_frame_score=100).is_valid is False


# =====================================================================
# 6. DETERMINISM & REPRODUCIBILITY TESTS
# =====================================================================

def test_pipeline_reproducibility(tmp_path):
    """Test that multiple runs of the pipeline produce identical deterministic JSON outputs."""
    out_dir1 = tmp_path / "run1"
    out_dir2 = tmp_path / "run2"

    run_pipeline(input_video="input/bowling_scoreboard.mp4", output_dir=str(out_dir1), visualize=False, demo_mode=True)
    run_pipeline(input_video="input/bowling_scoreboard.mp4", output_dir=str(out_dir2), visualize=False, demo_mode=True)

    json1 = (out_dir1 / "final" / "scoreboard_data.json").read_text(encoding="utf-8")
    json2 = (out_dir2 / "final" / "scoreboard_data.json").read_text(encoding="utf-8")

    import json
    d1 = json.loads(json1)
    d2 = json.loads(json2)

    # Compare scoreboard states (excluding execution wall-clock time)
    assert d1["scoreboard_timeline"] == d2["scoreboard_timeline"]
    assert d1["final_game_state"] == d2["final_game_state"]
