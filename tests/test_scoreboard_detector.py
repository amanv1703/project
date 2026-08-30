"""
Unit and integration tests for ScoreboardDetector module.
"""

import pytest
import numpy as np
import cv2

from src.scoreboard_detector import ScoreboardDetector, ScoreboardDetectionResult, detect_scoreboard, extract_scoreboard
from src.config import ScoreboardConfig


@pytest.fixture
def detector():
    return ScoreboardDetector()


@pytest.fixture
def synthetic_frame():
    """Create a realistic 1280x720 frame containing a high-contrast scoreboard rectangle."""
    frame = np.full((720, 1280, 3), 40, dtype=np.uint8)  # dark background

    # Draw scoreboard panel at (120, 80) to (1160, 640)
    x1, y1, x2, y2 = 120, 80, 1160, 640
    cv2.rectangle(frame, (x1, y1), (x2, y2), (220, 220, 220), -1)  # bright panel
    cv2.rectangle(frame, (x1, y1), (x2, y2), (10, 10, 10), 4)      # dark border

    # Add interior grid lines & text-like shapes
    for i in range(1, 11):
        gx = x1 + i * ((x2 - x1) // 11)
        cv2.line(frame, (gx, y1), (gx, y2), (50, 50, 50), 2)

    return frame


def test_empty_and_none_frame(detector):
    """Test handling of None and empty numpy array inputs."""
    res_none = detector.detect_scoreboard(None)
    assert res_none.status == "FAILED"
    assert res_none.bbox is None
    assert res_none.crop is None
    assert res_none.confidence == 0.0

    empty_frame = np.zeros((0, 0, 3), dtype=np.uint8)
    res_empty = detector.detect_scoreboard(empty_frame)
    assert res_empty.status == "FAILED"
    assert res_empty.bbox is None


def test_valid_frame_detection(detector, synthetic_frame):
    """Test successful detection on a valid synthetic frame."""
    result = detector.detect_scoreboard(synthetic_frame)

    assert result.status in ["DETECTED", "FALLBACK_ROI"]
    assert result.bbox is not None
    assert result.crop is not None
    assert result.confidence > 0.0

    x1, y1, x2, y2 = result.bbox
    assert 0 <= x1 < x2 <= 1280
    assert 0 <= y1 < y2 <= 720

    # Verify crop dimensions match bbox
    crop_h, crop_w = result.crop.shape[:2]
    assert crop_w == (x2 - x1)
    assert crop_h == (y2 - y1)


def test_bbox_validation(detector):
    """Test validation constraints on candidate bounding boxes."""
    frame_shape = (720, 1280, 3)

    # Valid bbox
    valid_bbox = (150, 100, 1100, 600)
    is_valid, reason, conf = detector.validate_bbox(valid_bbox, frame_shape)
    assert is_valid is True
    assert conf > 0.5

    # Out of bounds
    invalid_bounds = (-10, 50, 1300, 750)
    is_valid, reason, _ = detector.validate_bbox(invalid_bounds, frame_shape)
    assert is_valid is False
    assert "out of bounds" in reason.lower()

    # Too small
    small_bbox = (100, 100, 150, 130)
    is_valid, reason, _ = detector.validate_bbox(small_bbox, frame_shape)
    assert is_valid is False
    assert "too small" in reason.lower()

    # Inverted coordinates
    inverted_bbox = (500, 400, 200, 100)
    is_valid, _, _ = detector.validate_bbox(inverted_bbox, frame_shape)
    assert is_valid is False


def test_temporal_smoothing(detector):
    """Test that temporal smoothing produces stable bounding box coordinates without sudden jumps."""
    detector.reset_tracker()
    frame_shape = (720, 1280, 3)

    # Initial frame
    bbox1 = (100, 100, 900, 500)
    smoothed1, is_stable1 = detector.apply_temporal_smoothing(bbox1, frame_shape)
    assert smoothed1 == bbox1
    assert is_stable1 is True

    # Slight jitter in frame 2 (+4 pixels)
    bbox2 = (104, 102, 904, 502)
    smoothed2, is_stable2 = detector.apply_temporal_smoothing(bbox2, frame_shape)
    assert is_stable2 is True
    # Smoothed coordinates should be between bbox1 and bbox2
    assert bbox1[0] <= smoothed2[0] <= bbox2[0]

    # Extreme single-frame outlier jump (+200 pixels) -> Should be rejected and keep previous stable bbox
    bbox_outlier = (300, 300, 1100, 700)
    smoothed3, is_stable3 = detector.apply_temporal_smoothing(bbox_outlier, frame_shape)
    assert is_stable3 is False
    assert smoothed3 == smoothed2  # Retained previous stable bbox


def test_extract_scoreboard(synthetic_frame):
    """Test extract_scoreboard standalone function."""
    bbox = (200, 150, 800, 450)
    crop = extract_scoreboard(synthetic_frame, bbox)

    assert crop is not None
    assert crop.shape == (300, 600, 3)


def test_draw_detection(detector, synthetic_frame):
    """Test debug drawing overlay function."""
    result = detector.detect_scoreboard(synthetic_frame)
    annotated = detector.draw_detection(synthetic_frame, result)

    assert annotated is not None
    assert annotated.shape == synthetic_frame.shape
    # Frame should be modified with drawn rectangle and text
    assert not np.array_equal(annotated, synthetic_frame)
