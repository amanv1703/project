"""
Unit tests for TemporalFieldTracker and ScoreboardStateTracker.
"""

import pytest
from src.temporal_tracker import (
    TemporalFieldTracker,
    FieldObservation,
    ScoreboardStateTracker
)
from src.preprocessing import ScoreboardCellPatch
from src.ocr_engine import OCRResult


def test_stable_repeated_value():
    """Test that consistently repeated observations maintain a stable state."""
    tracker = TemporalFieldTracker(field_name="total_score", min_persistence=2)

    for i in range(1, 6):
        obs = FieldObservation(frame_idx=i, timestamp=i * 0.1, value="48", confidence=0.90, is_valid=True)
        val, status = tracker.add_observation(obs)
        assert val == "48"
        assert status == "STABLE"

    assert tracker.suppressed_outliers == 0
    assert tracker.confirmed_changes == 0


def test_isolated_outlier_suppression():
    """
    Test that an isolated single-frame OCR anomaly (48 -> 4B -> 48)
    is suppressed as OUTLIER_SUPPRESSED and does not corrupt stable state.
    """
    tracker = TemporalFieldTracker(field_name="total_score", min_persistence=2)

    # Frame 1 & 2: Stable 48
    tracker.add_observation(FieldObservation(1, 0.1, "48", 0.92, True))
    tracker.add_observation(FieldObservation(2, 0.2, "48", 0.94, True))

    # Frame 3: Transient OCR Glitch '4B'
    val3, status3 = tracker.add_observation(FieldObservation(3, 0.3, "4B", 0.60, True))
    assert val3 == "48"  # Retains stable 48!
    assert status3 == "OUTLIER_SUPPRESSED"
    assert tracker.suppressed_outliers == 1

    # Frame 4: Returns to 48
    val4, status4 = tracker.add_observation(FieldObservation(4, 0.4, "48", 0.91, True))
    assert val4 == "48"
    assert status4 == "STABLE"


def test_genuine_state_change():
    """
    Test that a genuine persistent state change (48 -> 56 -> 56)
    is confirmed after min_persistence (2 hits).
    """
    tracker = TemporalFieldTracker(field_name="total_score", min_persistence=2)

    # Frame 1 & 2: Initial stable 48
    tracker.add_observation(FieldObservation(1, 0.1, "48", 0.90, True))
    tracker.add_observation(FieldObservation(2, 0.2, "48", 0.90, True))

    # Frame 3: First occurrence of score update 56 -> Treated as candidate / outlier initially
    val3, status3 = tracker.add_observation(FieldObservation(3, 0.3, "56", 0.92, True))
    assert val3 == "48"
    assert status3 == "OUTLIER_SUPPRESSED"

    # Frame 4: Second consecutive occurrence of 56 -> Confirms genuine STATE_TRANSITION!
    val4, status4 = tracker.add_observation(FieldObservation(4, 0.4, "56", 0.95, True))
    assert val4 == "56"
    assert status4 == "STATE_TRANSITION"
    assert tracker.current_stable_value == "56"
    assert tracker.confirmed_changes == 1


def test_missing_ocr_gap_held():
    """Test that temporary missing/empty OCR frames hold the last stable value."""
    tracker = TemporalFieldTracker(field_name="total_score", max_gap_frames=10)

    # Initial stable
    tracker.add_observation(FieldObservation(1, 0.1, "80", 0.90, True))
    tracker.add_observation(FieldObservation(2, 0.2, "80", 0.90, True))

    # Missing frames 3 and 4 (empty string / invalid)
    val3, status3 = tracker.add_observation(FieldObservation(3, 0.3, "", 0.0, False))
    assert val3 == "80"
    assert status3 == "GAP_HELD"

    val4, status4 = tracker.add_observation(FieldObservation(4, 0.4, "", 0.0, False))
    assert val4 == "80"
    assert status4 == "GAP_HELD"


def test_expired_gap():
    """Test that an excessively long gap (> max_gap_frames) safely expires the state."""
    tracker = TemporalFieldTracker(field_name="total_score", max_gap_frames=5)

    tracker.add_observation(FieldObservation(1, 0.1, "80", 0.90, True))

    # Gap of 10 frames (frame 1 -> frame 11)
    val_exp, status_exp = tracker.add_observation(FieldObservation(11, 1.1, "", 0.0, False))
    assert val_exp == ""
    assert status_exp == "EXPIRED"


def test_scoreboard_state_tracker_timeline():
    """Test full multi-player ScoreboardStateTracker timeline aggregation."""
    state_tracker = ScoreboardStateTracker(num_players=2, min_persistence=2)

    # Simulate 5 frames
    for f in range(1, 6):
        t = f * 0.5

        # Create mock OCR results for Frame 1
        p0_patch = ScoreboardCellPatch("player_name", 0, None, None, None, None, (0, 0, 10, 10))
        p0_ocr = OCRResult("ALEX", "ALEX", 0.95, "player_name", True)

        p1_patch = ScoreboardCellPatch("player_name", 1, None, None, None, None, (0, 0, 10, 10))
        p1_ocr = OCRResult("SARAH", "SARAH", 0.95, "player_name", True)

        # Total score update in frame 4 & 5
        score_val = "28" if f < 4 else "38"
        tot_patch = ScoreboardCellPatch("total_score", 0, None, None, None, None, (0, 0, 10, 10))
        tot_ocr = OCRResult(score_val, score_val, 0.90, "total_score", True)

        raw_items = [
            (p0_patch, p0_ocr),
            (p1_patch, p1_ocr),
            (tot_patch, tot_ocr)
        ]

        players_state, field_statuses = state_tracker.process_frame(f, t, raw_items)
        assert len(players_state) == 2
        assert players_state[0]["name"] == "ALEX"

    timeline = state_tracker.finalize_timeline()
    assert len(timeline) >= 1
    metrics = state_tracker.get_summary_metrics()
    assert metrics["total_fields_tracked"] > 0
