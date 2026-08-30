"""
Unit tests for BowlingScoreValidator.
"""

import pytest
from src.validator import BowlingScoreValidator, ValidationResult


def test_valid_rolls():
    """Test valid roll characters."""
    v1 = BowlingScoreValidator.validate_roll("8", roll_idx=1, frame_idx=1)
    assert v1.is_valid is True
    assert v1.status == "VALID"
    assert v1.corrected_value == "8"

    v_strike = BowlingScoreValidator.validate_roll("X", roll_idx=1, frame_idx=1)
    assert v_strike.is_valid is True
    assert v_strike.corrected_value == "X"

    v_spare = BowlingScoreValidator.validate_roll("/", roll_idx=2, frame_idx=1, prev_roll="7")
    assert v_spare.is_valid is True
    assert v_spare.corrected_value == "/"


def test_illegal_spare_on_roll1():
    """Test that a spare '/' on Roll 1 is rejected."""
    v = BowlingScoreValidator.validate_roll("/", roll_idx=1, frame_idx=1)
    assert v.is_valid is False
    assert v.status == "REJECTED"


def test_frame_roll_sum_exceeds_10():
    """Test that roll1 + roll2 > 10 in frames 1-9 is rejected."""
    v = BowlingScoreValidator.validate_roll("7", roll_idx=2, frame_idx=1, prev_roll="6")
    assert v.is_valid is False
    assert v.status == "REJECTED"


def test_score_monotonicity():
    """Test that cumulative scores cannot decrease from previous frame."""
    # Frame 1 score = 20, Frame 2 score = 15 (decreased) -> UNCERTAIN / Invalid
    v = BowlingScoreValidator.validate_score_value("15", prev_frame_score=20)
    assert v.is_valid is False
    assert v.status == "UNCERTAIN"

    # Valid non-decreasing score
    v_valid = BowlingScoreValidator.validate_score_value("35", prev_frame_score=20)
    assert v_valid.is_valid is True
    assert v_valid.status == "VALID"


def test_score_boundaries():
    """Test boundary checks for bowling scores [0, 300]."""
    v_300 = BowlingScoreValidator.validate_score_value("300")
    assert v_300.is_valid is True

    v_350 = BowlingScoreValidator.validate_score_value("350")
    assert v_350.is_valid is False
    assert v_350.status == "REJECTED"

    v_neg = BowlingScoreValidator.validate_score_value("-5")
    assert v_neg.is_valid is False


def test_player_card_holistic_validation():
    """Test full player card validation."""
    player_data = {
        "player_idx": 0,
        "name": "ALEX",
        "frames": {
            "1": {"roll1": "8", "roll2": "1", "score": "9"},
            "2": {"roll1": "X", "roll2": "", "score": "29"},
            "3": {"roll1": "9", "roll2": "/", "score": "49"}
        },
        "total_score": "49"
    }

    validated_card, reliability = BowlingScoreValidator.validate_player_card(player_data)
    assert validated_card["validation_status"] == "VALID"
    assert reliability > 0.90
    assert validated_card["name"] == "ALEX"
