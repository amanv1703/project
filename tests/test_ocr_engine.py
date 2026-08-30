"""
Unit tests for ScoreboardOCREngine module.
"""

import pytest
import numpy as np
import cv2

from src.ocr_engine import ScoreboardOCREngine, OCRResult
from src.preprocessing import ScoreboardCellPatch


@pytest.fixture
def ocr_engine():
    return ScoreboardOCREngine()


@pytest.fixture
def digit_patch():
    """Create a high-contrast binary digit patch representing score '42'."""
    patch = np.full((60, 100), 255, dtype=np.uint8)  # white background
    cv2.putText(patch, "42", (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    return patch


def test_tesseract_config_modes(ocr_engine):
    """Test that different cell types receive appropriate PSM modes and whitelists."""
    name_cfg = ocr_engine.get_tesseract_config("player_name")
    assert "--psm 7" in name_cfg
    assert "tessedit_char_whitelist" in name_cfg

    roll_cfg = ocr_engine.get_tesseract_config("frame_roll")
    assert "--psm 10" in roll_cfg
    assert "0123456789X/-" in roll_cfg

    score_cfg = ocr_engine.get_tesseract_config("frame_score")
    assert "--psm 7" in score_cfg
    assert "0123456789" in score_cfg


def test_text_normalization_numeric(ocr_engine):
    """Test domain-specific normalization of numeric score fields."""
    # O to 0, S to 5, I to 1, B to 8
    assert ocr_engine.normalize_text("O", "frame_score") == "0"
    assert ocr_engine.normalize_text("S2", "frame_score") == "52"
    assert ocr_engine.normalize_text("I4B", "frame_score") == "148"
    assert ocr_engine.normalize_text("  120 \n", "total_score") == "120"
    assert ocr_engine.normalize_text("x", "frame_roll") == "X"
    assert ocr_engine.normalize_text("/", "frame_roll") == "/"
    assert ocr_engine.normalize_text("_", "frame_roll") == "-"


def test_text_normalization_name(ocr_engine):
    """Test normalization of player name field."""
    assert ocr_engine.normalize_text("john_doe-1", "player_name") == "JOHN_DOE-1"
    assert ocr_engine.normalize_text("  Alice  ", "player_name") == "ALICE"


def test_recognize_empty_and_blank_patch(ocr_engine):
    """Test that empty or uniform patches return clean non-crashing OCRResult."""
    # None input
    res_none = ocr_engine.recognize_patch(None, "frame_score")
    assert res_none.is_valid is False
    assert res_none.normalized_text == ""

    # Blank solid color patch
    blank = np.full((50, 50), 200, dtype=np.uint8)
    res_blank = ocr_engine.recognize_patch(blank, "frame_score")
    assert res_blank.is_valid is True
    assert res_blank.normalized_text == ""


def test_recognize_digit_patch(ocr_engine, digit_patch):
    """Test OCR recognition on synthetic digit patch."""
    res = ocr_engine.recognize_patch(digit_patch, "frame_score")
    assert res is not None
    assert isinstance(res, OCRResult)
    assert res.cell_type == "frame_score"
    assert res.confidence >= 0.0


def test_batch_process_cell_patches(ocr_engine):
    """Test batch processing of multiple cell patches."""
    p1 = ScoreboardCellPatch(
        cell_type="player_name",
        player_idx=0,
        frame_idx=None,
        roll_idx=None,
        patch=np.zeros((30, 80, 3), dtype=np.uint8),
        preprocessed_patch=np.full((30, 80), 255, dtype=np.uint8),
        relative_bbox=(0, 0, 80, 30)
    )
    p2 = ScoreboardCellPatch(
        cell_type="frame_roll",
        player_idx=0,
        frame_idx=1,
        roll_idx=1,
        patch=np.zeros((30, 40, 3), dtype=np.uint8),
        preprocessed_patch=np.full((30, 40), 255, dtype=np.uint8),
        relative_bbox=(80, 0, 120, 30)
    )

    results = ocr_engine.process_cell_patches([p1, p2])
    assert len(results) == 2
    assert results[0][0].cell_type == "player_name"
    assert results[1][0].cell_type == "frame_roll"
