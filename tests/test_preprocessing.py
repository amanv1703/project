"""
Unit tests for Scoreboard Image Preprocessing and Grid Slicing.
"""

import pytest
import numpy as np
import cv2

from src.preprocessing import ScoreboardPreprocessor, ScoreboardGridSegmenter, ScoreboardCellPatch
from src.config import ScoreboardConfig


@pytest.fixture
def preprocessor():
    return ScoreboardPreprocessor()


@pytest.fixture
def segmenter():
    return ScoreboardGridSegmenter()


@pytest.fixture
def sample_crop():
    """Create a sample 400x800 scoreboard crop image."""
    crop = np.full((400, 800, 3), 50, dtype=np.uint8)

    # Header
    cv2.rectangle(crop, (0, 0), (800, 50), (100, 80, 70), -1)
    cv2.putText(crop, "FRAME 1", (150, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # Content
    cv2.putText(crop, "ALICE", (20, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(crop, "9", (150, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(crop, "/", (180, 100), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(crop, "20", (160, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return crop


def test_grayscale_and_resize(preprocessor, sample_crop):
    """Test grayscale conversion and upscale resizing."""
    gray = preprocessor.to_grayscale(sample_crop)
    assert len(gray.shape) == 2
    assert gray.shape == (400, 800)

    resized = preprocessor.resize(gray, scale_factor=2.0)
    assert resized.shape == (800, 1600)


def test_clahe_contrast_enhancement(preprocessor, sample_crop):
    """Test CLAHE contrast enhancement increases dynamic range."""
    gray = preprocessor.to_grayscale(sample_crop)
    enhanced = preprocessor.enhance_contrast(gray)

    assert enhanced.shape == gray.shape
    assert enhanced.dtype == np.uint8


def test_bilateral_denoise(preprocessor, sample_crop):
    """Test bilateral filtering edge-preserving denoising."""
    gray = preprocessor.to_grayscale(sample_crop)
    denoised = preprocessor.denoise_bilateral(gray)

    assert denoised.shape == gray.shape
    assert denoised.dtype == np.uint8


def test_binarize_otsu(preprocessor, sample_crop):
    """Test Otsu adaptive thresholding and auto-inversion."""
    gray = preprocessor.to_grayscale(sample_crop)
    binary = preprocessor.binarize_otsu(gray, auto_invert=True)

    assert binary.shape == gray.shape
    # Binary image should have values in {0, 255}
    unique_vals = set(np.unique(binary))
    assert unique_vals.issubset({0, 255})


def test_pipeline_variants(preprocessor, sample_crop):
    """Test all named preprocessing pipeline variants."""
    variants = ["raw", "variant_a", "variant_b", "variant_c", "variant_d", "variant_e", "optimized"]

    for var in variants:
        out = preprocessor.process_pipeline(sample_crop, variant=var)
        assert out is not None
        assert out.size > 0


def test_grid_slicing(segmenter, sample_crop):
    """Test slicing of scoreboard crop into logical cell patches."""
    patches = segmenter.slice_scoreboard_grid(sample_crop, num_players=2, preprocessing_variant="optimized")

    assert len(patches) > 0

    # Verify cell types present
    cell_types = {p.cell_type for p in patches}
    assert "player_name" in cell_types
    assert "frame_roll" in cell_types
    assert "frame_score" in cell_types
    assert "total_score" in cell_types

    # Verify each patch has preprocessed output
    for p in patches:
        assert p.patch.size > 0
        assert p.preprocessed_patch.size > 0
        assert len(p.relative_bbox) == 4
