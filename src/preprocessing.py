"""
Scoreboard Image Preprocessing and Grid Segmentation Module.

Provides:
1. Configurable image transformations (Grayscale, CLAHE, Bilateral Denoising, Otsu Thresholding, Sharpening).
2. Multiple evaluation variants to benchmark OCR performance.
3. Cell-level grid slicing to separate player names, frame rolls, and cumulative scores.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from src.config import config, ScoreboardConfig


@dataclass
class ScoreboardCellPatch:
    """Represents a sliced sub-region (cell) of the scoreboard for targeted OCR."""
    cell_type: str                  # 'player_name', 'frame_roll', 'frame_score', 'total_score'
    player_idx: int                 # 0-indexed player row
    frame_idx: Optional[int]        # 1-10 (None for name/total)
    roll_idx: Optional[int]         # 1, 2, or 3 (None for name/total/frame_score)
    patch: np.ndarray               # BGR / Gray cropped patch
    preprocessed_patch: np.ndarray  # Preprocessed OCR-ready patch
    relative_bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) relative to scoreboard crop


class ScoreboardPreprocessor:
    """
    Applies tailored image preprocessing filters to enhance contrast,
    suppress lighting reflections, and binarize text characters for OCR.
    """

    def __init__(self, cfg: Optional[ScoreboardConfig] = None):
        self.cfg = cfg or config

    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """Convert BGR image to single-channel Grayscale."""
        if len(image.shape) == 2:
            return image
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    @staticmethod
    def resize(image: np.ndarray, scale_factor: float = 2.0) -> np.ndarray:
        """Upscale image using bicubic interpolation to enhance character stroke definition."""
        if scale_factor == 1.0:
            return image
        h, w = image.shape[:2]
        new_w, new_h = int(w * scale_factor), int(h * scale_factor)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

    def enhance_contrast(self, gray: np.ndarray) -> np.ndarray:
        """
        Apply Contrast Limited Adaptive Histogram Equalization (CLAHE).
        Prevents over-amplification of noise while balancing glare/reflections.
        """
        clahe = cv2.createCLAHE(
            clipLimit=self.cfg.CLAHE_CLIP_LIMIT,
            tileGridSize=self.cfg.CLAHE_TILE_GRID_SIZE
        )
        return clahe.apply(gray)

    def denoise_bilateral(self, gray: np.ndarray) -> np.ndarray:
        """
        Bilateral filtering denoises smooth background regions while preserving sharp edges of text strokes.
        """
        return cv2.bilateralFilter(
            gray,
            d=self.cfg.BILATERAL_D,
            sigmaColor=self.cfg.BILATERAL_SIGMA_COLOR,
            sigmaSpace=self.cfg.BILATERAL_SIGMA_SPACE
        )

    @staticmethod
    def sharpen(image: np.ndarray) -> np.ndarray:
        """Apply unsharp masking to enhance character boundary transitions."""
        blurred = cv2.GaussianBlur(image, (0, 0), 3)
        sharpened = cv2.addWeighted(image, 1.5, blurred, -0.5, 0)
        return sharpened

    @staticmethod
    def binarize_otsu(gray: np.ndarray, auto_invert: bool = True) -> np.ndarray:
        """
        Otsu's global adaptive thresholding.
        If auto_invert is True, ensures text is dark on white background (optimal for OCR).
        """
        # Determine background polarity: if mean > 127, background is bright; else background is dark
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        if auto_invert:
            # Check if majority of pixels are dark (bright text on dark screen -> invert)
            if np.mean(binary) < 127:
                binary = cv2.bitwise_not(binary)

        return binary

    @staticmethod
    def clean_morphology(binary: np.ndarray) -> np.ndarray:
        """Remove minor speckle noise and close minute font stroke gaps."""
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)
        return opened

    def process_pipeline(self, image: np.ndarray, variant: str = "optimized") -> np.ndarray:
        """
        Execute a named preprocessing pipeline variant.
        Supported variants:
        - 'raw': Unmodified input
        - 'variant_a': 2x Upscale only
        - 'variant_b': Grayscale + 2x Upscale
        - 'variant_c': Grayscale + CLAHE + 2x Upscale
        - 'variant_d': Grayscale + Otsu Threshold + 2x Upscale
        - 'variant_e': Grayscale + Sharpen + 2x Upscale
        - 'optimized': Grayscale + CLAHE + Bilateral Denoise + Otsu + 2x Upscale
        """
        if image is None or image.size == 0:
            return image

        if variant == "raw":
            return image

        if variant == "variant_a":
            return self.resize(image, 2.0)

        gray = self.to_grayscale(image)

        if variant == "variant_b":
            return self.resize(gray, 2.0)

        if variant == "variant_c":
            clahe = self.enhance_contrast(gray)
            return self.resize(clahe, 2.0)

        if variant == "variant_d":
            binary = self.binarize_otsu(gray)
            return self.resize(binary, 2.0)

        if variant == "variant_e":
            sharpened = self.sharpen(gray)
            return self.resize(sharpened, 2.0)

        # 'optimized' (Selected Best for Bowling Scoreboards)
        clahe = self.enhance_contrast(gray)
        denoised = self.denoise_bilateral(clahe)
        binary = self.binarize_otsu(denoised)
        cleaned = self.clean_morphology(binary)
        return self.resize(cleaned, 2.0)


class ScoreboardGridSegmenter:
    """
    Segments a cropped scoreboard into logical cell patches (names, frame rolls, scores).
    Enables field-level OCR with domain-specific whitelists and PSM modes.
    """

    def __init__(self, cfg: Optional[ScoreboardConfig] = None):
        self.cfg = cfg or config
        self.preprocessor = ScoreboardPreprocessor(cfg)

    def slice_scoreboard_grid(
        self,
        scoreboard_crop: np.ndarray,
        num_players: int = 3,
        preprocessing_variant: str = "optimized"
    ) -> List[ScoreboardCellPatch]:
        """
        Slices the scoreboard crop into logical structured cells.
        Assumes standard bowling layout:
        - Top banner/header (Frames 1-10)
        - Left column: Player Names
        - Middle grid: 10 Frame Columns, each with:
          - Top row/sub-box: Rolls (1, 2, and 3 for frame 10)
          - Bottom row: Cumulative Frame Score
        - Right column: Total Game Score
        """
        if scoreboard_crop is None or scoreboard_crop.size == 0:
            return []

        h, w = scoreboard_crop.shape[:2]
        patches: List[ScoreboardCellPatch] = []

        # Geometry estimation relative to crop dimensions
        header_height = int(h * 0.12)
        content_height = h - header_height
        player_row_height = content_height // max(1, num_players)

        name_col_width = int(w * 0.16)
        total_col_width = int(w * 0.10)
        frames_total_width = w - name_col_width - total_col_width
        frame_col_width = frames_total_width // 10

        for p_idx in range(num_players):
            row_y1 = header_height + p_idx * player_row_height
            row_y2 = row_y1 + player_row_height

            # 1. Player Name Cell
            name_bbox = (0, row_y1, name_col_width, row_y2)
            name_raw = scoreboard_crop[row_y1:row_y2, 0:name_col_width]
            name_prep = self.preprocessor.process_pipeline(name_raw, variant="variant_c")  # Grayscale+CLAHE is best for text names
            patches.append(ScoreboardCellPatch(
                cell_type="player_name",
                player_idx=p_idx,
                frame_idx=None,
                roll_idx=None,
                patch=name_raw,
                preprocessed_patch=name_prep,
                relative_bbox=name_bbox
            ))

            # 2. Frames 1 through 10
            for f_idx in range(1, 11):
                col_x1 = name_col_width + (f_idx - 1) * frame_col_width
                col_x2 = col_x1 + frame_col_width
                frame_raw = scoreboard_crop[row_y1:row_y2, col_x1:col_x2]

                cell_h = row_y2 - row_y1
                roll_area_h = int(cell_h * 0.50)
                score_area_y1 = row_y1 + roll_area_h

                # Frame 1 to 9: 2 rolls
                if f_idx < 10:
                    roll1_w = frame_col_width // 2
                    # Roll 1
                    r1_raw = scoreboard_crop[row_y1:row_y1 + roll_area_h, col_x1:col_x1 + roll1_w]
                    r1_prep = self.preprocessor.process_pipeline(r1_raw, variant=preprocessing_variant)
                    patches.append(ScoreboardCellPatch(
                        cell_type="frame_roll",
                        player_idx=p_idx,
                        frame_idx=f_idx,
                        roll_idx=1,
                        patch=r1_raw,
                        preprocessed_patch=r1_prep,
                        relative_bbox=(col_x1, row_y1, col_x1 + roll1_w, row_y1 + roll_area_h)
                    ))

                    # Roll 2 (often a small upper-right sub-box)
                    r2_raw = scoreboard_crop[row_y1:row_y1 + roll_area_h, col_x1 + roll1_w:col_x2]
                    r2_prep = self.preprocessor.process_pipeline(r2_raw, variant=preprocessing_variant)
                    patches.append(ScoreboardCellPatch(
                        cell_type="frame_roll",
                        player_idx=p_idx,
                        frame_idx=f_idx,
                        roll_idx=2,
                        patch=r2_raw,
                        preprocessed_patch=r2_prep,
                        relative_bbox=(col_x1 + roll1_w, row_y1, col_x2, row_y1 + roll_area_h)
                    ))
                else:
                    # 10th Frame: 3 possible roll slots
                    sub_w = frame_col_width // 3
                    for r_idx in (1, 2, 3):
                        rx1 = col_x1 + (r_idx - 1) * sub_w
                        rx2 = rx1 + sub_w if r_idx < 3 else col_x2
                        rx_raw = scoreboard_crop[row_y1:row_y1 + roll_area_h, rx1:rx2]
                        rx_prep = self.preprocessor.process_pipeline(rx_raw, variant=preprocessing_variant)
                        patches.append(ScoreboardCellPatch(
                            cell_type="frame_roll",
                            player_idx=p_idx,
                            frame_idx=10,
                            roll_idx=r_idx,
                            patch=rx_raw,
                            preprocessed_patch=rx_prep,
                            relative_bbox=(rx1, row_y1, rx2, row_y1 + roll_area_h)
                        ))

                # Cumulative Frame Score (bottom half of cell)
                score_raw = scoreboard_crop[score_area_y1:row_y2, col_x1:col_x2]
                score_prep = self.preprocessor.process_pipeline(score_raw, variant=preprocessing_variant)
                patches.append(ScoreboardCellPatch(
                    cell_type="frame_score",
                    player_idx=p_idx,
                    frame_idx=f_idx,
                    roll_idx=None,
                    patch=score_raw,
                    preprocessed_patch=score_prep,
                    relative_bbox=(col_x1, score_area_y1, col_x2, row_y2)
                ))

            # 3. Total Score Column
            total_x1 = w - total_col_width
            total_raw = scoreboard_crop[row_y1:row_y2, total_x1:w]
            total_prep = self.preprocessor.process_pipeline(total_raw, variant=preprocessing_variant)
            patches.append(ScoreboardCellPatch(
                cell_type="total_score",
                player_idx=p_idx,
                frame_idx=None,
                roll_idx=None,
                patch=total_raw,
                preprocessed_patch=total_prep,
                relative_bbox=(total_x1, row_y1, w, row_y2)
            ))

        return patches
