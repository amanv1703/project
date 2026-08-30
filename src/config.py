"""
Configuration module for Scoreboard Data Extraction pipeline.
Centralizes all geometric thresholds, ROI defaults, and processing parameters.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


@dataclass
class ScoreboardConfig:
    # Project paths (relative to workspace root, cross-platform)
    PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
    INPUT_DIR: Path = PROJECT_ROOT / "input"
    OUTPUT_DIR: Path = PROJECT_ROOT / "output"
    DOCS_DIR: Path = PROJECT_ROOT / "docs"
    SCREENSHOTS_DIR: Path = DOCS_DIR / "screenshots"

    DEFAULT_INPUT_VIDEO: Path = INPUT_DIR / "bowling_scoreboard.mp4"

    # Default / Reference Scoreboard ROI (x1, y1, x2, y2)
    DEFAULT_ROI_BBOX: Tuple[int, int, int, int] = (120, 80, 1160, 640)
    USE_FIXED_ROI_FALLBACK: bool = True

    # Detection & Validation constraints
    MIN_SCOREBOARD_WIDTH: int = 200
    MIN_SCOREBOARD_HEIGHT: int = 100
    MIN_ASPECT_RATIO: float = 1.2   # Width / Height
    MAX_ASPECT_RATIO: float = 4.5
    MIN_AREA_FRACTION: float = 0.05  # Min fraction of frame area
    MAX_AREA_FRACTION: float = 0.95  # Max fraction of frame area

    # Temporal smoothing & state machine parameters
    ENABLE_TEMPORAL_SMOOTHING: bool = True
    SMOOTHING_ALPHA: float = 0.70     # Weight for current frame bbox (EMA)
    MAX_JUMP_THRESHOLD_PX: int = 50   # Max allowable sudden shift between frames
    TEMPORAL_MIN_PERSISTENCE: int = 2 # Consecutive frames required to confirm state change
    TEMPORAL_MAX_GAP_FRAMES: int = 15 # Max frames to hold state during brief occlusion
    TEMPORAL_DECAY_FACTOR: float = 0.92

    # Preprocessing defaults
    CLAHE_CLIP_LIMIT: float = 2.5
    CLAHE_TILE_GRID_SIZE: Tuple[int, int] = (8, 8)
    BILATERAL_D: int = 9
    BILATERAL_SIGMA_COLOR: float = 75.0
    BILATERAL_SIGMA_SPACE: float = 75.0

    # Bowling Scoreboard Layout Specs
    NUM_PLAYERS_DEFAULT: int = 3
    NUM_FRAMES: int = 10

    @property
    def FINAL_DIR(self) -> Path:
        return self.OUTPUT_DIR / "final"

    @property
    def VISUALIZATION_DIR(self) -> Path:
        return self.OUTPUT_DIR / "visualization"

    @property
    def DEBUG_DIR(self) -> Path:
        return self.OUTPUT_DIR / "debug"

    @property
    def DEBUG_DETECTION_DIR(self) -> Path:
        return self.DEBUG_DIR / "detection"

    @property
    def DEBUG_OCR_DIR(self) -> Path:
        return self.DEBUG_DIR / "ocr"

    @property
    def DEBUG_TEMPORAL_DIR(self) -> Path:
        return self.DEBUG_DIR / "temporal"

    def set_output_dir(self, path: Path | str):
        """Re-target the output root directory dynamically."""
        self.OUTPUT_DIR = Path(path)
        self.ensure_dirs()

    def ensure_dirs(self):
        """Ensure all required output and docs directories exist."""
        directories = [
            self.INPUT_DIR,
            self.OUTPUT_DIR,
            self.FINAL_DIR,
            self.VISUALIZATION_DIR,
            self.DEBUG_DIR,
            self.DEBUG_DETECTION_DIR,
            self.DEBUG_OCR_DIR,
            self.DEBUG_TEMPORAL_DIR,
            self.DOCS_DIR,
            self.SCREENSHOTS_DIR
        ]
        for d in directories:
            d.mkdir(parents=True, exist_ok=True)


# Global default configuration instance
config = ScoreboardConfig()
