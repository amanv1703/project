"""
Scoreboard Detection and ROI Extraction Module.

This module is responsible for:
1. Detecting the scoreboard within a given video frame using geometric/contour analysis.
2. Validating the detected region against physical/aspect ratio invariants.
3. Applying temporal smoothing across frames to eliminate jitter.
4. Extracting and returning clean scoreboard crops for downstream preprocessing and OCR.
"""

from dataclasses import dataclass
from typing import Tuple, Optional, List
import cv2
import numpy as np

from src.config import config, ScoreboardConfig


@dataclass
class ScoreboardDetectionResult:
    """Dataclass holding detection outcomes and metadata."""
    bbox: Optional[Tuple[int, int, int, int]]  # (x1, y1, x2, y2)
    crop: Optional[np.ndarray]                 # BGR cropped image
    status: str                                # 'DETECTED', 'FALLBACK_ROI', 'FAILED'
    confidence: float                          # Measured geometric confidence [0.0 - 1.0]
    is_stable: bool                            # True if temporally smoothed/consistent
    details: str = ""                          # Descriptive diagnostic info


class ScoreboardDetector:
    """
    Scoreboard Detector and ROI Extractor.
    Combines classical computer vision contour/edge detection with temporal smoothing
    and configurable ROI fallback.
    """

    def __init__(self, cfg: Optional[ScoreboardConfig] = None):
        self.cfg = cfg or config
        self.previous_bbox: Optional[Tuple[int, int, int, int]] = None
        self.consecutive_detections: int = 0
        self.consecutive_failures: int = 0

    def reset_tracker(self):
        """Reset temporal smoothing state (e.g. at the start of a new video)."""
        self.previous_bbox = None
        self.consecutive_detections = 0
        self.consecutive_failures = 0

    def validate_bbox(self, bbox: Tuple[int, int, int, int], frame_shape: Tuple[int, ...]) -> Tuple[bool, str, float]:
        """
        Validate whether a candidate bounding box conforms to physical and geometric constraints.
        Returns: (is_valid, reason, confidence_score)
        """
        if bbox is None:
            return False, "Null bounding box", 0.0

        x1, y1, x2, y2 = bbox
        frame_h, frame_w = frame_shape[:2]

        # 1. Bounds check
        if x1 < 0 or y1 < 0 or x2 > frame_w or y2 > frame_h or x1 >= x2 or y1 >= y2:
            return False, f"Coordinates out of bounds: ({x1},{y1},{x2},{y2}) in {frame_w}x{frame_h}", 0.0

        w = x2 - x1
        h = y2 - y1

        # 2. Dimension constraints
        if w < self.cfg.MIN_SCOREBOARD_WIDTH or h < self.cfg.MIN_SCOREBOARD_HEIGHT:
            return False, f"Dimensions too small: {w}x{h}", 0.0

        area = w * h
        frame_area = frame_w * frame_h
        area_fraction = area / frame_area

        if area_fraction < self.cfg.MIN_AREA_FRACTION or area_fraction > self.cfg.MAX_AREA_FRACTION:
            return False, f"Area fraction {area_fraction:.3f} outside [{self.cfg.MIN_AREA_FRACTION}, {self.cfg.MAX_AREA_FRACTION}]", 0.0

        # 3. Aspect ratio check
        aspect_ratio = w / float(h)
        if aspect_ratio < self.cfg.MIN_ASPECT_RATIO or aspect_ratio > self.cfg.MAX_ASPECT_RATIO:
            return False, f"Aspect ratio {aspect_ratio:.2f} outside [{self.cfg.MIN_ASPECT_RATIO}, {self.cfg.MAX_ASPECT_RATIO}]", 0.0

        # Compute confidence score based on geometry fit
        aspect_target = 2.0  # Typical bowling scoreboard widescreen aspect ratio
        aspect_diff = abs(aspect_ratio - aspect_target) / aspect_target
        aspect_score = max(0.0, 1.0 - aspect_diff)

        area_target = 0.4
        area_diff = abs(area_fraction - area_target) / area_target
        area_score = max(0.0, 1.0 - area_diff)

        confidence = round(float(0.6 * aspect_score + 0.4 * area_score), 3)
        return True, "Valid ROI geometry", confidence

    def detect_candidate_contours(self, frame: np.ndarray) -> List[Tuple[int, int, int, int]]:
        """
        Use edge detection and morphological closing to detect prominent rectangular panels.
        """
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Multi-scale edge detection
        edges = cv2.Canny(blurred, 30, 120)

        # Morphological close to bridge gaps along rectangular boundaries
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        frame_h, frame_w = frame.shape[:2]

        for cnt in contours:
            peri = cv2.arcLength(cnt, True)
            approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)
            x, y, w, h = cv2.boundingRect(cnt)

            # Check if it has 4-ish corners and reasonable size
            if len(approx) >= 4 and w >= self.cfg.MIN_SCOREBOARD_WIDTH and h >= self.cfg.MIN_SCOREBOARD_HEIGHT:
                candidates.append((x, y, x + w, y + h))

        # Sort candidates by area descending
        candidates.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        return candidates

    def apply_temporal_smoothing(self, current_bbox: Tuple[int, int, int, int], frame_shape: Tuple[int, ...]) -> Tuple[Tuple[int, int, int, int], bool]:
        """
        Apply Exponential Moving Average (EMA) smoothing to bounding box coordinates
        to prevent frame-to-frame pixel jitter.
        """
        if not self.cfg.ENABLE_TEMPORAL_SMOOTHING or self.previous_bbox is None:
            self.previous_bbox = current_bbox
            return current_bbox, True

        prev_x1, prev_y1, prev_x2, prev_y2 = self.previous_bbox
        curr_x1, curr_y1, curr_x2, curr_y2 = current_bbox

        # Check for sudden impossible jumps
        shift = max(abs(curr_x1 - prev_x1), abs(curr_y1 - prev_y1),
                    abs(curr_x2 - prev_x2), abs(curr_y2 - prev_y2))

        if shift > self.cfg.MAX_JUMP_THRESHOLD_PX:
            # Sudden jump: retain previous stable bbox unless multiple frames confirm movement
            if self.consecutive_failures < 3:
                self.consecutive_failures += 1
                return self.previous_bbox, False
            else:
                # Accept new location after consecutive detections
                self.consecutive_failures = 0

        # Exponential moving average
        alpha = self.cfg.SMOOTHING_ALPHA
        smooth_x1 = int(round(alpha * curr_x1 + (1.0 - alpha) * prev_x1))
        smooth_y1 = int(round(alpha * curr_y1 + (1.0 - alpha) * prev_y1))
        smooth_x2 = int(round(alpha * curr_x2 + (1.0 - alpha) * prev_x2))
        smooth_y2 = int(round(alpha * curr_y2 + (1.0 - alpha) * prev_y2))

        # Clamp to frame dimensions
        frame_h, frame_w = frame_shape[:2]
        smooth_x1 = max(0, min(smooth_x1, frame_w - 1))
        smooth_y1 = max(0, min(smooth_y1, frame_h - 1))
        smooth_x2 = max(smooth_x1 + 1, min(smooth_x2, frame_w))
        smooth_y2 = max(smooth_y1 + 1, min(smooth_y2, frame_h))

        smoothed_bbox = (smooth_x1, smooth_y1, smooth_x2, smooth_y2)
        self.previous_bbox = smoothed_bbox
        return smoothed_bbox, True

    def extract_scoreboard(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
        """
        Crop the scoreboard image according to the specified bounding box.
        """
        if frame is None or bbox is None:
            return None

        x1, y1, x2, y2 = bbox
        frame_h, frame_w = frame.shape[:2]

        # Clamp coordinates safely
        x1 = max(0, min(x1, frame_w - 1))
        y1 = max(0, min(y1, frame_h - 1))
        x2 = max(x1 + 1, min(x2, frame_w))
        y2 = max(y1 + 1, min(y2, frame_h))

        crop = frame[y1:y2, x1:x2].copy()
        return crop

    def detect_scoreboard(self, frame: np.ndarray) -> ScoreboardDetectionResult:
        """
        Main detection pipeline:
        1. Validate frame input.
        2. Attempt contour/edge-based geometric detection.
        3. If detected candidate passes validation, apply temporal smoothing.
        4. If detection fails and fallback is enabled, use configured default ROI.
        5. Return clean ScoreboardDetectionResult with crop and metadata.
        """
        if frame is None or frame.size == 0:
            return ScoreboardDetectionResult(
                bbox=None,
                crop=None,
                status="FAILED",
                confidence=0.0,
                is_stable=False,
                details="Input frame is None or empty"
            )

        frame_shape = frame.shape

        # Step 1: Attempt automated contour detection
        candidates = self.detect_candidate_contours(frame)
        selected_bbox = None
        best_conf = 0.0
        best_reason = "No candidate found"

        for cand in candidates:
            valid, reason, conf = self.validate_bbox(cand, frame_shape)
            if valid and conf > best_conf:
                best_conf = conf
                selected_bbox = cand
                best_reason = reason

        # Step 2: Handle detection result or fallback
        if selected_bbox is not None and best_conf >= 0.4:
            smoothed_bbox, is_stable = self.apply_temporal_smoothing(selected_bbox, frame_shape)
            crop = self.extract_scoreboard(frame, smoothed_bbox)
            self.consecutive_detections += 1
            return ScoreboardDetectionResult(
                bbox=smoothed_bbox,
                crop=crop,
                status="DETECTED",
                confidence=best_conf,
                is_stable=is_stable,
                details=f"Automated detection successful: {best_reason}"
            )

        # Step 3: Fallback ROI if configured
        if self.cfg.USE_FIXED_ROI_FALLBACK:
            fallback_bbox = self.cfg.DEFAULT_ROI_BBOX
            valid, reason, conf = self.validate_bbox(fallback_bbox, frame_shape)
            if valid:
                smoothed_bbox, is_stable = self.apply_temporal_smoothing(fallback_bbox, frame_shape)
                crop = self.extract_scoreboard(frame, smoothed_bbox)
                return ScoreboardDetectionResult(
                    bbox=smoothed_bbox,
                    crop=crop,
                    status="FALLBACK_ROI",
                    confidence=0.85,  # High confidence in configured ROI
                    is_stable=True,
                    details=f"Using calibrated fallback ROI: {fallback_bbox}"
                )

        # Step 4: Complete failure
        return ScoreboardDetectionResult(
            bbox=None,
            crop=None,
            status="FAILED",
            confidence=0.0,
            is_stable=False,
            details=f"Detection failed and fallback disabled or invalid: {best_reason}"
        )

    def draw_detection(self, frame: np.ndarray, result: ScoreboardDetectionResult) -> np.ndarray:
        """
        Draw detection bounding box, HUD overlay, status, and confidence onto a copy of the frame.
        """
        annotated = frame.copy()
        if result.bbox is None:
            # Draw red failure banner
            cv2.putText(annotated, "SCOREBOARD: NOT DETECTED", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            return annotated

        x1, y1, x2, y2 = result.bbox
        w, h = x2 - x1, y2 - y1

        # Color based on status: Green for DETECTED, Cyan for FALLBACK_ROI
        color = (0, 255, 0) if result.status == "DETECTED" else (255, 255, 0)

        # Draw bounding rectangle with corner accents
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        corner_len = min(25, w // 8, h // 8)
        # Top-left corner
        cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, 4)
        cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, 4)
        # Top-right corner
        cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, 4)
        cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, 4)
        # Bottom-left corner
        cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color, 4)
        cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color, 4)
        # Bottom-right corner
        cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, 4)
        cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, 4)

        # Draw HUD label banner above bounding box
        label = f"Scoreboard [{result.status}] Conf: {result.confidence:.2f} ({w}x{h})"
        label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
        label_y1 = max(0, y1 - label_size[1] - 10)
        cv2.rectangle(annotated, (x1, label_y1), (x1 + label_size[0] + 10, y1), (0, 0, 0), -1)
        cv2.putText(annotated, label, (x1 + 5, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2, cv2.LINE_AA)

        return annotated


# Functional helpers
def detect_scoreboard(frame: np.ndarray, cfg: Optional[ScoreboardConfig] = None) -> ScoreboardDetectionResult:
    """Convenience functional wrapper for scoreboard detection."""
    detector = ScoreboardDetector(cfg)
    return detector.detect_scoreboard(frame)


def extract_scoreboard(frame: np.ndarray, bbox: Tuple[int, int, int, int]) -> Optional[np.ndarray]:
    """Convenience functional wrapper for scoreboard crop extraction."""
    detector = ScoreboardDetector()
    return detector.extract_scoreboard(frame, bbox)
