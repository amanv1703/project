"""
Scoreboard Visualizer and Video Annotation Module.

Renders real-time HUD overlays, detected bounding boxes, cell grids,
live OCR values, and bowling validation badges onto video frames.
"""

from typing import Dict, List, Optional, Tuple, Any
from pathlib import Path
import cv2
import numpy as np

from src.scoreboard_detector import ScoreboardDetectionResult


class ScoreboardVisualizer:
    """
    Renders rich visual telemetry onto video frames and writes annotated MP4 video.
    """

    def __init__(self, fps: float = 24.0):
        self.fps = fps

    def render_annotated_frame(
        self,
        frame: np.ndarray,
        detection_res: ScoreboardDetectionResult,
        players_state: List[Dict[str, Any]],
        timestamp: float,
        frame_idx: int,
        field_statuses: Optional[Dict[str, str]] = None
    ) -> np.ndarray:
        """
        Draw bounding box, HUD header banner, and player score summary onto the frame.
        """
        annotated = frame.copy()
        h, w = annotated.shape[:2]

        # 1. Draw Scoreboard Bounding Box
        if detection_res.bbox is not None:
            x1, y1, x2, y2 = detection_res.bbox
            color = (0, 255, 0) if detection_res.status == "DETECTED" else (255, 255, 0)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

            corner_len = min(20, (x2 - x1) // 8)
            cv2.line(annotated, (x1, y1), (x1 + corner_len, y1), color, 4)
            cv2.line(annotated, (x1, y1), (x1, y1 + corner_len), color, 4)
            cv2.line(annotated, (x2, y1), (x2 - corner_len, y1), color, 4)
            cv2.line(annotated, (x2, y1), (x2, y1 + corner_len), color, 4)
            cv2.line(annotated, (x1, y2), (x1 + corner_len, y2), color, 4)
            cv2.line(annotated, (x1, y2), (x1, y2 - corner_len), color, 4)
            cv2.line(annotated, (x2, y2), (x2 - corner_len, y2), color, 4)
            cv2.line(annotated, (x2, y2), (x2, y2 - corner_len), color, 4)

            # Scoreboard label
            lbl = f"Scoreboard [{detection_res.status}] Conf: {detection_res.confidence:.2f}"
            cv2.rectangle(annotated, (x1, max(0, y1 - 25)), (x1 + 320, y1), (0, 0, 0), -1)
            cv2.putText(annotated, lbl, (x1 + 5, y1 - 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        # 2. Draw Top Telemetry Banner
        banner_h = 45
        cv2.rectangle(annotated, (0, 0), (w, banner_h), (20, 20, 20), -1)
        cv2.line(annotated, (0, banner_h), (w, banner_h), (0, 220, 255), 2)

        telemetry_txt = f"FOG CV PIPELINE | Frame: {frame_idx:04d} | Time: {timestamp:.2f}s | Players: {len(players_state)}"
        cv2.putText(annotated, telemetry_txt, (20, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)

        # 3. Draw Live Score HUD Panel at Bottom Left
        panel_w = min(560, w - 40)
        panel_h = 40 + len(players_state) * 35
        panel_y1 = max(banner_h + 10, h - panel_h - 20)
        panel_x1 = 20

        # Semi-transparent HUD overlay
        overlay = annotated.copy()
        cv2.rectangle(overlay, (panel_x1, panel_y1), (panel_x1 + panel_w, panel_y1 + panel_h), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.75, annotated, 0.25, 0, annotated)
        cv2.rectangle(annotated, (panel_x1, panel_y1), (panel_x1 + panel_w, panel_y1 + panel_h), (0, 220, 255), 1)

        # HUD Title
        cv2.putText(annotated, "EXTRACTED SCOREBOARD TELEMETRY", (panel_x1 + 15, panel_y1 + 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)

        # Player Lines
        row_y = panel_y1 + 55
        for p in players_state:
            p_idx = p["player_idx"]
            name = p.get("name", f"PLAYER_{p_idx+1}")
            tot = p.get("total_score", "--")
            conf = p.get("confidence", 0.8)
            val_stat = p.get("validation_status", "VALID")

            stat_color = (0, 255, 0) if val_stat == "VALID" else (0, 165, 255)

            p_line = f"P{p_idx+1}: {name:<10} | F1: {p['frames']['1']['roll1']}/{p['frames']['1']['roll2']} | Tot: {tot} [{val_stat}]"
            cv2.putText(annotated, p_line, (panel_x1 + 15, row_y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, stat_color, 1, cv2.LINE_AA)
            row_y += 32

        return annotated

    def create_video_writer(self, output_path: str, width: int, height: int) -> cv2.VideoWriter:
        """Create an MP4 VideoWriter with standard H.264 / mp4v codec."""
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(output_path, fourcc, self.fps, (width, height))
