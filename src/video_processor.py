"""
Video Processor and Frame Sampling Module.

Handles:
1. Robust video ingestion and metadata extraction (Width, Height, FPS, Duration, Frame Count).
2. Dynamic temporal frame sampling.
3. Generator-based frame iteration to conserve memory.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Generator, Optional, Tuple, List
import cv2
import numpy as np


@dataclass
class VideoMetadata:
    """Dataclass holding extracted video stream metadata."""
    file_path: str
    width: int
    height: int
    fps: float
    total_frames: int
    duration_sec: float
    is_valid: bool
    details: str = ""


class VideoProcessor:
    """
    Ingests video streams and yields sampled frames with accurate timestamps.
    """

    def __init__(self, video_path: str, sample_fps: float = 2.0):
        self.video_path = Path(video_path)
        self.sample_fps = sample_fps
        self.metadata = self._extract_metadata()

    def _extract_metadata(self) -> VideoMetadata:
        """Extract metadata from video file."""
        if not self.video_path.exists():
            return VideoMetadata(
                file_path=str(self.video_path),
                width=0, height=0, fps=0.0, total_frames=0, duration_sec=0.0,
                is_valid=False, details=f"File not found: {self.video_path}"
            )

        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            return VideoMetadata(
                file_path=str(self.video_path),
                width=0, height=0, fps=0.0, total_frames=0, duration_sec=0.0,
                is_valid=False, details="Failed to open video file via OpenCV"
            )

        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps if fps > 0 else 0.0

        cap.release()

        return VideoMetadata(
            file_path=str(self.video_path),
            width=w,
            height=h,
            fps=round(fps, 2),
            total_frames=total_frames,
            duration_sec=round(duration, 2),
            is_valid=True,
            details="Video opened successfully"
        )

    def iterate_frames(self) -> Generator[Tuple[int, float, np.ndarray], None, None]:
        """
        Yields (frame_index, timestamp_sec, frame_bgr) according to sampling configuration.
        """
        if not self.metadata.is_valid:
            return

        cap = cv2.VideoCapture(str(self.video_path))
        fps = self.metadata.fps if self.metadata.fps > 0 else 30.0
        stride = max(1, int(round(fps / self.sample_fps))) if self.sample_fps > 0 else 1

        frame_idx = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % stride == 0:
                timestamp = round(frame_idx / fps, 3)
                yield (frame_idx, timestamp, frame)

            frame_idx += 1

        cap.release()
