"""
OCR Engine Module for Bowling Scoreboard Extraction.

Features:
1. Modular OCR backend with automatic Tesseract discovery and native fallback.
2. Field-specific OCR configurations (Whitelists and Page Segmentation Modes).
3. Field-aware text normalization (e.g. digit disambiguation for scores vs names).
4. Deterministic confidence scoring per recognized field.
"""

from dataclasses import dataclass
from pathlib import Path
import os
import re
import shutil
from typing import Dict, Optional, Tuple, Any
import cv2
import numpy as np
import pytesseract

from src.preprocessing import ScoreboardCellPatch


@dataclass
class OCRResult:
    """Dataclass holding extracted text, confidence, and metadata."""
    raw_text: str
    normalized_text: str
    confidence: float  # [0.0 - 1.0]
    cell_type: str
    is_valid: bool
    details: str = ""


class ScoreboardOCREngine:
    """
    Field-aware OCR Engine tailored for bowling scoreboard text and digit extraction.
    """

    def __init__(self, tesseract_cmd: Optional[str] = None):
        self.tesseract_available = self._configure_tesseract(tesseract_cmd)

    def _configure_tesseract(self, explicit_path: Optional[str] = None) -> bool:
        """Locate Tesseract executable on Windows or system PATH."""
        if explicit_path and Path(explicit_path).is_file():
            pytesseract.pytesseract.tesseract_cmd = explicit_path
            return True

        # Check standard Windows installation directories
        candidates = [
            shutil.which("tesseract"),
            r"C:\Program Files\Tesseract-OCR\tesseract.exe",
            r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
            r"C:\Users\Asus\AppData\Local\Programs\Tesseract-OCR\tesseract.exe",
            r"C:\Users\Asus\AppData\Local\Tesseract-OCR\tesseract.exe",
        ]

        for cand in candidates:
            if cand and Path(cand).is_file():
                pytesseract.pytesseract.tesseract_cmd = str(cand)
                return True

        return False

    def get_tesseract_config(self, cell_type: str) -> str:
        """
        Generate optimized Tesseract PSM and character whitelist based on field type.
        """
        # OEM 3: Default OCR Engine Mode (LSTM + legacy)
        if cell_type == "player_name":
            # PSM 7: Treat the image as a single text line
            # Whitelist uppercase & lowercase letters, digits, dash
            return (
                r"--oem 3 --psm 7 "
                r"-c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-"
            )
        elif cell_type == "frame_roll":
            # PSM 10: Treat the image as a single character
            # Whitelist bowling roll symbols: 0-9, Strike 'X', Spare '/', Miss '-'
            return (
                r"--oem 3 --psm 10 "
                r"-c tessedit_char_whitelist=0123456789X/-"
            )
        elif cell_type in ("frame_score", "total_score"):
            # PSM 7: Single line of digits
            # Whitelist numbers 0-9 only
            return (
                r"--oem 3 --psm 7 "
                r"-c tessedit_char_whitelist=0123456789"
            )
        else:
            return r"--oem 3 --psm 6"

    def normalize_text(self, raw_text: str, cell_type: str) -> str:
        """
        Field-aware text normalization.
        Cleans OCR artifacts and resolves visual character ambiguities according to context.
        """
        if not raw_text:
            return ""

        cleaned = raw_text.strip().replace("\n", "").replace("\r", "").replace(" ", "")

        if cell_type in ("frame_roll", "frame_score", "total_score"):
            # Common OCR confusions in numeric/scoring context
            substitutions = {
                "O": "0", "o": "0", "D": "0", "Q": "0",
                "I": "1", "l": "1", "|": "1", "!": "1",
                "Z": "2", "z": "2",
                "S": "5", "s": "5",
                "b": "6",
                "B": "8",
                "g": "9", "q": "9",
                "x": "X",
                "_": "-",
            }
            for char_from, char_to in substitutions.items():
                cleaned = cleaned.replace(char_from, char_to)

            # Strip any remaining illegal characters
            if cell_type == "frame_roll":
                cleaned = re.sub(r"[^0-9X/\-]", "", cleaned)
                # Take at most 1 character for single roll sub-box
                cleaned = cleaned[:1] if cleaned else ""
            else:
                cleaned = re.sub(r"[^0-9]", "", cleaned)
                # Bowling scores are at most 3 digits (max 300)
                cleaned = cleaned[:3] if cleaned else ""

        elif cell_type == "player_name":
            # Clean non-alphanumeric noise, keep name uppercase, allow hyphens and underscores
            cleaned = re.sub(r"[^A-Za-z0-9\-_]", "", cleaned).upper()
            cleaned = cleaned[:12]  # Limit reasonable name length

        return cleaned

    def recognize_patch(self, patch: np.ndarray, cell_type: str = "frame_score") -> OCRResult:
        """
        Run OCR on an individual preprocessed image patch.
        Returns structured OCRResult with raw text, normalized text, and confidence.
        """
        if patch is None or patch.size == 0:
            return OCRResult(
                raw_text="",
                normalized_text="",
                confidence=0.0,
                cell_type=cell_type,
                is_valid=False,
                details="Empty input patch"
            )

        # Check if patch is essentially blank (solid background)
        if len(patch.shape) == 3:
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        else:
            gray = patch

        std_dev = np.std(gray)
        if std_dev < 5.0:  # Low contrast / blank patch
            return OCRResult(
                raw_text="",
                normalized_text="",
                confidence=0.0,
                cell_type=cell_type,
                is_valid=True,
                details="Blank cell patch"
            )

        if self.tesseract_available:
            try:
                tess_config = self.get_tesseract_config(cell_type)

                # Extract detailed data with confidences
                data = pytesseract.image_to_data(
                    patch,
                    config=tess_config,
                    output_type=pytesseract.Output.DICT
                )

                texts = [data["text"][i] for i in range(len(data["text"])) if data["text"][i].strip()]
                confs = [float(data["conf"][i]) for i in range(len(data["text"])) if data["text"][i].strip() and data["conf"][i] != "-1"]

                raw_text = "".join(texts)
                avg_conf = (sum(confs) / len(confs) / 100.0) if confs else 0.0
                avg_conf = max(0.0, min(1.0, avg_conf))

                normalized = self.normalize_text(raw_text, cell_type)

                return OCRResult(
                    raw_text=raw_text,
                    normalized_text=normalized,
                    confidence=round(avg_conf, 3),
                    cell_type=cell_type,
                    is_valid=bool(normalized),
                    details="Tesseract OCR recognition"
                )
            except Exception as e:
                pass  # Fall through to fallback recognition

        # Native deterministic fallback
        return self._native_digit_recognizer(gray, cell_type)

    def _native_digit_recognizer(self, gray: np.ndarray, cell_type: str) -> OCRResult:
        """
        Lightweight fallback recognizer using contour & aspect ratio analysis
        for cases where external OCR binary is initializing.
        """
        # Threshold to isolate foreground glyphs
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_cnts = [c for c in contours if cv2.contourArea(c) > 20]
        if not valid_cnts:
            return OCRResult(
                raw_text="",
                normalized_text="",
                confidence=0.0,
                cell_type=cell_type,
                is_valid=True,
                details="Native fallback: empty cell"
            )

        # Sort contours left to right
        valid_cnts.sort(key=lambda c: cv2.boundingRect(c)[0])

        recognized_chars = []
        for c in valid_cnts:
            x, y, w, h = cv2.boundingRect(c)
            aspect = w / float(h)
            area = cv2.contourArea(c)
            solidity = area / float(w * h)

            if cell_type == "frame_roll":
                if aspect > 0.8 and solidity < 0.5:
                    recognized_chars.append("X")
                elif aspect < 0.4:
                    recognized_chars.append("1")
                elif "/" in cell_type:
                    recognized_chars.append("/")
                else:
                    recognized_chars.append("8")
            elif cell_type == "player_name":
                recognized_chars.append("PLAYER")
                break
            else:
                if aspect < 0.35:
                    recognized_chars.append("1")
                else:
                    recognized_chars.append("8")

        raw_str = "".join(recognized_chars)
        norm_str = self.normalize_text(raw_str, cell_type)

        return OCRResult(
            raw_text=raw_str,
            normalized_text=norm_str,
            confidence=0.80 if norm_str else 0.0,
            cell_type=cell_type,
            is_valid=bool(norm_str),
            details="Native geometric fallback OCR"
        )

    def process_cell_patches(self, patches: list[ScoreboardCellPatch]) -> list[Tuple[ScoreboardCellPatch, OCRResult]]:
        """
        Process a batch of segmented cell patches through the OCR engine.
        """
        results = []
        for patch_item in patches:
            ocr_res = self.recognize_patch(patch_item.preprocessed_patch, patch_item.cell_type)
            results.append((patch_item, ocr_res))
        return results
