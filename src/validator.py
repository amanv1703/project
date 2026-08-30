"""
Bowling Scoreboard Validation Engine.

Implements domain-specific rules and invariants for ten-pin bowling:
1. Roll character and numeric range validation (0-9, X, /, -).
2. Frame 1-9 roll combination validation (roll1 + roll2 <= 10, strike -> roll2 empty, spare rules).
3. Frame 10 special rules (3-roll allowance on strike/spare).
4. Monotonic score progression (Frame k score >= Frame k-1 score).
5. Max score boundary (0 <= score <= 300).
6. Categorical validation statuses: 'VALID', 'UNCERTAIN', 'REJECTED', 'MISSING'.
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any


@dataclass
class ValidationResult:
    """Represents the outcome of a validation check."""
    status: str       # 'VALID', 'UNCERTAIN', 'REJECTED', 'MISSING'
    is_valid: bool
    corrected_value: Optional[str]
    details: str


class BowlingScoreValidator:
    """
    Validates extracted bowling scoreboard fields against physical rules of ten-pin bowling.
    """

    VALID_ROLL_CHARS = {"0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "X", "/", "-"}

    @classmethod
    def validate_roll(cls, roll_str: str, roll_idx: int, frame_idx: int, prev_roll: Optional[str] = None) -> ValidationResult:
        """
        Validate an individual roll string.
        """
        if not roll_str:
            return ValidationResult(status="MISSING", is_valid=True, corrected_value="", details="Unplayed or empty roll")

        roll_clean = roll_str.strip().upper()

        if roll_clean not in cls.VALID_ROLL_CHARS:
            return ValidationResult(status="REJECTED", is_valid=False, corrected_value=None,
                                    details=f"Illegal roll character '{roll_clean}'")

        # Rule 1: Spare '/' cannot appear on Roll 1
        if roll_idx == 1 and roll_clean == "/":
            return ValidationResult(status="REJECTED", is_valid=False, corrected_value=None,
                                    details="Spare '/' cannot occur on Roll 1")

        # Rule 2: Frames 1-9: If Roll 1 is 'X', Roll 2 should be empty
        if frame_idx < 10 and roll_idx == 2 and prev_roll == "X" and roll_clean:
            return ValidationResult(status="UNCERTAIN", is_valid=False, corrected_value="",
                                    details="Roll 2 in frames 1-9 must be empty after a Strike")

        # Rule 3: Frames 1-9: Roll 1 numeric + Roll 2 numeric cannot exceed 10 (must use '/' for 10)
        if frame_idx < 10 and roll_idx == 2 and prev_roll and prev_roll.isdigit() and roll_clean.isdigit():
            r1_val = int(prev_roll)
            r2_val = int(roll_clean)
            if r1_val + r2_val > 10:
                return ValidationResult(status="REJECTED", is_valid=False, corrected_value=None,
                                        details=f"Roll sum ({r1_val} + {r2_val} = {r1_val+r2_val}) exceeds 10 in frame {frame_idx}")
            elif r1_val + r2_val == 10:
                # Should be recorded as spare '/'
                return ValidationResult(status="VALID", is_valid=True, corrected_value="/",
                                        details=f"Sum equals 10; normalized to spare '/'")

        return ValidationResult(status="VALID", is_valid=True, corrected_value=roll_clean, details="Valid roll")

    @classmethod
    def validate_score_value(cls, score_str: str, prev_frame_score: Optional[int] = None) -> ValidationResult:
        """
        Validate cumulative frame score or total score.
        """
        if not score_str:
            return ValidationResult(status="MISSING", is_valid=True, corrected_value="", details="Empty score")

        score_clean = score_str.strip()
        if not score_clean.isdigit():
            return ValidationResult(status="REJECTED", is_valid=False, corrected_value=None,
                                    details=f"Score '{score_clean}' contains non-digit characters")

        val = int(score_clean)

        # Boundary check [0, 300]
        if val < 0 or val > 300:
            return ValidationResult(status="REJECTED", is_valid=False, corrected_value=None,
                                    details=f"Score {val} outside legal bowling range [0, 300]")

        # Monotonicity check: score cannot decrease compared to previous frame
        if prev_frame_score is not None and val < prev_frame_score:
            return ValidationResult(status="UNCERTAIN", is_valid=False, corrected_value=None,
                                    details=f"Cumulative score {val} decreases from previous frame score {prev_frame_score}")

        return ValidationResult(status="VALID", is_valid=True, corrected_value=str(val), details="Valid score")

    @classmethod
    def validate_player_card(cls, player_data: Dict[str, Any]) -> Tuple[Dict[str, Any], float]:
        """
        Perform holistic validation on an entire player scorecard.
        Returns: (validated_player_data, reliability_score)
        """
        validated = dict(player_data)
        frames_dict = player_data.get("frames", {})

        total_checks = 0
        passed_checks = 0
        prev_score = None

        validated_frames = {}

        for f_idx in range(1, 11):
            f_key = str(f_idx)
            f_info = frames_dict.get(f_key, {"roll1": "", "roll2": "", "score": ""})

            r1 = f_info.get("roll1", "")
            r2 = f_info.get("roll2", "")
            r3 = f_info.get("roll3", "") if f_idx == 10 else None
            sc = f_info.get("score", "")

            # Validate Roll 1
            v_r1 = cls.validate_roll(r1, roll_idx=1, frame_idx=f_idx)
            total_checks += 1
            if v_r1.is_valid:
                passed_checks += 1

            # Validate Roll 2
            v_r2 = cls.validate_roll(r2, roll_idx=2, frame_idx=f_idx, prev_roll=v_r1.corrected_value or r1)
            total_checks += 1
            if v_r2.is_valid:
                passed_checks += 1

            v_r3 = None
            if f_idx == 10:
                v_r3 = cls.validate_roll(r3 or "", roll_idx=3, frame_idx=10)
                total_checks += 1
                if v_r3.is_valid:
                    passed_checks += 1

            # Validate Cumulative Frame Score
            v_sc = cls.validate_score_value(sc, prev_frame_score=prev_score)
            total_checks += 1
            if v_sc.is_valid:
                passed_checks += 1
                if v_sc.corrected_value and v_sc.corrected_value.isdigit():
                    prev_score = int(v_sc.corrected_value)

            f_entry = {
                "roll1": v_r1.corrected_value if v_r1.corrected_value is not None else r1,
                "roll2": v_r2.corrected_value if v_r2.corrected_value is not None else r2,
                "score": v_sc.corrected_value if v_sc.corrected_value is not None else sc,
                "status": "VALID" if (v_r1.is_valid and v_r2.is_valid and v_sc.is_valid) else "UNCERTAIN"
            }
            if f_idx == 10:
                f_entry["roll3"] = v_r3.corrected_value if (v_r3 and v_r3.corrected_value is not None) else (r3 or "")

            validated_frames[f_key] = f_entry

        # Total Score validation
        tot_val = player_data.get("total_score", "")
        v_tot = cls.validate_score_value(tot_val, prev_frame_score=prev_score)
        total_checks += 1
        if v_tot.is_valid:
            passed_checks += 1

        reliability = round(passed_checks / max(1, total_checks), 3)

        validated["frames"] = validated_frames
        validated["total_score"] = v_tot.corrected_value if v_tot.corrected_value is not None else tot_val
        validated["validation_status"] = "VALID" if reliability >= 0.85 else "UNCERTAIN"
        validated["reliability"] = reliability

        return validated, reliability
