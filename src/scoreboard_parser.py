"""
Scoreboard Parser and Structured Data Model.

Transforms raw OCR observations and temporal states into clean, validated,
and human-understandable bowling game scorecards.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import json
from src.validator import BowlingScoreValidator, ValidationResult


@dataclass
class StructuredFrameScore:
    """Represents a single bowling frame (Rolls 1-3, Score, Status)."""
    frame_number: int
    roll1: str
    roll2: str
    roll3: Optional[str]
    cumulative_score: str
    is_strike: bool
    is_spare: bool
    status: str


@dataclass
class StructuredPlayerScorecard:
    """Represents the complete game state of an individual player."""
    player_index: int
    player_name: str
    frames: Dict[str, Dict[str, str]]
    total_score: str
    reliability: float
    validation_status: str


@dataclass
class StructuredScoreboardSnapshot:
    """Represents the complete scoreboard at a specific timestamp/interval."""
    timestamp: float
    frame_index: int
    num_players: int
    players: List[Dict[str, Any]]
    overall_reliability: float
    event_type: str


class ScoreboardParser:
    """
    Parses temporal states and raw OCR extractions into validated structured datasets.
    """

    def __init__(self, validator: Optional[BowlingScoreValidator] = None):
        self.validator = validator or BowlingScoreValidator()

    def parse_player_dict(self, raw_player: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse, normalize, and validate a single player's scorecard dict.
        """
        validated_dict, reliability = self.validator.validate_player_card(raw_player)
        return validated_dict

    def parse_timeline_event(self, raw_event: Dict[str, Any]) -> Dict[str, Any]:
        """
        Parse a temporal timeline event into a verified structured state.
        """
        parsed_players = []
        reliabilities = []

        for p_data in raw_event.get("players", []):
            val_p = self.parse_player_dict(p_data)
            parsed_players.append(val_p)
            reliabilities.append(val_p.get("reliability", 0.8))

        avg_reliability = round(float(sum(reliabilities) / max(1, len(reliabilities))), 3)

        return {
            "start_time": raw_event.get("start_time", 0.0),
            "end_time": raw_event.get("end_time", 0.0),
            "start_frame": raw_event.get("start_frame", 1),
            "end_frame": raw_event.get("end_frame", 1),
            "event_type": raw_event.get("event_type", "STABLE"),
            "overall_reliability": avg_reliability,
            "players": parsed_players
        }

    def parse_full_timeline(self, raw_events: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Parse an entire sequence of timeline states.
        """
        return [self.parse_timeline_event(ev) for ev in raw_events]
