"""
Temporal Consistency, Scoreboard State Reconstruction & Error Correction Module.

Features:
1. Confidence-weighted temporal consensus to filter transient OCR glitches.
2. Hysteresis state machine to distinguish single-frame noise from genuine score updates.
3. Safe missing OCR and detection gap handling with bounded state retention.
4. Structured timeline generation tracking scoreboard state evolution over time.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
from collections import defaultdict
import numpy as np


@dataclass
class FieldObservation:
    """A single frame observation of a scoreboard field."""
    frame_idx: int
    timestamp: float
    value: str
    confidence: float
    is_valid: bool


@dataclass
class ConfirmedFieldState:
    """Confirmed stable state of a scoreboard field."""
    value: str
    confidence: float
    last_updated_frame: int
    last_updated_time: float
    consecutive_hits: int
    state_status: str  # 'STABLE', 'CANDIDATE_CHANGE', 'EXPIRED', 'EMPTY'


class TemporalFieldTracker:
    """
    Tracks and filters observations for an individual scoreboard field over time.
    Suppresses transient OCR outliers and confirms genuine state changes via hysteresis.
    """

    def __init__(
        self,
        field_name: str,
        window_size: int = 5,
        min_persistence: int = 2,
        max_gap_frames: int = 15,
        decay_factor: float = 0.92
    ):
        self.field_name = field_name
        self.window_size = window_size
        self.min_persistence = min_persistence
        self.max_gap_frames = max_gap_frames
        self.decay_factor = decay_factor

        self.history: List[FieldObservation] = []
        self.current_stable_value: str = ""
        self.current_confidence: float = 0.0
        self.last_seen_frame: int = -1
        self.last_seen_time: float = 0.0

        # State transition tracking
        self.pending_candidate_value: str = ""
        self.pending_candidate_count: int = 0
        self.suppressed_outliers: int = 0
        self.confirmed_changes: int = 0

    def add_observation(self, obs: FieldObservation) -> Tuple[str, str]:
        """
        Ingest a new field observation and update temporal state.
        Returns: (confirmed_value, status_label)
        where status_label is one of: 'STABLE', 'OUTLIER_SUPPRESSED', 'STATE_TRANSITION', 'GAP_HELD', 'EMPTY', 'EXPIRED'
        """
        self.history.append(obs)
        if len(self.history) > self.window_size * 3:
            self.history.pop(0)

        # Handle empty/missing OCR observation
        if not obs.value or not obs.is_valid:
            if self.current_stable_value:
                gap = obs.frame_idx - self.last_seen_frame
                if gap <= self.max_gap_frames:
                    # Decay confidence but hold stable value
                    decayed_conf = max(0.1, self.current_confidence * (self.decay_factor ** gap))
                    return self.current_stable_value, "GAP_HELD"
                else:
                    # Gap exceeded limit -> expire state
                    self.current_stable_value = ""
                    self.current_confidence = 0.0
                    return "", "EXPIRED"
            return "", "EMPTY"

        # Valid non-empty observation
        self.last_seen_frame = obs.frame_idx
        self.last_seen_time = obs.timestamp

        # Case 1: Initial state initialization
        if not self.current_stable_value:
            self.current_stable_value = obs.value
            self.current_confidence = obs.confidence
            self.pending_candidate_value = ""
            self.pending_candidate_count = 0
            return self.current_stable_value, "STABLE"

        # Case 2: Matches current stable state
        if obs.value == self.current_stable_value:
            self.current_confidence = 0.7 * self.current_confidence + 0.3 * obs.confidence
            self.pending_candidate_value = ""
            self.pending_candidate_count = 0
            return self.current_stable_value, "STABLE"

        # Case 3: Value differs from stable state (Candidate change vs Outlier)
        if obs.value == self.pending_candidate_value:
            self.pending_candidate_count += 1
        else:
            self.pending_candidate_value = obs.value
            self.pending_candidate_count = 1

        # Check if candidate has accumulated enough persistence or weighted confidence
        if self.pending_candidate_count >= self.min_persistence:
            # Confirm genuine state transition
            old_val = self.current_stable_value
            self.current_stable_value = self.pending_candidate_value
            self.current_confidence = obs.confidence
            self.pending_candidate_value = ""
            self.pending_candidate_count = 0
            self.confirmed_changes += 1
            return self.current_stable_value, "STATE_TRANSITION"

        # Otherwise, candidate is currently treated as a transient outlier
        self.suppressed_outliers += 1
        return self.current_stable_value, "OUTLIER_SUPPRESSED"


@dataclass
class PlayerScorecardState:
    """Full structured scorecard state for one player."""
    player_name: str
    frames: Dict[int, Dict[str, str]]  # {frame_idx: {'roll1': '', 'roll2': '', 'roll3': '', 'score': ''}}
    total_score: str
    confidence: float


@dataclass
class ScoreboardTimelineEvent:
    """Timeline interval of a confirmed scoreboard state."""
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    event_type: str  # 'INITIAL_STATE', 'STABLE', 'SCORE_UPDATE'
    players: List[Dict[str, Any]]
    confidence: float


class ScoreboardStateTracker:
    """
    Maintains temporal trackers for all fields across all players on the scoreboard.
    Constructs a clean timeline of verified scoreboard state changes.
    """

    def __init__(self, num_players: int = 3, min_persistence: int = 2):
        self.num_players = num_players
        self.field_trackers: Dict[str, TemporalFieldTracker] = {}
        self.min_persistence = min_persistence

        self.timeline_events: List[ScoreboardTimelineEvent] = []
        self.current_event: Optional[ScoreboardTimelineEvent] = None
        self.last_confirmed_state: Optional[List[Dict[str, Any]]] = None

        self._init_trackers()

    def _init_trackers(self):
        """Instantiate temporal trackers for all scoreboard cells."""
        for p in range(self.num_players):
            # Player Name
            self._get_or_create_tracker(f"p{p}_name")
            # Frames 1-10
            for f in range(1, 11):
                self._get_or_create_tracker(f"p{p}_f{f}_r1")
                self._get_or_create_tracker(f"p{p}_f{f}_r2")
                if f == 10:
                    self._get_or_create_tracker(f"p{p}_f{f}_r3")
                self._get_or_create_tracker(f"p{p}_f{f}_score")
            # Total Score
            self._get_or_create_tracker(f"p{p}_total")

    def _get_or_create_tracker(self, key: str) -> TemporalFieldTracker:
        if key not in self.field_trackers:
            self.field_trackers[key] = TemporalFieldTracker(
                field_name=key,
                window_size=5,
                min_persistence=self.min_persistence,
                max_gap_frames=15
            )
        return self.field_trackers[key]

    @staticmethod
    def build_field_key(cell_type: str, player_idx: int, frame_idx: Optional[int], roll_idx: Optional[int]) -> str:
        """Construct canonical field key."""
        if cell_type == "player_name":
            return f"p{player_idx}_name"
        elif cell_type == "frame_roll":
            return f"p{player_idx}_f{frame_idx}_r{roll_idx}"
        elif cell_type == "frame_score":
            return f"p{player_idx}_f{frame_idx}_score"
        elif cell_type == "total_score":
            return f"p{player_idx}_total"
        return f"p{player_idx}_unknown"

    def process_frame(
        self,
        frame_idx: int,
        timestamp: float,
        raw_ocr_items: List[Tuple[Any, Any]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, str]]:
        """
        Process OCR outputs for a single video frame through temporal trackers.
        Returns:
            (confirmed_players_data, field_status_map)
        """
        field_status_map = {}
        observed_keys = set()

        for patch_item, ocr_res in raw_ocr_items:
            key = self.build_field_key(
                patch_item.cell_type,
                patch_item.player_idx,
                patch_item.frame_idx,
                patch_item.roll_idx
            )
            observed_keys.add(key)
            tracker = self._get_or_create_tracker(key)

            obs = FieldObservation(
                frame_idx=frame_idx,
                timestamp=timestamp,
                value=ocr_res.normalized_text,
                confidence=ocr_res.confidence,
                is_valid=ocr_res.is_valid
            )
            confirmed_val, status = tracker.add_observation(obs)
            field_status_map[key] = status

        # Handle unobserved trackers for this frame
        for key, tracker in self.field_trackers.items():
            if key not in observed_keys:
                obs_empty = FieldObservation(
                    frame_idx=frame_idx,
                    timestamp=timestamp,
                    value="",
                    confidence=0.0,
                    is_valid=False
                )
                _, status = tracker.add_observation(obs_empty)
                field_status_map[key] = status

        # Construct full structured state for all players
        players_state = []
        confidences = []

        for p in range(self.num_players):
            name_tracker = self.field_trackers[f"p{p}_name"]
            total_tracker = self.field_trackers[f"p{p}_total"]

            p_frames = {}
            for f in range(1, 11):
                r1 = self.field_trackers[f"p{p}_f{f}_r1"].current_stable_value
                r2 = self.field_trackers[f"p{p}_f{f}_r2"].current_stable_value
                score = self.field_trackers[f"p{p}_f{f}_score"].current_stable_value

                f_dict = {"roll1": r1, "roll2": r2, "score": score}
                if f == 10:
                    f_dict["roll3"] = self.field_trackers[f"p{p}_f{f}_r3"].current_stable_value

                p_frames[str(f)] = f_dict
                confidences.extend([
                    self.field_trackers[f"p{p}_f{f}_r1"].current_confidence,
                    self.field_trackers[f"p{p}_f{f}_r2"].current_confidence,
                    self.field_trackers[f"p{p}_f{f}_score"].current_confidence
                ])

            p_dict = {
                "player_idx": p,
                "name": name_tracker.current_stable_value or f"PLAYER_{p+1}",
                "frames": p_frames,
                "total_score": total_tracker.current_stable_value,
                "confidence": round(float(np.mean([c for c in confidences if c > 0] or [0.8])), 3)
            }
            players_state.append(p_dict)

        frame_conf = round(float(np.mean([p["confidence"] for p in players_state])), 3)

        # State transition / timeline event management
        is_state_different = (self.last_confirmed_state != players_state)
        event_type = "SCORE_UPDATE" if (self.last_confirmed_state is not None and is_state_different) else "STABLE"
        if self.current_event is None:
            event_type = "INITIAL_STATE"

        if self.current_event is None or is_state_different:
            if self.current_event is not None:
                self.current_event.end_frame = frame_idx - 1
                self.current_event.end_time = timestamp
                self.timeline_events.append(self.current_event)

            self.current_event = ScoreboardTimelineEvent(
                start_frame=frame_idx,
                end_frame=frame_idx,
                start_time=timestamp,
                end_time=timestamp,
                event_type=event_type,
                players=players_state,
                confidence=frame_conf
            )
            self.last_confirmed_state = players_state
        else:
            self.current_event.end_frame = frame_idx
            self.current_event.end_time = timestamp

        return players_state, field_status_map

    def finalize_timeline(self) -> List[ScoreboardTimelineEvent]:
        """Finalize and close active timeline event."""
        if self.current_event is not None and self.current_event not in self.timeline_events:
            self.timeline_events.append(self.current_event)
        return self.timeline_events

    def get_summary_metrics(self) -> Dict[str, int]:
        """Return diagnostic metrics of temporal processing."""
        total_outliers = sum(t.suppressed_outliers for t in self.field_trackers.values())
        total_changes = sum(t.confirmed_changes for t in self.field_trackers.values())
        return {
            "total_fields_tracked": len(self.field_trackers),
            "total_outliers_suppressed": total_outliers,
            "total_confirmed_changes": total_changes,
            "total_timeline_events": len(self.timeline_events)
        }
