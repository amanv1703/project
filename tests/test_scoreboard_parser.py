"""
Unit tests for ScoreboardParser.
"""

import pytest
from src.scoreboard_parser import ScoreboardParser


@pytest.fixture
def parser():
    return ScoreboardParser()


def test_parse_player_dict(parser):
    """Test parsing and normalizing a player dictionary."""
    raw_player = {
        "player_idx": 0,
        "name": "SARAH",
        "frames": {
            "1": {"roll1": "9", "roll2": "/", "score": "20"},
            "2": {"roll1": "7", "roll2": "2", "score": "29"}
        },
        "total_score": "29"
    }

    parsed = parser.parse_player_dict(raw_player)
    assert parsed["name"] == "SARAH"
    assert parsed["total_score"] == "29"
    assert parsed["validation_status"] == "VALID"
    assert parsed["reliability"] > 0.85


def test_parse_timeline_event(parser):
    """Test parsing a single timeline event."""
    raw_event = {
        "start_time": 1.5,
        "end_time": 4.5,
        "start_frame": 3,
        "end_frame": 9,
        "event_type": "STABLE",
        "players": [
            {
                "player_idx": 0,
                "name": "JOHN",
                "frames": {"1": {"roll1": "X", "roll2": "", "score": "30"}},
                "total_score": "30"
            }
        ]
    }

    parsed = parser.parse_timeline_event(raw_event)
    assert parsed["start_time"] == 1.5
    assert parsed["event_type"] == "STABLE"
    assert len(parsed["players"]) == 1
    assert parsed["overall_reliability"] > 0.8


def test_parse_full_timeline(parser):
    """Test parsing an entire sequence of timeline events."""
    raw_events = [
        {
            "start_time": 0.0,
            "end_time": 2.0,
            "event_type": "INITIAL_STATE",
            "players": [{"player_idx": 0, "name": "ALEX", "frames": {}, "total_score": "0"}]
        },
        {
            "start_time": 2.0,
            "end_time": 5.0,
            "event_type": "SCORE_UPDATE",
            "players": [{"player_idx": 0, "name": "ALEX", "frames": {"1": {"roll1": "9", "roll2": "0", "score": "9"}}, "total_score": "9"}]
        }
    ]

    timeline = parser.parse_full_timeline(raw_events)
    assert len(timeline) == 2
    assert timeline[0]["event_type"] == "INITIAL_STATE"
    assert timeline[1]["event_type"] == "SCORE_UPDATE"
