"""
End-to-End Integration and CLI tests for main application entry point.
"""

import pytest
from pathlib import Path
from src.main import run_pipeline
from src.config import config


def test_main_pipeline_execution(tmp_path):
    """Test full end-to-end pipeline execution and output artifact generation."""
    out_dir = tmp_path / "test_output"

    exit_code = run_pipeline(
        input_video="input/bowling_scoreboard.mp4",
        output_dir=str(out_dir),
        sample_fps=2.0,
        num_players=2,
        visualize=True,
        debug=True,
        demo_mode=True
    )

    assert exit_code == 0

    # Verify final files exist
    final_json = out_dir / "final" / "scoreboard_data.json"
    final_csv = out_dir / "final" / "scoreboard_data.csv"
    annotated_vid = out_dir / "visualization" / "annotated_video.mp4"

    assert final_json.exists()
    assert final_csv.exists()
    assert annotated_vid.exists()

    assert final_json.stat().st_size > 0
    assert final_csv.stat().st_size > 0
    assert annotated_vid.stat().st_size > 0


def test_invalid_video_error_handling(tmp_path):
    """Test graceful failure when video is corrupt or unreadable."""
    corrupt_file = tmp_path / "corrupt.mp4"
    corrupt_file.write_text("not a real video")

    exit_code = run_pipeline(
        input_video=str(corrupt_file),
        output_dir=str(tmp_path / "corrupt_out"),
        visualize=False
    )

    assert exit_code == 1
