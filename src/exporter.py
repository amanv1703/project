"""
Structured Data Exporter and Report Generator.

Exports validated scoreboard data to:
1. output/final/scoreboard_data.json
2. output/final/scoreboard_data.csv
3. Human-readable formatted terminal dashboard summary with performance telemetry.
"""

from typing import Dict, List, Optional, Any
from pathlib import Path
import json
import pandas as pd


class ScoreboardExporter:
    """
    Serializes structured scoreboard results and prints execution summaries.
    """

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.final_dir = self.output_dir / "final"
        self.final_dir.mkdir(parents=True, exist_ok=True)

    def export_json(self, video_name: str, timeline_states: List[Dict[str, Any]], performance_metrics: Optional[Dict[str, Any]] = None) -> Path:
        """
        Export verified scoreboard states to clean structured JSON.
        """
        json_path = self.final_dir / "scoreboard_data.json"

        payload = {
            "video_file": video_name,
            "performance_metrics": performance_metrics or {},
            "total_states": len(timeline_states),
            "scoreboard_timeline": timeline_states,
            "final_game_state": timeline_states[-1]["players"] if timeline_states else []
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        return json_path

    def export_csv(self, timeline_states: List[Dict[str, Any]]) -> Path:
        """
        Export flattened tabular records to CSV for easy inspection in spreadsheet tools.
        """
        csv_path = self.final_dir / "scoreboard_data.csv"

        rows = []
        for state in timeline_states:
            s_time = state.get("start_time", 0.0)
            e_time = state.get("end_time", 0.0)
            ev_type = state.get("event_type", "STABLE")

            for p in state.get("players", []):
                row = {
                    "start_time_s": s_time,
                    "end_time_s": e_time,
                    "event_type": ev_type,
                    "player_idx": p.get("player_idx", 0),
                    "player_name": p.get("name", ""),
                    "total_score": p.get("total_score", ""),
                    "reliability": p.get("reliability", 0.0),
                    "validation_status": p.get("validation_status", "VALID")
                }
                # Add frame 1-10 rolls & scores
                frames = p.get("frames", {})
                for f_num in range(1, 11):
                    f_data = frames.get(str(f_num), {})
                    row[f"f{f_num}_r1"] = f_data.get("roll1", "")
                    row[f"f{f_num}_r2"] = f_data.get("roll2", "")
                    if f_num == 10:
                        row[f"f{f_num}_r3"] = f_data.get("roll3", "")
                    row[f"f{f_num}_score"] = f_data.get("score", "")

                rows.append(row)

        df = pd.DataFrame(rows)
        df.to_csv(csv_path, index=False)
        return csv_path

    def print_terminal_summary(
        self,
        video_name: str,
        timeline_states: List[Dict[str, Any]],
        json_path: Path,
        csv_path: Path,
        perf: Dict[str, Any]
    ):
        """
        Print formatted human-readable terminal dashboard.
        """
        print("\n" + "=" * 70)
        print("        FOG COMPUTER VISION - SCOREBOARD EXTRACTION COMPLETE")
        print("=" * 70)
        print(f" Source Video       : {video_name}")
        print(f" Frames Processed   : {perf.get('frames_processed', 0)} frames ({perf.get('video_duration_s', 0.0):.2f}s duration)")
        print(f" Processing Time    : {perf.get('processing_time_s', 0.0):.2f} seconds ({perf.get('processing_fps', 0.0):.1f} FPS)")
        print(f" Detection Success  : {perf.get('detection_success_count', 0)}/{perf.get('frames_processed', 0)}")
        print(f" Total States Found : {len(timeline_states)}")
        print(f" Output JSON        : {json_path}")
        print(f" Output CSV         : {csv_path}")
        print("-" * 70)

        if not timeline_states:
            print(" [WARNING] No confirmed scoreboard states extracted.")
            print("=" * 70 + "\n")
            return

        final_state = timeline_states[-1]
        print(f" FINAL CONFIRMED SCOREBOARD STATE (Time: {final_state.get('start_time', 0.0)}s - {final_state.get('end_time', 0.0)}s):")
        print("-" * 70)

        for p in final_state.get("players", []):
            p_name = p.get("name", "PLAYER")
            p_tot = p.get("total_score", "--")
            rel = p.get("reliability", 0.0)
            status = p.get("validation_status", "VALID")

            print(f" >> Player: {p_name:<12} | Total Score: {p_tot:<4} | Status: [{status}] (Reliability: {rel:.2f})")

            # Print frame summary
            frame_roll_strs = []
            frames = p.get("frames", {})
            for f in range(1, 11):
                f_info = frames.get(str(f), {})
                r1 = f_info.get("roll1", "-") or "-"
                r2 = f_info.get("roll2", "-") or "-"
                if f == 10:
                    r3 = f_info.get("roll3", "-") or "-"
                    frame_roll_strs.append(f"F{f}:[{r1}|{r2}|{r3}]")
                else:
                    frame_roll_strs.append(f"F{f}:[{r1}|{r2}]")

            print("    " + " ".join(frame_roll_strs[:5]))
            print("    " + " ".join(frame_roll_strs[5:]))
            print("")

        print("=" * 70 + "\n")
