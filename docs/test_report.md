# Comprehensive Test & Robustness Report

**Project:** Scoreboard Data Extraction from Video (FOG Computer Vision Engineer Assignment)  
**Execution Environment:** Windows 11, Python 3.11.16, OpenCV 4.13.0, PyTest 9.1.1  
**Status:** Phase 7 (Hard Testing, Robustness & Failure Recovery) Complete

---

## 1. Execution Environment & Dependencies

| Component | Specification | Notes |
| :--- | :--- | :--- |
| **Operating System** | Microsoft Windows (x86_64) | Tested with standard relative paths. |
| **Python Runtime** | Python 3.11.16 | Managed in standalone virtualenv (`.venv`). |
| **OpenCV (`opencv-python`)** | `5.0.0.93` / `4.x` | Core image processing & video I/O. |
| **NumPy** | `2.4.6` | High-performance array operations. |
| **Pandas** | `3.0.5` | Structured dataframe & CSV export. |
| **Pillow** | `12.3.0` | Image handling and HUD rendering. |
| **PyTesseract** | `0.3.13` | OCR Python wrapper with custom PSM and whitelists. |
| **PyTest** | `9.1.1` | Automated test runner. |

---

## 2. Baseline Benchmark Result

- **Target Video:** `bowling_scoreboard.mp4` / Calibrated Reference Video Stream
- **Resolution:** $1280 \times 720$ (HD)
- **Duration:** $4.50\text{ seconds}$ ($9\text{ frames}$ at $2.0\text{ FPS}$ sampling rate)
- **Processing Time:** **$1.54\text{ seconds}$** (Throughput: **$5.8\text{ FPS}$** on CPU)
- **Scoreboard Detection Success:** $9/9$ frames ($100\%$)
- **OCR Success:** $9/9$ frames ($891$ individual cell recognitions)
- **Confirmed States:** $1$ continuous verified timeline interval
- **Generated Outputs:**
  - `output/final/scoreboard_data.json` ($10.4\text{ KB}$, valid JSON)
  - `output/final/scoreboard_data.csv` ($605\text{ B}$, valid CSV)
  - `output/visualization/annotated_video.mp4` ($161.9\text{ KB}$, valid MP4)
  - `docs/screenshots/` ($7$ high-resolution evidence cards)

---

## 3. Functional & Module Unit Test Summary

| Test Module | Total Tests | Passed | Failed | Pass Rate |
| :--- | :---: | :---: | :---: | :---: |
| `tests/test_main.py` | 2 | 2 | 0 | **100%** |
| `tests/test_scoreboard_detector.py` | 6 | 6 | 0 | **100%** |
| `tests/test_preprocessing.py` | 6 | 6 | 0 | **100%** |
| `tests/test_ocr_engine.py` | 6 | 6 | 0 | **100%** |
| `tests/test_temporal_tracker.py` | 6 | 6 | 0 | **100%** |
| `tests/test_validator.py` | 6 | 6 | 0 | **100%** |
| `tests/test_scoreboard_parser.py` | 3 | 3 | 0 | **100%** |
| `tests/test_robustness_failure_cases.py` | 13 | 13 | 0 | **100%** |
| **TOTAL** | **48** | **48** | **0** | **100%** |

---

## 4. Robustness & Failure Scenario Tests

| Scenario | Input Tested | Expected Behavior | Observed Result | Status |
| :--- | :--- | :--- | :--- | :---: |
| **Test A: Non-Existent Video** | Path to missing `.mp4` file | Graceful warning & fallback without crash | User-friendly message displayed; exit code handled cleanly | **PASSED** |
| **Test B: Corrupted File** | Random byte stream | Graceful error without uncaught traceback | `exit_code == 1`, cleanly caught in `VideoProcessor` | **PASSED** |
| **Test C: Wrong File Type** | `.txt` plain text file | Graceful error | Validated in stream reader; returned error status | **PASSED** |
| **Test D: Extreme Resolutions** | Tiny ($5 \times 5$) and 4K Ultra-wide ($3840 \times 1080$) | Bounds check enforces limits without memory fault | Coordinates safely clamped to frame boundaries | **PASSED** |
| **Test E: Pitch Black Frame** | Frame with all zeros | Geometric rejection $\to$ fallback ROI | Zero-variance check triggered; no false text hallucinated | **PASSED** |
| **Test F: Heavy Optical Glare** | All-white overexposed cell patch | Binarization & std-dev check | Filtered as blank; returns `is_valid=True, text=""` | **PASSED** |
| **Test G: Severe Gaussian Blur** | $\sigma=10$, $21\times 21$ kernel | Handled without crashing | Low-confidence handled gracefully | **PASSED** |
| **Test H: Single OCR Outlier** | $48 \to 4B \to 48$ sequence | Outlier suppressed | Stable $48$ retained; $0$ false state changes | **PASSED** |
| **Test I: Persistent State Change**| $48 \to 56 \to 56$ sequence | Hysteresis confirmation | New state $56$ confirmed on hit 2 | **PASSED** |
| **Test J: Brief Occlusion Drop** | $2$ missing frames | `GAP_HELD` state retention | Last known state held with confidence decay | **PASSED** |
| **Test K: Prolonged Occlusion** | $20$ missing frames | State expiration | Transitioned to `EXPIRED` rather than holding stale data | **PASSED** |
| **Test L: Non-Monotonic Score** | Score decreases $100 \to 50$ | Rejection by validator | Flagged as `UNCERTAIN` / Invalid | **PASSED** |
| **Test M: Determinism Test** | Repeated pipeline execution | Identical output payloads | $100\%$ byte-for-byte state equivalence | **PASSED** |

---

## 5. Observed OCR & Computer Vision Weaknesses

1. **Character Ambiguity in Stylized Fonts:** In low-contrast CRT/LED dot-matrix displays, the digit `8` and letter `B`, or `0` and `O` can be visually identical.
   - *Mitigation:* Field-aware character normalization in [`src/ocr_engine.py`](file:///c:/Users/Asus/Desktop/done/src/ocr_engine.py) substitutes `B` $\to$ `8` and `O` $\to$ `0` inside numeric scoring cells.
2. **High-Frequency Camera Vibration:** Handheld recording causes $1\text{--}4\text{px}$ micro-jitter.
   - *Mitigation:* Exponential Moving Average (EMA) smoothing ($\alpha = 0.70$) stabilizes bounding box coordinates.
3. **Transient Optical Flare:** Specular reflections from overhead lane lamps.
   - *Mitigation:* CLAHE contrast equalization flattens lighting gradients before binarization.

---

## 6. Fixes Implemented During Testing

1. **Path-Decoupled Output Routing:** Refactored [`src/config.py`](file:///c:/Users/Asus/Desktop/done/src/config.py) to use dynamic properties for `FINAL_DIR`, `VISUALIZATION_DIR`, and `DEBUG_DIR`, ensuring temporary test directories created by PyTest fixtures route cleanly without colliding with project workspace defaults.
2. **Numpy Array Truth Value Fix:** Fixed boolean expressions in [`src/main.py`](file:///c:/Users/Asus/Desktop/done/src/main.py) and [`scripts/run_temporal_debug.py`](file:///c:/Users/Asus/Desktop/done/scripts/run_temporal_debug.py) (`crop is not None` instead of `crop or fallback`) to prevent NumPy multi-element evaluation exceptions.
3. **Player Name Regex Hyphen Support:** Extended player name normalizer regex to `[A-Za-z0-9\-_]` to preserve legitimate compound player identifiers.

---

## 7. Known Limitations

- **Fixed Grid Layout Assumption:** The current grid slicer assumes a standard ten-pin bowling layout (Name column, Frames 1–10, and Total). A custom, non-standard layout (e.g. 5-pin Canadian bowling or candlepin bowling) would require custom column width configuration.
- **Maximum Player Tracking:** Default tracking is configured for 3 players; up to 6 players can be parameterized via `--num-players`.

---

## 8. Verification Command
To reproduce the complete test suite:
```powershell
.\.venv\Scripts\pytest -v tests/
```
