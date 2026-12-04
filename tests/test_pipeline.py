"""End-to-end synthetic video rendering test (no YOLO weight downloads)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from somantk.demo.renderer import process_video
from somantk.perception.detector import Detection


class _FakeDetector:
    """Deterministic synthetic detector simulating an approaching forklift and stationary worker."""

    def __init__(self) -> None:
        self._frame = 0

    def detect(self, _frame_bgr: np.ndarray) -> tuple[list[Detection], float]:
        f = self._frame
        self._frame += 1
        fl_x = 40.0 + 12.0 * f
        dets = [
            Detection(fl_x, 120.0, fl_x + 80.0, 200.0, "forklift", 0.85, "forklift"),
            Detection(240.0, 130.0, 280.0, 190.0, "person", 0.90, "person"),
        ]
        return dets, 5.0


def test_process_video_produces_playable_mp4_and_summary(tmp_path: Path) -> None:
    in_mp4 = tmp_path / "synthetic_in.mp4"
    out_mp4 = tmp_path / "synthetic_out.mp4"
    summary_json = tmp_path / "summary.json"

    writer = cv2.VideoWriter(str(in_mp4), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for _ in range(15):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()

    summary = process_video(
        input_video=in_mp4,
        output_video=out_mp4,
        detector=_FakeDetector(),
        summary_json_path=summary_json,
    )

    assert out_mp4.exists() and out_mp4.stat().st_size > 0
    assert summary_json.exists()
    assert summary.total_frames == 15
    assert summary.total_unique_tracks_created == 2
    assert summary.risk_frame_counts.get("HIGH", 0) > 0
