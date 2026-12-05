"""Unit tests for the Somantk AI FastAPI web application (using synthetic video & fake detector)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient

from somantk.demo.api import AppSettings, create_app
from somantk.perception.detector import Detection


class _FakeDetector:
    def __init__(self) -> None:
        self._f = 0

    def detect(self, _frame_bgr: np.ndarray) -> tuple[list[Detection], float]:
        f = self._f
        self._f += 1
        fl_x = 30.0 + 10.0 * f
        return [
            Detection(fl_x, 100.0, fl_x + 70.0, 180.0, "forklift", 0.85, "forklift"),
            Detection(210.0, 110.0, 250.0, 175.0, "person", 0.90, "person"),
        ], 4.0


def _make_sample_mp4(path: Path, n_frames: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15.0, (320, 240))
    for _ in range(n_frames):
        writer.write(np.zeros((240, 320, 3), dtype=np.uint8))
    writer.release()


def test_api_health_samples_and_end_to_end_sample_analysis(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    _make_sample_mp4(samples_dir / "abc_run_10.ceiling_00.rgb.mp4", n_frames=12)

    settings = AppSettings(
        samples_dir=samples_dir,
        calibration_dir=tmp_path / "cal",
        jobs_dir=tmp_path / "jobs",
        max_upload_mb=1,
        max_frames=30,
    )
    client = TestClient(create_app(detector=_FakeDetector(), settings=settings))

    # Dashboard HTML & Health
    assert client.get("/").status_code == 200
    h = client.get("/api/health").json()
    assert h["status"] == "ok"
    assert h["samples_available"] == 1

    # Samples listing
    s = client.get("/api/samples").json()["samples"]
    assert len(s) == 1
    assert s[0]["id"] == "sample_00"
    assert "path" not in s[0]  # Internal path never exposed!

    # Run sample analysis in uncalibrated 2D mode
    resp = client.post(
        "/api/analyze",
        data={"sample_id": "sample_00", "mode": "uncalibrated", "max_frames": "12"},
    )
    assert resp.status_code == 200
    body = resp.json()
    job_id = body["job_id"]
    assert body["calibration_mode"] == "uncalibrated_2d"
    assert body["total_frames"] == 12
    assert len(body["risk_timeline_sample"]) > 0
    assert "explanation" in body["risk_timeline_sample"][0]

    # Fetch job JSON, video, and downloadable report
    assert client.get(f"/api/jobs/{job_id}").status_code == 200
    vid_resp = client.get(f"/api/jobs/{job_id}/video")
    assert vid_resp.status_code == 200
    assert len(vid_resp.content) > 0
    assert client.get(f"/api/jobs/{job_id}/report").status_code == 200

    # Path traversal / invalid job_id rejected
    assert client.get("/api/jobs/not-valid!").status_code == 400


def test_api_upload_size_limit_and_extension_guard(tmp_path: Path) -> None:
    settings = AppSettings(
        samples_dir=tmp_path / "samples",
        calibration_dir=tmp_path / "cal",
        jobs_dir=tmp_path / "jobs",
        max_upload_mb=1,
    )
    client = TestClient(create_app(detector=_FakeDetector(), settings=settings))

    # Disallowed extension
    r_bad_ext = client.post(
        "/api/analyze",
        files={"video": ("malware.exe", b"1234", "application/octet-stream")},
    )
    assert r_bad_ext.status_code == 400

    # Oversized upload (> 1 MiB)
    r_big = client.post(
        "/api/analyze",
        files={"video": ("huge.mp4", b"\x00" * (1024 * 1024 + 512), "video/mp4")},
    )
    assert r_big.status_code == 413

    # Calibrated mode without calibration_file rejected
    sample_mp4 = tmp_path / "tiny.mp4"
    _make_sample_mp4(sample_mp4, n_frames=5)
    r_nocal = client.post(
        "/api/analyze",
        data={"mode": "calibrated"},
        files={"video": ("tiny.mp4", sample_mp4.read_bytes(), "video/mp4")},
    )
    assert r_nocal.status_code == 400
