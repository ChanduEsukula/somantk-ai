"""Annotated MP4 video renderer and end-to-end Phase 2/4 MVP pipeline.

Overlays:
  - Bounding boxes, canonical class labels, confidence scores, persistent Track IDs
  - Historical trajectories (fading polylines)
  - Predicted future trajectories (1s, 2s, 3s constant-velocity vectors)
  - Pairwise interaction lines + Heuristic Risk indicator (LOW / MEDIUM / HIGH)
  - Calibration mode (`Calibrated z=0 (m)` vs `Uncalibrated 2D`), Data Quality state
  - Estimated TTCA (seconds), frame timestamp, and model inference latency (ms)
  - Automatic browser-compatible H.264 (`libx264`, `yuv420p`, `+faststart`) transcode via ffmpeg
"""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np
from pydantic import BaseModel, Field

from somantk.dynamics.projection import CalibratedCamera
from somantk.dynamics.tracker import ByteTracker, Track
from somantk.forecasting.collision_risk import (
    CollisionRiskEngine,
    FrameRiskAssessment,
    HeuristicRiskLevel,
)
from somantk.perception.detector import Detection

COLOR_BY_CLASS: dict[str, tuple[int, int, int]] = {
    "forklift": (0, 165, 255),  # Orange (BGR)
    "person": (255, 215, 0),  # Cyan-Blue (BGR)
}

COLOR_BY_RISK: dict[HeuristicRiskLevel, tuple[int, int, int]] = {
    HeuristicRiskLevel.LOW: (60, 180, 75),  # Green (BGR)
    HeuristicRiskLevel.MEDIUM: (0, 200, 255),  # Amber (BGR)
    HeuristicRiskLevel.HIGH: (40, 40, 235),  # Red (BGR)
}


class DetectorProtocol(Protocol):
    """Minimal detector interface for production and unit-test dependency injection."""

    def detect(self, frame_bgr: np.ndarray) -> tuple[list[Detection], float]: ...


class VideoRunSummary(BaseModel):
    """Structured telemetry and explainable risk summary for one processed video."""

    input_video: str
    output_video: str
    calibration_mode: str = "uncalibrated_2d"
    h264_transcoded: bool = False
    total_frames: int
    fps: float
    resolution_wh: list[int]
    total_detections_by_class: dict[str, int]
    total_unique_tracks_created: int
    risk_frame_counts: dict[str, int]
    data_quality_counts: dict[str, int] = Field(default_factory=dict)
    peak_heuristic_risk: str = "LOW"
    min_estimated_ttca_sec: float | None
    min_calibrated_sep_m: float | None = None
    mean_inference_ms: float
    p95_inference_ms: float
    mean_total_frame_ms: float
    effective_fps: float
    risk_timeline_sample: list[dict[str, Any]] = Field(default_factory=list)
    alert_events: list[dict[str, Any]] = Field(default_factory=list)
    engineering_disclaimer: str = (
        "Engineering prototype only — NOT a certified industrial safety system. "
        "Risk tiers are deterministic constant-velocity heuristics, not calibrated probabilities. "
        "Calibrated z=0 estimates represent ground-plane center separation (not exact object-boundary "
        "clearance) and carry ~0.7-1.6m forklift chassis projection offset."
    )


def draw_annotated_frame(
    frame_bgr: np.ndarray,
    tracks: list[Track],
    assessment: FrameRiskAssessment,
    inference_ms: float,
    horizons_sec: tuple[float, ...] = (1.0, 2.0, 3.0),
) -> np.ndarray:
    """Draw detections, tracks, trajectories, predicted paths, and HUD onto a BGR frame."""
    canvas = frame_bgr.copy()
    h_img, w_img = canvas.shape[:2]

    track_by_id = {t.track_id: t for t in tracks}
    for pair in assessment.pairs:
        fl = track_by_id.get(pair.forklift_track_id)
        pe = track_by_id.get(pair.person_track_id)
        if fl is None or pe is None:
            continue
        p1 = (int(round(fl.cx)), int(round(fl.cy)))
        p2 = (int(round(pe.cx)), int(round(pe.cy)))
        r_col = COLOR_BY_RISK[pair.overall_heuristic_risk]
        cv2.line(canvas, p1, p2, r_col, 2, cv2.LINE_AA)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        ttca_txt = (
            f"TTCA~{pair.estimated_ttca_sec:.1f}s"
            if pair.estimated_ttca_sec is not None
            else "diverging"
        )
        sep_txt = (
            f"{pair.calibrated_center_sep_m:.1f}m | "
            if pair.calibrated_center_sep_m is not None
            else ""
        )
        cv2.putText(
            canvas,
            f"{pair.overall_heuristic_risk.value} ({sep_txt}{ttca_txt})",
            (max(10, mid[0] - 75), max(85, mid[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            r_col,
            2,
            cv2.LINE_AA,
        )

    for trk in tracks:
        if trk.time_since_update > 3:
            continue
        col = COLOR_BY_CLASS.get(trk.class_name, (200, 200, 200))
        x1, y1, x2, y2 = (int(round(v)) for v in (trk.x1, trk.y1, trk.x2, trk.y2))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, 2)

        label = f"ID#{trk.track_id} {trk.class_name} {trk.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        ly = max(th + 8, y1 - 6)
        cv2.rectangle(canvas, (x1, ly - th - 6), (x1 + tw + 8, ly + 2), col, -1)
        cv2.putText(
            canvas,
            label,
            (x1 + 4, ly - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (15, 15, 15),
            2,
            cv2.LINE_AA,
        )

        pts = [(int(round(p.cx)), int(round(p.cy))) for p in trk.history]
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                canvas, [arr], isClosed=False, color=col, thickness=2, lineType=cv2.LINE_AA
            )

        if trk.hits >= 3 and trk.speed_px_per_sec >= 8.0:
            prev_pt = (int(round(trk.cx)), int(round(trk.cy)))
            for h_sec in horizons_sec:
                fx = int(np.clip(round(trk.cx + trk.vx * h_sec), 0, w_img - 1))
                fy = int(np.clip(round(trk.cy + trk.vy * h_sec), 0, h_img - 1))
                cv2.line(canvas, prev_pt, (fx, fy), (255, 255, 255), 2, cv2.LINE_AA)
                cv2.circle(canvas, (fx, fy), 4, col, -1)
                cv2.putText(
                    canvas,
                    f"+{h_sec:g}s",
                    (fx + 5, fy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (240, 240, 240),
                    1,
                    cv2.LINE_AA,
                )
                prev_pt = (fx, fy)

    banner_h = 70
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w_img, banner_h), (15, 18, 24), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)

    risk_col = COLOR_BY_RISK[assessment.overall_heuristic_risk]
    cv2.rectangle(canvas, (14, 12), (295, 56), risk_col, -1)
    cv2.putText(
        canvas,
        f"HEURISTIC RISK: {assessment.overall_heuristic_risk.value}",
        (24, 41),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.70,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )

    ttca_str = (
        f"{assessment.min_estimated_ttca_sec:.2f}s"
        if assessment.min_estimated_ttca_sec is not None
        else "N/A"
    )
    mode_lbl = (
        "Calibrated z=0 (center m)"
        if assessment.calibration_mode == "calibrated_z0"
        else "Uncalibrated 2D (px-scale)"
    )
    info_line1 = (
        f"Somantk AI | t={assessment.time_sec:05.2f}s (F{assessment.frame_index:03d}) | "
        f"Est. TTCA: {ttca_str} | {inference_ms:.1f} ms | {assessment.data_quality.value}"
    )
    info_line2 = f"Mode: {mode_lbl} | Heuristic prototype (not calibrated probability)"
    cv2.putText(
        canvas,
        info_line1,
        (315, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        info_line2,
        (315, 56),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (185, 195, 205),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _open_video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("mp4v", "avc1"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {path}")


def _transcode_to_browser_h264(raw_mp4: Path, final_mp4: Path) -> bool:
    """Transcode MP4 to universal browser-playable H.264 (yuv420p + faststart) via ffmpeg."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        if raw_mp4 != final_mp4:
            shutil.move(str(raw_mp4), str(final_mp4))
        return False

    cmd = [
        ffmpeg_bin,
        "-y",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        "-an",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
        if raw_mp4 != final_mp4:
            raw_mp4.unlink(missing_ok=True)
        return True
    if raw_mp4 != final_mp4:
        shutil.move(str(raw_mp4), str(final_mp4))
    return False


def process_video(
    input_video: Path,
    output_video: Path,
    detector: DetectorProtocol,
    *,
    tracker: ByteTracker | None = None,
    risk_engine: CollisionRiskEngine | None = None,
    camera_params: list[dict[str, Any]] | None = None,
    max_frames: int | None = None,
    summary_json_path: Path | None = None,
    transcode_h264: bool = True,
) -> VideoRunSummary:
    """Run Detection -> ByteTrack -> CollisionRisk -> Browser-Compatible Annotated MP4."""
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    trk = tracker or ByteTracker(fps=fps)
    engine = risk_engine or CollisionRiskEngine()

    raw_out = output_video.with_suffix(".raw.mp4") if transcode_h264 else output_video
    writer = _open_video_writer(raw_out, fps=fps, width=width, height=height)

    det_counts: Counter[str] = Counter()
    risk_counts: Counter[str] = Counter()
    dq_counts: Counter[str] = Counter()
    inf_latencies: list[float] = []
    frame_latencies: list[float] = []
    min_ttca_overall: float | None = None
    min_cal_sep_overall: float | None = None
    timeline_sample: list[dict[str, Any]] = []
    alert_events: list[dict[str, Any]] = []
    prev_risk_state: str | None = None

    frame_idx = 0
    try:
        while True:
            if max_frames is not None and frame_idx >= max_frames:
                break
            ok, frame = cap.read()
            if not ok:
                break

            t_frame_start = time.perf_counter()
            dets, inf_ms = detector.detect(frame)
            for d in dets:
                det_counts[d.class_name] += 1

            tracks = trk.update(dets, frame_index=frame_idx)
            cam = (
                CalibratedCamera.from_jsonl_record(camera_params[frame_idx])
                if camera_params is not None and frame_idx < len(camera_params)
                else None
            )
            assessment = engine.assess_frame(tracks, frame_index=frame_idx, fps=fps, camera=cam)

            risk_val = assessment.overall_heuristic_risk.value
            risk_counts[risk_val] += 1
            dq_counts[assessment.data_quality.value] += 1

            if assessment.min_estimated_ttca_sec is not None and (
                min_ttca_overall is None or assessment.min_estimated_ttca_sec < min_ttca_overall
            ):
                min_ttca_overall = assessment.min_estimated_ttca_sec

            if assessment.min_calibrated_sep_m is not None and (
                min_cal_sep_overall is None or assessment.min_calibrated_sep_m < min_cal_sep_overall
            ):
                min_cal_sep_overall = assessment.min_calibrated_sep_m

            annotated = draw_annotated_frame(
                frame, tracks, assessment, inference_ms=inf_ms, horizons_sec=engine.horizons_sec
            )
            writer.write(annotated)

            inf_latencies.append(inf_ms)
            frame_latencies.append((time.perf_counter() - t_frame_start) * 1000.0)

            # Record 10 Hz timeline (every 3 frames at 30 fps) for smooth dashboard chart
            if frame_idx % 3 == 0:
                timeline_sample.append(
                    {
                        "frame": frame_idx,
                        "time_sec": assessment.time_sec,
                        "risk": risk_val,
                        "data_quality": assessment.data_quality.value,
                        "ttca_sec": assessment.min_estimated_ttca_sec,
                        "calibrated_sep_m": assessment.min_calibrated_sep_m,
                        "normalized_sep": assessment.min_normalized_sep,
                        "explanation": assessment.explanation,
                    }
                )

            # Log key risk state transitions & warnings for the explainable alert feed
            if risk_val != prev_risk_state and (
                risk_val in ("MEDIUM", "HIGH") or prev_risk_state in ("MEDIUM", "HIGH")
            ):
                alert_events.append(
                    {
                        "frame": frame_idx,
                        "time_sec": assessment.time_sec,
                        "risk": risk_val,
                        "data_quality": assessment.data_quality.value,
                        "ttca_sec": assessment.min_estimated_ttca_sec,
                        "calibrated_sep_m": assessment.min_calibrated_sep_m,
                        "explanation": assessment.explanation,
                    }
                )
            prev_risk_state = risk_val
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    h264_ok = _transcode_to_browser_h264(raw_out, output_video) if transcode_h264 else False

    mean_inf = float(np.mean(inf_latencies)) if inf_latencies else 0.0
    p95_inf = float(np.percentile(inf_latencies, 95)) if inf_latencies else 0.0
    mean_tot = float(np.mean(frame_latencies)) if frame_latencies else 0.0
    eff_fps = 1000.0 / mean_tot if mean_tot > 0 else 0.0

    peak_risk = (
        "HIGH"
        if risk_counts.get("HIGH", 0) > 0
        else ("MEDIUM" if risk_counts.get("MEDIUM", 0) > 0 else "LOW")
    )

    summary = VideoRunSummary(
        input_video=str(input_video),
        output_video=str(output_video),
        calibration_mode="calibrated_z0" if camera_params else "uncalibrated_2d",
        h264_transcoded=h264_ok,
        total_frames=frame_idx,
        fps=round(fps, 2),
        resolution_wh=[width, height],
        total_detections_by_class=dict(det_counts),
        total_unique_tracks_created=trk.total_tracks_created,
        risk_frame_counts=dict(risk_counts),
        data_quality_counts=dict(dq_counts),
        peak_heuristic_risk=peak_risk,
        min_estimated_ttca_sec=min_ttca_overall,
        min_calibrated_sep_m=min_cal_sep_overall,
        mean_inference_ms=round(mean_inf, 2),
        p95_inference_ms=round(p95_inf, 2),
        mean_total_frame_ms=round(mean_tot, 2),
        effective_fps=round(eff_fps, 2),
        risk_timeline_sample=timeline_sample,
        alert_events=alert_events[:40],
    )

    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(
            json.dumps(summary.model_dump(), indent=2) + "\n", encoding="utf-8"
        )
    return summary
