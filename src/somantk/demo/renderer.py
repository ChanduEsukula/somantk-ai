"""Annotated MP4 video renderer and end-to-end Phase 2 MVP pipeline.

Overlays:
  - Bounding boxes, canonical class labels, confidence scores, persistent Track IDs
  - Historical trajectories (fading polylines)
  - Predicted future trajectories (1s, 2s, 3s constant-velocity vectors)
  - Pairwise interaction lines + Heuristic Risk indicator (LOW / MEDIUM / HIGH)
  - Estimated TTCA (seconds), frame timestamp, and model inference latency (ms)
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np
from pydantic import BaseModel, Field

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
    """Structured telemetry and summary for one processed demonstration video."""

    input_video: str
    output_video: str
    total_frames: int
    fps: float
    resolution_wh: list[int]
    total_detections_by_class: dict[str, int]
    total_unique_tracks_created: int
    risk_frame_counts: dict[str, int]
    min_estimated_ttca_sec: float | None
    mean_inference_ms: float
    p95_inference_ms: float
    mean_total_frame_ms: float
    effective_fps: float
    risk_timeline_sample: list[dict] = Field(default_factory=list)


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

    # 1. Draw pairwise interaction connectors for active forklift-person pairs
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
        cv2.putText(
            canvas,
            f"{pair.overall_heuristic_risk.value} ({ttca_txt})",
            (mid[0] - 55, max(80, mid[1] - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            r_col,
            2,
            cv2.LINE_AA,
        )

    # 2. Draw tracks: boxes, IDs, historical trails, and 1s/2s/3s predicted vectors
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

        # Historical trajectory polyline
        pts = [(int(round(p.cx)), int(round(p.cy))) for p in trk.history]
        if len(pts) >= 2:
            arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(
                canvas, [arr], isClosed=False, color=col, thickness=2, lineType=cv2.LINE_AA
            )

        # Predicted future trajectories (1s, 2s, 3s)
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

    # 3. Top HUD Banner
    banner_h = 66
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w_img, banner_h), (18, 20, 24), -1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0, canvas)

    risk_col = COLOR_BY_RISK[assessment.overall_heuristic_risk]
    cv2.rectangle(canvas, (14, 12), (295, 54), risk_col, -1)
    cv2.putText(
        canvas,
        f"HEURISTIC RISK: {assessment.overall_heuristic_risk.value}",
        (24, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.72,
        (15, 15, 15),
        2,
        cv2.LINE_AA,
    )

    ttca_str = (
        f"{assessment.min_estimated_ttca_sec:.2f}s"
        if assessment.min_estimated_ttca_sec is not None
        else "N/A"
    )
    info_line1 = (
        f"Somantk AI MVP | t={assessment.time_sec:05.2f}s (Frame {assessment.frame_index:03d}) | "
        f"Est. TTCA: {ttca_str} | Inference: {inference_ms:.1f} ms"
    )
    info_line2 = "Const-Vel 2D Baseline (1s/2s/3s horizons) | Uncalibrated pixel-scale heuristic (not probability)"
    cv2.putText(
        canvas,
        info_line1,
        (315, 31),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        info_line2,
        (315, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        (185, 195, 205),
        1,
        cv2.LINE_AA,
    )
    return canvas


def _open_video_writer(path: Path, fps: float, width: int, height: int) -> cv2.VideoWriter:
    path.parent.mkdir(parents=True, exist_ok=True)
    for codec in ("avc1", "mp4v"):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps, (width, height))
        if writer.isOpened():
            return writer
        writer.release()
    raise RuntimeError(f"Could not open VideoWriter for {path}")


def process_video(
    input_video: Path,
    output_video: Path,
    detector: DetectorProtocol,
    *,
    tracker: ByteTracker | None = None,
    risk_engine: CollisionRiskEngine | None = None,
    max_frames: int | None = None,
    summary_json_path: Path | None = None,
) -> VideoRunSummary:
    """Run Detection -> ByteTrack -> CollisionRisk -> Annotated MP4 end-to-end."""
    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open input video: {input_video}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    trk = tracker or ByteTracker(fps=fps)
    engine = risk_engine or CollisionRiskEngine()
    writer = _open_video_writer(output_video, fps=fps, width=width, height=height)

    det_counts: Counter[str] = Counter()
    risk_counts: Counter[str] = Counter()
    inf_latencies: list[float] = []
    frame_latencies: list[float] = []
    min_ttca_overall: float | None = None
    timeline_sample: list[dict] = []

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
            assessment = engine.assess_frame(tracks, frame_index=frame_idx, fps=fps)

            risk_counts[assessment.overall_heuristic_risk.value] += 1
            if assessment.min_estimated_ttca_sec is not None and (
                min_ttca_overall is None or assessment.min_estimated_ttca_sec < min_ttca_overall
            ):
                min_ttca_overall = assessment.min_estimated_ttca_sec

            annotated = draw_annotated_frame(
                frame, tracks, assessment, inference_ms=inf_ms, horizons_sec=engine.horizons_sec
            )
            writer.write(annotated)

            inf_latencies.append(inf_ms)
            frame_latencies.append((time.perf_counter() - t_frame_start) * 1000.0)

            if frame_idx % 15 == 0:
                timeline_sample.append(
                    {
                        "frame": frame_idx,
                        "time_sec": assessment.time_sec,
                        "risk": assessment.overall_heuristic_risk.value,
                        "ttca_sec": assessment.min_estimated_ttca_sec,
                    }
                )
            frame_idx += 1
    finally:
        cap.release()
        writer.release()

    mean_inf = float(np.mean(inf_latencies)) if inf_latencies else 0.0
    p95_inf = float(np.percentile(inf_latencies, 95)) if inf_latencies else 0.0
    mean_tot = float(np.mean(frame_latencies)) if frame_latencies else 0.0
    eff_fps = 1000.0 / mean_tot if mean_tot > 0 else 0.0

    summary = VideoRunSummary(
        input_video=str(input_video),
        output_video=str(output_video),
        total_frames=frame_idx,
        fps=round(fps, 2),
        resolution_wh=[width, height],
        total_detections_by_class=dict(det_counts),
        total_unique_tracks_created=trk.total_tracks_created,
        risk_frame_counts=dict(risk_counts),
        min_estimated_ttca_sec=min_ttca_overall,
        mean_inference_ms=round(mean_inf, 2),
        p95_inference_ms=round(p95_inf, 2),
        mean_total_frame_ms=round(mean_tot, 2),
        effective_fps=round(eff_fps, 2),
        risk_timeline_sample=timeline_sample,
    )

    if summary_json_path is not None:
        summary_json_path.parent.mkdir(parents=True, exist_ok=True)
        summary_json_path.write_text(
            json.dumps(summary.model_dump(), indent=2) + "\n", encoding="utf-8"
        )
    return summary
