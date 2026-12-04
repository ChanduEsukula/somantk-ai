"""Lightweight ByteTrack-style two-stage multi-object tracker.

Implements the core ByteTrack association principle:
  - Stage 1: Match high-confidence detections (`conf >= high_thresh`) to active
    tracks via linear assignment (Hungarian algorithm) over IoU cost.
  - Stage 2: Match remaining unmatched active tracks to low-confidence detections
    (`low_thresh <= conf < high_thresh`), preserving track identity across brief
    occlusion or confidence dips without spawning false-positive tracks.

Maintains per-track trajectory history and EMA-smoothed pixel velocities (px/s).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from somantk.perception.detector import Detection


@dataclass
class TrackPoint:
    """Single historical observation of a tracked object in pixel space."""

    frame_index: int
    cx: float
    cy: float
    width: float
    height: float


@dataclass
class Track:
    """Active multi-object track with constant-velocity state and history."""

    track_id: int
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float
    vx: float = 0.0  # pixels / second
    vy: float = 0.0  # pixels / second
    hits: int = 1
    age: int = 1
    time_since_update: int = 0
    history: deque[TrackPoint] = field(default_factory=lambda: deque(maxlen=90))

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def speed_px_per_sec(self) -> float:
        return float(np.hypot(self.vx, self.vy))

    def predict(self, dt: float) -> None:
        """Advance bounding box using constant-velocity kinematics."""
        dx = self.vx * dt
        dy = self.vy * dt
        self.x1 += dx
        self.x2 += dx
        self.y1 += dy
        self.y2 += dy
        self.age += 1
        self.time_since_update += 1

    def update(self, det: Detection, frame_index: int, dt: float, vel_alpha: float = 0.35) -> None:
        """Update track state from matched detection and smooth velocity estimate."""
        if self.history:
            prev = self.history[-1]
            elapsed = max(dt, (frame_index - prev.frame_index) * dt)
            inst_vx = (det.cx - prev.cx) / elapsed
            inst_vy = (det.cy - prev.cy) / elapsed
            self.vx = vel_alpha * inst_vx + (1.0 - vel_alpha) * self.vx
            self.vy = vel_alpha * inst_vy + (1.0 - vel_alpha) * self.vy

        self.x1 = det.x1
        self.y1 = det.y1
        self.x2 = det.x2
        self.y2 = det.y2
        self.confidence = det.confidence
        self.hits += 1
        self.time_since_update = 0
        self.history.append(
            TrackPoint(
                frame_index=frame_index,
                cx=det.cx,
                cy=det.cy,
                width=det.width,
                height=det.height,
            )
        )


def _iou_matrix(tracks: list[Track], dets: list[Detection]) -> np.ndarray:
    mat = np.zeros((len(tracks), len(dets)), dtype=np.float64)
    for i, trk in enumerate(tracks):
        area_t = max(0.0, trk.x2 - trk.x1) * max(0.0, trk.y2 - trk.y1)
        for j, det in enumerate(dets):
            if trk.class_name != det.class_name:
                continue
            ix1 = max(trk.x1, det.x1)
            iy1 = max(trk.y1, det.y1)
            ix2 = min(trk.x2, det.x2)
            iy2 = min(trk.y2, det.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0.0:
                continue
            area_d = max(0.0, det.x2 - det.x1) * max(0.0, det.y2 - det.y1)
            mat[i, j] = inter / max(1e-6, area_t + area_d - inter)
    return mat


def _associate(
    tracks: list[Track],
    dets: list[Detection],
    iou_threshold: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    if not tracks or not dets:
        return [], list(range(len(tracks))), list(range(len(dets)))

    iou = _iou_matrix(tracks, dets)
    cost = 1.0 - iou
    row_ind, col_ind = linear_sum_assignment(cost)

    matched: list[tuple[int, int]] = []
    unmatched_t = set(range(len(tracks)))
    unmatched_d = set(range(len(dets)))

    for r, c in zip(row_ind, col_ind, strict=True):
        if iou[r, c] >= iou_threshold:
            matched.append((int(r), int(c)))
            unmatched_t.discard(int(r))
            unmatched_d.discard(int(c))

    return matched, sorted(unmatched_t), sorted(unmatched_d)


class ByteTracker:
    """Two-stage IoU + constant-velocity ByteTrack multi-object tracker."""

    def __init__(
        self,
        fps: float = 30.0,
        high_thresh: float = 0.25,
        low_thresh: float = 0.08,
        match_iou_high: float = 0.25,
        match_iou_low: float = 0.15,
        max_lost_frames: int = 20,
        vel_alpha: float = 0.35,
    ) -> None:
        self.fps = fps
        self.dt = 1.0 / fps
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou_high = match_iou_high
        self.match_iou_low = match_iou_low
        self.max_lost_frames = max_lost_frames
        self.vel_alpha = vel_alpha
        self._next_id = 1
        self.tracks: list[Track] = []
        self.total_tracks_created: int = 0

    def update(self, detections: list[Detection], frame_index: int) -> list[Track]:
        """Advance all tracks by one frame and associate high- and low-confidence detections."""
        for trk in self.tracks:
            trk.predict(self.dt)

        high_dets = [d for d in detections if d.confidence >= self.high_thresh]
        low_dets = [d for d in detections if self.low_thresh <= d.confidence < self.high_thresh]

        # Stage 1: Associate high-confidence detections with all active tracks
        matched_hi, unmatched_t_idx, unmatched_hi_idx = _associate(
            self.tracks, high_dets, iou_threshold=self.match_iou_high
        )
        for ti, di in matched_hi:
            self.tracks[ti].update(high_dets[di], frame_index, self.dt, self.vel_alpha)

        # Stage 2: Associate remaining unmatched tracks with low-confidence detections
        rem_tracks = [self.tracks[i] for i in unmatched_t_idx]
        matched_lo, _, _ = _associate(rem_tracks, low_dets, iou_threshold=self.match_iou_low)
        for local_ti, di in matched_lo:
            orig_ti = unmatched_t_idx[local_ti]
            self.tracks[orig_ti].update(low_dets[di], frame_index, self.dt, self.vel_alpha)

        # Spawn new tracks ONLY from unmatched high-confidence detections
        for di in unmatched_hi_idx:
            det = high_dets[di]
            new_trk = Track(
                track_id=self._next_id,
                class_name=det.class_name,
                x1=det.x1,
                y1=det.y1,
                x2=det.x2,
                y2=det.y2,
                confidence=det.confidence,
            )
            new_trk.history.append(
                TrackPoint(
                    frame_index=frame_index,
                    cx=det.cx,
                    cy=det.cy,
                    width=det.width,
                    height=det.height,
                )
            )
            self._next_id += 1
            self.total_tracks_created += 1
            self.tracks.append(new_trk)

        # Prune stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_lost_frames]
        return list(self.tracks)
