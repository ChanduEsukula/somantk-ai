"""Deterministic constant-velocity collision-risk baseline (uncalibrated 2D).

IMPORTANT SCIENTIFIC CONSTRAINTS:
1. All distances are computed in **pixel space** and **scale-normalized** by the
   combined agent bounding-box characteristic radius (dimensionless). This module
   NEVER claims metric (meter) distances from uncalibrated 2D cameras.
2. Risk levels (`LOW`, `MEDIUM`, `HIGH`) and numeric risk indicators are
   **deterministic heuristics**, NOT calibrated probabilities.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from pydantic import BaseModel, Field

from somantk.dynamics.tracker import Track


class HeuristicRiskLevel(StrEnum):
    """Explicitly non-probabilistic heuristic risk tiers."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class PairwiseCollisionForecast(BaseModel):
    """Constant-velocity interaction forecast for one (forklift, person) track pair."""

    forklift_track_id: int
    person_track_id: int
    current_pixel_distance: float
    current_normalized_separation: float
    relative_speed_px_per_sec: float
    closing_speed_px_per_sec: float  # > 0 means approaching
    estimated_ttca_sec: float | None  # None if moving apart
    min_predicted_pixel_distance: float
    min_predicted_normalized_separation: float
    predicted_box_intersection_by_horizon: dict[str, bool] = Field(default_factory=dict)
    horizon_risk_levels: dict[str, HeuristicRiskLevel] = Field(default_factory=dict)
    overall_heuristic_risk: HeuristicRiskLevel
    is_calibrated_probability: bool = False
    units_note: str = "uncalibrated_2d_scale_normalized"


class FrameRiskAssessment(BaseModel):
    """Frame-level aggregation of all pairwise forklift-human interaction forecasts."""

    frame_index: int
    time_sec: float
    overall_heuristic_risk: HeuristicRiskLevel
    min_estimated_ttca_sec: float | None
    pairs: list[PairwiseCollisionForecast] = Field(default_factory=list)


def _boxes_intersect(
    cx1: float,
    cy1: float,
    w1: float,
    h1: float,
    cx2: float,
    cy2: float,
    w2: float,
    h2: float,
    margin_scale: float = 1.0,
) -> bool:
    return (
        abs(cx1 - cx2) <= 0.5 * (w1 + w2) * margin_scale
        and abs(cy1 - cy2) <= 0.5 * (h1 + h2) * margin_scale
    )


class CollisionRiskEngine:
    """Deterministic constant-velocity forecasting engine over 1, 2, and 3 s horizons."""

    def __init__(
        self,
        horizons_sec: tuple[float, ...] = (1.0, 2.0, 3.0),
        min_track_hits: int = 3,
        max_stale_frames: int = 5,
        high_norm_sep: float = 0.85,
        medium_norm_sep: float = 1.45,
        min_closing_speed_px: float = 12.0,
    ) -> None:
        self.horizons_sec = tuple(sorted(horizons_sec))
        self.max_horizon_sec = max(self.horizons_sec)
        self.min_track_hits = min_track_hits
        self.max_stale_frames = max_stale_frames
        self.high_norm_sep = high_norm_sep
        self.medium_norm_sep = medium_norm_sep
        self.min_closing_speed_px = min_closing_speed_px

    def evaluate_pair(self, forklift: Track, person: Track) -> PairwiseCollisionForecast:
        """Compute constant-velocity TTCA, min separation, box intersection, and heuristic risk."""
        dp = np.array([person.cx - forklift.cx, person.cy - forklift.cy], dtype=np.float64)
        dv = np.array([person.vx - forklift.vx, person.vy - forklift.vy], dtype=np.float64)

        cur_dist = float(np.linalg.norm(dp))
        rel_speed = float(np.linalg.norm(dv))
        # Characteristic scale = sum of half-diagonals of the two 2D bounding boxes
        r_fl = 0.5 * float(np.hypot(forklift.width, forklift.height))
        r_pe = 0.5 * float(np.hypot(person.width, person.height))
        combined_scale = max(10.0, r_fl + r_pe)
        cur_norm_sep = cur_dist / combined_scale

        # Closing speed > 0 when dp · dv < 0 (approaching)
        dot_dp_dv = float(np.dot(dp, dv))
        closing_speed = -dot_dp_dv / max(1e-6, cur_dist) if cur_dist > 1e-6 else 0.0

        # Analytical TTCA clamped to [0, max_horizon_sec]
        if dot_dp_dv < 0.0 and rel_speed > 1e-3:
            t_star_raw = -dot_dp_dv / (rel_speed * rel_speed)
            t_star = float(np.clip(t_star_raw, 0.0, self.max_horizon_sec))
            est_ttca: float | None = round(t_star, 3)
        else:
            t_star = 0.0
            est_ttca = None

        min_pred_dist = float(np.linalg.norm(dp + t_star * dv))
        min_norm_sep = min_pred_dist / combined_scale

        # Check per-horizon predicted box intersection & heuristic risk tier
        intersections: dict[str, bool] = {}
        horizon_risks: dict[str, HeuristicRiskLevel] = {}

        for h in self.horizons_sec:
            h_key = f"{h:g}s"
            # Sample 10 steps along [0, h] to detect trajectory box intersection
            intersects = False
            for alpha in np.linspace(0.0, h, 11):
                fl_cx = forklift.cx + forklift.vx * alpha
                fl_cy = forklift.cy + forklift.vy * alpha
                pe_cx = person.cx + person.vx * alpha
                pe_cy = person.cy + person.vy * alpha
                if _boxes_intersect(
                    fl_cx,
                    fl_cy,
                    forklift.width,
                    forklift.height,
                    pe_cx,
                    pe_cy,
                    person.width,
                    person.height,
                ):
                    intersects = True
                    break
            intersections[h_key] = intersects

            # Min separation within [0, h]
            t_h = min(t_star, h) if est_ttca is not None else 0.0
            d_h_norm = float(np.linalg.norm(dp + t_h * dv)) / combined_scale
            approaching = closing_speed >= self.min_closing_speed_px

            if (intersects and (approaching or cur_norm_sep <= self.high_norm_sep)) or (
                d_h_norm <= self.high_norm_sep and approaching
            ):
                horizon_risks[h_key] = HeuristicRiskLevel.HIGH
            elif d_h_norm <= self.medium_norm_sep and (approaching or cur_norm_sep <= 1.15):
                horizon_risks[h_key] = HeuristicRiskLevel.MEDIUM
            else:
                horizon_risks[h_key] = HeuristicRiskLevel.LOW

        rank = {HeuristicRiskLevel.LOW: 0, HeuristicRiskLevel.MEDIUM: 1, HeuristicRiskLevel.HIGH: 2}
        overall = max(horizon_risks.values(), key=lambda lvl: rank[lvl])

        return PairwiseCollisionForecast(
            forklift_track_id=forklift.track_id,
            person_track_id=person.track_id,
            current_pixel_distance=round(cur_dist, 2),
            current_normalized_separation=round(cur_norm_sep, 3),
            relative_speed_px_per_sec=round(rel_speed, 2),
            closing_speed_px_per_sec=round(closing_speed, 2),
            estimated_ttca_sec=est_ttca,
            min_predicted_pixel_distance=round(min_pred_dist, 2),
            min_predicted_normalized_separation=round(min_norm_sep, 3),
            predicted_box_intersection_by_horizon=intersections,
            horizon_risk_levels=horizon_risks,
            overall_heuristic_risk=overall,
        )

    def assess_frame(
        self,
        tracks: list[Track],
        frame_index: int,
        fps: float = 30.0,
    ) -> FrameRiskAssessment:
        """Assess all confirmed forklift-person track pairs in the current frame."""
        eligible = [
            t
            for t in tracks
            if t.hits >= self.min_track_hits and t.time_since_update <= self.max_stale_frames
        ]
        forklifts = [t for t in eligible if t.class_name == "forklift"]
        persons = [t for t in eligible if t.class_name == "person"]

        pairs = [self.evaluate_pair(fl, pe) for fl in forklifts for pe in persons]
        rank = {HeuristicRiskLevel.LOW: 0, HeuristicRiskLevel.MEDIUM: 1, HeuristicRiskLevel.HIGH: 2}
        overall = (
            max((p.overall_heuristic_risk for p in pairs), key=lambda lvl: rank[lvl])
            if pairs
            else HeuristicRiskLevel.LOW
        )
        ttcas = [p.estimated_ttca_sec for p in pairs if p.estimated_ttca_sec is not None]
        min_ttca = min(ttcas) if ttcas else None

        return FrameRiskAssessment(
            frame_index=frame_index,
            time_sec=round(frame_index / fps, 3),
            overall_heuristic_risk=overall,
            min_estimated_ttca_sec=min_ttca,
            pairs=pairs,
        )
