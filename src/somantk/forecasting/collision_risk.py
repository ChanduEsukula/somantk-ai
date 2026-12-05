"""Deterministic constant-velocity collision-risk baseline (calibrated & uncalibrated).

IMPORTANT ENGINEERING CONSTRAINTS:
1. Risk levels (`LOW`, `MEDIUM`, `HIGH`) are **deterministic heuristics**, NEVER
   calibrated collision probabilities.
2. In uncalibrated 2D mode, all separations are **pixel-space scale-normalized**
   (dimensionless) — never claiming metric meters.
3. In calibrated `z=0` mode (`CalibratedCamera` provided), separations are
   **estimated ground-plane center separations in meters** (explicitly distinct
   from exact object-boundary clearance, with ~0.7-1.6 m forklift chassis offset).
4. Explicit `DataQualityState` reports `MISSING_AGENTS` and `LOW_CONFIDENCE`
   rather than silently defaulting to a false sense of safety.
"""

from __future__ import annotations

from enum import StrEnum

import numpy as np
from pydantic import BaseModel, Field

from somantk.dynamics.projection import CalibratedCamera
from somantk.dynamics.tracker import Track


class HeuristicRiskLevel(StrEnum):
    """Explicitly non-probabilistic heuristic risk tiers."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class DataQualityState(StrEnum):
    """Observation quality state for transparent missing-data / low-confidence reporting."""

    NOMINAL = "NOMINAL"
    LOW_CONFIDENCE = "LOW_CONFIDENCE"
    MISSING_AGENTS = "MISSING_AGENTS"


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
    calibrated_center_sep_m: float | None = None
    calibrated_min_pred_sep_m: float | None = None
    calibrated_closing_speed_mps: float | None = None
    predicted_box_intersection_by_horizon: dict[str, bool] = Field(default_factory=dict)
    horizon_risk_levels: dict[str, HeuristicRiskLevel] = Field(default_factory=dict)
    overall_heuristic_risk: HeuristicRiskLevel
    data_quality: DataQualityState = DataQualityState.NOMINAL
    explanation: str = ""
    is_calibrated_probability: bool = False
    units_note: str = "uncalibrated_2d_scale_normalized"


class FrameRiskAssessment(BaseModel):
    """Frame-level aggregation of all pairwise forklift-human interaction forecasts."""

    frame_index: int
    time_sec: float
    overall_heuristic_risk: HeuristicRiskLevel
    data_quality: DataQualityState = DataQualityState.NOMINAL
    calibration_mode: str = "uncalibrated_2d"
    min_estimated_ttca_sec: float | None
    min_calibrated_sep_m: float | None = None
    min_normalized_sep: float | None = None
    explanation: str = ""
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
        high_calibrated_m: float = 2.5,
        medium_calibrated_m: float = 4.0,
        min_closing_speed_mps: float = 0.25,
        low_conf_threshold: float = 0.25,
    ) -> None:
        self.horizons_sec = tuple(sorted(horizons_sec))
        self.max_horizon_sec = max(self.horizons_sec)
        self.min_track_hits = min_track_hits
        self.max_stale_frames = max_stale_frames
        self.high_norm_sep = high_norm_sep
        self.medium_norm_sep = medium_norm_sep
        self.min_closing_speed_px = min_closing_speed_px
        self.high_calibrated_m = high_calibrated_m
        self.medium_calibrated_m = medium_calibrated_m
        self.min_closing_speed_mps = min_closing_speed_mps
        self.low_conf_threshold = low_conf_threshold

    def _estimate_ground_velocity(
        self,
        track: Track,
        camera: CalibratedCamera,
        fps: float,
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Project current & recent track bottom-center to z=0 plane for metric velocity (m/s)."""
        p_now = camera.unproject_pixel_to_plane(track.cx, track.y2, plane_z=0.0)
        if p_now is None:
            return None
        pos_xy = p_now[:2]
        if len(track.history) < 2:
            return pos_xy, np.zeros(2, dtype=np.float64)
        # Use a ~0.3s lookback window for stable ground-plane finite-difference velocity
        lookback_idx = max(0, len(track.history) - 9)
        prev_pt = track.history[lookback_idx]
        cur_pt = track.history[-1]
        dt = max(1.0 / fps, (cur_pt.frame_index - prev_pt.frame_index) / fps)
        p_prev = camera.unproject_pixel_to_plane(
            prev_pt.cx, prev_pt.cy + 0.5 * prev_pt.height, plane_z=0.0
        )
        if p_prev is None:
            return pos_xy, np.zeros(2, dtype=np.float64)
        vel_xy = (pos_xy - p_prev[:2]) / dt
        return pos_xy, vel_xy

    def evaluate_pair(
        self,
        forklift: Track,
        person: Track,
        *,
        camera: CalibratedCamera | None = None,
        fps: float = 30.0,
    ) -> PairwiseCollisionForecast:
        """Compute constant-velocity TTCA, separation, box intersection, and explainable risk."""
        dp = np.array([person.cx - forklift.cx, person.cy - forklift.cy], dtype=np.float64)
        dv = np.array([person.vx - forklift.vx, person.vy - forklift.vy], dtype=np.float64)

        cur_dist = float(np.linalg.norm(dp))
        rel_speed = float(np.linalg.norm(dv))
        r_fl = 0.5 * float(np.hypot(forklift.width, forklift.height))
        r_pe = 0.5 * float(np.hypot(person.width, person.height))
        combined_scale = max(10.0, r_fl + r_pe)
        cur_norm_sep = cur_dist / combined_scale

        dot_dp_dv = float(np.dot(dp, dv))
        closing_speed = -dot_dp_dv / max(1e-6, cur_dist) if cur_dist > 1e-6 else 0.0

        if dot_dp_dv < 0.0 and rel_speed > 1e-3:
            t_star_raw = -dot_dp_dv / (rel_speed * rel_speed)
            t_star = float(np.clip(t_star_raw, 0.0, self.max_horizon_sec))
            est_ttca: float | None = round(t_star, 3)
        else:
            t_star = 0.0
            est_ttca = None

        min_pred_dist = float(np.linalg.norm(dp + t_star * dv))
        min_norm_sep = min_pred_dist / combined_scale

        # Optional calibrated z=0 ground-plane projection
        cal_sep_m: float | None = None
        cal_min_sep_m: float | None = None
        cal_close_mps: float | None = None
        cal_dp: np.ndarray | None = None
        cal_dv: np.ndarray | None = None
        cal_t_star: float = 0.0

        if camera is not None:
            fl_g = self._estimate_ground_velocity(forklift, camera, fps)
            pe_g = self._estimate_ground_velocity(person, camera, fps)
            if fl_g is not None and pe_g is not None:
                cal_dp = pe_g[0] - fl_g[0]
                cal_dv = pe_g[1] - fl_g[1]
                cal_dist = float(np.linalg.norm(cal_dp))
                cal_rel_v = float(np.linalg.norm(cal_dv))
                cal_dot = float(np.dot(cal_dp, cal_dv))
                cal_close = -cal_dot / max(1e-6, cal_dist) if cal_dist > 1e-6 else 0.0
                if cal_dot < 0.0 and cal_rel_v > 1e-3:
                    cal_t_star = float(
                        np.clip(-cal_dot / (cal_rel_v**2), 0.0, self.max_horizon_sec)
                    )
                    est_ttca = round(cal_t_star, 3)
                else:
                    cal_t_star = 0.0
                    est_ttca = None
                cal_sep_m = round(cal_dist, 3)
                cal_min_sep_m = round(float(np.linalg.norm(cal_dp + cal_t_star * cal_dv)), 3)
                cal_close_mps = round(cal_close, 3)

        intersections: dict[str, bool] = {}
        horizon_risks: dict[str, HeuristicRiskLevel] = {}
        use_calibrated = cal_dp is not None and cal_dv is not None and cal_close_mps is not None

        for h in self.horizons_sec:
            h_key = f"{h:g}s"
            intersects = False
            for alpha in np.linspace(0.0, h, 11):
                if _boxes_intersect(
                    forklift.cx + forklift.vx * alpha,
                    forklift.cy + forklift.vy * alpha,
                    forklift.width,
                    forklift.height,
                    person.cx + person.vx * alpha,
                    person.cy + person.vy * alpha,
                    person.width,
                    person.height,
                ):
                    intersects = True
                    break
            intersections[h_key] = intersects

            if use_calibrated:
                assert cal_dp is not None and cal_dv is not None and cal_close_mps is not None
                t_h = min(cal_t_star, h) if est_ttca is not None else 0.0
                d_h_m = float(np.linalg.norm(cal_dp + t_h * cal_dv))
                approaching_m = cal_close_mps >= self.min_closing_speed_mps
                if d_h_m <= self.high_calibrated_m and (
                    approaching_m or (cal_sep_m or 99.0) <= self.high_calibrated_m
                ):
                    horizon_risks[h_key] = HeuristicRiskLevel.HIGH
                elif d_h_m <= self.medium_calibrated_m and (
                    approaching_m or (cal_sep_m or 99.0) <= 3.0
                ):
                    horizon_risks[h_key] = HeuristicRiskLevel.MEDIUM
                else:
                    horizon_risks[h_key] = HeuristicRiskLevel.LOW
            else:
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

        low_conf = min(forklift.confidence, person.confidence) < self.low_conf_threshold
        dq = DataQualityState.LOW_CONFIDENCE if low_conf else DataQualityState.NOMINAL

        ttca_txt = f"{est_ttca:.2f}s" if est_ttca is not None else "diverging/parallel"
        if use_calibrated:
            units_note = "calibrated_ground_plane_z0_center_meters"
            explanation = (
                f"{overall.value} (Heuristic, calibrated z=0 center estimate — not boundary clearance): "
                f"Forklift #{forklift.track_id} & Person #{person.track_id} at {cal_sep_m:.2f}m "
                f"(pred min {cal_min_sep_m:.2f}m, closing {cal_close_mps:.2f} m/s, est. TTCA {ttca_txt})."
            )
        else:
            units_note = "uncalibrated_2d_scale_normalized"
            overlap_horizons = [hk for hk, hit in intersections.items() if hit]
            ov_txt = (
                f"pred 2D overlap within {overlap_horizons[0]}"
                if overlap_horizons
                else "no 2D overlap"
            )
            explanation = (
                f"{overall.value} (Heuristic, uncalibrated 2D image-space — not meters): "
                f"Forklift #{forklift.track_id} & Person #{person.track_id} norm-sep {cur_norm_sep:.2f} "
                f"(pred min {min_norm_sep:.2f}, closing {closing_speed:.0f} px/s, est. TTCA {ttca_txt}, {ov_txt})."
            )
        if low_conf:
            explanation += " [LOW_CONFIDENCE detection]"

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
            calibrated_center_sep_m=cal_sep_m,
            calibrated_min_pred_sep_m=cal_min_sep_m,
            calibrated_closing_speed_mps=cal_close_mps,
            predicted_box_intersection_by_horizon=intersections,
            horizon_risk_levels=horizon_risks,
            overall_heuristic_risk=overall,
            data_quality=dq,
            explanation=explanation,
            units_note=units_note,
        )

    def assess_frame(
        self,
        tracks: list[Track],
        frame_index: int,
        fps: float = 30.0,
        *,
        camera: CalibratedCamera | None = None,
    ) -> FrameRiskAssessment:
        """Assess all confirmed forklift-person track pairs in the current frame."""
        eligible = [
            t
            for t in tracks
            if t.hits >= self.min_track_hits and t.time_since_update <= self.max_stale_frames
        ]
        forklifts = [t for t in eligible if t.class_name == "forklift"]
        persons = [t for t in eligible if t.class_name == "person"]

        pairs = [
            self.evaluate_pair(fl, pe, camera=camera, fps=fps) for fl in forklifts for pe in persons
        ]
        rank = {HeuristicRiskLevel.LOW: 0, HeuristicRiskLevel.MEDIUM: 1, HeuristicRiskLevel.HIGH: 2}
        cal_mode = "calibrated_z0" if camera is not None else "uncalibrated_2d"

        if not pairs:
            missing_parts = []
            if not forklifts:
                missing_parts.append("forklift")
            if not persons:
                missing_parts.append("person")
            return FrameRiskAssessment(
                frame_index=frame_index,
                time_sec=round(frame_index / fps, 3),
                overall_heuristic_risk=HeuristicRiskLevel.LOW,
                data_quality=DataQualityState.MISSING_AGENTS,
                calibration_mode=cal_mode,
                min_estimated_ttca_sec=None,
                explanation=(
                    f"MISSING_AGENTS: No confirmed {' and '.join(missing_parts)} track active "
                    f"(requires >= {self.min_track_hits} hits)."
                ),
                pairs=[],
            )

        worst_pair = max(
            pairs,
            key=lambda p: (
                rank[p.overall_heuristic_risk],
                -(
                    p.calibrated_min_pred_sep_m
                    if p.calibrated_min_pred_sep_m is not None
                    else p.min_predicted_normalized_separation
                ),
            ),
        )
        ttcas = [p.estimated_ttca_sec for p in pairs if p.estimated_ttca_sec is not None]
        cal_seps = [
            p.calibrated_center_sep_m for p in pairs if p.calibrated_center_sep_m is not None
        ]
        norm_seps = [p.current_normalized_separation for p in pairs]
        dq = (
            DataQualityState.LOW_CONFIDENCE
            if any(p.data_quality == DataQualityState.LOW_CONFIDENCE for p in pairs)
            else DataQualityState.NOMINAL
        )

        return FrameRiskAssessment(
            frame_index=frame_index,
            time_sec=round(frame_index / fps, 3),
            overall_heuristic_risk=worst_pair.overall_heuristic_risk,
            data_quality=dq,
            calibration_mode=cal_mode,
            min_estimated_ttca_sec=min(ttcas) if ttcas else None,
            min_calibrated_sep_m=min(cal_seps) if cal_seps else None,
            min_normalized_sep=min(norm_seps) if norm_seps else None,
            explanation=worst_pair.explanation,
            pairs=pairs,
        )
