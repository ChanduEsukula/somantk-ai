"""Unit tests for deterministic constant-velocity collision risk engine."""

from __future__ import annotations

from somantk.dynamics.tracker import Track
from somantk.forecasting.collision_risk import CollisionRiskEngine, HeuristicRiskLevel


def test_approaching_pair_triggers_high_risk_and_accurate_ttca() -> None:
    engine = CollisionRiskEngine(horizons_sec=(1.0, 2.0, 3.0), min_track_hits=3)

    # Forklift at x=100 moving right at 100 px/s; person stationary at x=300 -> TTCA = 2.0s
    fl = Track(1, "forklift", 50, 200, 150, 300, 0.8, vx=100.0, vy=0.0, hits=5)
    pe = Track(2, "person", 280, 220, 320, 280, 0.8, vx=0.0, vy=0.0, hits=5)

    res = engine.assess_frame([fl, pe], frame_index=30, fps=30.0)
    assert res.overall_heuristic_risk == HeuristicRiskLevel.HIGH
    assert res.min_estimated_ttca_sec is not None
    assert abs(res.min_estimated_ttca_sec - 2.0) < 0.05
    assert res.pairs[0].predicted_box_intersection_by_horizon["2s"] is True
    assert res.pairs[0].is_calibrated_probability is False
    assert res.pairs[0].units_note == "uncalibrated_2d_scale_normalized"


def test_diverging_pair_is_low_risk_with_none_ttca() -> None:
    engine = CollisionRiskEngine(horizons_sec=(1.0, 2.0, 3.0), min_track_hits=3)

    fl = Track(1, "forklift", 50, 200, 150, 300, 0.8, vx=-80.0, vy=0.0, hits=5)
    pe = Track(2, "person", 500, 220, 540, 280, 0.8, vx=40.0, vy=0.0, hits=5)

    res = engine.assess_frame([fl, pe], frame_index=30, fps=30.0)
    assert res.overall_heuristic_risk == HeuristicRiskLevel.LOW
    assert res.min_estimated_ttca_sec is None
    assert res.pairs[0].closing_speed_px_per_sec < 0.0
