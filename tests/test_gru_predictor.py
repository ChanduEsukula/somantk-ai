"""Unit tests for Constant-Velocity baseline and PyTorch GRU trajectory predictor."""

from __future__ import annotations

import numpy as np

from somantk.forecasting.gru_predictor import (
    DT_10HZ,
    RunTrajectory,
    benchmark_gru_inference,
    build_sliding_windows,
    evaluate_predictions,
    train_gru_predictor,
)


def _make_synthetic_runs(n_runs: int = 4) -> list[RunTrajectory]:
    runs = []
    t = np.arange(60, dtype=np.float64) * DT_10HZ
    for i in range(n_runs):
        # Smooth curved forklift trajectory + walking human
        fl_xy = np.stack([t * 1.2, 0.15 * (t**2) + 0.1 * i], axis=1)
        hu_xy = np.stack([6.0 - t * 0.3, 1.5 + 0.05 * t], axis=1)
        runs.append(RunTrajectory(run_id=f"syn_run_{i:02d}", forklift_xy=fl_xy, human_xy=hu_xy))
    return runs


def test_gru_trains_and_evaluates_on_synthetic_run_grouped_split() -> None:
    runs = _make_synthetic_runs(4)
    train_w = build_sliding_windows(runs[:2], step_stride=2)
    val_w = build_sliding_windows(runs[2:3], step_stride=2)
    test_w = build_sliding_windows(runs[3:4], step_stride=2)

    model, hist = train_gru_predictor(
        train_w, val_w, epochs=15, batch_size=16, seed=42, device="cpu"
    )
    assert len(hist["train_loss"]) == 15

    cv_preds = np.stack([w.cv_future for w in test_w], axis=0)
    gru_preds, mean_ms = benchmark_gru_inference(model, test_w, device="cpu")

    cv_m = evaluate_predictions(
        test_w, cv_preds, model_name="constant_velocity", mean_inference_ms=0.05
    )
    gru_m = evaluate_predictions(test_w, gru_preds, model_name="gru", mean_inference_ms=mean_ms)

    assert cv_m.n_test_runs == 1
    assert gru_m.n_test_runs == 1
    assert gru_m.ade_3s_m < cv_m.ade_3s_m  # GRU learns quadratic curve better than CV!
