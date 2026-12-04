"""Unit tests for Constant-Velocity baseline and PyTorch GRU trajectory predictor."""

from __future__ import annotations

import numpy as np
import torch

from somantk.forecasting.gru_predictor import (
    DT_10HZ,
    GRU_MODEL_CONFIGS,
    RunTrajectory,
    augment_batch_rigid_2d,
    benchmark_gru_inference,
    build_sliding_windows,
    compute_run_clustered_ci,
    degrade_windows_with_vision_noise,
    evaluate_predictions,
    evaluate_time_only_baseline,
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
        train_w, val_w, epochs=15, batch_size=16, use_augmentation=False, seed=42, device="cpu"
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


def test_rigid_2d_augmentation_preserves_distances_and_baselines_work() -> None:
    runs = _make_synthetic_runs(6)
    train_w = build_sliding_windows(runs[:4], step_stride=2)
    test_w = build_sliding_windows(runs[4:], step_stride=2)

    # Verify rigid 2D augmentation preserves relative distance norm
    x = torch.tensor(np.stack([w.features for w in train_w[:8]]))
    c = torch.tensor(np.stack([w.cv_future for w in train_w[:8]]))
    y = torch.tensor(np.stack([w.gt_future for w in train_w[:8]]))
    x_aug, _, y_aug = augment_batch_rigid_2d(x, c, y)
    orig_rel_norm = torch.linalg.norm(x[:, :, 8:10], dim=-1)
    aug_rel_norm = torch.linalg.norm(x_aug[:, :, 8:10], dim=-1)
    assert torch.allclose(orig_rel_norm, aug_rel_norm, atol=1e-4)
    assert torch.allclose(
        torch.linalg.norm(y[:, :, :2], dim=-1),
        torch.linalg.norm(y_aug[:, :, :2], dim=-1),
        atol=1e-4,
    )

    # Verify E00 time-only shortcut baseline, tiny_h16 training, bootstrap CI, and noisy eval
    e00 = evaluate_time_only_baseline(train_w, test_w)
    assert e00.n_eval_runs == 2

    tiny_model, _ = train_gru_predictor(
        train_w, test_w, config=GRU_MODEL_CONFIGS["tiny_h16"], epochs=5, seed=42, device="cpu"
    )
    preds, _ = benchmark_gru_inference(tiny_model, test_w, device="cpu")
    cis = compute_run_clustered_ci(test_w, preds, n_resamples=100)
    assert cis["ade_3s_m"].ci_low_95 <= cis["ade_3s_m"].ci_high_95

    noisy_w = degrade_windows_with_vision_noise(test_w, position_noise_std_m=0.2, seed=42)
    assert len(noisy_w) == len(test_w)
