"""Unit tests for Pipeline B: Trajectory curation and MLP/LSTM/GRU/CV/Stationary suite."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from somantk.data.trajectory_curation import (
    TrajectoryQualityStatus,
    audit_run_trajectory,
    curate_trajectories,
    write_curation_manifest,
)
from somantk.forecasting.gru_predictor import DT_10HZ, RunTrajectory, build_sliding_windows
from somantk.forecasting.sequence_models import (
    TrainingConfig,
    build_default_model_suite,
    count_parameters,
    evaluate_model_suite,
    select_best_model_on_val,
    train_trajectory_model,
)


def _curved_run(run_id: str, offset: float = 0.0) -> RunTrajectory:
    t = np.arange(60, dtype=np.float64) * DT_10HZ
    fl_xy = np.stack([t * 1.2, 0.15 * (t**2) + offset], axis=1)
    hu_xy = np.stack([6.0 - t * 0.3, 1.5 + 0.05 * t], axis=1)
    return RunTrajectory(run_id=run_id, forklift_xy=fl_xy, human_xy=hu_xy)


def test_curation_distinguishes_moving_stationary_frozen_and_corrupt(tmp_path: Path) -> None:
    t = np.arange(60, dtype=np.float64) * DT_10HZ

    moving = _curved_run("run_moving")
    legit_stationary = RunTrajectory(
        run_id="run_waiting_human",
        forklift_xy=np.stack([t * 1.0, np.zeros_like(t)], axis=1),
        human_xy=np.tile(np.array([[4.0, 1.0]]), (60, 1)),  # waiting human
    )
    frozen = RunTrajectory(
        run_id="run_frozen",
        forklift_xy=np.tile(np.array([[1.0, 1.0]]), (60, 1)),
        human_xy=np.tile(np.array([[5.0, 2.0]]), (60, 1)),
    )
    corrupt_jump_fl = np.stack([t * 1.0, np.zeros_like(t)], axis=1)
    corrupt_jump_fl[30:, 0] += 10.0  # 10 m teleport in 0.1 s
    corrupt = RunTrajectory(
        run_id="run_corrupt",
        forklift_xy=corrupt_jump_fl,
        human_xy=np.stack([5.0 - t * 0.2, np.ones_like(t)], axis=1),
    )

    a_mov = audit_run_trajectory(moving)
    a_stat = audit_run_trajectory(legit_stationary)
    a_froz = audit_run_trajectory(frozen)
    a_corr = audit_run_trajectory(corrupt)

    assert a_mov.status == TrajectoryQualityStatus.VALID_MOVING
    assert a_mov.exclude_from_trajectory_training is False

    assert a_stat.status == TrajectoryQualityStatus.LEGITIMATE_STATIONARY
    assert a_stat.exclude_from_trajectory_training is False

    assert a_froz.status == TrajectoryQualityStatus.FROZEN_COORDINATES
    assert a_froz.exclude_from_trajectory_training is True
    # Frozen-coordinate runs are NOT automatically excluded from 2D object detection
    assert a_froz.exclude_from_object_detection is False

    assert a_corr.status == TrajectoryQualityStatus.CORRUPT_ANNOTATION
    assert a_corr.exclude_from_trajectory_training is True

    usable, manifest = curate_trajectories(
        [(moving, "a"), (legit_stationary, "b"), (frozen, "c"), (corrupt, "d")],
        split_lookup={
            "run_moving": "train",
            "run_waiting_human": "val",
            "run_frozen": "train",
            "run_corrupt": "test",
        },
    )
    assert [r.run_id for r in usable["train"]] == ["run_moving"]
    assert [r.run_id for r in usable["val"]] == ["run_waiting_human"]
    assert manifest.quarantined_frozen_run_ids == ["run_frozen"]
    assert manifest.corrupt_run_ids == ["run_corrupt"]

    out_file = write_curation_manifest(manifest, tmp_path / "curation.json")
    assert out_file.exists()


def test_five_model_suite_trains_and_selects_on_val_only() -> None:
    runs = [_curved_run(f"syn_{i:02d}", offset=0.08 * i) for i in range(6)]
    train_w = build_sliding_windows(runs[:3], step_stride=2)
    val_w = build_sliding_windows(runs[3:4], step_stride=2)
    test_w = build_sliding_windows(runs[4:], step_stride=2)

    suite = build_default_model_suite()
    assert set(suite.keys()) == {
        "stationary",
        "constant_velocity",
        "residual_mlp",
        "residual_lstm",
        "residual_gru",
    }

    # Verify parameter counts
    assert count_parameters(suite["stationary"]) == (0, 0)
    assert count_parameters(suite["constant_velocity"]) == (0, 0)
    assert count_parameters(suite["residual_mlp"])[0] > 20_000
    assert count_parameters(suite["residual_lstm"])[0] > 50_000
    assert count_parameters(suite["residual_gru"])[0] > 40_000

    # Forward shape check across all 5 models
    x = torch.randn(4, 10, 10)
    c = torch.randn(4, 30, 4)
    for model in suite.values():
        out = model(x, c)
        assert out.shape == (4, 30, 4)

    # Train MLP, LSTM, GRU with fast synthetic epochs
    cfg = TrainingConfig(epochs=15, batch_size=16, use_augmentation=False, patience=10, seed=42)
    trained = {
        "stationary": suite["stationary"],
        "constant_velocity": suite["constant_velocity"],
    }
    for name in ("residual_mlp", "residual_lstm", "residual_gru"):
        m, hist = train_trajectory_model(
            suite[name], name, train_w, val_w, config=cfg, device="cpu"
        )
        trained[name] = m
        assert len(hist.train_loss) >= 1
        assert len(hist.val_loss) == len(hist.train_loss)

    val_metrics, _ = evaluate_model_suite(trained, val_w, device="cpu")
    winner = select_best_model_on_val(val_metrics, primary_metric="ade_3s_m")
    assert winner in trained

    # All learned models beat stationary baseline on curved synthetic trajectories
    test_metrics, _ = evaluate_model_suite(trained, test_w, device="cpu")
    assert test_metrics["residual_mlp"].ade_3s_m < test_metrics["stationary"].ade_3s_m
    assert test_metrics["residual_lstm"].ade_3s_m < test_metrics["stationary"].ade_3s_m
    assert test_metrics["residual_gru"].ade_3s_m < test_metrics["stationary"].ade_3s_m
