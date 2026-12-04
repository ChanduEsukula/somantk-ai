"""Unit tests for physical annotation validation and continuous target computation."""

from __future__ import annotations

import json
from pathlib import Path

from somantk.data.annotations import (
    KinematicsSource,
    audit_extracted_run,
    canonical_run_id_from_stem,
    compute_continuous_targets,
)


def test_canonical_run_id_strips_20char_hex_prefix() -> None:
    stem = "0851b7a332077a4fc0e2_01021d3989e38beb3395_run_10_seed_213384163"
    assert canonical_run_id_from_stem(stem) == "01021d3989e38beb3395_run_10_seed_213384163"
    assert canonical_run_id_from_stem("plain_run_id") == "plain_run_id"


def test_compute_continuous_targets_horizons_and_thresholds() -> None:
    # 5 seconds at 10 fps (50 frames): separation decreases linearly from 5.0m to 1.0m at frame 40
    sep = {f: max(1.0, 5.0 - 0.1 * f) for f in range(50)}
    targets = compute_continuous_targets(
        sep,
        fps=10.0,
        horizons_sec=(1.0, 2.0, 3.0),
        thresholds_m=(1.5, 2.5, 3.5),
    )

    assert len(targets) == 40  # Frames 0..39 have at least a 1s (10-frame) horizon
    t0 = targets[0]
    assert t0.source_regime == KinematicsSource.ORACLE_SIMULATOR_3D
    assert t0.time_to_closest_approach_sec == 4.0
    assert t0.min_future_separation_m["1s"] == 4.0
    assert t0.min_future_separation_m["2s"] == 3.0
    assert t0.min_future_separation_m["3s"] == 2.0
    assert t0.threshold_crossed["3s"]["2.5m"] is True
    assert t0.threshold_crossed["3s"]["1.5m"] is False


def test_audit_extracted_run_validates_sync_and_targets(tmp_path: Path) -> None:
    stem = "0851b7a332077a4fc0e2_run_test_01"
    (tmp_path / f"{stem}.meta.json").write_text('{"run_id": "run_test_01"}', encoding="utf-8")

    n_frames = 60  # 2 seconds at 30 fps
    cp_lines = [
        json.dumps({"metersPerSceneUnit": 1.0, "renderProductResolution": [1920, 1080]})
        for _ in range(n_frames)
    ]

    od_lines = []
    for f in range(n_frames):
        # Forklift moves from x=5.0 toward worker at x=0.0
        fl_x = 5.0 - 0.05 * f
        frame = {
            "agents": {
                "/World/Characters/Worker/Worker_0": {
                    "label": {"class": "character"},
                    "annotators": {
                        "bounding_box_3d_fast": {
                            "x_min": -0.2,
                            "x_max": 0.2,
                            "y_min": -0.2,
                            "y_max": 0.2,
                            "z_min": 0.0,
                            "z_max": 1.7,
                            "occlusionRatio": -1.0,
                            "transform": [
                                [1, 0, 0, 0],
                                [0, 1, 0, 0],
                                [0, 0, 1, 0],
                                [0.0, 0.0, 0.0, 1.0],
                            ],
                        }
                    },
                    "metro_agent_data": {"world_position": [0.0, 0.0, 0.0]},
                },
                "/World/Robots/forklift/Forklift": {
                    "label": {"class": "robot"},
                    "annotators": {
                        "bounding_box_3d_fast": {
                            "x_min": -1.0,
                            "x_max": 1.0,
                            "y_min": -0.5,
                            "y_max": 0.5,
                            "z_min": 0.0,
                            "z_max": 1.7,
                            "occlusionRatio": -1.0,
                            "transform": [
                                [1, 0, 0, 0],
                                [0, 1, 0, 0],
                                [0, 0, 1, 0],
                                [fl_x, 0.0, 0.0, 1.0],
                            ],
                        }
                    },
                    "metro_agent_data": {"world_position": [fl_x, 0.0, 0.0]},
                },
            },
            "objects": {},
        }
        od_lines.append(json.dumps(frame))

    for cam in ("ceiling_00", "eye_00"):
        (tmp_path / f"{stem}.{cam}.camera_params.jsonl").write_text(
            "\n".join(cp_lines) + "\n", encoding="utf-8"
        )
        (tmp_path / f"{stem}.{cam}.object_detection.jsonl").write_text(
            "\n".join(od_lines) + "\n", encoding="utf-8"
        )

    audit, targets = audit_extracted_run(tmp_path, stem, clean_run_ids={"run_test_01"})
    assert audit.matched_in_runs_parquet is True
    assert audit.n_cameras_found == 2
    assert audit.all_cameras_synchronized is True
    assert audit.max_cross_camera_obb_center_diff_m == 0.0
    assert audit.occlusion_ratio_populated is False
    assert audit.start_separation_m == 5.0
    assert audit.min_separation_m is not None and audit.min_separation_m < 2.2
    assert audit.valid_horizon_frame_counts["1s"] == 30
    assert len(targets) == 30
