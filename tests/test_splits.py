"""Unit tests for matched, nested, run-grouped research splits."""

from __future__ import annotations

import pandas as pd

from somantk.data.splits import assert_split_integrity, build_matched_nested_splits


def _make_runs_df(n_clean: int = 100) -> pd.DataFrame:
    rows = []
    for i in range(n_clean):
        rows.append(
            {
                "run_id": f"run_{i:04d}",
                "scenario": "nearmiss",
                "hf_dir": "forklift_human_nearmiss",
                "source_kind": "multi_camera_run",
                "seed": float(10_000 + i),
                "n_cameras": 10,
                "total_bytes": 150_000_000,
                "source_run_s3": f"s3://bucket/run_{i:04d}/",
                "shard_name": f"nearmiss-rgb-{i // 30:05d}.tar",
                "shard_path_in_repo": f"rgb/forklift_human_nearmiss/nearmiss-rgb-{i // 30:05d}.tar",
                "clip_keys": [f"run_{i:04d}.ceiling_00"],
            }
        )
    # Add an unmatched legacy run that must be excluded
    rows.append(
        {
            "run_id": "legacy_0001",
            "scenario": "nearmiss",
            "hf_dir": "forklift_human_nearmiss",
            "source_kind": "extras_single_view",
            "seed": None,
            "n_cameras": 1,
            "total_bytes": 15_000_000,
            "source_run_s3": None,
            "shard_name": "nearmiss-rgb-00099.tar",
            "shard_path_in_repo": "rgb/forklift_human_nearmiss/nearmiss-rgb-00099.tar",
            "clip_keys": ["legacy_0001.cam_00"],
        }
    )
    return pd.DataFrame(rows)


def test_nested_splits_are_disjoint_and_strictly_nested() -> None:
    df = _make_runs_df(100)
    matched_ids = {f"run_{i:04d}" for i in range(80)}  # Only 80 matched in artifact manifest

    manifest = build_matched_nested_splits(
        runs_df=df,
        artifact_run_ids=matched_ids,
        pinned_revision="d5b88d3abcf659f304a107f4336b71b4e2159133",
        seed=42,
        nested_sizes={"pilot_10": 10, "small_25": 25, "research_50": 50},
    )

    assert manifest.total_matched_runs == 80
    assert "legacy_0001" not in manifest.full_train_run_ids
    assert set(manifest.nested_train_subsets["pilot_10"]).issubset(
        set(manifest.nested_train_subsets["small_25"])
    )
    assert set(manifest.nested_train_subsets["small_25"]).issubset(
        set(manifest.nested_train_subsets["research_50"])
    )
    assert set(manifest.nested_train_subsets["research_50"]).issubset(
        set(manifest.full_train_run_ids)
    )
    assert_split_integrity(manifest, df)


def test_excluded_from_test_keeps_inspected_runs_out_of_test() -> None:
    df = _make_runs_df(100)
    matched_ids = {f"run_{i:04d}" for i in range(100)}
    inspected = {f"run_{i:04d}" for i in range(15)}

    manifest = build_matched_nested_splits(
        runs_df=df,
        artifact_run_ids=matched_ids,
        pinned_revision="d5b88d3abcf659f304a107f4336b71b4e2159133",
        seed=42,
        excluded_from_test_run_ids=inspected,
    )
    assert len(set(manifest.test_run_ids) & inspected) == 0
    assert_split_integrity(manifest, df)
