"""Tests for Parquet metadata schema and referential integrity validation."""

from __future__ import annotations

import pandas as pd

from somantk.data.schema import validate_metadata_tables


def test_valid_synthetic_metadata_passes(
    synthetic_metadata: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    runs_df, clips_df = synthetic_metadata
    report = validate_metadata_tables(runs_df, clips_df)

    assert report.valid is True
    assert report.errors == []
    assert report.runs_row_count == 7
    assert report.clips_row_count == 18
    assert report.duplicate_run_ids == 0
    assert report.orphan_clip_count == 0
    assert report.camera_count_mismatch_runs == 0
    assert any("null seed" in w for w in report.warnings)


def test_missing_required_column_fails(
    synthetic_metadata: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    runs_df, clips_df = synthetic_metadata
    bad_runs = runs_df.drop(columns=["n_cameras"])
    report = validate_metadata_tables(bad_runs, clips_df)

    assert report.valid is False
    assert any("n_cameras" in err for err in report.errors)


def test_orphan_clip_fails(
    synthetic_metadata: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    runs_df, clips_df = synthetic_metadata
    bad_clips = clips_df.copy()
    bad_clips.loc[0, "run_id"] = "nonexistent_run"
    report = validate_metadata_tables(runs_df, bad_clips)

    assert report.valid is False
    assert report.orphan_clip_count == 1


def test_multi_camera_run_with_null_seed_fails(
    synthetic_metadata: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    runs_df, clips_df = synthetic_metadata
    bad_runs = runs_df.copy()
    bad_runs.loc[0, "seed"] = None
    report = validate_metadata_tables(bad_runs, clips_df)

    assert report.valid is False
    assert any("multi_camera_run" in err for err in report.errors)
