"""Schema validation for PhysicalAI SDG-Warehouse Parquet metadata indexes."""

from __future__ import annotations

import pandas as pd
from pydantic import BaseModel, Field

REQUIRED_RUNS_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "hf_dir",
    "source_kind",
    "seed",
    "n_cameras",
    "total_bytes",
    "source_run_s3",
    "shard_name",
    "shard_path_in_repo",
    "clip_keys",
)

REQUIRED_CLIPS_COLUMNS: tuple[str, ...] = (
    "clip_key",
    "run_id",
    "scenario",
    "hf_dir",
    "source_kind",
    "seed",
    "camera_alias",
    "camera_source",
    "source_rgb_s3",
    "hash_filename",
    "size",
    "shard_name",
    "shard_path_in_repo",
)

NON_NULL_RUNS_COLUMNS: tuple[str, ...] = (
    "run_id",
    "scenario",
    "hf_dir",
    "source_kind",
    "n_cameras",
    "total_bytes",
    "shard_name",
    "shard_path_in_repo",
    "clip_keys",
)

NON_NULL_CLIPS_COLUMNS: tuple[str, ...] = (
    "clip_key",
    "run_id",
    "scenario",
    "hf_dir",
    "source_kind",
    "camera_alias",
    "camera_source",
    "source_rgb_s3",
    "hash_filename",
    "size",
    "shard_name",
    "shard_path_in_repo",
)


class SchemaValidationReport(BaseModel):
    """Structured result of validating runs.parquet and clips.parquet."""

    valid: bool
    runs_row_count: int
    clips_row_count: int
    runs_columns: list[str]
    clips_columns: list[str]
    errors: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    null_counts_runs: dict[str, int] = Field(default_factory=dict)
    null_counts_clips: dict[str, int] = Field(default_factory=dict)
    duplicate_run_ids: int = 0
    duplicate_clip_keys: int = 0
    orphan_clip_count: int = 0
    missing_clips_run_count: int = 0
    camera_count_mismatch_runs: int = 0
    non_positive_size_clips: int = 0
    duplicate_non_null_seeds: int = 0


def validate_metadata_tables(
    runs_df: pd.DataFrame,
    clips_df: pd.DataFrame,
) -> SchemaValidationReport:
    """Validate column presence, types, nulls, uniqueness, and referential integrity.

    Args:
        runs_df: DataFrame loaded from `metadata/runs.parquet`.
        clips_df: DataFrame loaded from `metadata/clips.parquet`.

    Returns:
        SchemaValidationReport with `valid=True` iff zero hard errors occurred.
    """
    errors: list[str] = []
    warnings: list[str] = []

    missing_runs_cols = [c for c in REQUIRED_RUNS_COLUMNS if c not in runs_df.columns]
    missing_clips_cols = [c for c in REQUIRED_CLIPS_COLUMNS if c not in clips_df.columns]

    if missing_runs_cols:
        errors.append(f"runs.parquet missing required columns: {missing_runs_cols}")
    if missing_clips_cols:
        errors.append(f"clips.parquet missing required columns: {missing_clips_cols}")

    null_counts_runs = {col: int(runs_df[col].isna().sum()) for col in runs_df.columns}
    null_counts_clips = {col: int(clips_df[col].isna().sum()) for col in clips_df.columns}

    if errors:
        return SchemaValidationReport(
            valid=False,
            runs_row_count=len(runs_df),
            clips_row_count=len(clips_df),
            runs_columns=list(runs_df.columns),
            clips_columns=list(clips_df.columns),
            errors=errors,
            warnings=warnings,
            null_counts_runs=null_counts_runs,
            null_counts_clips=null_counts_clips,
        )

    # Non-null constraints on core columns
    for col in NON_NULL_RUNS_COLUMNS:
        n_null = null_counts_runs.get(col, 0)
        if n_null > 0:
            errors.append(f"runs.parquet column '{col}' has {n_null} null values")

    for col in NON_NULL_CLIPS_COLUMNS:
        n_null = null_counts_clips.get(col, 0)
        if n_null > 0:
            errors.append(f"clips.parquet column '{col}' has {n_null} null values")

    # Nullable provenance fields (seed, source_run_s3) -> warn if present
    if null_counts_runs.get("seed", 0) > 0:
        warnings.append(
            f"runs.parquet has {null_counts_runs['seed']} rows with null seed "
            "(expected for legacy single-view extras; must be excluded from multi-view benchmark)."
        )
    if null_counts_runs.get("source_run_s3", 0) > 0:
        warnings.append(
            f"runs.parquet has {null_counts_runs['source_run_s3']} rows with null source_run_s3."
        )

    # Primary key uniqueness
    duplicate_run_ids = int(runs_df["run_id"].duplicated().sum())
    if duplicate_run_ids > 0:
        errors.append(f"runs.parquet has {duplicate_run_ids} duplicate run_id values")

    duplicate_clip_keys = int(clips_df["clip_key"].duplicated().sum())
    if duplicate_clip_keys > 0:
        errors.append(f"clips.parquet has {duplicate_clip_keys} duplicate clip_key values")

    # Referential integrity between runs and clips
    run_id_set = set(runs_df["run_id"].dropna())
    clip_run_id_set = set(clips_df["run_id"].dropna())
    orphan_clip_count = int((~clips_df["run_id"].isin(run_id_set)).sum())
    missing_clips_run_count = len(run_id_set - clip_run_id_set)

    if orphan_clip_count > 0:
        errors.append(f"clips.parquet has {orphan_clip_count} orphan clips with unknown run_id")
    if missing_clips_run_count > 0:
        errors.append(f"runs.parquet has {missing_clips_run_count} runs with zero rows in clips")

    # Positive size / camera count checks
    non_positive_size_clips = int((clips_df["size"] <= 0).sum())
    if non_positive_size_clips > 0:
        errors.append(f"clips.parquet has {non_positive_size_clips} clips with size <= 0")

    if int((runs_df["n_cameras"] <= 0).sum()) > 0:
        errors.append("runs.parquet has rows with n_cameras <= 0")

    if int((runs_df["total_bytes"] <= 0).sum()) > 0:
        errors.append("runs.parquet has rows with total_bytes <= 0")

    # Camera count consistency between runs.n_cameras and clips row counts per run_id
    clip_counts = clips_df.groupby("run_id").size()
    mapped_counts = runs_df["run_id"].map(clip_counts).fillna(0).astype("int64")
    camera_count_mismatch_runs = int((runs_df["n_cameras"] != mapped_counts).sum())
    if camera_count_mismatch_runs > 0:
        errors.append(
            f"{camera_count_mismatch_runs} runs have n_cameras != number of rows in clips.parquet"
        )

    # Seed uniqueness check among non-null seeds
    duplicate_non_null_seeds = int(runs_df["seed"].dropna().duplicated().sum())
    if duplicate_non_null_seeds > 0:
        warnings.append(
            f"runs.parquet has {duplicate_non_null_seeds} duplicate non-null seed values; "
            "splits must group by seed as well as run_id."
        )

    # Multi-camera runs should always have non-null seeds
    multi_cam_null_seeds = int(
        runs_df.loc[runs_df["source_kind"] == "multi_camera_run", "seed"].isna().sum()
    )
    if multi_cam_null_seeds > 0:
        errors.append(f"{multi_cam_null_seeds} multi_camera_run rows have null seed values")

    return SchemaValidationReport(
        valid=len(errors) == 0,
        runs_row_count=len(runs_df),
        clips_row_count=len(clips_df),
        runs_columns=list(runs_df.columns),
        clips_columns=list(clips_df.columns),
        errors=errors,
        warnings=warnings,
        null_counts_runs=null_counts_runs,
        null_counts_clips=null_counts_clips,
        duplicate_run_ids=duplicate_run_ids,
        duplicate_clip_keys=duplicate_clip_keys,
        orphan_clip_count=orphan_clip_count,
        missing_clips_run_count=missing_clips_run_count,
        camera_count_mismatch_runs=camera_count_mismatch_runs,
        non_positive_size_clips=non_positive_size_clips,
        duplicate_non_null_seeds=duplicate_non_null_seeds,
    )
