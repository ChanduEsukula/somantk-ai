"""Dataset metadata auditing and report generation for Somantk AI."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field

from somantk.config import AuditConfig, DatasetConfig
from somantk.data.downloader import DatasetProvenance
from somantk.data.schema import SchemaValidationReport, validate_metadata_tables

BYTES_PER_MIB = 1024**2
BYTES_PER_GIB = 1024**3
BYTES_PER_TIB = 1024**4


class ScenarioSummary(BaseModel):
    """Per-scenario statistics computed from runs.parquet and clips.parquet."""

    scenario: str
    hf_dir: str
    runs: int
    clips: int
    unique_rgb_shards: int
    rgb_bytes: int
    rgb_gib: float
    mean_cameras_per_run: float
    source_kind_runs: dict[str, int]
    source_kind_clips: dict[str, int]


class StorageTierEstimate(BaseModel):
    """Estimated number of complete multi-camera runs fitting a storage budget."""

    tier_name: str
    budget_gib: float
    estimated_complete_runs: int
    estimated_clips: int
    estimated_rgb_shards: int
    mean_run_mib: float


class TargetBenchmarkSummary(BaseModel):
    """Audit summary for the initial forklift-human near-miss benchmark."""

    target_scenario: str
    target_hf_dir: str
    excluded_source_kinds: list[str]
    total_runs_raw: int
    excluded_legacy_runs: int
    excluded_legacy_clips: int
    clean_multi_camera_runs: int
    clean_multi_camera_clips: int
    clean_full_rig_runs: int
    max_cameras_per_run: int
    clean_partial_rig_runs: int
    clean_unique_rgb_shards: int
    clean_rgb_gib: float
    excluded_legacy_rgb_gib: float
    clean_camera_alias_counts: dict[str, int]
    clean_camera_count_histogram: dict[str, int]
    projected_splits_by_run: dict[str, int]
    storage_tier_estimates: list[StorageTierEstimate]


class AnnotationAuditFindings(BaseModel):
    """Findings on event-level annotations and negative examples from official docs + Parquet."""

    parquet_has_event_timestamps: bool = False
    parquet_has_negative_flag: bool = False
    official_readme_clip_fps: int = 30
    official_readme_resolution: str = "1920x1080"
    official_readme_clip_lengths_sec: dict[str, int] = Field(
        default_factory=lambda: {
            "nearmiss": 10,
            "fire": 10,
            "forklift_collision": 15,
            "box_pickup": 15,
        }
    )
    official_readme_total_storage_tib: dict[str, float] = Field(
        default_factory=lambda: {
            "rgb_tier_tib": 2.24,
            "artifacts_tier_tib": 16.33,
            "combined_tib": 18.57,
        }
    )
    official_readme_nearmiss_artifacts_tib: float = 2.46
    official_readme_nearmiss_artifact_shards: int = 547
    readme_schema_discrepancy: str = (
        "Official README example filters `clips.scenario == 'forklift_human_nearmiss'`, "
        "whereas actual Parquet columns store `scenario == 'nearmiss'` and "
        "`hf_dir == 'forklift_human_nearmiss'`."
    )
    research_blockers: list[str] = Field(
        default_factory=lambda: [
            "No exact event timestamp (t_event / closest-approach frame) in runs.parquet or "
            "clips.parquet. Phase 1B must inspect a single approved shard's meta.json and "
            "artifacts/object_detection.jsonl to check whether t_event is stored or must be "
            "deterministically derived from 3D world-space forklift-human bounding-box distance.",
            "Every staged nearmiss run is guaranteed to contain a near-miss or direct-contact "
            "event per official README; no dedicated 'safe forklift-passes-human' negative "
            "runs are indexed in Parquet. Using box_pickup (worker only, no forklift) directly "
            "as negatives risks trivial forklift-presence shortcut learning.",
            "87.8% of raw nearmiss runs (11,768 / 13,410) are extras_single_view records with "
            "null seed, null source_run_s3, and a single cam_00 view; these must be excluded "
            "from the initial multi-view benchmark.",
            "Full RGB tier is ~2.19 TiB (2.24 TiB with tar overhead) and artifacts tier is "
            "~16.33 TiB; local MacBook Air development requires strict shard budgeting or "
            "WebDataset streaming on Google Colab.",
        ]
    )


class DatasetAuditReport(BaseModel):
    """Complete machine-readable Phase 1A dataset audit report."""

    generated_at_utc: str
    repo_id: str
    pinned_revision: str
    provenance_loaded: bool
    schema_validation: SchemaValidationReport
    total_runs: int
    total_clips: int
    total_unique_rgb_shards: int
    total_rgb_bytes: int
    total_rgb_gib: float
    total_rgb_tib: float
    clip_size_mib_stats: dict[str, float]
    run_size_mib_stats: dict[str, float]
    source_kind_runs: dict[str, int]
    source_kind_clips: dict[str, int]
    camera_alias_counts: dict[str, int]
    scenarios: list[ScenarioSummary]
    target_benchmark: TargetBenchmarkSummary
    annotation_findings: AnnotationAuditFindings


def _series_mib_stats(series: pd.Series) -> dict[str, float]:
    mib = series.astype("float64") / BYTES_PER_MIB
    if mib.empty:
        return {"min": 0.0, "median": 0.0, "mean": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "min": round(float(mib.min()), 3),
        "median": round(float(mib.median()), 3),
        "mean": round(float(mib.mean()), 3),
        "p95": round(float(mib.quantile(0.95)), 3),
        "max": round(float(mib.max()), 3),
    }


def _sorted_counts(series: pd.Series) -> dict[str, int]:
    vc = series.value_counts(dropna=False)
    return {str(k): int(v) for k, v in vc.items()}


def run_dataset_audit(
    runs_df: pd.DataFrame,
    clips_df: pd.DataFrame,
    dataset_config: DatasetConfig,
    audit_config: AuditConfig,
    provenance: DatasetProvenance | None = None,
) -> DatasetAuditReport:
    """Audit runs.parquet and clips.parquet and return a structured DatasetAuditReport."""
    schema_report = validate_metadata_tables(runs_df, clips_df)
    if not schema_report.valid:
        raise ValueError("Metadata schema validation failed: " + "; ".join(schema_report.errors))

    total_rgb_bytes = int(clips_df["size"].sum())

    # Scenario summaries
    scenarios: list[ScenarioSummary] = []
    for scenario_name, run_grp in runs_df.groupby("scenario", sort=True):
        clip_grp = clips_df[clips_df["scenario"] == scenario_name]
        hf_dirs = run_grp["hf_dir"].dropna().unique().tolist()
        hf_dir = str(hf_dirs[0]) if hf_dirs else ""
        rgb_bytes = int(clip_grp["size"].sum())
        scenarios.append(
            ScenarioSummary(
                scenario=str(scenario_name),
                hf_dir=hf_dir,
                runs=int(len(run_grp)),
                clips=int(len(clip_grp)),
                unique_rgb_shards=int(clip_grp["shard_path_in_repo"].nunique()),
                rgb_bytes=rgb_bytes,
                rgb_gib=round(rgb_bytes / BYTES_PER_GIB, 3),
                mean_cameras_per_run=round(float(run_grp["n_cameras"].mean()), 3),
                source_kind_runs=_sorted_counts(run_grp["source_kind"]),
                source_kind_clips=_sorted_counts(clip_grp["source_kind"]),
            )
        )

    # Target scenario (forklift-human near-miss) deep audit
    target_runs = runs_df[runs_df["scenario"] == audit_config.target_scenario]
    target_clips = clips_df[clips_df["scenario"] == audit_config.target_scenario]

    excluded_mask_runs = target_runs["source_kind"].isin(audit_config.exclude_legacy_source_kinds)
    excluded_mask_clips = target_clips["source_kind"].isin(audit_config.exclude_legacy_source_kinds)

    excluded_runs = target_runs[excluded_mask_runs]
    excluded_clips = target_clips[excluded_mask_clips]
    clean_runs = target_runs[~excluded_mask_runs]
    clean_clips = target_clips[~excluded_mask_clips]

    max_cams = int(clean_runs["n_cameras"].max()) if not clean_runs.empty else 0
    full_rig_runs = int((clean_runs["n_cameras"] == max_cams).sum()) if max_cams > 0 else 0
    partial_rig_runs = int(len(clean_runs) - full_rig_runs)

    # Run-grouped leakage-safe split counts
    n_clean = len(clean_runs)
    n_train = int(round(n_clean * audit_config.split_ratios.train))
    n_val = int(round(n_clean * audit_config.split_ratios.val))
    n_test = max(0, n_clean - n_train - n_val)

    # Storage tier projections for clean multi-camera near-miss runs
    mean_run_bytes = float(clean_runs["total_bytes"].mean()) if not clean_runs.empty else 0.0
    mean_cams = float(clean_runs["n_cameras"].mean()) if not clean_runs.empty else 0.0
    clean_rgb_bytes = int(clean_clips["size"].sum())
    clean_unique_shards = int(clean_clips["shard_path_in_repo"].nunique())
    avg_shard_gib = (
        (clean_rgb_bytes / BYTES_PER_GIB) / clean_unique_shards if clean_unique_shards > 0 else 0.0
    )

    tier_estimates: list[StorageTierEstimate] = []
    for tier_name, budget_gib in audit_config.storage_budget_tiers_gib.items():
        if mean_run_bytes > 0:
            est_runs = min(n_clean, int((budget_gib * BYTES_PER_GIB) // mean_run_bytes))
            est_clips = int(round(est_runs * mean_cams))
            est_shards = (
                min(clean_unique_shards, max(1, int(round(budget_gib / avg_shard_gib))))
                if avg_shard_gib > 0
                else 0
            )
        else:
            est_runs, est_clips, est_shards = 0, 0, 0
        tier_estimates.append(
            StorageTierEstimate(
                tier_name=tier_name,
                budget_gib=float(budget_gib),
                estimated_complete_runs=est_runs,
                estimated_clips=est_clips,
                estimated_rgb_shards=est_shards,
                mean_run_mib=round(mean_run_bytes / BYTES_PER_MIB, 2),
            )
        )

    cam_hist = {
        str(int(k)): int(v)
        for k, v in clean_runs["n_cameras"].value_counts().sort_index(ascending=False).items()
    }

    target_summary = TargetBenchmarkSummary(
        target_scenario=audit_config.target_scenario,
        target_hf_dir=audit_config.target_hf_dir,
        excluded_source_kinds=list(audit_config.exclude_legacy_source_kinds),
        total_runs_raw=int(len(target_runs)),
        excluded_legacy_runs=int(len(excluded_runs)),
        excluded_legacy_clips=int(len(excluded_clips)),
        clean_multi_camera_runs=int(len(clean_runs)),
        clean_multi_camera_clips=int(len(clean_clips)),
        clean_full_rig_runs=full_rig_runs,
        max_cameras_per_run=max_cams,
        clean_partial_rig_runs=partial_rig_runs,
        clean_unique_rgb_shards=clean_unique_shards,
        clean_rgb_gib=round(clean_rgb_bytes / BYTES_PER_GIB, 3),
        excluded_legacy_rgb_gib=round(int(excluded_clips["size"].sum()) / BYTES_PER_GIB, 3),
        clean_camera_alias_counts=_sorted_counts(clean_clips["camera_alias"]),
        clean_camera_count_histogram=cam_hist,
        projected_splits_by_run={"train": n_train, "val": n_val, "test": n_test},
        storage_tier_estimates=tier_estimates,
    )

    return DatasetAuditReport(
        generated_at_utc=datetime.now(UTC).isoformat(),
        repo_id=dataset_config.repo_id,
        pinned_revision=provenance.pinned_revision if provenance else dataset_config.revision,
        provenance_loaded=provenance is not None,
        schema_validation=schema_report,
        total_runs=int(len(runs_df)),
        total_clips=int(len(clips_df)),
        total_unique_rgb_shards=int(clips_df["shard_path_in_repo"].nunique()),
        total_rgb_bytes=total_rgb_bytes,
        total_rgb_gib=round(total_rgb_bytes / BYTES_PER_GIB, 3),
        total_rgb_tib=round(total_rgb_bytes / BYTES_PER_TIB, 4),
        clip_size_mib_stats=_series_mib_stats(clips_df["size"]),
        run_size_mib_stats=_series_mib_stats(runs_df["total_bytes"]),
        source_kind_runs=_sorted_counts(runs_df["source_kind"]),
        source_kind_clips=_sorted_counts(clips_df["source_kind"]),
        camera_alias_counts=_sorted_counts(clips_df["camera_alias"]),
        scenarios=scenarios,
        target_benchmark=target_summary,
        annotation_findings=AnnotationAuditFindings(),
    )


def render_markdown_report(report: DatasetAuditReport) -> str:
    """Render a human-readable Markdown research audit report."""
    tb = report.target_benchmark
    af = report.annotation_findings
    sv = report.schema_validation

    lines: list[str] = [
        "# Somantk AI — Phase 1A Dataset Audit Report",
        "",
        f"- **Generated (UTC):** `{report.generated_at_utc}`",
        f"- **Hugging Face Dataset:** `{report.repo_id}`",
        f"- **Pinned Revision SHA:** `{report.pinned_revision}`",
        f"- **Schema Validation:** `{'PASS' if sv.valid else 'FAIL'}` "
        f"({sv.runs_row_count:,} runs, {sv.clips_row_count:,} clips, "
        f"{len(sv.errors)} errors, {len(sv.warnings)} warnings)",
        "- **Video Shards Downloaded:** `0` (metadata-only audit per Phase 1A constraints)",
        "",
        "## 1. Executive Summary",
        "",
        f"Across all four scenarios, the Parquet metadata indexes record **{report.total_runs:,} "
        f"simulation runs** and **{report.total_clips:,} camera clips** spanning "
        f"**{report.total_unique_rgb_shards:,} RGB WebDataset shards** totaling "
        f"**{report.total_rgb_gib:,.2f} GiB ({report.total_rgb_tib:.3f} TiB)** of raw MP4 payloads "
        f"(NVIDIA README reports ~{af.official_readme_total_storage_tib['rgb_tier_tib']:.2f} TiB "
        f"including tar/JSON overhead, plus ~{af.official_readme_total_storage_tib['artifacts_tier_tib']:.2f} TiB "
        f"for the artifacts tier, for ~{af.official_readme_total_storage_tib['combined_tib']:.2f} TiB total).",
        "",
        f"For the initial target use case (`scenario == '{tb.target_scenario}'`, "
        f"`hf_dir == '{tb.target_hf_dir}'`), **{tb.excluded_legacy_runs:,} of "
        f"{tb.total_runs_raw:,} runs ({(tb.excluded_legacy_runs / tb.total_runs_raw * 100.0) if tb.total_runs_raw else 0.0:.1f}%)** "
        f"are single-view `{', '.join(tb.excluded_source_kinds)}` samples with null `seed` and null "
        f"`source_run_s3`. Excluding these ambiguous legacy samples yields "
        f"**{tb.clean_multi_camera_runs:,} clean multi-camera runs** "
        f"({tb.clean_multi_camera_clips:,} synchronized clips across "
        f"{tb.clean_unique_rgb_shards} RGB shards, **{tb.clean_rgb_gib:.2f} GiB**), of which "
        f"**{tb.clean_full_rig_runs:,}** have the complete {tb.max_cameras_per_run}-camera rig "
        f"(5 ceiling + 5 eye-level).",
        "",
        "## 2. Scenario Distributions & Storage Requirements",
        "",
        "| Scenario | HF Directory | Runs | Clips | RGB Shards | RGB Size (GiB) | Mean Cams/Run | Source Kinds (Runs) |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]

    for sc in report.scenarios:
        sk_str = ", ".join(f"{k}: {v:,}" for k, v in sc.source_kind_runs.items())
        lines.append(
            f"| `{sc.scenario}` | `{sc.hf_dir}` | {sc.runs:,} | {sc.clips:,} | "
            f"{sc.unique_rgb_shards:,} | {sc.rgb_gib:,.2f} | {sc.mean_cameras_per_run:.2f} | {sk_str} |"
        )

    lines.extend(
        [
            "",
            "### Clip & Run Size Statistics (RGB MP4 Payloads)",
            "",
            f"- **Clip size (MiB):** min={report.clip_size_mib_stats['min']}, "
            f"median={report.clip_size_mib_stats['median']}, "
            f"mean={report.clip_size_mib_stats['mean']}, "
            f"p95={report.clip_size_mib_stats['p95']}, "
            f"max={report.clip_size_mib_stats['max']}",
            f"- **Run size (MiB):** min={report.run_size_mib_stats['min']}, "
            f"median={report.run_size_mib_stats['median']}, "
            f"mean={report.run_size_mib_stats['mean']}, "
            f"p95={report.run_size_mib_stats['p95']}, "
            f"max={report.run_size_mib_stats['max']}",
            "",
            "## 3. Source-Kind & Integrity Audit",
            "",
            "| `source_kind` | Runs | Clips | Notes |",
            "|---|---:|---:|---|",
        ]
    )

    for sk, r_cnt in report.source_kind_runs.items():
        c_cnt = report.source_kind_clips.get(sk, 0)
        note = (
            "Excluded from initial benchmark (null seed, null source_run_s3, 1 camera)"
            if sk in tb.excluded_source_kinds
            else "Synchronized multi-view runs with deterministic seed"
        )
        lines.append(f"| `{sk}` | {r_cnt:,} | {c_cnt:,} | {note} |")

    lines.extend(
        [
            "",
            "### Referential Integrity Checks",
            "",
            f"- Duplicate `run_id` in `runs.parquet`: `{sv.duplicate_run_ids}`",
            f"- Duplicate `clip_key` in `clips.parquet`: `{sv.duplicate_clip_keys}`",
            f"- Orphan clips (`run_id` missing in `runs.parquet`): `{sv.orphan_clip_count}`",
            f"- Runs with `n_cameras` mismatch vs `clips.parquet`: `{sv.camera_count_mismatch_runs}`",
            f"- Duplicate non-null `seed` values across runs: `{sv.duplicate_non_null_seeds}`",
            f"- Clips with non-positive `size`: `{sv.non_positive_size_clips}`",
            "",
            "## 4. Target Benchmark Audit (`forklift_human_nearmiss`)",
            "",
            f"- **Raw runs:** {tb.total_runs_raw:,}",
            f"- **Excluded legacy runs (`{', '.join(tb.excluded_source_kinds)}`):** "
            f"{tb.excluded_legacy_runs:,} runs ({tb.excluded_legacy_clips:,} clips, "
            f"{tb.excluded_legacy_rgb_gib:.2f} GiB)",
            f"- **Clean multi-camera runs:** {tb.clean_multi_camera_runs:,} runs "
            f"({tb.clean_multi_camera_clips:,} clips, {tb.clean_unique_rgb_shards} RGB shards, "
            f"{tb.clean_rgb_gib:.2f} GiB)",
            f"- **Full-rig ({tb.max_cameras_per_run} cameras) runs:** {tb.clean_full_rig_runs:,} "
            f"| **Partial-rig (<{tb.max_cameras_per_run} cameras) runs:** {tb.clean_partial_rig_runs:,}",
            f"- **Leakage-safe run-grouped split projection (70/15/15):** "
            f"train={tb.projected_splits_by_run['train']:,}, "
            f"val={tb.projected_splits_by_run['val']:,}, "
            f"test={tb.projected_splits_by_run['test']:,} runs "
            "(all synchronized camera views of a run stay strictly in one split).",
            "",
            "### Clean Near-Miss Camera Alias Distribution",
            "",
            "| `camera_alias` | Clips |",
            "|---|---:|",
        ]
    )

    for alias, cnt in sorted(tb.clean_camera_alias_counts.items()):
        lines.append(f"| `{alias}` | {cnt:,} |")

    lines.extend(
        [
            "",
            "### Estimated Storage Budget Tiers (Clean Near-Miss RGB Only)",
            "",
            "| Tier | Budget (GiB) | Est. Complete Runs | Est. Clips | Est. RGB Shards | Mean Run Size (MiB) |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for tier in tb.storage_tier_estimates:
        lines.append(
            f"| `{tier.tier_name}` | {tier.budget_gib:.1f} | {tier.estimated_complete_runs:,} | "
            f"{tier.estimated_clips:,} | {tier.estimated_rgb_shards:,} | {tier.mean_run_mib:.2f} |"
        )

    lines.extend(
        [
            "",
            f"> **Note on Artifacts Tier:** Per official NVIDIA documentation, the near-miss "
            f"`artifacts/` tier (depth, segmentation, edges, `instance_id_segmentation.npz`, "
            f"`object_detection.jsonl`, `camera_params.jsonl`, plus repeated RGB) spans "
            f"{af.official_readme_nearmiss_artifact_shards} shards (~{af.official_readme_nearmiss_artifacts_tib:.2f} TiB, "
            f"roughly 4.5x larger than the RGB tier). Any shard download requires explicit approval.",
            "",
            "## 5. Event-Level Annotation & Negative-Sample Investigation",
            "",
            f"- **Parquet `runs.parquet`/`clips.parquet` contain exact event timestamps?** "
            f"`{af.parquet_has_event_timestamps}`",
            f"- **Parquet indexes contain explicit negative-example flags?** "
            f"`{af.parquet_has_negative_flag}`",
            f"- **Video specification (official README):** `{af.official_readme_resolution}` at "
            f"`{af.official_readme_clip_fps} fps`; clip durations: "
            + ", ".join(f"`{k}`={v}s" for k, v in af.official_readme_clip_lengths_sec.items()),
            f"- **Documentation schema discrepancy:** {af.readme_schema_discrepancy}",
            "",
            "### Identified Research Blockers (Action Required in Phase 1B)",
            "",
        ]
    )

    for idx, blocker in enumerate(af.research_blockers, start=1):
        lines.append(f"{idx}. {blocker}")

    lines.append("")
    return "\n".join(lines)


def write_audit_reports(
    report: DatasetAuditReport,
    json_path: Path,
    markdown_path: Path,
) -> dict[str, Any]:
    """Write machine-readable JSON and human-readable Markdown audit reports."""
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)

    payload = report.model_dump()
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(render_markdown_report(report), encoding="utf-8")
    return payload
