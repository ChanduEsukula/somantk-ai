"""Tests for dataset auditing statistics and JSON/Markdown report rendering."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from somantk.config import AuditConfig, DatasetConfig
from somantk.data.audit import run_dataset_audit, write_audit_reports


def test_run_dataset_audit_computes_distributions_and_excludes_legacy(
    synthetic_metadata: tuple[pd.DataFrame, pd.DataFrame],
    dataset_config: DatasetConfig,
    audit_config: AuditConfig,
) -> None:
    runs_df, clips_df = synthetic_metadata
    report = run_dataset_audit(runs_df, clips_df, dataset_config, audit_config)

    assert report.total_runs == 7
    assert report.total_clips == 18
    assert report.total_unique_rgb_shards == 4
    assert report.source_kind_runs == {"multi_camera_run": 5, "extras_single_view": 2}

    tb = report.target_benchmark
    assert tb.target_scenario == "nearmiss"
    assert tb.total_runs_raw == 6
    assert tb.excluded_legacy_runs == 2
    assert tb.clean_multi_camera_runs == 4
    assert tb.clean_multi_camera_clips == 14
    assert tb.clean_full_rig_runs == 3
    assert tb.clean_partial_rig_runs == 1
    assert tb.clean_unique_rgb_shards == 2
    assert sum(tb.projected_splits_by_run.values()) == tb.clean_multi_camera_runs


def test_write_audit_reports_outputs_json_and_markdown(
    tmp_path: Path,
    synthetic_metadata: tuple[pd.DataFrame, pd.DataFrame],
    dataset_config: DatasetConfig,
    audit_config: AuditConfig,
) -> None:
    runs_df, clips_df = synthetic_metadata
    report = run_dataset_audit(runs_df, clips_df, dataset_config, audit_config)

    json_path = tmp_path / "reports/audit.json"
    md_path = tmp_path / "docs/audit.md"
    write_audit_reports(report, json_path=json_path, markdown_path=md_path)

    parsed = json.loads(json_path.read_text(encoding="utf-8"))
    assert parsed["total_runs"] == 7
    assert parsed["annotation_findings"]["parquet_has_event_timestamps"] is False

    md_text = md_path.read_text(encoding="utf-8")
    assert "Phase 1A Dataset Audit Report" in md_text
    assert "extras_single_view" in md_text
    assert "Identified Research Blockers" in md_text
