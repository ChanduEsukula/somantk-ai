"""End-to-end CLI tests using temporary synthetic Parquet files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from somantk.cli import main


def test_cli_audit_succeeds_with_synthetic_parquet(
    tmp_path: Path,
    synthetic_metadata: tuple[pd.DataFrame, pd.DataFrame],
) -> None:
    runs_df, clips_df = synthetic_metadata

    meta_dir = tmp_path / "raw/metadata"
    meta_dir.mkdir(parents=True)
    runs_df.to_parquet(meta_dir / "runs.parquet", index=False)
    clips_df.to_parquet(meta_dir / "clips.parquet", index=False)

    ds_cfg = tmp_path / "dataset.yaml"
    ds_cfg.write_text(
        'repo_id: "nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes"\n'
        'repo_type: "dataset"\n'
        'revision: "d5b88d3abcf659f304a107f4336b71b4e2159133"\n',
        encoding="utf-8",
    )
    audit_cfg = tmp_path / "audit.yaml"
    audit_cfg.write_text('target_scenario: "nearmiss"\n', encoding="utf-8")

    exit_code = main(
        [
            "audit",
            "--dataset-config",
            str(ds_cfg),
            "--audit-config",
            str(audit_cfg),
            "--workspace",
            str(tmp_path),
        ]
    )

    assert exit_code == 0
    assert (tmp_path / "reports/dataset_audit_report.json").exists()
    assert (tmp_path / "docs/dataset_audit_report.md").exists()


def test_cli_audit_returns_nonzero_when_metadata_missing(tmp_path: Path) -> None:
    ds_cfg = tmp_path / "dataset.yaml"
    ds_cfg.write_text('revision: "d5b88d3abcf659f304a107f4336b71b4e2159133"\n', encoding="utf-8")
    audit_cfg = tmp_path / "audit.yaml"
    audit_cfg.write_text('target_scenario: "nearmiss"\n', encoding="utf-8")

    exit_code = main(
        [
            "audit",
            "--dataset-config",
            str(ds_cfg),
            "--audit-config",
            str(audit_cfg),
            "--workspace",
            str(tmp_path),
        ]
    )
    assert exit_code == 1
