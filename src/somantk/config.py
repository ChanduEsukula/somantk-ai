"""Configuration models and loaders for Somantk AI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, field_validator, model_validator


class MetadataFilesConfig(BaseModel):
    """Relative paths of metadata index files inside the Hugging Face dataset."""

    runs: str = "metadata/runs.parquet"
    clips: str = "metadata/clips.parquet"

    @field_validator("runs", "clips")
    @classmethod
    def must_be_parquet_metadata(cls, value: str) -> str:
        if not value.endswith(".parquet"):
            raise ValueError(f"Only Parquet metadata files are permitted in Phase 1A: {value}")
        if value.endswith((".tar", ".tar.gz", ".mp4")):
            raise ValueError(f"Video shards are prohibited in metadata config: {value}")
        return value


class LocalPathsConfig(BaseModel):
    """Local workspace paths for metadata, provenance, and audit outputs."""

    raw_metadata_dir: Path = Path("raw/metadata")
    provenance_file: Path = Path("manifests/dataset_provenance.json")
    audit_json_path: Path = Path("reports/dataset_audit_report.json")
    audit_markdown_path: Path = Path("docs/dataset_audit_report.md")


class SafetyConfig(BaseModel):
    """Hard safety guardrails preventing accidental full-dataset downloads."""

    allow_video_shards: bool = False
    max_unapproved_download_mb: float = Field(default=100.0, gt=0)


class DatasetConfig(BaseModel):
    """Top-level dataset configuration."""

    repo_id: str = "nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes"
    repo_type: str = "dataset"
    revision: str = Field(..., min_length=7)
    metadata_files: MetadataFilesConfig = Field(default_factory=MetadataFilesConfig)
    local_paths: LocalPathsConfig = Field(default_factory=LocalPathsConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)


class HorizonConfig(BaseModel):
    """Forecasting horizon bounds in seconds."""

    min: float = Field(default=1.0, gt=0)
    max: float = Field(default=3.0, gt=0)


class SplitRatiosConfig(BaseModel):
    """Run-grouped train/val/test split ratios."""

    train: float = Field(default=0.70, gt=0, lt=1)
    val: float = Field(default=0.15, gt=0, lt=1)
    test: float = Field(default=0.15, gt=0, lt=1)

    @model_validator(mode="after")
    def ratios_sum_to_one(self) -> SplitRatiosConfig:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {total:.6f}")
        return self


class AuditConfig(BaseModel):
    """Dataset auditing and split-planning configuration."""

    target_scenario: str = "nearmiss"
    target_hf_dir: str = "forklift_human_nearmiss"
    exclude_legacy_source_kinds: list[str] = Field(default_factory=lambda: ["extras_single_view"])
    prediction_horizon_seconds: HorizonConfig = Field(default_factory=HorizonConfig)
    split_ratios: SplitRatiosConfig = Field(default_factory=SplitRatiosConfig)
    storage_budget_tiers_gib: dict[str, float] = Field(
        default_factory=lambda: {
            "macbook_dev_pilot": 5.0,
            "colab_benchmark_subset": 25.0,
            "extended_multi_scenario": 100.0,
        }
    )


def _load_yaml(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {path}")
    return data


def load_dataset_config(path: Path = Path("configs/dataset.yaml")) -> DatasetConfig:
    """Load and validate dataset configuration from YAML."""
    return DatasetConfig.model_validate(_load_yaml(path))


def load_audit_config(path: Path = Path("configs/audit.yaml")) -> AuditConfig:
    """Load and validate audit configuration from YAML."""
    return AuditConfig.model_validate(_load_yaml(path))
