"""Deterministic, nested, run-grouped research splits with leakage assertions.

Guarantees:
1. Only matched runs (present in both clean `runs.parquet` and the artifact manifest)
   are eligible for supervised experiments.
2. Evaluation partitions (`val` and `test`) are strictly independent and fixed
   across all training subset scales.
3. Training subsets are strictly nested:
   `pilot_30` ⊂ `small_100` ⊂ `research_500` ⊂ `full_train`.
4. All synchronized cameras of a simulation run (and its deterministic seed)
   reside strictly in one partition.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field


class NestedSplitManifest(BaseModel):
    """Serializable manifest of matched, nested, leakage-free run-grouped splits."""

    generated_at_utc: str
    pinned_revision: str
    scenario: str
    seed: int
    total_matched_runs: int
    excluded_from_test_run_ids: list[str] = Field(default_factory=list)
    val_run_ids: list[str]
    test_run_ids: list[str]
    full_train_run_ids: list[str]
    nested_train_subsets: dict[str, list[str]] = Field(default_factory=dict)
    rgb_shards_by_subset: dict[str, list[str]] = Field(default_factory=dict)


def _deterministic_rank(run_id: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{run_id}".encode()).hexdigest()


def assert_split_integrity(
    manifest: NestedSplitManifest,
    runs_df: pd.DataFrame,
) -> None:
    """Assert zero run_id/seed leakage across partitions and strict training subset nesting."""
    train_set = set(manifest.full_train_run_ids)
    val_set = set(manifest.val_run_ids)
    test_set = set(manifest.test_run_ids)

    if train_set & val_set:
        raise AssertionError("Leakage detected: overlap between train and val run_ids")
    if train_set & test_set:
        raise AssertionError("Leakage detected: overlap between train and test run_ids")
    if val_set & test_set:
        raise AssertionError("Leakage detected: overlap between val and test run_ids")

    excluded_set = set(manifest.excluded_from_test_run_ids)
    if excluded_set & test_set:
        raise AssertionError(
            "Leakage detected: previously inspected run_ids found in untouched test_run_ids"
        )

    # Verify seed disjointness across partitions
    seed_map = runs_df.set_index("run_id")["seed"].dropna().to_dict()
    train_seeds = {seed_map[r] for r in train_set if r in seed_map}
    val_seeds = {seed_map[r] for r in val_set if r in seed_map}
    test_seeds = {seed_map[r] for r in test_set if r in seed_map}
    if (train_seeds & val_seeds) or (train_seeds & test_seeds) or (val_seeds & test_seeds):
        raise AssertionError("Leakage detected: shared simulation seed across splits")

    # Verify strict subset nesting inside full_train
    ordered_names = [
        name for name, _ in sorted(manifest.nested_train_subsets.items(), key=lambda kv: len(kv[1]))
    ]
    prev_set: set[str] = set()
    for name in ordered_names:
        cur_set = set(manifest.nested_train_subsets[name])
        if not prev_set.issubset(cur_set):
            raise AssertionError(f"Subset '{name}' violates strict nesting property")
        if not cur_set.issubset(train_set):
            raise AssertionError(f"Subset '{name}' contains runs outside full_train")
        prev_set = cur_set


def build_matched_nested_splits(
    runs_df: pd.DataFrame,
    artifact_run_ids: set[str],
    *,
    pinned_revision: str,
    scenario: str = "nearmiss",
    seed: int = 42,
    val_fraction: float = 0.15,
    test_fraction: float = 0.20,
    nested_sizes: dict[str, int] | None = None,
    excluded_from_test_run_ids: set[str] | None = None,
) -> NestedSplitManifest:
    """Create deterministic, nested, run-grouped splits over matched clean runs.

    If `excluded_from_test_run_ids` is provided (e.g., previously inspected pilot/demo
    runs), those runs are strictly excluded from `test_run_ids` so the final test set
    remains genuinely untouched.
    """
    clean = runs_df[
        (runs_df["scenario"] == scenario)
        & (runs_df["source_kind"] == "multi_camera_run")
        & (runs_df["run_id"].isin(artifact_run_ids))
    ].copy()

    if clean.empty:
        raise ValueError("No matched clean runs found between runs.parquet and artifact manifest")

    clean["_rank"] = clean["run_id"].map(lambda rid: _deterministic_rank(str(rid), seed))
    clean = clean.sort_values("_rank").reset_index(drop=True)

    n_total = len(clean)
    n_test = max(1, int(round(n_total * test_fraction)))
    n_val = max(1, int(round(n_total * val_fraction)))
    if n_test + n_val >= n_total:
        raise ValueError(f"Not enough matched runs ({n_total}) for val+test splits")

    excluded = set(excluded_from_test_run_ids or set())
    eligible_for_test = clean[~clean["run_id"].isin(excluded)]
    if len(eligible_for_test) < n_test:
        raise ValueError(
            f"Only {len(eligible_for_test)} untouched runs available for test split of size {n_test}"
        )

    test_ids = eligible_for_test["run_id"].iloc[:n_test].tolist()
    test_set = set(test_ids)
    dev_pool = clean[~clean["run_id"].isin(test_set)].reset_index(drop=True)

    val_ids = dev_pool["run_id"].iloc[:n_val].tolist()
    train_ids = dev_pool["run_id"].iloc[n_val:].tolist()

    sizes = nested_sizes or {
        "train_18": 18,
        "train_100": 100,
        "train_300": 300,
        "train_500": 500,
        "train_1068": len(train_ids),
    }
    nested_subsets: dict[str, list[str]] = {}
    for name, target_n in sorted(sizes.items(), key=lambda kv: kv[1]):
        nested_subsets[name] = train_ids[: min(target_n, len(train_ids))]

    shard_lookup = clean.set_index("run_id")["shard_path_in_repo"].to_dict()
    rgb_shards_by_subset: dict[str, list[str]] = {
        "val": sorted({shard_lookup[r] for r in val_ids}),
        "test": sorted({shard_lookup[r] for r in test_ids}),
        "full_train": sorted({shard_lookup[r] for r in train_ids}),
    }
    for name, rids in nested_subsets.items():
        rgb_shards_by_subset[name] = sorted({shard_lookup[r] for r in rids})

    manifest = NestedSplitManifest(
        generated_at_utc=datetime.now(UTC).isoformat(),
        pinned_revision=pinned_revision,
        scenario=scenario,
        seed=seed,
        total_matched_runs=n_total,
        excluded_from_test_run_ids=sorted(excluded & set(clean["run_id"])),
        val_run_ids=val_ids,
        test_run_ids=test_ids,
        full_train_run_ids=train_ids,
        nested_train_subsets=nested_subsets,
        rgb_shards_by_subset=rgb_shards_by_subset,
    )
    assert_split_integrity(manifest, clean)
    return manifest


def load_artifact_manifest_run_ids(manifest_path: Path) -> set[str]:
    """Extract canonical run_ids from `manifest_nearmiss_artifacts.json`."""
    raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    runs_dict = raw.get("runs", {})
    return {str(k).rstrip("/") for k in runs_dict}
