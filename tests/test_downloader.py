"""Tests for pinned-revision metadata downloader and safety guardrails."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from somantk.config import DatasetConfig, SafetyConfig
from somantk.data.downloader import _assert_metadata_only, download_metadata_indexes


def test_download_metadata_indexes_records_provenance(
    tmp_path: Path,
    dataset_config: DatasetConfig,
) -> None:
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    calls: list[dict[str, str]] = []

    def fake_download(*, repo_id: str, repo_type: str, filename: str, revision: str) -> str:
        calls.append(
            {
                "repo_id": repo_id,
                "repo_type": repo_type,
                "filename": filename,
                "revision": revision,
            }
        )
        out = cache_dir / Path(filename).name
        out.write_bytes(b"PAR1-synthetic-parquet-content")
        return str(out)

    prov = download_metadata_indexes(
        config=dataset_config,
        workspace_root=tmp_path,
        download_fn=fake_download,
    )

    assert len(calls) == 2
    assert all(c["revision"] == dataset_config.revision for c in calls)
    assert prov.pinned_revision == dataset_config.revision
    assert set(prov.files.keys()) == {"runs", "clips"}
    assert (tmp_path / "raw/metadata/runs.parquet").exists()
    assert (tmp_path / "raw/metadata/clips.parquet").exists()

    manifest = json.loads((tmp_path / "manifests/dataset_provenance.json").read_text())
    assert manifest["pinned_revision"] == dataset_config.revision
    assert len(manifest["files"]["runs"]["sha256"]) == 64


def test_refuses_video_shards() -> None:
    with pytest.raises(ValueError, match="Refusing to download video/shard"):
        _assert_metadata_only(
            "rgb/forklift_human_nearmiss/nearmiss-rgb-00000.tar",
            allow_video_shards=False,
        )


def test_refuses_oversized_unapproved_download(tmp_path: Path) -> None:
    cfg = DatasetConfig(
        revision="d5b88d3abcf659f304a107f4336b71b4e2159133",
        safety=SafetyConfig(allow_video_shards=False, max_unapproved_download_mb=0.0001),
    )
    big_file = tmp_path / "big.parquet"
    big_file.write_bytes(b"x" * 2048)

    def fake_download(**_kwargs: str) -> str:
        return str(big_file)

    with pytest.raises(RuntimeError, match="exceeds safety limit"):
        download_metadata_indexes(cfg, workspace_root=tmp_path, download_fn=fake_download)
