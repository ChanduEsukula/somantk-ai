"""Pinned-revision Hugging Face metadata downloader with provenance tracking.

Strictly downloads only the metadata Parquet indexes (`metadata/runs.parquet`
and `metadata/clips.parquet`) and refuses to download video shards (`.tar`,
`.tar.gz`, `.mp4`, etc.) unless explicitly unlocked in a future phase.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from huggingface_hub import hf_hub_download
from pydantic import BaseModel, Field

from somantk.config import DatasetConfig

DISALLOWED_EXTENSIONS = (".tar", ".tar.gz", ".mp4", ".avi", ".mkv", ".mov", ".webm")


class DownloadedFileRecord(BaseModel):
    """Provenance record for a single downloaded metadata file."""

    remote_path: str
    local_path: str
    size_bytes: int
    sha256: str
    downloaded_at_utc: str


class DatasetProvenance(BaseModel):
    """Machine-readable dataset provenance manifest."""

    repo_id: str
    repo_type: str
    pinned_revision: str
    downloaded_at_utc: str
    files: dict[str, DownloadedFileRecord] = Field(default_factory=dict)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _assert_metadata_only(remote_path: str, allow_video_shards: bool) -> None:
    lower = remote_path.lower()
    if any(lower.endswith(ext) for ext in DISALLOWED_EXTENSIONS) and not allow_video_shards:
        raise ValueError(
            f"Refusing to download video/shard file '{remote_path}': "
            "video shard downloads require explicit approval and are disabled in Phase 1A."
        )
    if not lower.endswith(".parquet"):
        raise ValueError(
            f"Only Parquet metadata indexes are allowed in Phase 1A, got '{remote_path}'."
        )


def download_metadata_indexes(
    config: DatasetConfig,
    workspace_root: Path | None = None,
    force: bool = False,
    download_fn: Callable[..., str] | None = None,
) -> DatasetProvenance:
    """Download only runs.parquet and clips.parquet at the pinned HF revision.

    Args:
        config: Validated DatasetConfig specifying repo_id, pinned revision, and paths.
        workspace_root: Base directory for relative local paths. Defaults to CWD.
        force: If True, re-download even if local file exists.
        download_fn: Injectable download callable (defaults to `hf_hub_download`) for testing.

    Returns:
        DatasetProvenance written to `config.local_paths.provenance_file`.
    """
    root = workspace_root or Path.cwd()
    raw_dir = root / config.local_paths.raw_metadata_dir
    raw_dir.mkdir(parents=True, exist_ok=True)
    provenance_path = root / config.local_paths.provenance_file
    provenance_path.parent.mkdir(parents=True, exist_ok=True)

    downloader = download_fn or hf_hub_download
    max_bytes = int(config.safety.max_unapproved_download_mb * 1024 * 1024)

    targets = {
        "runs": config.metadata_files.runs,
        "clips": config.metadata_files.clips,
    }

    records: dict[str, DownloadedFileRecord] = {}
    now_utc = datetime.now(UTC).isoformat()

    for key, remote_path in targets.items():
        _assert_metadata_only(remote_path, config.safety.allow_video_shards)
        local_file = raw_dir / Path(remote_path).name

        if force or not local_file.exists():
            cached_path = Path(
                downloader(
                    repo_id=config.repo_id,
                    repo_type=config.repo_type,
                    filename=remote_path,
                    revision=config.revision,
                )
            )
            file_size = cached_path.stat().st_size
            if file_size > max_bytes:
                raise RuntimeError(
                    f"Downloaded file '{remote_path}' ({file_size / (1024 * 1024):.2f} MB) "
                    f"exceeds safety limit ({config.safety.max_unapproved_download_mb:.2f} MB)."
                )
            shutil.copy2(cached_path, local_file)

        size_bytes = local_file.stat().st_size
        if size_bytes > max_bytes:
            raise RuntimeError(
                f"Local file '{local_file}' ({size_bytes / (1024 * 1024):.2f} MB) "
                f"exceeds safety limit ({config.safety.max_unapproved_download_mb:.2f} MB)."
            )

        rel_local = (
            str(local_file.relative_to(root))
            if local_file.is_relative_to(root)
            else str(local_file)
        )
        records[key] = DownloadedFileRecord(
            remote_path=remote_path,
            local_path=rel_local,
            size_bytes=size_bytes,
            sha256=_sha256_file(local_file),
            downloaded_at_utc=now_utc,
        )

    provenance = DatasetProvenance(
        repo_id=config.repo_id,
        repo_type=config.repo_type,
        pinned_revision=config.revision,
        downloaded_at_utc=now_utc,
        files=records,
    )
    provenance_path.write_text(
        json.dumps(provenance.model_dump(), indent=2) + "\n",
        encoding="utf-8",
    )
    return provenance
