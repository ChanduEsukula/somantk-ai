"""Unit tests for budget-enforced HTTP Range TAR indexing and selective extraction."""

from __future__ import annotations

import io
import tarfile
from pathlib import Path

import pytest

from somantk.data.acquisition import (
    BudgetExceededError,
    RemoteTarRangeReader,
    TransferBudget,
)


def _build_synthetic_tar_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_transfer_budget_enforces_hard_cap() -> None:
    budget = TransferBudget(max_bytes=1024)
    budget.reserve(512, "first")
    budget.record(512)
    assert budget.remaining_bytes == 512

    with pytest.raises(BudgetExceededError):
        budget.reserve(513, "overflow")


def test_remote_tar_range_reader_skips_mp4_and_extracts_jsonl(tmp_path: Path) -> None:
    # Include a long filename (>100 chars) to exercise PAX extended header parsing!
    long_mp4 = "a" * 110 + ".ceiling_00.rgb.mp4"
    tar_bytes = _build_synthetic_tar_bytes(
        {
            "run1.meta.json": b'{"run_id": "run1"}',
            long_mp4: b"\x00" * (200 * 1024),  # 200 KiB fake MP4 that must be skipped!
            "run1.ceiling_00.object_detection.jsonl": b'{"agents": {}}\n',
        }
    )

    def fake_probe(url: str) -> tuple[str, int, bool]:
        return url, len(tar_bytes), True

    def fake_range(_url: str, start: int, end_inclusive: int) -> bytes:
        return tar_bytes[start : end_inclusive + 1]

    budget = TransferBudget(max_bytes=50 * 1024)  # 50 KiB cap << 200 KiB MP4!
    reader = RemoteTarRangeReader(
        url="https://example.test/shard.tar",
        budget=budget,
        probe_fn=fake_probe,
        range_fetch_fn=fake_range,
    )
    entries = reader.index_members()
    assert len(entries) == 3
    assert any(e.name == long_mp4 for e in entries)

    telemetry = reader.extract_matching_members(
        entries,
        output_dir=tmp_path / "out",
        allowed_suffixes=(".meta.json", ".object_detection.jsonl"),
    )
    assert telemetry.members_extracted == 2
    assert telemetry.network_bytes_transferred < 10 * 1024  # Skipped 200 KiB MP4 completely!
    assert telemetry.selected_payload_bytes == len(b'{"run_id": "run1"}') + len(b'{"agents": {}}\n')
    assert (tmp_path / "out/run1.meta.json").exists()
    assert not (tmp_path / "out" / Path(long_mp4).name).exists()
