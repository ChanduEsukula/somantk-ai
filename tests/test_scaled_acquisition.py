"""Unit tests for global 15 GiB PersistentTransferLedger and per-camera calibration guards."""

from __future__ import annotations

from pathlib import Path

import pytest

from somantk.data.acquisition import BudgetExceededError
from somantk.data.scaled_acquisition import (
    PersistentTransferLedger,
    assert_camera_calibration_match,
    select_reference_camera_for_run,
)


def test_persistent_ledger_tracks_across_reloads_and_enforces_cap(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.json"
    led1 = PersistentTransferLedger(ledger_path, max_bytes=2000)
    led1.reserve(800, "part1")
    led1.record(800)
    led1.record_event(stage="stage_a", resource="shard_0", bytes_transferred=800)

    # Reload in a simulated resumed Colab session
    led2 = PersistentTransferLedger(ledger_path, max_bytes=2000)
    assert led2.transferred_bytes == 800
    assert led2.remaining_bytes == 1200

    with pytest.raises(BudgetExceededError):
        led2.reserve(1201, "overflow")


def test_select_reference_camera_prefers_ceiling_00_with_fallback() -> None:
    assert select_reference_camera_for_run(["eye_00", "ceiling_02", "ceiling_00"]) == "ceiling_00"
    assert select_reference_camera_for_run(["eye_00", "ceiling_03", "ceiling_01"]) == "ceiling_01"
    assert select_reference_camera_for_run(["eye_02", "eye_00"]) == "eye_00"


def test_assert_camera_calibration_match_blocks_mismatched_cameras() -> None:
    run_id, cam = assert_camera_calibration_match(
        "0851b7a332077a4fc0e2_run_10.ceiling_00.rgb.mp4",
        "0851b7a332077a4fc0e2_run_10.ceiling_00.camera_params.jsonl",
    )
    assert run_id == "run_10"
    assert cam == "ceiling_00"

    with pytest.raises(ValueError, match="Camera calibration mismatch"):
        assert_camera_calibration_match(
            "0851b7a332077a4fc0e2_run_10.eye_00.rgb.mp4",
            "0851b7a332077a4fc0e2_run_10.ceiling_00.camera_params.jsonl",
        )
