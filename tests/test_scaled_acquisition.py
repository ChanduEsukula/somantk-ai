"""Unit tests for global 15 GiB PersistentTransferLedger and per-camera calibration guards."""

from __future__ import annotations

import io
import json
import tarfile
from collections.abc import Iterator
from pathlib import Path

import httpx
import pytest

from somantk.data.acquisition import BudgetExceededError, RemoteTarRangeReader
from somantk.data.scaled_acquisition import (
    PersistentTransferLedger,
    ResumableShardAcquirer,
    assert_camera_calibration_match,
    select_reference_camera_for_run,
    select_stage_b_target_runs,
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


def test_interrupted_stream_persists_partial_bytes_to_ledger(tmp_path: Path) -> None:
    ledger_path = tmp_path / "ledger.json"
    ledger = PersistentTransferLedger(ledger_path, max_bytes=10_000)

    class _InterruptedStream(httpx.SyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield b"x" * 256
            raise httpx.ReadError("simulated network disconnect mid-stream")

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            206,
            stream=_InterruptedStream(),
            headers={"content-range": "bytes 0-511/2048", "content-length": "512"},
        )

    client = httpx.Client(transport=httpx.MockTransport(handler))
    reader = RemoteTarRangeReader(
        url="https://example.test/shard.tar", budget=ledger, client=client
    )
    reader.resolved_url = "https://example.test/shard.tar"

    with pytest.raises(httpx.ReadError):
        reader.fetch_range(0, 511)

    # In-flight reservation released AND 256 partial bytes persisted across reload!
    assert ledger.in_flight_bytes == 0
    assert ledger.transferred_bytes == 256
    reloaded = PersistentTransferLedger(ledger_path, max_bytes=10_000)
    assert reloaded.transferred_bytes == 256
    client.close()


def _make_tar_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.PAX_FORMAT) as tf:
        for name, data in members.items():
            ti = tarfile.TarInfo(name=name)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    return buf.getvalue()


def test_compact_mode_preserves_camera_params_and_stage_b_c_work(tmp_path: Path) -> None:
    # Build synthetic 120-frame (4s @ 30fps -> 40 steps @ 10Hz) object_detection.jsonl
    od_lines = []
    for f in range(120):
        frame = {
            "agents": {
                "/World/Robots/forklift/Forklift": {
                    "label": {"class": "robot"},
                    "metro_agent_data": {"world_position": [f * 0.02, 0.0, 0.0]},
                },
                "/World/Characters/Worker/Worker_0": {
                    "label": {"class": "character"},
                    "metro_agent_data": {"world_position": [5.0, 0.5, 0.0]},
                },
            }
        }
        od_lines.append(json.dumps(frame))
    od_bytes = ("\n".join(od_lines) + "\n").encode("utf-8")
    cp_bytes = b'{"metersPerSceneUnit": 1.0, "renderProductResolution": [1920, 1080]}\n'
    stem = "0851b7a332077a4fc0e2_run_demo_01"

    tar_a = _make_tar_bytes(
        {
            f"{stem}.meta.json": b'{"run_id": "run_demo_01"}',
            f"{stem}.ceiling_00.object_detection.jsonl": od_bytes,
            f"{stem}.ceiling_00.camera_params.jsonl": cp_bytes,
            f"{stem}.ceiling_00.rgb.mp4": b"FAKE_MP4_CEILING",
            f"{stem}.eye_00.camera_params.jsonl": cp_bytes,
            f"{stem}.eye_00.rgb.mp4": b"FAKE_MP4_EYE",
        }
    )
    tar_c = _make_tar_bytes(
        {
            "bp_run_01.cam_00.rgb.mp4": b"FAKE_BP_MP4",
            "bp_run_01.cam_00.camera_params.jsonl": cp_bytes,
        }
    )

    shard_map = {
        "https://huggingface.co/datasets/org/ds/resolve/rev1/artifacts/shard_a.tar": tar_a,
        "https://huggingface.co/datasets/org/ds/resolve/rev1/rgb/shard_c.tar": tar_c,
    }
    ledger = PersistentTransferLedger(tmp_path / "ledger.json", max_bytes=5_000_000)

    def make_reader(url: str) -> RemoteTarRangeReader:
        raw = shard_map[url]
        return RemoteTarRangeReader(
            url=url,
            budget=ledger,
            probe_fn=lambda u: (u, len(raw), True),
            range_fetch_fn=lambda _u, s, e: raw[s : e + 1],
        )

    acq = ResumableShardAcquirer(
        repo_id="org/ds",
        revision="rev1",
        ledger=ledger,
        state_path=tmp_path / "state.json",
        max_workers=2,
        reader_factory=make_reader,
    )

    # Stage A in Compact Mode (keep_raw_jsonl=False) must still preserve camera_params.jsonl!
    res_a = acq.acquire_stage_a_shard(
        "artifacts/shard_a.tar", tmp_path / "stage_a", keep_raw_jsonl=False
    )
    assert res_a["runs_extracted"] == 1
    assert res_a["bytes_transferred"] > 0
    assert (tmp_path / "stage_a/trajectories_10hz/run_demo_01.json").exists()
    assert (tmp_path / "stage_a/camera_params/run_demo_01.ceiling_00.camera_params.jsonl").exists()

    # Stage B calibrated RGB extracts both ceiling_00 + eye_00 and preserves both calibrations!
    recs_b = acq.acquire_stage_b_calibrated_rgb(
        target_run_ids=["run_demo_01"],
        tmp_clip_dir=tmp_path / "tmp_b",
        permanent_calibration_dir=tmp_path / "perm_cal_b",
    )
    assert len(recs_b) == 2
    assert (tmp_path / "perm_cal_b/run_demo_01.ceiling_00.camera_params.jsonl").exists()
    assert (tmp_path / "perm_cal_b/run_demo_01.eye_00.camera_params.jsonl").exists()

    # Stage C non-hazardous extraction
    recs_c = acq.acquire_stage_c_non_hazardous(
        shard_specs=[("box_pickup", "rgb/shard_c.tar", 1)],
        tmp_clip_dir=tmp_path / "tmp_c",
        permanent_calibration_dir=tmp_path / "perm_cal_c",
    )
    assert len(recs_c) == 1
    assert (tmp_path / "perm_cal_c/box_pickup_bp_run_01.cam_00.camera_params.jsonl").exists()

    # Stage B target selection respects v2 splits
    sel = select_stage_b_target_runs(
        {"test_run_ids": ["r1", "r2"], "val_run_ids": ["r3"], "full_train_run_ids": ["r4"]},
        eligible_dual_cam_run_ids={"r1", "r3", "r4"},
        n_test=1,
        n_val=1,
        n_train=1,
    )
    assert sel == {"test": ["r1"], "val": ["r3"], "train": ["r4"]}


def test_local_ssd_ledger_syncs_and_recovers_highest_count(tmp_path: Path) -> None:
    drive_led = tmp_path / "drive/ledger.json"
    local_led = tmp_path / "ssd/ledger.json"
    led = PersistentTransferLedger(
        drive_led,
        max_bytes=10_000,
        local_ledger_path=local_led,
        drive_sync_interval_sec=3600.0,  # Large interval to verify local write precedes Drive sync
    )
    with led.atomic_reservation(400, "req1") as tr:
        tr["actual"] = 400
    assert local_led.exists()

    # Subsequent write stays on local SSD until flush()
    with led.atomic_reservation(300, "req2") as tr:
        tr["actual"] = 300

    # Simulated crash recovery loads max(drive, local) = 700 bytes!
    recovered = PersistentTransferLedger(drive_led, max_bytes=10_000, local_ledger_path=local_led)
    assert recovered.transferred_bytes == 700

    led.flush()
    reloaded_drive_only = PersistentTransferLedger(drive_led, max_bytes=10_000)
    assert reloaded_drive_only.transferred_bytes == 700


def test_tar_index_cache_avoids_reindexing_and_progress_callback_fires(tmp_path: Path) -> None:
    od_lines = [
        json.dumps(
            {
                "agents": {
                    "/World/Robots/forklift/Forklift": {
                        "label": {"class": "robot"},
                        "metro_agent_data": {"world_position": [f * 0.02, 0.0, 0.0]},
                    },
                    "/World/Characters/Worker/Worker_0": {
                        "label": {"class": "character"},
                        "metro_agent_data": {"world_position": [5.0, 0.5, 0.0]},
                    },
                }
            }
        )
        for f in range(120)
    ]
    stem = "0851b7a332077a4fc0e2_run_cache_01"
    tar_raw = _make_tar_bytes(
        {
            f"{stem}.meta.json": b'{"run_id": "run_cache_01"}',
            f"{stem}.ceiling_00.object_detection.jsonl": ("\n".join(od_lines) + "\n").encode(),
            f"{stem}.ceiling_00.camera_params.jsonl": b'{"metersPerSceneUnit": 1.0}\n',
            f"{stem}.ceiling_00.rgb.mp4": b"FAKE_MP4",
        }
    )

    ledger = PersistentTransferLedger(
        tmp_path / "drive_ledger.json",
        max_bytes=5_000_000,
        local_ledger_path=tmp_path / "ssd_ledger.json",
    )
    readers_created: list[RemoteTarRangeReader] = []

    def make_reader(url: str) -> RemoteTarRangeReader:
        r = RemoteTarRangeReader(
            url=url,
            budget=ledger,
            probe_fn=lambda u: (u, len(tar_raw), True),
            range_fetch_fn=lambda _u, s, e: tar_raw[s : e + 1],
        )
        readers_created.append(r)
        return r

    idx_cache_dir = tmp_path / "tar_indexes"
    acq = ResumableShardAcquirer(
        repo_id="org/ds",
        revision="rev1",
        ledger=ledger,
        state_path=tmp_path / "state.json",
        max_workers=4,
        local_tmp_dir=tmp_path / "local_ssd_tmp",
        tar_index_cache_dir=idx_cache_dir,
        reader_factory=make_reader,
    )

    progress_events: list[dict] = []
    acq.run_stage_a_batch(
        ["artifacts/shard_0.tar"],
        compact_out_dir=tmp_path / "stage_a",
        progress_callback=progress_events.append,
    )
    assert len(progress_events) == 1
    assert progress_events[0]["completed_global"] == 1
    assert "req_per_sec" in progress_events[0] and "eta_min" in progress_events[0]
    assert readers_created[0].header_requests > 0
    assert list(idx_cache_dir.glob("*.idx.json"))

    # Stage B must reuse the cached TAR index -> 0 header requests!
    acq.acquire_stage_b_calibrated_rgb(
        target_run_ids=["run_cache_01"],
        tmp_clip_dir=tmp_path / "tmp_b",
        permanent_calibration_dir=tmp_path / "perm_cal",
        cameras=("ceiling_00",),
    )
    assert readers_created[1].header_requests == 0
