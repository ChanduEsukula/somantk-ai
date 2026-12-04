"""Resumable, globally budget-enforced scaled acquisition utilities for Google Colab.

Optimizations & Safety Guarantees:
1. Persistent global 15 GiB cap (`PersistentTransferLedger`) with atomic in-flight
   byte reservations across concurrent workers.
2. Fast local-SSD crash-safe ledger persistence + throttled/event-driven Google Drive
   sync (eliminating per-request Drive FUSE lock stalls while preserving crash safety).
3. Shared pooled HTTP/1.1 `httpx.Client` (`max_workers` up to 16) + persistent TAR
   member index caching (`tar_indexes/{shard_stem}.json`) so Stage B issues zero TAR
   header requests for already-indexed shards.
4. Local Colab SSD temporary staging (`local_tmp_dir`) so temporary JSONLs/MP4s never
   write to Google Drive FUSE; only validated compact 10 Hz JSONs, preserved per-camera
   `camera_params.jsonl`, TAR indexes, and checkpoints persist to Drive.
5. Live progress telemetry: shards completed, runs, requests/sec, MiB/s, ledger GiB, ETA.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, Field

from somantk.data.acquisition import (
    BudgetExceededError,
    RemoteTarRangeReader,
    TarMemberEntry,
    TransferBudget,
)
from somantk.data.annotations import canonical_run_id_from_stem
from somantk.forecasting.gru_predictor import load_run_trajectory_from_jsonl

GLOBAL_MAX_TRANSFER_BYTES = 15 * 1024**3  # Hard 15.0 GiB global cap


class LedgerEvent(BaseModel):
    """Single recorded network transfer event (including retries)."""

    timestamp_utc: str
    stage: str
    resource: str
    bytes_transferred: int
    attempt: int = 1


class PersistentTransferLedger(TransferBudget):
    """Thread-safe, crash-safe global byte budget with optional fast local-SSD staging.

    When `local_ledger_path` is provided (e.g., `/content/tmp_somantk/ledger.json`),
    every settled request persists immediately to fast local SSD (~0.2 ms) while
    `ledger_path` (Google Drive FUSE) is synced outside the hot reservation lock
    every `drive_sync_interval_sec` seconds, on every `record_event()`, and on `flush()`.
    """

    def __init__(
        self,
        ledger_path: Path,
        max_bytes: int = GLOBAL_MAX_TRANSFER_BYTES,
        *,
        local_ledger_path: Path | None = None,
        drive_sync_interval_sec: float = 5.0,
    ) -> None:
        super().__init__(max_bytes=max_bytes)
        self.ledger_path = Path(ledger_path)
        self.local_ledger_path = Path(local_ledger_path) if local_ledger_path else None
        self.drive_sync_interval_sec = float(drive_sync_interval_sec)
        self._io_lock = threading.Lock()
        self._last_drive_sync = 0.0
        self.events: list[LedgerEvent] = []
        self._load_if_exists()

    def _read_ledger_file(self, path: Path) -> tuple[int, list[LedgerEvent]] | None:
        if not path.exists():
            return None
        data = json.loads(path.read_text(encoding="utf-8"))
        cum = int(data.get("cumulative_bytes", 0))
        evts = [LedgerEvent.model_validate(e) for e in data.get("events", [])]
        return cum, evts

    def _load_if_exists(self) -> None:
        candidates: list[tuple[int, list[LedgerEvent]]] = []
        for p in (self.ledger_path, self.local_ledger_path):
            if p is not None:
                loaded = self._read_ledger_file(p)
                if loaded is not None:
                    candidates.append(loaded)
        if not candidates:
            return
        # Always resume from the highest cumulative byte count so crashes never undercount
        cum, evts = max(candidates, key=lambda item: item[0])
        self.transferred_bytes = cum
        self.events = evts
        if self.transferred_bytes > self.max_bytes:
            raise BudgetExceededError(
                f"Persisted ledger ({self.transferred_bytes:,} B) already exceeds "
                f"global cap ({self.max_bytes:,} B)."
            )

    def _snapshot_payload_locked(self) -> dict[str, Any]:
        return {
            "max_bytes": self.max_bytes,
            "cumulative_bytes": self.transferred_bytes,
            "in_flight_bytes": self.in_flight_bytes,
            "remaining_bytes": max(
                0, self.max_bytes - self.transferred_bytes - self.in_flight_bytes
            ),
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "events": [e.model_dump() for e in self.events],
        }

    @staticmethod
    def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)

    def _persist_snapshot(self, payload: dict[str, Any], *, force_drive: bool = False) -> None:
        """Write to local SSD immediately; sync to Drive FUSE throttled or when forced."""
        with self._io_lock:
            if self.local_ledger_path is not None:
                self._atomic_write_json(self.local_ledger_path, payload)
                now = time.monotonic()
                if force_drive or (now - self._last_drive_sync) >= self.drive_sync_interval_sec:
                    self._atomic_write_json(self.ledger_path, payload)
                    self._last_drive_sync = now
            else:
                self._atomic_write_json(self.ledger_path, payload)
                self._last_drive_sync = time.monotonic()

    def flush(self) -> None:
        """Force an immediate atomic write to the durable Google Drive ledger."""
        with self._lock:
            payload = self._snapshot_payload_locked()
        self._persist_snapshot(payload, force_drive=True)

    def settle_in_flight(self, reserved_bytes: int, actual_bytes: int) -> None:
        """Atomically settle in-flight bytes and persist crash-safely without blocking workers on Drive."""
        exceeded = False
        payload: dict[str, Any] | None = None
        with self._lock:
            self.in_flight_bytes = max(0, self.in_flight_bytes - int(reserved_bytes))
            self.transferred_bytes += int(actual_bytes)
            if actual_bytes > 0:
                payload = self._snapshot_payload_locked()
            if self.transferred_bytes > self.max_bytes:
                exceeded = True

        if payload is not None:
            self._persist_snapshot(payload, force_drive=exceeded)
        if exceeded:
            raise BudgetExceededError(
                f"Cumulative transfer {self.transferred_bytes:,} bytes exceeded "
                f"hard budget of {self.max_bytes:,} bytes."
            )

    def record(self, actual_bytes: int) -> None:
        exceeded = False
        payload: dict[str, Any] | None = None
        with self._lock:
            self.transferred_bytes += int(actual_bytes)
            if actual_bytes > 0:
                payload = self._snapshot_payload_locked()
            if self.transferred_bytes > self.max_bytes:
                exceeded = True

        if payload is not None:
            self._persist_snapshot(payload, force_drive=exceeded)
        if exceeded:
            raise BudgetExceededError(
                f"Cumulative transfer {self.transferred_bytes:,} bytes exceeded "
                f"hard budget of {self.max_bytes:,} bytes."
            )

    def record_event(
        self,
        *,
        stage: str,
        resource: str,
        bytes_transferred: int,
        attempt: int = 1,
    ) -> None:
        """Append a structured transfer audit event and flush to durable Drive ledger."""
        with self._lock:
            self.events.append(
                LedgerEvent(
                    timestamp_utc=datetime.now(UTC).isoformat(),
                    stage=stage,
                    resource=resource,
                    bytes_transferred=int(bytes_transferred),
                    attempt=attempt,
                )
            )
            payload = self._snapshot_payload_locked()
        self._persist_snapshot(payload, force_drive=True)


def select_reference_camera_for_run(camera_aliases: list[str]) -> str:
    """Deterministically pick 1 validated reference camera (prefer ceiling_00, else ceiling_*, else eye_*)."""
    if not camera_aliases:
        raise ValueError("No camera aliases available for run")
    unique = sorted(set(camera_aliases))
    if "ceiling_00" in unique:
        return "ceiling_00"
    ceilings = [c for c in unique if c.startswith("ceiling_")]
    if ceilings:
        return ceilings[0]
    eyes = [c for c in unique if c.startswith("eye_")]
    if eyes:
        return eyes[0]
    return unique[0]


def assert_camera_calibration_match(
    rgb_member_name: str,
    camera_params_member_name: str,
) -> tuple[str, str]:
    """Verify an RGB clip and camera_params.jsonl belong to the exact same run and camera_alias."""
    rgb_parts = Path(rgb_member_name).name.split(".")
    cp_parts = Path(camera_params_member_name).name.split(".")
    if len(rgb_parts) < 4 or len(cp_parts) < 4:
        raise ValueError(
            f"Unexpected member naming: rgb={rgb_member_name}, cp={camera_params_member_name}"
        )
    rgb_stem, rgb_cam = rgb_parts[0], rgb_parts[1]
    cp_stem, cp_cam = cp_parts[0], cp_parts[1]
    if rgb_stem != cp_stem or rgb_cam != cp_cam:
        raise ValueError(
            f"Camera calibration mismatch! RGB=({rgb_stem}, {rgb_cam}) vs "
            f"camera_params=({cp_stem}, {cp_cam}). Never reuse another camera's calibration."
        )
    return canonical_run_id_from_stem(rgb_stem), rgb_cam


def select_stage_b_target_runs(
    split_manifest: dict[str, Any],
    eligible_dual_cam_run_ids: set[str],
    *,
    n_test: int = 100,
    n_val: int = 50,
    n_train: int = 50,
) -> dict[str, list[str]]:
    """Deterministically select 200 diverse dual-view runs (400 RGB clips) respecting v2 splits."""
    test_sel = [r for r in split_manifest["test_run_ids"] if r in eligible_dual_cam_run_ids][
        :n_test
    ]
    val_sel = [r for r in split_manifest["val_run_ids"] if r in eligible_dual_cam_run_ids][:n_val]
    train_sel = [r for r in split_manifest["full_train_run_ids"] if r in eligible_dual_cam_run_ids][
        :n_train
    ]
    return {"test": test_sel, "val": val_sel, "train": train_sel}


class AcquisitionState(BaseModel):
    """Resumable checkpoint state persisted to Google Drive (backward-compatible with v1)."""

    completed_shards: dict[str, dict[str, Any]] = Field(default_factory=dict)
    failed_shards: dict[str, str] = Field(default_factory=dict)
    extracted_runs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stage_b_clips: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stage_c_clips: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ResumableShardAcquirer:
    """High-throughput, pooled HTTP/1.1, resumable, 15 GiB-capped HTTP Range TAR acquirer."""

    def __init__(
        self,
        *,
        repo_id: str,
        revision: str,
        ledger: PersistentTransferLedger,
        state_path: Path,
        headers: dict[str, str] | None = None,
        max_workers: int = 12,
        max_retries: int = 3,
        local_tmp_dir: Path | None = None,
        tar_index_cache_dir: Path | None = None,
        reader_factory: Callable[[str], RemoteTarRangeReader] | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.ledger = ledger
        self.state_path = Path(state_path)
        self.headers = dict(headers or {})
        self.max_workers = max(1, min(max_workers, 16))
        self.max_retries = max_retries
        self.local_tmp_dir = Path(local_tmp_dir) if local_tmp_dir else None
        self.tar_index_cache_dir = Path(tar_index_cache_dir) if tar_index_cache_dir else None
        self._reader_factory = reader_factory
        self._state_lock = threading.Lock()
        self._shared_client: httpx.Client | None = None
        self.state = self._load_state()

    def _get_shared_client(self) -> httpx.Client:
        if self._shared_client is None:
            pool_size = max(16, self.max_workers * 2)
            self._shared_client = httpx.Client(
                http2=False,  # Pooled HTTP/1.1 avoids sync httpcore H2 disconnects under threads
                follow_redirects=True,
                timeout=30.0,
                headers=self.headers,
                limits=httpx.Limits(
                    max_connections=pool_size,
                    max_keepalive_connections=pool_size,
                ),
            )
        return self._shared_client

    def close(self) -> None:
        if self._shared_client is not None:
            self._shared_client.close()
            self._shared_client = None
        self.ledger.flush()

    def __enter__(self) -> ResumableShardAcquirer:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _load_state(self) -> AcquisitionState:
        if self.state_path.exists():
            return AcquisitionState.model_validate(
                json.loads(self.state_path.read_text(encoding="utf-8"))
            )
        return AcquisitionState()

    def _save_state_locked(self) -> None:
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state.model_dump(), indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.state_path)

    def _shard_url(self, shard_rel_path: str) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}/resolve/{self.revision}/{shard_rel_path}"

    def _make_reader(self, url: str) -> RemoteTarRangeReader:
        if self._reader_factory is not None:
            return self._reader_factory(url)
        return RemoteTarRangeReader(
            url=url,
            budget=self.ledger,
            headers=self.headers,
            client=self._get_shared_client(),
        )

    def _tar_index_path(self, shard_rel_path: str, fallback_dir: Path | None = None) -> Path | None:
        base = self.tar_index_cache_dir or (
            fallback_dir / "tar_indexes" if fallback_dir is not None else None
        )
        if base is None:
            return None
        safe = shard_rel_path.replace("/", "__") + ".idx.json"
        return base / safe

    def _load_or_index_shard(
        self,
        reader: RemoteTarRangeReader,
        shard_rel_path: str,
        fallback_dir: Path | None = None,
    ) -> list[TarMemberEntry]:
        """Return cached TAR member byte offsets if present, else index and persist cache."""
        idx_path = self._tar_index_path(shard_rel_path, fallback_dir=fallback_dir)
        if idx_path is not None and idx_path.exists():
            cached = json.loads(idx_path.read_text(encoding="utf-8"))
            reader.probe()
            return [TarMemberEntry.model_validate(e) for e in cached]

        entries = reader.index_members()
        if idx_path is not None:
            idx_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = idx_path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps([e.model_dump() for e in entries]) + "\n",
                encoding="utf-8",
            )
            tmp.replace(idx_path)
        return entries

    def acquire_stage_a_shard(
        self,
        shard_rel_path: str,
        compact_out_dir: Path,
        *,
        keep_raw_jsonl: bool = False,
    ) -> dict[str, Any]:
        """Extract 1 ref-camera 10 Hz trajectory + preserve matching camera_params.jsonl per run."""
        with self._state_lock:
            if shard_rel_path in self.state.completed_shards:
                return self.state.completed_shards[shard_rel_path]

        url = self._shard_url(shard_rel_path)
        tmp_base = self.local_tmp_dir or (compact_out_dir / "_tmp")
        shard_tmp = tmp_base / Path(shard_rel_path).stem
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            reader = self._make_reader(url)
            try:
                with reader as r:
                    entries = self._load_or_index_shard(
                        r, shard_rel_path, fallback_dir=compact_out_dir
                    )
                    cams_by_stem: dict[str, list[str]] = {}
                    entry_by_name: dict[str, TarMemberEntry] = {}
                    for e in entries:
                        name = Path(e.name).name
                        entry_by_name[name] = e
                        if name.endswith(".object_detection.jsonl"):
                            parts = name.split(".")
                            if len(parts) >= 4:
                                cams_by_stem.setdefault(parts[0], []).append(parts[1])

                    selected_entries: list[TarMemberEntry] = []
                    chosen_ref_cam: dict[str, str] = {}
                    for stem, cams in sorted(cams_by_stem.items()):
                        ref_cam = select_reference_camera_for_run(cams)
                        chosen_ref_cam[stem] = ref_cam
                        for suffix in (
                            f"{stem}.meta.json",
                            f"{stem}.{ref_cam}.object_detection.jsonl",
                            f"{stem}.{ref_cam}.camera_params.jsonl",
                        ):
                            if suffix in entry_by_name:
                                selected_entries.append(entry_by_name[suffix])

                    shard_tmp.mkdir(parents=True, exist_ok=True)
                    for e in selected_entries:
                        data = (
                            b""
                            if e.size == 0
                            else r.fetch_range(
                                e.data_offset, e.data_offset + e.size - 1, is_header=False
                            )
                        )
                        (shard_tmp / Path(e.name).name).write_bytes(data)

                    traj_dir = compact_out_dir / "trajectories_10hz"
                    cal_dir = compact_out_dir / "camera_params"
                    traj_dir.mkdir(parents=True, exist_ok=True)
                    cal_dir.mkdir(parents=True, exist_ok=True)

                    extracted_runs: dict[str, dict[str, Any]] = {}
                    for stem, ref_cam in chosen_ref_cam.items():
                        od_p = shard_tmp / f"{stem}.{ref_cam}.object_detection.jsonl"
                        cp_p = shard_tmp / f"{stem}.{ref_cam}.camera_params.jsonl"
                        if not od_p.exists():
                            continue
                        run_traj = load_run_trajectory_from_jsonl(od_p, stride=3)
                        if run_traj is None:
                            continue

                        cal_out_str: str | None = None
                        if cp_p.exists():
                            cal_out = cal_dir / f"{run_traj.run_id}.{ref_cam}.camera_params.jsonl"
                            shutil.copy2(cp_p, cal_out)
                            cal_out_str = str(cal_out)

                        compact_payload = json.dumps(
                            {
                                "run_id": run_traj.run_id,
                                "shard_path": shard_rel_path,
                                "reference_camera": ref_cam,
                                "forklift_xy": run_traj.forklift_xy.tolist(),
                                "human_xy": run_traj.human_xy.tolist(),
                            }
                        ).encode("utf-8")
                        out_file = traj_dir / f"{run_traj.run_id}.json"
                        out_file.write_bytes(compact_payload)
                        extracted_runs[run_traj.run_id] = {
                            "shard_path": shard_rel_path,
                            "reference_camera": ref_cam,
                            "n_steps_10hz": int(len(run_traj.forklift_xy)),
                            "sha256": _sha256_bytes(compact_payload),
                            "compact_file": str(out_file),
                            "camera_params_file": cal_out_str,
                        }

                    if not keep_raw_jsonl:
                        for f in shard_tmp.glob("*"):
                            f.unlink(missing_ok=True)
                        shard_tmp.rmdir()

                shard_bytes = reader.bytes_transferred
                shard_reqs = reader.header_requests + reader.payload_requests
                self.ledger.record_event(
                    stage="stage_a_trajectories",
                    resource=shard_rel_path,
                    bytes_transferred=shard_bytes,
                    attempt=attempt,
                )
                summary = {
                    "shard_path": shard_rel_path,
                    "runs_extracted": len(extracted_runs),
                    "bytes_transferred": shard_bytes,
                    "http_requests": shard_reqs,
                    "completed_at_utc": datetime.now(UTC).isoformat(),
                }
                with self._state_lock:
                    self.state.completed_shards[shard_rel_path] = summary
                    self.state.extracted_runs.update(extracted_runs)
                    self.state.failed_shards.pop(shard_rel_path, None)
                    self._save_state_locked()
                return summary
            except BudgetExceededError:
                self.ledger.flush()
                raise
            except Exception as exc:
                last_err = exc
                if reader.bytes_transferred > 0:
                    self.ledger.record_event(
                        stage="stage_a_retry",
                        resource=shard_rel_path,
                        bytes_transferred=reader.bytes_transferred,
                        attempt=attempt,
                    )
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 1.5**attempt))

        with self._state_lock:
            self.state.failed_shards[shard_rel_path] = str(last_err)
            self._save_state_locked()
        raise RuntimeError(
            f"Failed shard {shard_rel_path} after {self.max_retries} attempts: {last_err}"
        )

    def run_stage_a_batch(
        self,
        shard_paths: list[str],
        compact_out_dir: Path,
        *,
        keep_raw_jsonl: bool = False,
        progress_callback: Callable[[dict[str, Any]], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Process multiple Stage A artifact shards with bounded concurrency & live telemetry."""
        pending = [s for s in shard_paths if s not in self.state.completed_shards]
        results: list[dict[str, Any]] = [
            self.state.completed_shards[s] for s in shard_paths if s in self.state.completed_shards
        ]
        if not pending:
            return results

        t_start = time.perf_counter()
        batch_bytes = 0
        batch_reqs = 0
        done_in_batch = 0

        try:
            with ThreadPoolExecutor(max_workers=self.max_workers) as pool:
                futs = {
                    pool.submit(
                        self.acquire_stage_a_shard,
                        s,
                        compact_out_dir,
                        keep_raw_jsonl=keep_raw_jsonl,
                    ): s
                    for s in pending
                }
                for fut in as_completed(futs):
                    res = fut.result()
                    results.append(res)
                    done_in_batch += 1
                    batch_bytes += int(res.get("bytes_transferred", 0))
                    batch_reqs += int(res.get("http_requests", 0))
                    elapsed = max(1e-6, time.perf_counter() - t_start)
                    remaining = len(pending) - done_in_batch
                    rate_shards_s = done_in_batch / elapsed
                    eta_min = (remaining / rate_shards_s) / 60.0 if rate_shards_s > 0 else 0.0
                    if progress_callback is not None:
                        progress_callback(
                            {
                                "shard_path": res["shard_path"],
                                "completed_in_batch": done_in_batch,
                                "pending_total": len(pending),
                                "completed_global": len(self.state.completed_shards),
                                "runs_global": len(self.state.extracted_runs),
                                "req_per_sec": round(batch_reqs / elapsed, 1),
                                "mib_per_sec": round((batch_bytes / (1024**2)) / elapsed, 2),
                                "ledger_gib": round(self.ledger.transferred_bytes / (1024**3), 3),
                                "eta_min": round(eta_min, 1),
                            }
                        )
        finally:
            self.ledger.flush()
        return results

    def acquire_stage_b_calibrated_rgb(
        self,
        target_run_ids: list[str],
        tmp_clip_dir: Path,
        permanent_calibration_dir: Path,
        *,
        cameras: tuple[str, ...] = ("ceiling_00", "eye_00"),
        fallback_index_dir: Path | None = None,
    ) -> list[dict[str, Any]]:
        """Acquire calibrated near-miss RGB clips using cached TAR indexes (0 header RTTs!)."""
        tmp_clip_dir.mkdir(parents=True, exist_ok=True)
        permanent_calibration_dir.mkdir(parents=True, exist_ok=True)

        runs_by_shard: dict[str, list[str]] = {}
        for rid in target_run_ids:
            info = self.state.extracted_runs.get(rid)
            if info and "shard_path" in info:
                runs_by_shard.setdefault(str(info["shard_path"]), []).append(rid)

        extracted_records: list[dict[str, Any]] = []
        for shard_rel_path, rids in sorted(runs_by_shard.items()):
            pending_pairs = [
                (rid, cam)
                for rid in rids
                for cam in cameras
                if f"{rid}.{cam}" not in self.state.stage_b_clips
            ]
            if not pending_pairs:
                continue

            url = self._shard_url(shard_rel_path)
            reader = self._make_reader(url)
            with reader as r:
                entries = self._load_or_index_shard(
                    r, shard_rel_path, fallback_dir=fallback_index_dir
                )
                by_name = {Path(e.name).name: e for e in entries}
                for rid, cam in pending_pairs:
                    rgb_match = next(
                        (name for name in by_name if name.endswith(f"{rid}.{cam}.rgb.mp4")),
                        None,
                    )
                    cp_match = next(
                        (
                            name
                            for name in by_name
                            if name.endswith(f"{rid}.{cam}.camera_params.jsonl")
                        ),
                        None,
                    )
                    if rgb_match is None or cp_match is None:
                        continue
                    assert_camera_calibration_match(rgb_match, cp_match)

                    e_rgb = by_name[rgb_match]
                    e_cp = by_name[cp_match]
                    rgb_bytes = r.fetch_range(e_rgb.data_offset, e_rgb.data_offset + e_rgb.size - 1)
                    cp_bytes = r.fetch_range(e_cp.data_offset, e_cp.data_offset + e_cp.size - 1)

                    rgb_out = tmp_clip_dir / f"{rid}.{cam}.rgb.mp4"
                    cp_out = permanent_calibration_dir / f"{rid}.{cam}.camera_params.jsonl"
                    rgb_out.write_bytes(rgb_bytes)
                    cp_out.write_bytes(cp_bytes)

                    rec = {
                        "run_id": rid,
                        "camera_alias": cam,
                        "shard_path": shard_rel_path,
                        "rgb_path": str(rgb_out),
                        "camera_params_path": str(cp_out),
                        "rgb_bytes": len(rgb_bytes),
                        "camera_params_bytes": len(cp_bytes),
                        "rgb_sha256": _sha256_bytes(rgb_bytes),
                    }
                    extracted_records.append(rec)
                    with self._state_lock:
                        self.state.stage_b_clips[f"{rid}.{cam}"] = rec
                        self._save_state_locked()

            self.ledger.record_event(
                stage="stage_b_calibrated_rgb",
                resource=shard_rel_path,
                bytes_transferred=reader.bytes_transferred,
            )
        return extracted_records

    def acquire_stage_c_non_hazardous(
        self,
        shard_specs: list[tuple[str, str, int]],
        tmp_clip_dir: Path,
        permanent_calibration_dir: Path,
    ) -> list[dict[str, Any]]:
        """Acquire 50 out-of-scenario non-hazardous clips (25 box_pickup + 25 forklift_collision)."""
        tmp_clip_dir.mkdir(parents=True, exist_ok=True)
        permanent_calibration_dir.mkdir(parents=True, exist_ok=True)
        extracted_records: list[dict[str, Any]] = []

        for scenario_tag, shard_rel_path, max_clips in shard_specs:
            url = self._shard_url(shard_rel_path)
            reader = self._make_reader(url)
            taken = 0
            with reader as r:
                entries = self._load_or_index_shard(r, shard_rel_path)
                by_name = {Path(e.name).name: e for e in entries}
                rgb_names = sorted(n for n in by_name if n.endswith(".rgb.mp4"))
                seen_stems: set[str] = set()

                for rgb_name in rgb_names:
                    if taken >= max_clips:
                        break
                    stem = rgb_name.split(".")[0]
                    if stem in seen_stems:
                        continue
                    seen_stems.add(stem)
                    clip_key = f"{scenario_tag}:{rgb_name}"
                    if clip_key in self.state.stage_c_clips:
                        taken += 1
                        continue

                    e_rgb = by_name[rgb_name]
                    rgb_bytes = r.fetch_range(e_rgb.data_offset, e_rgb.data_offset + e_rgb.size - 1)
                    rgb_out = tmp_clip_dir / f"{scenario_tag}_{rgb_name}"
                    rgb_out.write_bytes(rgb_bytes)

                    cp_name = rgb_name.replace(".rgb.mp4", ".camera_params.jsonl")
                    cp_out_str: str | None = None
                    if cp_name in by_name:
                        assert_camera_calibration_match(rgb_name, cp_name)
                        e_cp = by_name[cp_name]
                        cp_bytes = r.fetch_range(e_cp.data_offset, e_cp.data_offset + e_cp.size - 1)
                        cp_out = permanent_calibration_dir / f"{scenario_tag}_{cp_name}"
                        cp_out.write_bytes(cp_bytes)
                        cp_out_str = str(cp_out)

                    rec = {
                        "scenario": scenario_tag,
                        "shard_path": shard_rel_path,
                        "rgb_path": str(rgb_out),
                        "camera_params_path": cp_out_str,
                        "rgb_bytes": len(rgb_bytes),
                        "rgb_sha256": _sha256_bytes(rgb_bytes),
                    }
                    extracted_records.append(rec)
                    taken += 1
                    with self._state_lock:
                        self.state.stage_c_clips[clip_key] = rec
                        self._save_state_locked()

            self.ledger.record_event(
                stage=f"stage_c_{scenario_tag}",
                resource=shard_rel_path,
                bytes_transferred=reader.bytes_transferred,
            )
        return extracted_records
