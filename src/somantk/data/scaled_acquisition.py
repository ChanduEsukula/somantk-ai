"""Resumable, globally budget-enforced scaled acquisition utilities for Google Colab.

Enforces:
1. A persistent global 15 GiB network transfer cap (`PersistentTransferLedger`)
   covering retries, TAR header indexing, metadata, JSONL annotations, and RGB clips.
2. Exact per-camera calibration matching (`assert_camera_calibration_match`) so
   no RGB video ever reuses another camera's intrinsics/extrinsics.
3. Automatic reference-camera fallback (prefer `ceiling_00`, else first sorted
   `ceiling_*` / `eye_*`) for the 23 clean runs missing `ceiling_00`.
4. Compact Google Drive persistence: parses extracted JSONLs into compact 10 Hz
   trajectory rows with SHA-256 checksums and prunes raw JSONLs after compaction.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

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
    """Thread-safe, JSON-persisted global byte budget across resumable Colab sessions."""

    def __init__(
        self,
        ledger_path: Path,
        max_bytes: int = GLOBAL_MAX_TRANSFER_BYTES,
    ) -> None:
        super().__init__(max_bytes=max_bytes)
        self.ledger_path = Path(ledger_path)
        self._lock = threading.Lock()
        self.events: list[LedgerEvent] = []
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.ledger_path.exists():
            return
        data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        self.transferred_bytes = int(data.get("cumulative_bytes", 0))
        self.events = [LedgerEvent.model_validate(e) for e in data.get("events", [])]
        if self.transferred_bytes > self.max_bytes:
            raise BudgetExceededError(
                f"Persisted ledger ({self.transferred_bytes:,} B) already exceeds "
                f"global cap ({self.max_bytes:,} B)."
            )

    def _persist_locked(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "max_bytes": self.max_bytes,
            "cumulative_bytes": self.transferred_bytes,
            "remaining_bytes": self.remaining_bytes,
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "events": [e.model_dump() for e in self.events],
        }
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.ledger_path)

    def reserve(self, planned_bytes: int, context: str = "") -> None:
        with self._lock:
            super().reserve(planned_bytes, context=context)

    def record(self, actual_bytes: int) -> None:
        with self._lock:
            super().record(actual_bytes)

    def record_event(
        self,
        *,
        stage: str,
        resource: str,
        bytes_transferred: int,
        attempt: int = 1,
    ) -> None:
        """Persist a completed (or retried) resource transfer event."""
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
            self._persist_locked()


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


class AcquisitionState(BaseModel):
    """Resumable checkpoint state persisted to Google Drive."""

    completed_shards: dict[str, dict[str, Any]] = Field(default_factory=dict)
    failed_shards: dict[str, str] = Field(default_factory=dict)
    extracted_runs: dict[str, dict[str, Any]] = Field(default_factory=dict)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class ResumableShardAcquirer:
    """Bounded-concurrency, resumable, 15 GiB-capped HTTP Range TAR acquirer."""

    def __init__(
        self,
        *,
        repo_id: str,
        revision: str,
        ledger: PersistentTransferLedger,
        state_path: Path,
        headers: dict[str, str] | None = None,
        max_workers: int = 4,
        max_retries: int = 3,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.ledger = ledger
        self.state_path = Path(state_path)
        self.headers = dict(headers or {})
        self.max_workers = max(1, min(max_workers, 8))
        self.max_retries = max_retries
        self._state_lock = threading.Lock()
        self.state = self._load_state()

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

    def acquire_stage_a_shard(
        self,
        shard_rel_path: str,
        compact_out_dir: Path,
        *,
        keep_raw_jsonl: bool = False,
    ) -> dict[str, Any]:
        """Extract 1 ref-camera 10 Hz trajectory + camera_params per run in one artifact shard."""
        with self._state_lock:
            if shard_rel_path in self.state.completed_shards:
                return self.state.completed_shards[shard_rel_path]

        url = self._shard_url(shard_rel_path)
        shard_tmp = compact_out_dir / "_tmp" / Path(shard_rel_path).stem
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            bytes_before = self.ledger.transferred_bytes
            try:
                with RemoteTarRangeReader(url=url, budget=self.ledger, headers=self.headers) as r:
                    entries = r.index_members()
                    # Group members by run stem to select 1 ref camera per run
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
                    extracted_runs: dict[str, dict[str, Any]] = {}
                    for e in selected_entries:
                        data = (
                            b""
                            if e.size == 0
                            else r.fetch_range(
                                e.data_offset, e.data_offset + e.size - 1, is_header=False
                            )
                        )
                        (shard_tmp / Path(e.name).name).write_bytes(data)

                    # Compact each run into lightweight 10 Hz JSON trajectory + checksum
                    traj_dir = compact_out_dir / "trajectories_10hz"
                    traj_dir.mkdir(parents=True, exist_ok=True)
                    for stem, ref_cam in chosen_ref_cam.items():
                        od_p = shard_tmp / f"{stem}.{ref_cam}.object_detection.jsonl"
                        if not od_p.exists():
                            continue
                        run_traj = load_run_trajectory_from_jsonl(od_p, stride=3)
                        if run_traj is None:
                            continue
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
                        }

                    if not keep_raw_jsonl:
                        for f in shard_tmp.glob("*"):
                            f.unlink(missing_ok=True)
                        shard_tmp.rmdir()

                delta_bytes = self.ledger.transferred_bytes - bytes_before
                self.ledger.record_event(
                    stage="stage_a_trajectories",
                    resource=shard_rel_path,
                    bytes_transferred=delta_bytes,
                    attempt=attempt,
                )
                summary = {
                    "shard_path": shard_rel_path,
                    "runs_extracted": len(extracted_runs),
                    "bytes_transferred": delta_bytes,
                    "completed_at_utc": datetime.now(UTC).isoformat(),
                }
                with self._state_lock:
                    self.state.completed_shards[shard_rel_path] = summary
                    self.state.extracted_runs.update(extracted_runs)
                    self.state.failed_shards.pop(shard_rel_path, None)
                    self._save_state_locked()
                return summary
            except BudgetExceededError:
                raise
            except Exception as exc:
                last_err = exc
                delta_bytes = self.ledger.transferred_bytes - bytes_before
                if delta_bytes > 0:
                    self.ledger.record_event(
                        stage="stage_a_retry",
                        resource=shard_rel_path,
                        bytes_transferred=delta_bytes,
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
    ) -> list[dict[str, Any]]:
        """Process multiple Stage A artifact shards with bounded concurrency & resumability."""
        pending = [s for s in shard_paths if s not in self.state.completed_shards]
        results: list[dict[str, Any]] = [
            self.state.completed_shards[s] for s in shard_paths if s in self.state.completed_shards
        ]
        if not pending:
            return results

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
                results.append(fut.result())
        return results
