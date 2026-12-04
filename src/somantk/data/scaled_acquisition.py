"""Resumable, globally budget-enforced scaled acquisition utilities for Google Colab.

Enforces:
1. A persistent global 15 GiB network transfer cap (`PersistentTransferLedger`)
   with atomic in-flight byte reservations across concurrent workers and
   immediate persistence even on interrupted requests or runtime disconnects.
2. Exact per-shard telemetry using per-reader `bytes_transferred` (never polluted
   by concurrent workers).
3. Exact per-camera calibration matching (`assert_camera_calibration_match`) AND
   permanent preservation of matching `camera_params.jsonl` files in Compact Mode.
4. Full resumable execution for:
   - Stage A: All 1,642 eligible `nearmiss` runs (547 shards, 1 ref cam -> 10 Hz JSON).
   - Stage B: 400 diverse `nearmiss` RGB clips (200 runs x ceiling_00 + eye_00) +
              matching `camera_params.jsonl` preserved in Drive.
   - Stage C: 50 out-of-scenario non-hazardous clips (25 box_pickup + 25 forklift_collision)
              + matching `camera_params.jsonl` preserved in Drive.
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
            "in_flight_bytes": self.in_flight_bytes,
            "remaining_bytes": max(
                0, self.max_bytes - self.transferred_bytes - self.in_flight_bytes
            ),
            "updated_at_utc": datetime.now(UTC).isoformat(),
            "events": [e.model_dump() for e in self.events],
        }
        tmp = self.ledger_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.ledger_path)

    def settle_in_flight(self, reserved_bytes: int, actual_bytes: int) -> None:
        """Atomically settle in-flight bytes and persist immediately if any bytes were read."""
        with self._lock:
            self.in_flight_bytes = max(0, self.in_flight_bytes - int(reserved_bytes))
            self.transferred_bytes += int(actual_bytes)
            if actual_bytes > 0:
                self._persist_locked()
            if self.transferred_bytes > self.max_bytes:
                raise BudgetExceededError(
                    f"Cumulative transfer {self.transferred_bytes:,} bytes exceeded "
                    f"hard budget of {self.max_bytes:,} bytes."
                )

    def record(self, actual_bytes: int) -> None:
        with self._lock:
            self.transferred_bytes += int(actual_bytes)
            if actual_bytes > 0:
                self._persist_locked()
            if self.transferred_bytes > self.max_bytes:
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
        """Append a structured transfer audit event and persist."""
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
    """Resumable checkpoint state persisted to Google Drive."""

    completed_shards: dict[str, dict[str, Any]] = Field(default_factory=dict)
    failed_shards: dict[str, str] = Field(default_factory=dict)
    extracted_runs: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stage_b_clips: dict[str, dict[str, Any]] = Field(default_factory=dict)
    stage_c_clips: dict[str, dict[str, Any]] = Field(default_factory=dict)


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
        reader_factory: Callable[[str], RemoteTarRangeReader] | None = None,
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.ledger = ledger
        self.state_path = Path(state_path)
        self.headers = dict(headers or {})
        self.max_workers = max(1, min(max_workers, 8))
        self.max_retries = max_retries
        self._reader_factory = reader_factory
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

    def _make_reader(self, url: str) -> RemoteTarRangeReader:
        if self._reader_factory is not None:
            return self._reader_factory(url)
        return RemoteTarRangeReader(url=url, budget=self.ledger, headers=self.headers)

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
        shard_tmp = compact_out_dir / "_tmp" / Path(shard_rel_path).stem
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            reader = self._make_reader(url)
            try:
                with reader as r:
                    entries = r.index_members()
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

                        # Preserve matching per-camera calibration permanently even in Compact Mode!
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

                # Exact per-shard transfer count isolated from concurrent workers!
                shard_bytes = reader.bytes_transferred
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

    def acquire_stage_b_calibrated_rgb(
        self,
        target_run_ids: list[str],
        tmp_clip_dir: Path,
        permanent_calibration_dir: Path,
        *,
        cameras: tuple[str, ...] = ("ceiling_00", "eye_00"),
    ) -> list[dict[str, Any]]:
        """Acquire 400 calibrated near-miss RGB clips (200 runs x 2 views) from Stage A shard map.

        Saves temporary `.rgb.mp4` clips to `tmp_clip_dir` (ephemeral Colab SSD) and
        permanently persists each clip's exact matching `.camera_params.jsonl` to
        `permanent_calibration_dir` (Google Drive) so Compact Mode never loses calibration.
        """
        tmp_clip_dir.mkdir(parents=True, exist_ok=True)
        permanent_calibration_dir.mkdir(parents=True, exist_ok=True)

        # Group target runs by their artifact shard discovered in Stage A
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
                entries = r.index_members()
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
        """Acquire 50 out-of-scenario non-hazardous clips (25 box_pickup + 25 forklift_collision).

        Args:
            shard_specs: List of `(scenario_tag, shard_rel_path, max_clips_from_shard)`.
        """
        tmp_clip_dir.mkdir(parents=True, exist_ok=True)
        permanent_calibration_dir.mkdir(parents=True, exist_ok=True)
        extracted_records: list[dict[str, Any]] = []

        for scenario_tag, shard_rel_path, max_clips in shard_specs:
            url = self._shard_url(shard_rel_path)
            reader = self._make_reader(url)
            taken = 0
            with reader as r:
                entries = r.index_members()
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
