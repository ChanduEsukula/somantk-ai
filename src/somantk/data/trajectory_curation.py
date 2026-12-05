"""Non-destructive physical trajectory curation and frozen-run quarantine.

Distinguishes:
  - `VALID_MOVING`: Both or primary agents exhibit physically plausible motion.
  - `LEGITIMATE_STATIONARY`: One agent is stationary (e.g., waiting worker) while
    the other moves, or motion cleanly decelerates to rest without bit-exact lock.
  - `FROZEN_COORDINATES`: Both agents remain locked (< 1 mm total path length)
    across the entire run (simulator stuck-spawn artifact). Quarantined from
    *trajectory training* without deleting files and *never* automatically
    excluded from 2D object detection if RGB frames and bounding boxes are valid.
  - `CORRUPT_ANNOTATION`: Non-finite values, too few frames, or unphysical
    teleportation spikes (> 3.0 m per 0.1 s step = 30 m/s).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from somantk.data.annotations import canonical_run_id_from_stem
from somantk.forecasting.gru_predictor import (
    DT_10HZ,
    OBS_STEPS,
    PRED_STEPS,
    RunTrajectory,
    load_run_trajectory_from_jsonl,
)


class TrajectoryQualityStatus(StrEnum):
    """Auditable quality classification for a single 10 Hz physical trajectory."""

    VALID_MOVING = "valid_moving"
    LEGITIMATE_STATIONARY = "legitimate_stationary"
    FROZEN_COORDINATES = "frozen_coordinates"
    CORRUPT_ANNOTATION = "corrupt_annotation"


class RunTrajectoryAudit(BaseModel):
    """Per-run kinematic quality audit record."""

    run_id: str
    source_path: str
    split: str = "unassigned"
    num_steps_10hz: int
    forklift_net_disp_m: float
    forklift_path_length_m: float
    forklift_max_step_m: float
    human_net_disp_m: float
    human_path_length_m: float
    human_max_step_m: float
    min_separation_m: float
    status: TrajectoryQualityStatus
    reason: str
    exclude_from_trajectory_training: bool
    exclude_from_object_detection: bool = False


class TrajectoryCurationManifest(BaseModel):
    """Reproducible curation manifest with exact counts and provenance."""

    generated_at_utc: str
    split_manifest_path: str | None = None
    thresholds: dict[str, float]
    total_inspected: int
    counts_by_status: dict[str, int]
    counts_by_split_and_status: dict[str, dict[str, int]]
    usable_run_ids_by_split: dict[str, list[str]]
    quarantined_frozen_run_ids: list[str]
    corrupt_run_ids: list[str]
    records: list[RunTrajectoryAudit] = Field(default_factory=list)


def load_run_trajectory_auto(path: Path, stride: int = 3) -> RunTrajectory | None:
    """Load a 10 Hz `RunTrajectory` from compact `.json`, `.npz`, or raw `.jsonl`."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return load_run_trajectory_from_jsonl(path, stride=stride)

    if suffix == ".npz":
        data = np.load(path, allow_pickle=False)
        if "forklift_xy" not in data or "human_xy" not in data:
            return None
        run_id = (
            str(data["run_id"].item())
            if "run_id" in data
            else canonical_run_id_from_stem(path.stem)
        )
        return RunTrajectory(
            run_id=run_id,
            forklift_xy=np.asarray(data["forklift_xy"], dtype=np.float64),
            human_xy=np.asarray(data["human_xy"], dtype=np.float64),
        )

    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if "forklift_xy" not in payload or "human_xy" not in payload:
            return None
        run_id = str(payload.get("run_id") or canonical_run_id_from_stem(path.stem))
        return RunTrajectory(
            run_id=run_id,
            forklift_xy=np.asarray(payload["forklift_xy"], dtype=np.float64),
            human_xy=np.asarray(payload["human_xy"], dtype=np.float64),
        )

    return None


def audit_run_trajectory(
    traj: RunTrajectory,
    *,
    source_path: str = "",
    split: str = "unassigned",
    min_steps: int = OBS_STEPS + PRED_STEPS,
    frozen_path_eps_m: float = 0.05,
    moving_path_threshold_m: float = 0.25,
    max_plausible_step_m: float = 3.0,
) -> RunTrajectoryAudit:
    """Classify one 10 Hz trajectory without deleting or mutating data.

    Rules:
      1. Non-finite coordinates, shape mismatch, too few steps, or single-step
         teleportation (> `max_plausible_step_m` per 0.1 s = 30 m/s) -> `CORRUPT_ANNOTATION`.
      2. Both forklift and human total path lengths < `frozen_path_eps_m` ->
         `FROZEN_COORDINATES` (quarantined from trajectory training, NOT from 2D detection).
      3. Both agents move >= `moving_path_threshold_m` -> `VALID_MOVING`.
      4. One agent is stationary (< `moving_path_threshold_m`) while the other moves
         (>= `moving_path_threshold_m`), or small non-frozen motion -> `LEGITIMATE_STATIONARY`
         (retained for trajectory training so models learn realistic yielding/waiting).
    """
    fl = np.asarray(traj.forklift_xy, dtype=np.float64)
    hu = np.asarray(traj.human_xy, dtype=np.float64)

    if (
        fl.ndim != 2
        or hu.ndim != 2
        or fl.shape[1] != 2
        or hu.shape[1] != 2
        or fl.shape[0] != hu.shape[0]
        or fl.shape[0] < min_steps
        or not np.all(np.isfinite(fl))
        or not np.all(np.isfinite(hu))
    ):
        return RunTrajectoryAudit(
            run_id=traj.run_id,
            source_path=source_path,
            split=split,
            num_steps_10hz=int(min(fl.shape[0], hu.shape[0]))
            if fl.ndim == 2 and hu.ndim == 2
            else 0,
            forklift_net_disp_m=0.0,
            forklift_path_length_m=0.0,
            forklift_max_step_m=0.0,
            human_net_disp_m=0.0,
            human_path_length_m=0.0,
            human_max_step_m=0.0,
            min_separation_m=0.0,
            status=TrajectoryQualityStatus.CORRUPT_ANNOTATION,
            reason="non_finite_or_insufficient_frames",
            exclude_from_trajectory_training=True,
            exclude_from_object_detection=False,
        )

    fl_steps = np.linalg.norm(np.diff(fl, axis=0), axis=1)
    hu_steps = np.linalg.norm(np.diff(hu, axis=0), axis=1)
    fl_path = float(np.sum(fl_steps))
    hu_path = float(np.sum(hu_steps))
    fl_net = float(np.linalg.norm(fl[-1] - fl[0]))
    hu_net = float(np.linalg.norm(hu[-1] - hu[0]))
    fl_max = float(np.max(fl_steps)) if len(fl_steps) else 0.0
    hu_max = float(np.max(hu_steps)) if len(hu_steps) else 0.0
    min_sep = float(np.min(np.linalg.norm(fl - hu, axis=1)))

    if fl_max > max_plausible_step_m or hu_max > max_plausible_step_m:
        status = TrajectoryQualityStatus.CORRUPT_ANNOTATION
        reason = (
            f"unphysical_step_jump (fl_max={fl_max:.2f}m, hu_max={hu_max:.2f}m in {DT_10HZ:.1f}s)"
        )
        exclude_traj = True
    elif fl_path < frozen_path_eps_m and hu_path < frozen_path_eps_m:
        status = TrajectoryQualityStatus.FROZEN_COORDINATES
        reason = (
            f"both_agents_frozen (fl_path={fl_path:.4f}m, hu_path={hu_path:.4f}m "
            f"< {frozen_path_eps_m}m)"
        )
        exclude_traj = True
    elif fl_path >= moving_path_threshold_m and hu_path >= moving_path_threshold_m:
        status = TrajectoryQualityStatus.VALID_MOVING
        reason = "both_agents_moving"
        exclude_traj = False
    elif fl_path >= moving_path_threshold_m or hu_path >= moving_path_threshold_m:
        status = TrajectoryQualityStatus.LEGITIMATE_STATIONARY
        stationary_agent = "human" if hu_path < moving_path_threshold_m else "forklift"
        reason = f"legitimate_stationary_{stationary_agent}_while_other_moves"
        exclude_traj = False
    else:
        # Both agents moved slightly above frozen_path_eps_m but below moving_path_threshold_m
        status = TrajectoryQualityStatus.LEGITIMATE_STATIONARY
        reason = "low_speed_non_frozen_interaction"
        exclude_traj = False

    return RunTrajectoryAudit(
        run_id=traj.run_id,
        source_path=source_path,
        split=split,
        num_steps_10hz=int(fl.shape[0]),
        forklift_net_disp_m=round(fl_net, 4),
        forklift_path_length_m=round(fl_path, 4),
        forklift_max_step_m=round(fl_max, 4),
        human_net_disp_m=round(hu_net, 4),
        human_path_length_m=round(hu_path, 4),
        human_max_step_m=round(hu_max, 4),
        min_separation_m=round(min_sep, 4),
        status=status,
        reason=reason,
        exclude_from_trajectory_training=exclude_traj,
        exclude_from_object_detection=False,
    )


def curate_trajectories(
    trajectories: list[tuple[RunTrajectory, str]],
    *,
    split_lookup: dict[str, str] | None = None,
    split_manifest_path: str | None = None,
    frozen_path_eps_m: float = 0.05,
    moving_path_threshold_m: float = 0.25,
    max_plausible_step_m: float = 3.0,
) -> tuple[dict[str, list[RunTrajectory]], TrajectoryCurationManifest]:
    """Curate trajectories into run-grouped splits and build an auditable manifest.

    Args:
        trajectories: List of `(RunTrajectory, source_path)` pairs.
        split_lookup: Optional mapping `run_id -> "train" | "val" | "test"`.
            Checks both full `run_id` and `canonical_run_id_from_stem(run_id)`.

    Returns:
        `(usable_by_split, manifest)` where `usable_by_split` contains only
        `VALID_MOVING` and `LEGITIMATE_STATIONARY` runs grouped by split.
    """
    lookup = split_lookup or {}
    usable_by_split: dict[str, list[RunTrajectory]] = {
        "train": [],
        "val": [],
        "test": [],
        "unassigned": [],
    }
    counts_by_status: dict[str, int] = {s.value: 0 for s in TrajectoryQualityStatus}
    counts_by_split: dict[str, dict[str, int]] = {}
    quarantined_frozen: list[str] = []
    corrupt_ids: list[str] = []
    records: list[RunTrajectoryAudit] = []

    for traj, src_path in trajectories:
        canon = canonical_run_id_from_stem(traj.run_id)
        split = lookup.get(traj.run_id) or lookup.get(canon) or "unassigned"
        audit = audit_run_trajectory(
            traj,
            source_path=src_path,
            split=split,
            frozen_path_eps_m=frozen_path_eps_m,
            moving_path_threshold_m=moving_path_threshold_m,
            max_plausible_step_m=max_plausible_step_m,
        )
        records.append(audit)
        counts_by_status[audit.status.value] += 1
        counts_by_split.setdefault(split, {s.value: 0 for s in TrajectoryQualityStatus})
        counts_by_split[split][audit.status.value] += 1

        if audit.status == TrajectoryQualityStatus.FROZEN_COORDINATES:
            quarantined_frozen.append(traj.run_id)
        elif audit.status == TrajectoryQualityStatus.CORRUPT_ANNOTATION:
            corrupt_ids.append(traj.run_id)
        else:
            usable_by_split.setdefault(split, []).append(traj)

    manifest = TrajectoryCurationManifest(
        generated_at_utc=datetime.now(UTC).isoformat(),
        split_manifest_path=split_manifest_path,
        thresholds={
            "frozen_path_eps_m": frozen_path_eps_m,
            "moving_path_threshold_m": moving_path_threshold_m,
            "max_plausible_step_m": max_plausible_step_m,
        },
        total_inspected=len(records),
        counts_by_status=counts_by_status,
        counts_by_split_and_status=counts_by_split,
        usable_run_ids_by_split={
            sp: [t.run_id for t in runs] for sp, runs in usable_by_split.items() if runs
        },
        quarantined_frozen_run_ids=sorted(quarantined_frozen),
        corrupt_run_ids=sorted(corrupt_ids),
        records=records,
    )
    return usable_by_split, manifest


def load_split_lookup(split_manifest_path: Path) -> dict[str, str]:
    """Load `run_id -> split` mapping from `splits_nearmiss_v2_untouched_test.json`."""
    raw: dict[str, Any] = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    lookup: dict[str, str] = {}
    for split_name, key in (
        ("train", "train_run_ids"),
        ("val", "val_run_ids"),
        ("test", "test_run_ids"),
    ):
        for rid in raw.get(key, []):
            lookup[str(rid)] = split_name
            lookup[canonical_run_id_from_stem(str(rid))] = split_name
    return lookup


def write_curation_manifest(manifest: TrajectoryCurationManifest, output_path: Path) -> Path:
    """Persist the non-destructive curation & quarantine manifest to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    return output_path
