"""Reproducible physical annotation inspection and continuous target computation.

Strictly separates privileged simulator ground truth (`ORACLE_SIMULATOR_3D`)
from vision-derived kinematics (`VISION_DERIVED_2D` / `VISION_DERIVED_3D`) so
oracle metadata can never silently enter camera-only model inputs.
"""

from __future__ import annotations

import json
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, Field


class KinematicsSource(StrEnum):
    """Explicit provenance regime for kinematic features and targets."""

    ORACLE_SIMULATOR_3D = "oracle_simulator_3d"
    VISION_DERIVED_2D = "vision_derived_2d"
    VISION_DERIVED_3D = "vision_derived_3d"


class FrameTarget(BaseModel):
    """Continuous physical forecasting targets at a single observation frame."""

    frame_index: int
    time_sec: float
    current_separation_m: float
    time_to_closest_approach_sec: float
    min_future_separation_m: dict[str, float]
    threshold_crossed: dict[str, dict[str, bool]]
    source_regime: KinematicsSource = KinematicsSource.ORACLE_SIMULATOR_3D


class RunPhysicalAudit(BaseModel):
    """Validation and physical trajectory summary for a single extracted run."""

    shard_stem: str
    canonical_run_id: str
    matched_in_runs_parquet: bool
    n_cameras_found: int
    frames_per_camera: dict[str, int]
    all_cameras_synchronized: bool
    meters_per_scene_unit: float
    resolution_wh: list[int]
    fps_assumed: float = 30.0
    max_cross_camera_obb_center_diff_m: float
    max_cross_camera_world_pos_diff_m: float
    occlusion_ratio_populated: bool
    forklift_prim_path: str | None
    human_prim_path: str | None
    forklift_frames_present: int
    human_frames_present: int
    common_frames: int
    start_separation_m: float | None
    min_separation_m: float | None
    closest_approach_frame: int | None
    closest_approach_time_sec: float | None
    end_separation_m: float | None
    valid_horizon_frame_counts: dict[str, int] = Field(default_factory=dict)
    source_regime: KinematicsSource = KinematicsSource.ORACLE_SIMULATOR_3D


def canonical_run_id_from_stem(shard_stem: str) -> str:
    """Strip the 20-char shard prefix hash from a WebDataset artifact stem."""
    if "_" in shard_stem:
        prefix, rest = shard_stem.split("_", 1)
        if len(prefix) == 20 and all(c in "0123456789abcdef" for c in prefix.lower()):
            return rest
    return shard_stem


def _obb_world_center(bb3d: dict[str, Any]) -> np.ndarray:
    """Transform local 3D bounding-box center into USD world coordinates (row-vector convention)."""
    tf = np.asarray(bb3d["transform"], dtype=np.float64).reshape(4, 4)
    local_center = np.array(
        [
            0.5 * (float(bb3d["x_min"]) + float(bb3d["x_max"])),
            0.5 * (float(bb3d["y_min"]) + float(bb3d["y_max"])),
            0.5 * (float(bb3d["z_min"]) + float(bb3d["z_max"])),
            1.0,
        ],
        dtype=np.float64,
    )
    return (local_center @ tf)[:3]


def parse_camera_params_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load per-frame camera intrinsics/extrinsics from `camera_params.jsonl`."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def parse_object_detection_jsonl(path: Path) -> list[dict[str, Any]]:
    """Load per-frame agent/object detections from `object_detection.jsonl`."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def compute_continuous_targets(
    separation_m: dict[int, float],
    *,
    fps: float = 30.0,
    horizons_sec: tuple[float, ...] = (1.0, 2.0, 3.0),
    thresholds_m: tuple[float, ...] = (1.5, 2.5, 3.5),
    source_regime: KinematicsSource = KinematicsSource.ORACLE_SIMULATOR_3D,
) -> list[FrameTarget]:
    """Compute continuous future physical separation, TTCA, and threshold-crossing targets.

    Args:
        separation_m: Mapping `frame_index -> 3D separation in meters`.
        fps: Frame rate (default 30.0 fps per NVIDIA SDG-Warehouse specification).
        horizons_sec: Prediction horizons in seconds (default 1.0, 2.0, 3.0).
        thresholds_m: Safety separation thresholds in meters (default 1.5, 2.5, 3.5).
        source_regime: Provenance tag (must remain `ORACLE_SIMULATOR_3D` for GT targets).

    Returns:
        List of `FrameTarget` objects for all frames with at least one valid future horizon.
    """
    if not separation_m:
        return []

    frames = sorted(separation_m.keys())
    max_frame = frames[-1]
    closest_frame = min(frames, key=lambda f: separation_m[f])
    closest_time = closest_frame / fps

    targets: list[FrameTarget] = []
    for f in frames:
        min_future: dict[str, float] = {}
        crossed: dict[str, dict[str, bool]] = {}

        for h in horizons_sec:
            h_frames = int(round(h * fps))
            end_f = f + h_frames
            if end_f > max_frame:
                continue
            window_vals = [
                separation_m[tau] for tau in range(f + 1, end_f + 1) if tau in separation_m
            ]
            if not window_vals:
                continue
            d_min = float(min(window_vals))
            h_key = f"{h:g}s"
            min_future[h_key] = round(d_min, 4)
            crossed[h_key] = {f"{thr:g}m": bool(d_min <= thr) for thr in thresholds_m}

        if not min_future:
            continue

        t_sec = f / fps
        targets.append(
            FrameTarget(
                frame_index=f,
                time_sec=round(t_sec, 4),
                current_separation_m=round(float(separation_m[f]), 4),
                time_to_closest_approach_sec=round(closest_time - t_sec, 4),
                min_future_separation_m=min_future,
                threshold_crossed=crossed,
                source_regime=source_regime,
            )
        )
    return targets


def audit_extracted_run(
    run_dir: Path,
    shard_stem: str,
    clean_run_ids: set[str] | None = None,
    fps: float = 30.0,
) -> tuple[RunPhysicalAudit, list[FrameTarget]]:
    """Audit all extracted camera JSONLs for one simulation run and compute continuous targets."""
    od_files = sorted(run_dir.glob(f"{shard_stem}.*.object_detection.jsonl"))
    cp_files = sorted(run_dir.glob(f"{shard_stem}.*.camera_params.jsonl"))
    if not od_files:
        raise FileNotFoundError(f"No object_detection.jsonl files found for {shard_stem}")

    canonical_id = canonical_run_id_from_stem(shard_stem)
    matched = canonical_id in clean_run_ids if clean_run_ids is not None else False

    meters_per_unit = 1.0
    resolution_wh = [0, 0]
    if cp_files:
        cp_frames = parse_camera_params_jsonl(cp_files[0])
        if cp_frames:
            meters_per_unit = float(cp_frames[0].get("metersPerSceneUnit", 1.0))
            resolution_wh = [int(x) for x in cp_frames[0].get("renderProductResolution", [0, 0])]

    frames_per_cam: dict[str, int] = {}
    ref_obb: dict[tuple[str, str], dict[int, np.ndarray]] | None = None
    ref_wpos: dict[tuple[str, str], dict[int, np.ndarray]] | None = None
    max_obb_diff = 0.0
    max_wpos_diff = 0.0
    occlusion_populated = False

    for cf in od_files:
        cam_alias = cf.name.split(".")[-3]
        lines = parse_object_detection_jsonl(cf)
        frames_per_cam[cam_alias] = len(lines)

        cam_obb: dict[tuple[str, str], dict[int, np.ndarray]] = {}
        cam_wpos: dict[tuple[str, str], dict[int, np.ndarray]] = {}

        for t, frame_obj in enumerate(lines):
            for prim, info in frame_obj.get("agents", {}).items():
                cls = str(info.get("label", {}).get("class", "unknown"))
                ann = info.get("annotators", {})
                bb3d = ann.get("bounding_box_3d_fast") or ann.get("bounding_box_3d")
                if bb3d:
                    occ = float(bb3d.get("occlusionRatio", -1.0))
                    if occ >= 0.0:
                        occlusion_populated = True
                    if "transform" in bb3d:
                        cam_obb.setdefault((prim, cls), {})[t] = (
                            _obb_world_center(bb3d) * meters_per_unit
                        )
                metro = info.get("metro_agent_data", {})
                if "world_position" in metro:
                    cam_wpos.setdefault((prim, cls), {})[t] = (
                        np.asarray(metro["world_position"], dtype=np.float64) * meters_per_unit
                    )

        if ref_obb is None:
            ref_obb = cam_obb
            ref_wpos = cam_wpos
        else:
            for key, pos_map in cam_obb.items():
                if key in ref_obb:
                    for t, vec in pos_map.items():
                        if t in ref_obb[key]:
                            max_obb_diff = max(
                                max_obb_diff, float(np.linalg.norm(vec - ref_obb[key][t]))
                            )
            assert ref_wpos is not None
            for key, pos_map in cam_wpos.items():
                if key in ref_wpos:
                    for t, vec in pos_map.items():
                        if t in ref_wpos[key]:
                            max_wpos_diff = max(
                                max_wpos_diff, float(np.linalg.norm(vec - ref_wpos[key][t]))
                            )

    assert ref_obb is not None
    fl_keys = [k for k in ref_obb if "forklift" in k[0].lower() or k[1] == "robot"]
    hu_keys = [k for k in ref_obb if k[1] == "character" or "worker" in k[0].lower()]

    fl_prim = fl_keys[0][0] if fl_keys else None
    hu_prim = hu_keys[0][0] if hu_keys else None
    fl_map = ref_obb[fl_keys[0]] if fl_keys else {}
    hu_map = ref_obb[hu_keys[0]] if hu_keys else {}

    common_frames = sorted(set(fl_map.keys()) & set(hu_map.keys()))
    sep_map = {t: float(np.linalg.norm(fl_map[t] - hu_map[t])) for t in common_frames}
    targets = compute_continuous_targets(sep_map, fps=fps)

    if sep_map:
        min_frame = min(sep_map, key=lambda t: sep_map[t])
        start_sep = round(sep_map[common_frames[0]], 4)
        min_sep = round(sep_map[min_frame], 4)
        end_sep = round(sep_map[common_frames[-1]], 4)
        closest_t = round(min_frame / fps, 4)
    else:
        min_frame = None
        start_sep = min_sep = end_sep = closest_t = None

    horizon_counts = {
        h_key: sum(1 for tgt in targets if h_key in tgt.min_future_separation_m)
        for h_key in ("1s", "2s", "3s")
    }

    audit = RunPhysicalAudit(
        shard_stem=shard_stem,
        canonical_run_id=canonical_id,
        matched_in_runs_parquet=matched,
        n_cameras_found=len(od_files),
        frames_per_camera=frames_per_cam,
        all_cameras_synchronized=len(set(frames_per_cam.values())) == 1,
        meters_per_scene_unit=meters_per_unit,
        resolution_wh=resolution_wh,
        fps_assumed=fps,
        max_cross_camera_obb_center_diff_m=round(max_obb_diff, 6),
        max_cross_camera_world_pos_diff_m=round(max_wpos_diff, 6),
        occlusion_ratio_populated=occlusion_populated,
        forklift_prim_path=fl_prim,
        human_prim_path=hu_prim,
        forklift_frames_present=len(fl_map),
        human_frames_present=len(hu_map),
        common_frames=len(common_frames),
        start_separation_m=start_sep,
        min_separation_m=min_sep,
        closest_approach_frame=min_frame,
        closest_approach_time_sec=closest_t,
        end_separation_m=end_sep,
        valid_horizon_frame_counts=horizon_counts,
    )
    return audit, targets
