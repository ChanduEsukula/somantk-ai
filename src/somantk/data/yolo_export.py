"""Frame sampling, strict validation, and YOLO-format dataset exporter (Pipeline A).

Converts matched NVIDIA Isaac Sim `(video.mp4, object_detection.jsonl)` pairs into
Ultralytics YOLO format (`images/{split}/`, `labels/{split}/`, `dataset.yaml`) with:
  - Strict run-grouped split integrity (no two camera views of the same `run_id`
    may appear in different splits).
  - Frame sampling (default stride=20 -> 1.5 fps) to eliminate redundant adjacent frames.
  - Video dimension, frame count, and timestamp/frame-index alignment validation.
  - Verified class mapping: `character -> 0 (human)`, verified forklift `robot -> 1 (forklift)`.
  - Hard-negative verification: confirms zero forklift annotations exist before
    writing a forklift-free label file.
  - Normalized bounding-box validation (`0 <= cx, cy <= 1`, `0 < w, h <= 1`).
  - Reproducible provenance manifest (`yolo_dataset_manifest.json`) with exact counts.
  - Note: Frozen-coordinate trajectory runs are NOT excluded here as long as their
    RGB frames and 2D bounding boxes are valid.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
from pydantic import BaseModel, Field

from somantk.data.annotations import canonical_run_id_from_stem

YOLO_CLASSES: dict[int, str] = {0: "human", 1: "forklift"}


@dataclass(frozen=True)
class ClipAnnotationPair:
    """One matched `(video_path, jsonl_path)` belonging to a single simulation run and view."""

    run_id: str
    camera_name: str
    split: str  # "train" | "val" | "test"
    video_path: Path
    jsonl_path: Path
    is_hard_negative: bool = False


class YoloBox(BaseModel):
    """Validated normalized YOLO bounding box `[class_id, cx, cy, w, h]`."""

    class_id: int
    cx: float
    cy: float
    w: float
    h: float

    def to_yolo_line(self) -> str:
        return f"{self.class_id} {self.cx:.6f} {self.cy:.6f} {self.w:.6f} {self.h:.6f}"


class ClipExportSummary(BaseModel):
    """Per-clip validation and export summary."""

    run_id: str
    camera_name: str
    split: str
    is_hard_negative: bool
    video_width: int
    video_height: int
    video_fps: float
    video_frame_count: int
    jsonl_frame_count: int
    frames_sampled: int
    frames_exported: int
    frames_skipped: int
    human_boxes: int
    forklift_boxes: int
    rejection_reasons: dict[str, int] = Field(default_factory=dict)


class YoloDatasetManifest(BaseModel):
    """Reproducible provenance manifest for an exported YOLO dataset."""

    generated_at_utc: str
    dataset_root: str
    dataset_yaml_path: str
    classes: dict[int, str]
    frame_stride: int
    min_box_px: float
    jpeg_quality: int
    resize_wh: list[int] | None
    run_ids_by_split: dict[str, list[str]]
    counts_by_split: dict[str, dict[str, int]]
    counts_by_camera: dict[str, int]
    total_clips_processed: int
    total_images_exported: int
    total_human_boxes: int
    total_forklift_boxes: int
    verified_hard_negative_images: int
    clips: list[ClipExportSummary] = Field(default_factory=list)


def classify_agent_for_yolo(prim_path: str, agent_info: dict[str, Any]) -> int | None:
    """Map an NVIDIA `object_detection.jsonl` agent record to YOLO class ID or `None`.

    - `character` -> `0` (`human`)
    - `robot` with verified forklift identity (`"forklift"` in prim_path, asset_url,
      or label metadata) -> `1` (`forklift`)
    - Everything else (pallets, racks, non-forklift robots) -> `None`
    """
    label = agent_info.get("label", {}) or {}
    cls = str(label.get("class", "")).strip().lower()
    prim_l = prim_path.lower()
    asset_l = str(agent_info.get("asset_url", "") or label.get("asset_name", "")).lower()

    if cls == "character":
        return 0
    if cls == "robot" and ("forklift" in prim_l or "forklift" in asset_l):
        return 1
    return None


def convert_bbox_to_yolo(
    bb2d: dict[str, Any],
    *,
    img_width: int,
    img_height: int,
    class_id: int,
    min_box_px: float = 8.0,
) -> YoloBox | None:
    """Clamp, filter, and normalize a pixel `[x_min, y_min, x_max, y_max]` box to YOLO format."""
    try:
        x1 = float(bb2d["x_min"])
        y1 = float(bb2d["y_min"])
        x2 = float(bb2d["x_max"])
        y2 = float(bb2d["y_max"])
    except (KeyError, TypeError, ValueError):
        return None

    x1 = max(0.0, min(float(img_width), x1))
    y1 = max(0.0, min(float(img_height), y1))
    x2 = max(0.0, min(float(img_width), x2))
    y2 = max(0.0, min(float(img_height), y2))

    bw = x2 - x1
    bh = y2 - y1
    if bw < min_box_px or bh < min_box_px:
        return None

    cx = (x1 + 0.5 * bw) / float(img_width)
    cy = (y1 + 0.5 * bh) / float(img_height)
    w = bw / float(img_width)
    h = bh / float(img_height)

    if not (0.0 <= cx <= 1.0 and 0.0 <= cy <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
        return None

    return YoloBox(class_id=class_id, cx=cx, cy=cy, w=w, h=h)


def extract_verified_yolo_boxes(
    frame_record: dict[str, Any],
    *,
    img_width: int,
    img_height: int,
    min_box_px: float = 8.0,
) -> tuple[list[YoloBox], bool]:
    """Extract all valid YOLO boxes from one JSONL frame record.

    Returns:
        `(boxes, has_any_forklift_agent)` where `has_any_forklift_agent` is True
        if a forklift agent exists in the frame metadata (even if its 2D box was
        occluded/tiny), used to verify hard-negative frames strictly.
    """
    boxes: list[YoloBox] = []
    has_forklift = False
    agents = frame_record.get("agents", {}) or {}

    for prim_path, info in agents.items():
        cls_id = classify_agent_for_yolo(str(prim_path), info)
        if cls_id is None:
            continue
        if cls_id == 1:
            has_forklift = True

        ann = info.get("annotators", {}) or {}
        bb2d = ann.get("bounding_box_2d_tight_fast") or ann.get("bounding_box_2d_tight")
        if not isinstance(bb2d, dict):
            continue
        box = convert_bbox_to_yolo(
            bb2d,
            img_width=img_width,
            img_height=img_height,
            class_id=cls_id,
            min_box_px=min_box_px,
        )
        if box is not None:
            boxes.append(box)

    return boxes, has_forklift


def assert_run_grouped_clip_splits(clips: list[ClipAnnotationPair]) -> None:
    """Guarantee no `run_id` appears in more than one split across any camera view."""
    seen: dict[str, str] = {}
    for clip in clips:
        canon = canonical_run_id_from_stem(clip.run_id)
        if clip.split not in {"train", "val", "test"}:
            raise ValueError(
                f"Invalid split {clip.split!r} for clip {clip.run_id}/{clip.camera_name}"
            )
        prev = seen.get(canon)
        if prev is not None and prev != clip.split:
            raise ValueError(
                f"Run-grouped split leak detected: run_id={canon!r} appears in both "
                f"{prev!r} and {clip.split!r} (camera={clip.camera_name!r})."
            )
        seen[canon] = clip.split


def _validate_frame_alignment(
    frame_record: dict[str, Any],
    *,
    expected_frame_idx: int,
    fps: float,
    timestamp_tol_sec: float = 0.05,
) -> tuple[bool, str | None]:
    """Validate optional frame index and timestamp alignment in a JSONL frame record."""
    if "frame_index" in frame_record:
        rec_idx = int(frame_record["frame_index"])
        if rec_idx != expected_frame_idx:
            return False, f"frame_index_mismatch({rec_idx}!={expected_frame_idx})"

    if "timestamp_sec" in frame_record and fps > 0:
        expected_ts = expected_frame_idx / fps
        actual_ts = float(frame_record["timestamp_sec"])
        if abs(actual_ts - expected_ts) > timestamp_tol_sec:
            return False, f"timestamp_mismatch({actual_ts:.3f}!={expected_ts:.3f})"

    return True, None


def export_yolo_dataset(
    clips: list[ClipAnnotationPair],
    output_dir: Path,
    *,
    frame_stride: int = 20,
    min_box_px: float = 8.0,
    resize_wh: tuple[int, int] | None = (1280, 720),
    jpeg_quality: int = 92,
    expected_video_wh: tuple[int, int] | None = None,
    max_frame_count_diff: int = 2,
) -> YoloDatasetManifest:
    """Export validated, run-grouped YOLO images, labels, `dataset.yaml`, and manifest.

    Args:
        clips: Matched `(video, jsonl)` pairs with run-grouped split labels.
        output_dir: Root directory for the exported YOLO dataset.
        frame_stride: Sample every N-th frame (default 20 = 1.5 fps on 30 fps clips).
        min_box_px: Minimum width/height in source pixels for a valid 2D box.
        resize_wh: Optional `(width, height)` for saved JPEG images (YOLO labels are
            normalized so resizing preserves exact box coordinates).
        jpeg_quality: JPEG compression quality (1-100).
        expected_video_wh: Optional expected `(width, height)` to strictly enforce.
        max_frame_count_diff: Maximum tolerated `|video_frames - jsonl_frames|`.
    """
    assert_run_grouped_clip_splits(clips)

    for split in ("train", "val", "test"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    counts_by_split: dict[str, dict[str, int]] = {
        sp: {"clips": 0, "images": 0, "human_boxes": 0, "forklift_boxes": 0, "hard_neg_images": 0}
        for sp in ("train", "val", "test")
    }
    counts_by_camera: dict[str, int] = {}
    run_ids_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    clip_summaries: list[ClipExportSummary] = []

    for clip in clips:
        canon_run = canonical_run_id_from_stem(clip.run_id)
        jsonl_lines = [
            ln for ln in clip.jsonl_path.read_text(encoding="utf-8").splitlines() if ln.strip()
        ]
        n_jsonl = len(jsonl_lines)

        cap = cv2.VideoCapture(str(clip.video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open video: {clip.video_path}")

        vid_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        vid_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        vid_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
        vid_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if expected_video_wh is not None and (vid_w, vid_h) != expected_video_wh:
            cap.release()
            raise ValueError(
                f"Video dimension mismatch for {clip.video_path}: "
                f"got {(vid_w, vid_h)}, expected {expected_video_wh}"
            )
        if abs(vid_frames - n_jsonl) > max_frame_count_diff:
            cap.release()
            raise ValueError(
                f"Frame count alignment mismatch for {clip.video_path}: "
                f"video={vid_frames}, jsonl={n_jsonl} (max_diff={max_frame_count_diff})"
            )

        n_common = min(vid_frames, n_jsonl)
        target_indices = set(range(0, n_common, max(1, frame_stride)))

        sampled = 0
        exported = 0
        skipped = 0
        hu_count = 0
        fl_count = 0
        rejections: dict[str, int] = {}

        frame_idx = 0
        while frame_idx < n_common:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if frame_idx in target_indices:
                sampled += 1
                rec = json.loads(jsonl_lines[frame_idx])
                aligned, err_reason = _validate_frame_alignment(
                    rec, expected_frame_idx=frame_idx, fps=vid_fps
                )
                if not aligned:
                    skipped += 1
                    rejections[err_reason or "alignment_error"] = (
                        rejections.get(err_reason or "alignment_error", 0) + 1
                    )
                    frame_idx += 1
                    continue

                boxes, has_forklift = extract_verified_yolo_boxes(
                    rec, img_width=vid_w, img_height=vid_h, min_box_px=min_box_px
                )

                if clip.is_hard_negative and has_forklift:
                    skipped += 1
                    rejections["unverified_hard_negative_contains_forklift"] = (
                        rejections.get("unverified_hard_negative_contains_forklift", 0) + 1
                    )
                    frame_idx += 1
                    continue

                if not clip.is_hard_negative and not boxes:
                    skipped += 1
                    rejections["no_valid_target_boxes"] = (
                        rejections.get("no_valid_target_boxes", 0) + 1
                    )
                    frame_idx += 1
                    continue

                img_to_save = (
                    cv2.resize(frame_bgr, resize_wh, interpolation=cv2.INTER_AREA)
                    if resize_wh is not None and (vid_w, vid_h) != resize_wh
                    else frame_bgr
                )

                stem = f"{canon_run}__{clip.camera_name}__f{frame_idx:04d}"
                img_out = output_dir / "images" / clip.split / f"{stem}.jpg"
                lbl_out = output_dir / "labels" / clip.split / f"{stem}.txt"

                cv2.imwrite(
                    str(img_out), img_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), jpeg_quality]
                )
                lbl_text = "\n".join(b.to_yolo_line() for b in boxes)
                lbl_out.write_text(lbl_text + ("\n" if lbl_text else ""), encoding="utf-8")

                exported += 1
                hu_n = sum(1 for b in boxes if b.class_id == 0)
                fl_n = sum(1 for b in boxes if b.class_id == 1)
                hu_count += hu_n
                fl_count += fl_n
                counts_by_split[clip.split]["images"] += 1
                counts_by_split[clip.split]["human_boxes"] += hu_n
                counts_by_split[clip.split]["forklift_boxes"] += fl_n
                if clip.is_hard_negative:
                    counts_by_split[clip.split]["hard_neg_images"] += 1
                counts_by_camera[clip.camera_name] = counts_by_camera.get(clip.camera_name, 0) + 1

            frame_idx += 1

        cap.release()
        counts_by_split[clip.split]["clips"] += 1
        run_ids_by_split[clip.split].add(canon_run)
        clip_summaries.append(
            ClipExportSummary(
                run_id=canon_run,
                camera_name=clip.camera_name,
                split=clip.split,
                is_hard_negative=clip.is_hard_negative,
                video_width=vid_w,
                video_height=vid_h,
                video_fps=round(vid_fps, 3),
                video_frame_count=vid_frames,
                jsonl_frame_count=n_jsonl,
                frames_sampled=sampled,
                frames_exported=exported,
                frames_skipped=skipped,
                human_boxes=hu_count,
                forklift_boxes=fl_count,
                rejection_reasons=rejections,
            )
        )

    dataset_yaml = output_dir / "dataset.yaml"
    yaml_lines = [
        f"path: {output_dir.resolve()}",
        "train: images/train",
        "val: images/val",
        "test: images/test",
        "names:",
        "  0: human",
        "  1: forklift",
    ]
    dataset_yaml.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")

    manifest = YoloDatasetManifest(
        generated_at_utc=datetime.now(UTC).isoformat(),
        dataset_root=str(output_dir.resolve()),
        dataset_yaml_path=str(dataset_yaml.resolve()),
        classes=YOLO_CLASSES,
        frame_stride=frame_stride,
        min_box_px=min_box_px,
        jpeg_quality=jpeg_quality,
        resize_wh=list(resize_wh) if resize_wh is not None else None,
        run_ids_by_split={sp: sorted(rids) for sp, rids in run_ids_by_split.items()},
        counts_by_split=counts_by_split,
        counts_by_camera=counts_by_camera,
        total_clips_processed=len(clip_summaries),
        total_images_exported=sum(c.frames_exported for c in clip_summaries),
        total_human_boxes=sum(c.human_boxes for c in clip_summaries),
        total_forklift_boxes=sum(c.forklift_boxes for c in clip_summaries),
        verified_hard_negative_images=sum(
            counts_by_split[sp]["hard_neg_images"] for sp in ("train", "val", "test")
        ),
        clips=clip_summaries,
    )
    (output_dir / "yolo_dataset_manifest.json").write_text(
        manifest.model_dump_json(indent=2), encoding="utf-8"
    )
    return manifest
