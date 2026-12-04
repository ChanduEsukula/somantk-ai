"""Quantitative detection, tracking, and trajectory forecasting evaluation metrics."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel, Field
from scipy.optimize import linear_sum_assignment

from somantk.perception.detector import Detection


@dataclass(frozen=True)
class GroundTruthBox:
    """Single 2D ground-truth box with persistent simulator object ID."""

    frame_index: int
    object_id: str
    class_name: str
    x1: float
    y1: float
    x2: float
    y2: float


class ClassDetectionMetrics(BaseModel):
    """Precision, recall, F1, mean IoU, and duplicate detection stats for one class."""

    class_name: str
    gt_count: int
    pred_count: int
    true_positives: int
    false_positives: int
    false_negatives: int
    duplicate_detections: int
    precision: float
    recall: float
    f1: float
    mean_iou: float


class TrackingMetrics(BaseModel):
    """Multi-object tracking consistency metrics."""

    gt_objects: int
    gt_observations: int
    matched_observations: int
    unique_track_ids_matched: int
    id_switches: int
    fragmentations: int
    tracking_coverage: float
    avg_tracks_per_gt_object: float


class ClipEvaluationReport(BaseModel):
    """Combined detection + tracking evaluation for one video clip."""

    clip_name: str
    total_frames: int
    iou_threshold: float
    detection_by_class: dict[str, ClassDetectionMetrics] = Field(default_factory=dict)
    tracking: TrackingMetrics


def _iou_xyxy(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(1e-6, area_a + area_b - inter)


def evaluate_detections_and_tracks(
    gt_by_frame: dict[int, list[GroundTruthBox]],
    preds_by_frame: dict[int, list[Detection]],
    tracks_by_frame: dict[int, list[tuple[int, str, tuple[float, float, float, float]]]],
    *,
    clip_name: str,
    total_frames: int,
    iou_threshold: float = 0.50,
    duplicate_iou_threshold: float = 0.30,
) -> ClipEvaluationReport:
    """Evaluate 2D detections (P/R/F1/IoU/duplicates) and tracking (IDSW/fragmentation)."""
    classes = sorted({g.class_name for gs in gt_by_frame.values() for g in gs})
    det_metrics: dict[str, ClassDetectionMetrics] = {}

    for cls in classes:
        tp = fp = fn = dup = 0
        ious: list[float] = []
        gt_total = pred_total = 0

        for f in range(total_frames):
            gts = [g for g in gt_by_frame.get(f, []) if g.class_name == cls]
            preds = [p for p in preds_by_frame.get(f, []) if p.class_name == cls]
            gt_total += len(gts)
            pred_total += len(preds)

            if not gts:
                fp += len(preds)
                continue
            if not preds:
                fn += len(gts)
                continue

            mat = np.zeros((len(gts), len(preds)), dtype=np.float64)
            for i, g in enumerate(gts):
                for j, p in enumerate(preds):
                    mat[i, j] = _iou_xyxy((g.x1, g.y1, g.x2, g.y2), (p.x1, p.y1, p.x2, p.y2))

            row_ind, col_ind = linear_sum_assignment(1.0 - mat)
            matched_preds: set[int] = set()
            matched_gts: set[int] = set()
            for r, c in zip(row_ind, col_ind, strict=True):
                if mat[r, c] >= iou_threshold:
                    tp += 1
                    ious.append(float(mat[r, c]))
                    matched_gts.add(int(r))
                    matched_preds.add(int(c))

            fn += len(gts) - len(matched_gts)
            for j in range(len(preds)):
                if j not in matched_preds:
                    fp += 1
                    # Duplicate if unmatched pred overlaps an already-matched GT box
                    if any(mat[r, j] >= duplicate_iou_threshold for r in matched_gts):
                        dup += 1

        prec = tp / max(1, tp + fp)
        rec = tp / max(1, tp + fn)
        f1 = 2 * prec * rec / max(1e-9, prec + rec)
        det_metrics[cls] = ClassDetectionMetrics(
            class_name=cls,
            gt_count=gt_total,
            pred_count=pred_total,
            true_positives=tp,
            false_positives=fp,
            false_negatives=fn,
            duplicate_detections=dup,
            precision=round(prec, 4),
            recall=round(rec, 4),
            f1=round(f1, 4),
            mean_iou=round(float(np.mean(ious)) if ious else 0.0, 4),
        )

    # Tracking consistency evaluation (ID switches, fragmentation, coverage)
    gt_obs = 0
    matched_obs = 0
    id_switches = 0
    fragmentations = 0
    last_track_id_for_gt: dict[str, int] = {}
    was_tracked_prev_frame: dict[str, bool] = defaultdict(bool)
    seen_tracks_per_gt: dict[str, set[int]] = defaultdict(set)
    all_gt_ids: set[str] = set()
    all_matched_track_ids: set[int] = set()

    for f in range(total_frames):
        gts = gt_by_frame.get(f, [])
        trks = tracks_by_frame.get(f, [])
        gt_obs += len(gts)
        for g in gts:
            all_gt_ids.add(g.object_id)

        if not gts:
            continue

        matched_gt_this_frame: dict[str, int] = {}
        if trks:
            mat = np.zeros((len(gts), len(trks)), dtype=np.float64)
            for i, g in enumerate(gts):
                for j, (_tid, tcls, tbox) in enumerate(trks):
                    if g.class_name != tcls:
                        continue
                    mat[i, j] = _iou_xyxy((g.x1, g.y1, g.x2, g.y2), tbox)
            row_ind, col_ind = linear_sum_assignment(1.0 - mat)
            for r, c in zip(row_ind, col_ind, strict=True):
                if mat[r, c] >= 0.30:  # Standard tracking association IoU
                    gid = gts[r].object_id
                    tid = trks[c][0]
                    matched_gt_this_frame[gid] = tid

        for g in gts:
            gid = g.object_id
            if gid in matched_gt_this_frame:
                tid = matched_gt_this_frame[gid]
                matched_obs += 1
                all_matched_track_ids.add(tid)
                seen_tracks_per_gt[gid].add(tid)
                if gid in last_track_id_for_gt and last_track_id_for_gt[gid] != tid:
                    id_switches += 1
                if gid in last_track_id_for_gt and not was_tracked_prev_frame[gid]:
                    fragmentations += 1
                last_track_id_for_gt[gid] = tid
                was_tracked_prev_frame[gid] = True
            else:
                was_tracked_prev_frame[gid] = False

    n_gt_obj = len(all_gt_ids)
    avg_trks = (
        float(np.mean([len(seen_tracks_per_gt[g]) for g in all_gt_ids])) if n_gt_obj > 0 else 0.0
    )

    tracking = TrackingMetrics(
        gt_objects=n_gt_obj,
        gt_observations=gt_obs,
        matched_observations=matched_obs,
        unique_track_ids_matched=len(all_matched_track_ids),
        id_switches=id_switches,
        fragmentations=fragmentations,
        tracking_coverage=round(matched_obs / max(1, gt_obs), 4),
        avg_tracks_per_gt_object=round(avg_trks, 2),
    )

    return ClipEvaluationReport(
        clip_name=clip_name,
        total_frames=total_frames,
        iou_threshold=iou_threshold,
        detection_by_class=det_metrics,
        tracking=tracking,
    )
