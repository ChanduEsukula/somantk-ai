"""Unit tests for detection (P/R/F1/IoU/duplicates) and tracking (IDSW/frags) metrics."""

from __future__ import annotations

from somantk.evaluation.metrics import GroundTruthBox, evaluate_detections_and_tracks
from somantk.perception.detector import Detection


def test_evaluate_detections_and_tracks_detects_duplicates_and_id_switch() -> None:
    gt = {
        0: [GroundTruthBox(0, "fl_0", "forklift", 10, 10, 110, 110)],
        1: [GroundTruthBox(1, "fl_0", "forklift", 20, 10, 120, 110)],
        2: [GroundTruthBox(2, "fl_0", "forklift", 30, 10, 130, 110)],
    }
    preds = {
        0: [
            Detection(10, 10, 110, 110, "forklift", 0.90),
            Detection(15, 12, 112, 112, "forklift", 0.40),  # duplicate!
        ],
        1: [Detection(20, 10, 120, 110, "forklift", 0.85)],
        2: [Detection(30, 10, 130, 110, "forklift", 0.88)],
    }
    tracks = {
        0: [(1, "forklift", (10, 10, 110, 110))],
        1: [(1, "forklift", (20, 10, 120, 110))],
        2: [(2, "forklift", (30, 10, 130, 110))],  # ID switch 1 -> 2!
    }

    rep = evaluate_detections_and_tracks(
        gt, preds, tracks, clip_name="test_clip", total_frames=3, iou_threshold=0.50
    )
    fl = rep.detection_by_class["forklift"]
    assert fl.true_positives == 3
    assert fl.duplicate_detections == 1
    assert fl.recall == 1.0
    assert rep.tracking.id_switches == 1
    assert rep.tracking.tracking_coverage == 1.0
