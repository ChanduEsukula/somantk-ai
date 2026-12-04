"""Unit tests for ByteTrack two-stage tracker and class-aware NMS."""

from __future__ import annotations

from somantk.dynamics.tracker import ByteTracker
from somantk.perception.detector import Detection, class_aware_nms


def test_class_aware_nms_merges_overlapping_same_class() -> None:
    dets = [
        Detection(10, 10, 110, 110, "forklift", 0.70, "forklift"),
        Detection(12, 12, 112, 112, "forklift", 0.50, "yellow forklift"),
        Detection(10, 10, 110, 110, "person", 0.60, "person"),
    ]
    kept = class_aware_nms(dets, iou_threshold=0.45)
    assert len(kept) == 2
    assert {d.class_name for d in kept} == {"forklift", "person"}


def test_bytetrack_preserves_id_across_low_confidence_dip() -> None:
    tracker = ByteTracker(fps=10.0, high_thresh=0.30, low_thresh=0.10)

    # Frame 0 & 1: high-confidence detection moving right by +10 px/frame (+100 px/s)
    t0 = tracker.update([Detection(100, 100, 180, 180, "forklift", 0.80)], frame_index=0)
    assert len(t0) == 1
    orig_id = t0[0].track_id

    t1 = tracker.update([Detection(110, 100, 190, 180, "forklift", 0.75)], frame_index=1)
    assert len(t1) == 1
    assert t1[0].track_id == orig_id
    assert t1[0].vx > 0.0

    # Frame 2: confidence dips to 0.15 (below high_thresh, above low_thresh) -> Stage 2 recovery!
    t2 = tracker.update([Detection(120, 100, 200, 180, "forklift", 0.15)], frame_index=2)
    assert len(t2) == 1
    assert t2[0].track_id == orig_id
    assert t2[0].hits == 3
    assert tracker.total_tracks_created == 1
