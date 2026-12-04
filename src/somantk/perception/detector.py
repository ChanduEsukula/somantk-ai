"""Open-vocabulary warehouse object detector (person + forklift).

Uses Ultralytics YOLO-World (`yolov8s-worldv2`) with prompt ensembling for
forklifts because standard COCO 80-class detectors do not include a forklift
class. Applies class-aware NMS to merge synonym detections cleanly.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PROMPTS: tuple[str, ...] = (
    "person",
    "forklift",
    "yellow forklift",
    "forklift truck",
    "industrial vehicle",
)

CANONICAL_CLASS_MAP: dict[str, str] = {
    "person": "person",
    "worker": "person",
    "forklift": "forklift",
    "yellow forklift": "forklift",
    "forklift truck": "forklift",
    "industrial vehicle": "forklift",
}


@dataclass(frozen=True)
class Detection:
    """Single 2D bounding-box detection in pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_name: str
    confidence: float
    raw_label: str = ""

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)


def box_iou_xyxy(a: Detection, b: Detection) -> float:
    """Compute Intersection-over-Union (IoU) between two detections."""
    ix1 = max(a.x1, b.x1)
    iy1 = max(a.y1, b.y1)
    ix2 = min(a.x2, b.x2)
    iy2 = min(a.y2, b.y2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a.x2 - a.x1) * max(0.0, a.y2 - a.y1)
    area_b = max(0.0, b.x2 - b.x1) * max(0.0, b.y2 - b.y1)
    return inter / max(1e-6, area_a + area_b - inter)


def class_aware_nms(detections: list[Detection], iou_threshold: float = 0.45) -> list[Detection]:
    """Suppress overlapping duplicate boxes belonging to the same canonical class."""
    if not detections:
        return []
    kept: list[Detection] = []
    by_class: dict[str, list[Detection]] = {}
    for det in detections:
        by_class.setdefault(det.class_name, []).append(det)

    for dets in by_class.values():
        ordered = sorted(dets, key=lambda d: d.confidence, reverse=True)
        while ordered:
            best = ordered.pop(0)
            kept.append(best)
            ordered = [d for d in ordered if box_iou_xyxy(best, d) < iou_threshold]
    return kept


class OpenVocabWarehouseDetector:
    """Prompt-ensembled YOLO-World detector for warehouse humans and forklifts."""

    def __init__(
        self,
        weights_path: str | Path = "raw/models/yolov8s-worldv2.pt",
        prompts: tuple[str, ...] = DEFAULT_PROMPTS,
        conf_threshold: float = 0.08,
        nms_iou: float = 0.45,
        imgsz: int = 640,
        device: str | None = None,
    ) -> None:
        import torch
        from ultralytics import YOLOWorld

        self.weights_path = str(weights_path)
        self.prompts = list(prompts)
        self.conf_threshold = conf_threshold
        self.nms_iou = nms_iou
        self.imgsz = imgsz
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")

        self._model: Any = YOLOWorld(self.weights_path)
        self._model.set_classes(self.prompts)

    def detect(self, frame_bgr: np.ndarray) -> tuple[list[Detection], float]:
        """Run inference on one BGR frame; return (canonical detections, latency_ms)."""
        t0 = time.perf_counter()
        result = self._model.predict(
            frame_bgr,
            device=self.device,
            conf=self.conf_threshold,
            imgsz=self.imgsz,
            verbose=False,
        )[0]
        latency_ms = (time.perf_counter() - t0) * 1000.0

        raw_dets: list[Detection] = []
        boxes = result.boxes
        if boxes is not None and len(boxes) > 0:
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), conf, cid in zip(xyxy, confs, clss, strict=True):
                raw_label = str(result.names[int(cid)])
                canonical = CANONICAL_CLASS_MAP.get(raw_label.lower(), raw_label.lower())
                raw_dets.append(
                    Detection(
                        x1=float(x1),
                        y1=float(y1),
                        x2=float(x2),
                        y2=float(y2),
                        class_name=canonical,
                        confidence=float(conf),
                        raw_label=raw_label,
                    )
                )

        return class_aware_nms(raw_dets, iou_threshold=self.nms_iou), latency_ms
