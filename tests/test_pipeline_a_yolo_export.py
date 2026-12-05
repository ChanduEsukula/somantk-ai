"""Unit tests for Pipeline A: YOLO frame sampling, validation, and hard-negative checks."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from somantk.data.yolo_export import (
    ClipAnnotationPair,
    assert_run_grouped_clip_splits,
    classify_agent_for_yolo,
    convert_bbox_to_yolo,
    export_yolo_dataset,
)


def _write_synthetic_clip(
    video_path: Path,
    jsonl_path: Path,
    *,
    n_frames: int = 40,
    width: int = 320,
    height: int = 240,
    fps: float = 30.0,
    include_forklift: bool = True,
    include_human: bool = True,
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(video_path), fourcc, fps, (width, height))
    assert writer.isOpened()

    lines: list[str] = []
    for idx in range(n_frames):
        frame = np.full((height, width, 3), (idx * 5) % 255, dtype=np.uint8)
        writer.write(frame)

        agents: dict[str, dict] = {}
        if include_human:
            agents["/World/Characters/worker_01"] = {
                "label": {"class": "character"},
                "annotators": {
                    "bounding_box_2d_tight_fast": {
                        "x_min": 40.0 + idx,
                        "y_min": 60.0,
                        "x_max": 90.0 + idx,
                        "y_max": 180.0,
                    }
                },
            }
        if include_forklift:
            agents["/World/Robots/forklift_01"] = {
                "label": {"class": "robot"},
                "annotators": {
                    "bounding_box_2d_tight_fast": {
                        "x_min": 150.0,
                        "y_min": 80.0,
                        "x_max": 260.0,
                        "y_max": 210.0,
                    }
                },
            }
        lines.append(
            json.dumps(
                {
                    "frame_index": idx,
                    "timestamp_sec": round(idx / fps, 6),
                    "agents": agents,
                }
            )
        )
    writer.release()
    jsonl_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_class_mapping_and_bbox_normalization() -> None:
    assert classify_agent_for_yolo("/World/worker_01", {"label": {"class": "character"}}) == 0
    assert classify_agent_for_yolo("/World/forklift_01", {"label": {"class": "robot"}}) == 1
    assert classify_agent_for_yolo("/World/amr_cart_01", {"label": {"class": "robot"}}) is None
    assert classify_agent_for_yolo("/World/pallet_01", {"label": {"class": "prop"}}) is None

    box = convert_bbox_to_yolo(
        {"x_min": -10, "y_min": 20, "x_max": 100, "y_max": 120},
        img_width=200,
        img_height=200,
        class_id=1,
    )
    assert box is not None
    assert 0.0 <= box.cx <= 1.0 and 0.0 <= box.cy <= 1.0
    assert 0.0 < box.w <= 1.0 and 0.0 < box.h <= 1.0
    assert box.w == pytest.approx(0.5)

    tiny = convert_bbox_to_yolo(
        {"x_min": 10, "y_min": 10, "x_max": 14, "y_max": 14},
        img_width=200,
        img_height=200,
        class_id=0,
        min_box_px=8.0,
    )
    assert tiny is None


def test_split_leak_across_cameras_is_rejected(tmp_path: Path) -> None:
    clips = [
        ClipAnnotationPair(
            "run_01", "ceiling_00", "train", tmp_path / "a.mp4", tmp_path / "a.jsonl"
        ),
        ClipAnnotationPair("run_01", "eye_00", "test", tmp_path / "b.mp4", tmp_path / "b.jsonl"),
    ]
    with pytest.raises(ValueError, match="Run-grouped split leak"):
        assert_run_grouped_clip_splits(clips)


def test_yolo_export_and_hard_negative_verification(tmp_path: Path) -> None:
    # 1. Valid positive clip (train)
    pos_mp4 = tmp_path / "run_01.ceiling_00.mp4"
    pos_jsonl = tmp_path / "run_01.ceiling_00.jsonl"
    _write_synthetic_clip(
        pos_mp4, pos_jsonl, n_frames=40, include_forklift=True, include_human=True
    )

    # 2. Verified hard-negative clip (val: human only, NO forklift)
    hn_ok_mp4 = tmp_path / "run_02.eye_00.mp4"
    hn_ok_jsonl = tmp_path / "run_02.eye_00.jsonl"
    _write_synthetic_clip(
        hn_ok_mp4, hn_ok_jsonl, n_frames=40, include_forklift=False, include_human=True
    )

    # 3. Unverified hard-negative clip (test: falsely marked hard_negative even though forklift exists!)
    hn_bad_mp4 = tmp_path / "run_03.eye_00.mp4"
    hn_bad_jsonl = tmp_path / "run_03.eye_00.jsonl"
    _write_synthetic_clip(
        hn_bad_mp4, hn_bad_jsonl, n_frames=40, include_forklift=True, include_human=True
    )

    out_dir = tmp_path / "yolo_ds"
    manifest = export_yolo_dataset(
        [
            ClipAnnotationPair("run_01", "ceiling_00", "train", pos_mp4, pos_jsonl, False),
            ClipAnnotationPair("run_02", "eye_00", "val", hn_ok_mp4, hn_ok_jsonl, True),
            ClipAnnotationPair("run_03", "eye_00", "test", hn_bad_mp4, hn_bad_jsonl, True),
        ],
        out_dir,
        frame_stride=20,
        resize_wh=(320, 240),
        expected_video_wh=(320, 240),
    )

    # 40 frames with stride 20 -> frames 0 and 20 (2 frames/clip)
    assert manifest.counts_by_split["train"]["images"] == 2
    assert manifest.counts_by_split["train"]["human_boxes"] == 2
    assert manifest.counts_by_split["train"]["forklift_boxes"] == 2

    # Verified hard-negative exported 2 images with 0 forklift boxes
    assert manifest.counts_by_split["val"]["images"] == 2
    assert manifest.counts_by_split["val"]["forklift_boxes"] == 0
    assert manifest.verified_hard_negative_images == 2

    # Unverified hard-negative containing a forklift was rejected (0 images exported)
    assert manifest.counts_by_split["test"]["images"] == 0
    assert (out_dir / "dataset.yaml").exists()
    assert (out_dir / "yolo_dataset_manifest.json").exists()


def test_notebooks_06_and_07_have_valid_json_and_python_ast() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for nb_name in (
        "06_cv_transfer_learning_yolo.ipynb",
        "07_trajectory_forecasting_mlp_lstm_gru.ipynb",
    ):
        nb_path = repo_root / "notebooks" / "colab" / nb_name
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        assert data["nbformat"] == 4
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        assert len(code_cells) >= 4
        for cell in code_cells:
            lines = []
            for ln in cell["source"]:
                stripped = ln.lstrip()
                if stripped.startswith(("!", "%")):
                    indent = ln[: len(ln) - len(stripped)]
                    lines.append(f"{indent}pass\n")
                else:
                    lines.append(ln)
            ast.parse("".join(lines))
