"""Shared synthetic metadata fixtures for Somantk AI unit tests."""

from __future__ import annotations

import pandas as pd
import pytest

from somantk.config import AuditConfig, DatasetConfig


@pytest.fixture()
def dataset_config() -> DatasetConfig:
    return DatasetConfig(
        repo_id="nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes",
        repo_type="dataset",
        revision="d5b88d3abcf659f304a107f4336b71b4e2159133",
    )


@pytest.fixture()
def audit_config() -> AuditConfig:
    return AuditConfig()


@pytest.fixture()
def synthetic_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create small synthetic runs and clips DataFrames mirroring the real schema."""
    runs_rows: list[dict] = []
    clips_rows: list[dict] = []

    # 4 clean multi-camera near-miss runs (3 full 4-cam rigs, 1 partial 2-cam rig)
    nearmiss_specs = [
        (
            "run_nm_01",
            1001.0,
            ["ceiling_00", "ceiling_01", "eye_00", "eye_01"],
            "nearmiss-rgb-00000.tar",
        ),
        (
            "run_nm_02",
            1002.0,
            ["ceiling_00", "ceiling_01", "eye_00", "eye_01"],
            "nearmiss-rgb-00000.tar",
        ),
        (
            "run_nm_03",
            1003.0,
            ["ceiling_00", "ceiling_01", "eye_00", "eye_01"],
            "nearmiss-rgb-00001.tar",
        ),
        ("run_nm_04", 1004.0, ["ceiling_00", "eye_00"], "nearmiss-rgb-00001.tar"),
    ]
    for run_id, seed, cams, shard in nearmiss_specs:
        clip_keys = [f"{run_id}.{c}" for c in cams]
        clip_size = 15 * 1024 * 1024  # 15 MiB each
        runs_rows.append(
            {
                "run_id": run_id,
                "scenario": "nearmiss",
                "hf_dir": "forklift_human_nearmiss",
                "source_kind": "multi_camera_run",
                "seed": seed,
                "n_cameras": len(cams),
                "total_bytes": clip_size * len(cams),
                "source_run_s3": f"s3://bucket/{run_id}/",
                "shard_name": shard,
                "shard_path_in_repo": f"rgb/forklift_human_nearmiss/{shard}",
                "clip_keys": clip_keys,
            }
        )
        for cam, ck in zip(cams, clip_keys, strict=True):
            clips_rows.append(
                {
                    "clip_key": ck,
                    "run_id": run_id,
                    "scenario": "nearmiss",
                    "hf_dir": "forklift_human_nearmiss",
                    "source_kind": "multi_camera_run",
                    "seed": seed,
                    "camera_alias": cam,
                    "camera_source": f"_World_Cameras_{cam}",
                    "source_rgb_s3": f"s3://bucket/{run_id}/{cam}/rgb.mp4",
                    "hash_filename": f"{ck}_rgb.mp4",
                    "size": clip_size,
                    "shard_name": shard,
                    "shard_path_in_repo": f"rgb/forklift_human_nearmiss/{shard}",
                }
            )

    # 2 legacy single-view near-miss runs (null seed, null source_run_s3)
    for idx in (1, 2):
        run_id = f"run_legacy_{idx:02d}"
        ck = f"{run_id}.cam_00"
        clip_size = 20 * 1024 * 1024
        shard = "nearmiss-rgb-00099.tar"
        runs_rows.append(
            {
                "run_id": run_id,
                "scenario": "nearmiss",
                "hf_dir": "forklift_human_nearmiss",
                "source_kind": "extras_single_view",
                "seed": None,
                "n_cameras": 1,
                "total_bytes": clip_size,
                "source_run_s3": None,
                "shard_name": shard,
                "shard_path_in_repo": f"rgb/forklift_human_nearmiss/{shard}",
                "clip_keys": [ck],
            }
        )
        clips_rows.append(
            {
                "clip_key": ck,
                "run_id": run_id,
                "scenario": "nearmiss",
                "hf_dir": "forklift_human_nearmiss",
                "source_kind": "extras_single_view",
                "seed": None,
                "camera_alias": "cam_00",
                "camera_source": "single_view",
                "source_rgb_s3": f"s3://bucket/{run_id}/rgb.mp4",
                "hash_filename": f"{ck}_rgb.mp4",
                "size": clip_size,
                "shard_name": shard,
                "shard_path_in_repo": f"rgb/forklift_human_nearmiss/{shard}",
            }
        )

    # 1 clean box_pickup multi-camera run
    bp_cams = ["cam_00", "cam_01"]
    bp_keys = [f"run_bp_01.{c}" for c in bp_cams]
    bp_size = 10 * 1024 * 1024
    runs_rows.append(
        {
            "run_id": "run_bp_01",
            "scenario": "box_pickup",
            "hf_dir": "warehouse_box_pickup",
            "source_kind": "multi_camera_run",
            "seed": 2001.0,
            "n_cameras": 2,
            "total_bytes": bp_size * 2,
            "source_run_s3": "s3://bucket/run_bp_01/",
            "shard_name": "box_pickup-rgb-00000.tar",
            "shard_path_in_repo": "rgb/warehouse_box_pickup/box_pickup-rgb-00000.tar",
            "clip_keys": bp_keys,
        }
    )
    for cam, ck in zip(bp_cams, bp_keys, strict=True):
        clips_rows.append(
            {
                "clip_key": ck,
                "run_id": "run_bp_01",
                "scenario": "box_pickup",
                "hf_dir": "warehouse_box_pickup",
                "source_kind": "multi_camera_run",
                "seed": 2001.0,
                "camera_alias": cam,
                "camera_source": f"_World_Cameras_{cam}",
                "source_rgb_s3": f"s3://bucket/run_bp_01/{cam}/rgb.mp4",
                "hash_filename": f"{ck}_rgb.mp4",
                "size": bp_size,
                "shard_name": "box_pickup-rgb-00000.tar",
                "shard_path_in_repo": "rgb/warehouse_box_pickup/box_pickup-rgb-00000.tar",
            }
        )

    return pd.DataFrame(runs_rows), pd.DataFrame(clips_rows)
