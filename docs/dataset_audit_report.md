# Somantk AI — Phase 1A Dataset Audit Report

- **Generated (UTC):** `2026-12-04T18:04:32.028024+00:00`
- **Hugging Face Dataset:** `nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes`
- **Pinned Revision SHA:** `d5b88d3abcf659f304a107f4336b71b4e2159133`
- **Schema Validation:** `PASS` (29,195 runs, 122,967 clips, 0 errors, 2 warnings)
- **Video Shards Downloaded:** `0` (metadata-only audit per Phase 1A constraints)

## 1. Executive Summary

Across all four scenarios, the Parquet metadata indexes record **29,195 simulation runs** and **122,967 camera clips** spanning **459 RGB WebDataset shards** totaling **2,246.05 GiB (2.193 TiB)** of raw MP4 payloads (NVIDIA README reports ~2.24 TiB including tar/JSON overhead, plus ~16.33 TiB for the artifacts tier, for ~18.57 TiB total).

For the initial target use case (`scenario == 'nearmiss'`, `hf_dir == 'forklift_human_nearmiss'`), **11,768 of 13,410 runs (87.8%)** are single-view `extras_single_view` samples with null `seed` and null `source_run_s3`. Excluding these ambiguous legacy samples yields **1,642 clean multi-camera runs** (16,171 synchronized clips across 51 RGB shards, **247.50 GiB**), of which **1,566** have the complete 10-camera rig (5 ceiling + 5 eye-level).

## 2. Scenario Distributions & Storage Requirements

| Scenario | HF Directory | Runs | Clips | RGB Shards | RGB Size (GiB) | Mean Cams/Run | Source Kinds (Runs) |
|---|---|---:|---:|---:|---:|---:|---|
| `box_pickup` | `warehouse_box_pickup` | 2,601 | 25,677 | 107 | 519.67 | 9.87 | multi_camera_run: 2,601 |
| `fire` | `warehouse_fire` | 9,064 | 44,734 | 125 | 618.56 | 4.93 | multi_camera_run: 9,064 |
| `forklift_collision` | `forklift_shelf_collision` | 4,120 | 24,617 | 114 | 558.76 | 5.97 | multi_camera_run: 4,120 |
| `nearmiss` | `forklift_human_nearmiss` | 13,410 | 27,939 | 113 | 549.05 | 2.08 | extras_single_view: 11,768, multi_camera_run: 1,642 |

### Clip & Run Size Statistics (RGB MP4 Payloads)

- **Clip size (MiB):** min=0.056, median=15.551, mean=18.704, p95=24.28, max=216.207
- **Run size (MiB):** min=0.085, median=72.177, mean=78.779, p95=206.531, max=218.026

## 3. Source-Kind & Integrity Audit

| `source_kind` | Runs | Clips | Notes |
|---|---:|---:|---|
| `multi_camera_run` | 17,427 | 111,199 | Synchronized multi-view runs with deterministic seed |
| `extras_single_view` | 11,768 | 11,768 | Excluded from initial benchmark (null seed, null source_run_s3, 1 camera) |

### Referential Integrity Checks

- Duplicate `run_id` in `runs.parquet`: `0`
- Duplicate `clip_key` in `clips.parquet`: `0`
- Orphan clips (`run_id` missing in `runs.parquet`): `0`
- Runs with `n_cameras` mismatch vs `clips.parquet`: `0`
- Duplicate non-null `seed` values across runs: `0`
- Clips with non-positive `size`: `0`

## 4. Target Benchmark Audit (`forklift_human_nearmiss`)

- **Raw runs:** 13,410
- **Excluded legacy runs (`extras_single_view`):** 11,768 runs (11,768 clips, 301.55 GiB)
- **Clean multi-camera runs:** 1,642 runs (16,171 clips, 51 RGB shards, 247.50 GiB)
- **Full-rig (10 cameras) runs:** 1,566 | **Partial-rig (<10 cameras) runs:** 76
- **Leakage-safe run-grouped split projection (70/15/15):** train=1,149, val=246, test=247 runs (all synchronized camera views of a run stay strictly in one split).

### Clean Near-Miss Camera Alias Distribution

| `camera_alias` | Clips |
|---|---:|
| `ceiling_00` | 1,619 |
| `ceiling_01` | 1,612 |
| `ceiling_02` | 1,609 |
| `ceiling_03` | 1,614 |
| `ceiling_04` | 1,621 |
| `eye_00` | 1,619 |
| `eye_01` | 1,623 |
| `eye_02` | 1,615 |
| `eye_03` | 1,622 |
| `eye_04` | 1,617 |

### Estimated Storage Budget Tiers (Clean Near-Miss RGB Only)

| Tier | Budget (GiB) | Est. Complete Runs | Est. Clips | Est. RGB Shards | Mean Run Size (MiB) |
|---|---:|---:|---:|---:|---:|
| `macbook_dev_pilot` | 5.0 | 33 | 325 | 1 | 154.35 |
| `colab_benchmark_subset` | 25.0 | 165 | 1,625 | 5 | 154.35 |
| `extended_multi_scenario` | 100.0 | 663 | 6,529 | 21 | 154.35 |

> **Note on Artifacts Tier:** Per official NVIDIA documentation, the near-miss `artifacts/` tier (depth, segmentation, edges, `instance_id_segmentation.npz`, `object_detection.jsonl`, `camera_params.jsonl`, plus repeated RGB) spans 547 shards (~2.46 TiB, roughly 4.5x larger than the RGB tier). Any shard download requires explicit approval.

## 5. Event-Level Annotation & Negative-Sample Investigation

- **Parquet `runs.parquet`/`clips.parquet` contain exact event timestamps?** `False`
- **Parquet indexes contain explicit negative-example flags?** `False`
- **Video specification (official README):** `1920x1080` at `30 fps`; clip durations: `nearmiss`=10s, `fire`=10s, `forklift_collision`=15s, `box_pickup`=15s
- **Documentation schema discrepancy:** Official README example filters `clips.scenario == 'forklift_human_nearmiss'`, whereas actual Parquet columns store `scenario == 'nearmiss'` and `hf_dir == 'forklift_human_nearmiss'`.

### Identified Research Blockers (Action Required in Phase 1B)

1. No exact event timestamp (t_event / closest-approach frame) in runs.parquet or clips.parquet. Phase 1B must inspect a single approved shard's meta.json and artifacts/object_detection.jsonl to check whether t_event is stored or must be deterministically derived from 3D world-space forklift-human bounding-box distance.
2. Every staged nearmiss run is guaranteed to contain a near-miss or direct-contact event per official README; no dedicated 'safe forklift-passes-human' negative runs are indexed in Parquet. Using box_pickup (worker only, no forklift) directly as negatives risks trivial forklift-presence shortcut learning.
3. 87.8% of raw nearmiss runs (11,768 / 13,410) are extras_single_view records with null seed, null source_run_s3, and a single cam_00 view; these must be excluded from the initial multi-view benchmark.
4. Full RGB tier is ~2.19 TiB (2.24 TiB with tar overhead) and artifacts tier is ~16.33 TiB; local MacBook Air development requires strict shard budgeting or WebDataset streaming on Google Colab.
