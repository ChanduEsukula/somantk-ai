# Somantk AI — Artifact Acquisition & Archive Retrieval Analysis

**Date:** 2026-12-04  
**Dataset:** `nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes`  
**Pinned Revision:** `d5b88d3abcf659f304a107f4336b71b4e2159133`  
**Repository Root Verified:** `/Users/chanduesukula/data` (local Git repo initialized on branch `main`; `git remote -v` currently empty — remote origin must be attached before pushing).

---

## 1. Archive Format & Actual HTTP Range Retrieval Capabilities

Probing `artifacts/forklift_human_nearmiss/` shards directly against Hugging Face Hub resolved to `us.aws.cdn.hf.co` and empirically confirmed:

1. **HTTP Range Support (`206 Partial Content`):** `Accept-Ranges: bytes` is advertised and honored on `.tar` artifact shards.
2. **Compression:** Shards are **uncompressed POSIX `ustar`** (`magic = b'ustar\x00'`), using POSIX.1-2001 PAX extended headers (`././@PaxHeader`, type `x`) for filenames exceeding 100 bytes.
3. **True Selective Random-Access Extraction Is Feasible:** Because the `.tar` archives are uncompressed and support byte-range requests, `RemoteTarRangeReader` (`src/somantk/data/acquisition.py`) walks 512-byte TAR headers by jumping directly over skipped `.mp4` and `.npz` payloads (`next_offset = data_offset + ceil(size / 512) * 512`).
4. **Critical Outlier Discovery (`nearmiss-artifacts-00000.tar`):**
   - `nearmiss-artifacts-00000.tar`: **79,179,560,960 bytes (73.74 GiB)** — contains uncompressed ~2.49 GiB `instance_id_segmentation` entries per camera! Blindly downloading shard `00000` would exceed a 6 GiB budget by **12×**.
   - `nearmiss-artifacts-00001.tar`..`00004.tar`: **4.34–4.55 GiB** each (~3 complete 10-camera runs per shard).

---

## 2. Empirical Telemetry: Payload vs. Local Disk vs. Network Transfer

Running `RemoteTarRangeReader` on `nearmiss-artifacts-00001.tar` under a hard **6.0 GiB (`6,442,450,944` bytes)** `TransferBudget`:

| Metric | Measured Value | % of Full Shard |
|---|---:|---:|
| Full remote archive size (`nearmiss-artifacts-00001.tar`) | `4,890,439,680` B (**4.555 GiB**) | 100.00% |
| TAR header index network transfer (276 members, 367 requests, 28.1s) | `170,189` B (**166.2 KiB**) | 0.0035% |
| Selected payload size (66 files: 3 `meta.json`, 3 `metadata.txt`, 30 `camera_params.jsonl`, 30 `object_detection.jsonl`) | `75,790,576` B (**72.28 MiB**) | 1.55% |
| **Actual total network bytes transferred (index + payloads)** | **`75,960,765` B (72.44 MiB)** | **1.55%** |
| Peak local disk usage | `75,790,576` B (**72.28 MiB**) | 1.55% |
| Sequential full-shard streaming alternative (JSONL-only disk retention) | `4,890,439,680` B network / `72.28 MiB` disk | 100% network / 1.55% disk |

### Why Member-Level Breakdown Matters
Inside `nearmiss-artifacts-00001.tar` (3 runs × 10 cameras = 30 views):
- `instance_id_segmentation_mapping.jsonl`: **2,861.69 MiB** (62% of shard — skipped!)
- `rgb.mp4`: 468.17 MiB (skipped)
- `edges.mp4`: 350.22 MiB (skipped)
- `shaded_seg.mp4`: 338.81 MiB (skipped)
- `instance_id_segmentation.npz`: 273.58 MiB (skipped)
- `segmentation.mp4`: 232.27 MiB (skipped)
- `depth.mp4`: 66.62 MiB (skipped)
- **`object_detection.jsonl`**: **62.79 MiB** (2.09 MiB/camera)
- **`camera_params.jsonl`**: **9.45 MiB** (0.32 MiB/camera)
- **`meta.json` + `metadata.txt`**: **0.04 MiB**

> **Critical Distinction:** Sequential streaming (`curl | tar`) only reduces *local disk* usage while still transferring 100% of the 4.555 GiB archive over the network. By contrast, **HTTP Range TAR header jumping reduces BOTH network transfer AND local disk usage by 64.4×** (and by **~600×** if fetching only 1 reference camera's `object_detection.jsonl` per run for world-coordinate 3D targets, since all 10 cameras share the same 3D world trajectories within 1.3–5.0 cm!).

---

## 3. Exact RGB-to-Artifact Mapping & Manifest Limitations

Inspecting `metadata/manifests/manifest_nearmiss_artifacts.json` (3.27 MB):
- Maps **16,171 MP4s** across **1,642 unique simulation runs**.
- Exact overlap with `runs.parquet` clean `nearmiss` (`source_kind == "multi_camera_run"`): **1,642 / 1,642 (100.0%)**.
- Exact overlap with `extras_single_view` legacy runs: **0 / 11,768 (0.0%)**.
- **Limitation:** `manifest_nearmiss_artifacts.json` maps `hash_filename -> S3 artifact folder`, **NOT** `run_id -> artifact shard filename` or TAR byte offset. Therefore, locating a specific `run_id` inside `artifacts/` requires indexing shard TAR headers once (~166 KiB per shard, ~91 MiB total to index all 547 shards).
- **Independence from RGB Acquisition:** Confirmed **YES**. 3D physical ground-truth annotations (`meta.json`, `object_detection.jsonl`, `camera_params.jsonl`) can be acquired completely independently of RGB `.mp4` shards.

---

## 4. Estimated Scaling Costs (Selective HTTP Range vs. Sequential Streaming)

| Scale | Artifact Shards (~3 runs/shard) | Sequential Network Transfer | HTTP Range Network Transfer (All 10 Cams JSONL) | HTTP Range Network Transfer (1 Ref Cam 3D GT + `meta.json`) | RGB-Only Network Transfer (~33 runs/shard) |
|---|---:|---:|---:|---:|---:|
| **1-Shard Smoke (3 runs)** | 1 | 4.55 GiB | **72.4 MiB** *(measured)* | **~7.4 MiB** | 4.92 GiB (1 shard = 33 runs) |
| **Eligibility Audit (45 runs)** | 15 | ~68 GiB | **~1.06 GiB** | **~111 MiB** | 0 GiB (not needed) |
| **Small (100 runs)** | ~34 | ~155 GiB | **~2.4 GiB** | **~250 MiB** | ~19.7 GiB (4 shards) |
| **Research (500 runs)** | ~167 | ~760 GiB | **~11.8 GiB** | **~1.2 GiB** | ~78.7 GiB (16 shards) |
| **Full Matched (1,642 runs)** | 547 | ~2.46 TiB | **~38.7 GiB** | **~4.0 GiB** | 247.5 GiB (51 shards) |
