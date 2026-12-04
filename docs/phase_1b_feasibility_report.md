# Somantk AI — Phase 1B Feasibility & Smoke-Test Report

**Date:** 2026-12-04  
**Inspected Shard:** `artifacts/forklift_human_nearmiss/nearmiss-artifacts-00001.tar` (pinned revision `d5b88d3abcf659f304a107f4336b71b4e2159133`)  
**Hard Transfer Limit:** `6.0 GiB` | **Actual Network Bytes Transferred:** `75,960,765` bytes (**72.44 MiB**, 1.18% of budget)  
**Machine-Readable Audit Output:** `reports/phase_1b_smoke_audit.json`

> **Statistical Scope Disclaimer:** This report reflects a **1-shard schema and feasibility smoke test (3 runs)**. Dataset-wide eligibility (e.g., percentage of runs with $t_{\text{closest}} \ge 4.0\text{ s}$) MUST NOT be inferred from 3 runs.

---

## 1. Smoke-Test Run Results (`nearmiss-artifacts-00001.tar`)

| Canonical `run_id` | Matched in `runs.parquet` | Cams | Frames / Cam | Max Cross-Cam OBB Diff | Start Sep | Min Sep | $t_{\text{closest}}$ | Valid Horizon Frames (`1s`/`2s`/`3s`) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `01021d3989e38beb3395_run_10_seed_213384163` | `True` | 10 | 300 (sync) | `0.0128 m` | `5.97 m` | `1.37 m` | `7.53 s` | `270 / 240 / 210` |
| `0137e00c677a4118e887_run_2_seed_1276653305` | `True` | 10 | 300 (sync) | `0.0182 m` | `5.09 m` | `2.51 m` | `3.50 s` | `270 / 240 / 210` |
| `00f2bbb80d7badad0134_run_25_seed_750796930` | `True` | 10 | 300 (sync) | `0.0504 m` | `4.56 m` | `2.09 m` | `3.73 s` | `270 / 240 / 210` |

---

## 2. Validated Physical Annotation Fields & Caveats

### Confirmed Usable Fields
- **Physical Units & Resolution:** `metersPerSceneUnit = 1.0` (verified meters), `renderProductResolution = [1920, 1080]`, Z-up world frame (worker height ~1.70 m, forklift height ~2.93 m, length ~3.03 m, width ~1.13 m).
- **Camera Synchronization:** All 10 cameras have exactly 300 frames (10.0 s at uniform 30 fps) with 1.3–5.0 cm cross-camera 3D OBB center agreement.
- **Persistent Object Identities:** USD `prim_path` (`Worker_0` / `character`, `Forklift` / `robot`) is persistent across 300/300 frames in all 3 runs.
- **Camera Intrinsics & Extrinsics:** `cameraProjection`, `cameraViewTransform`, `cameraFocalLength`, `cameraAperture` present per frame in `camera_params.jsonl`.
- **2D Bounding Boxes:** `bounding_box_2d_tight_fast` and `bounding_box_2d_loose_fast` present per agent per frame.

### Discovered Caveats & Data Traps
1. **`occlusionRatio` Is Unpopulated (`-1.0`):** Both 2D and 3D `_fast` annotators emit `-1.0` sentinel values. Occlusion/truncation slicing must instead be computed from 2D bbox visibility/area/border-clipping.
2. **No Explicit Wall-Clock Timestamps:** Frame timing is implicit (`frame_index / 30.0` s).
3. **Privileged Simulator Fields (`metro_agent_data`):** `current_task_name` (`"Idle"`, `"turn_left"`) and `speed` (nominal parameter `150.0` even during `"Idle"`, NOT instantaneous m/s velocity) must be banned from all model inputs.
4. **Early $t_{\text{closest}}$ in 2 of 3 Smoke Runs:** Runs 2 and 3 reached closest approach at `3.50 s` and `3.73 s`. While continuous future separation $d_{\min}(t; H)$ remains valid across 210–270 frames/run, pre-closest-approach 3.0 s anticipation windows require $t_{\text{closest}} \ge W + 3.0\text{ s}$ (e.g., $\ge 4.0\text{ s}$ for a 1 s observation window).

---

## 3. Proposed Phase 1B.2: Statistically Meaningful Eligibility Audit (Requires Budget Approval)

Because 3 runs cannot establish dataset-wide $t_{\text{closest}}$ or $d_{\min}$ distributions, we propose a lightweight, stratified **45-run eligibility audit** across **15 uniformly spaced artifact shards** (skipping outlier `00000.tar`, sampling e.g. shards `00010, 00045, 00080, ..., 00500`):
- **Mode:** HTTP Range TAR header jumping extracting **only `meta.json` + 1 reference camera's `object_detection.jsonl` + `camera_params.jsonl`** per run.
- **Estimated Network Transfer:** **~115 MiB total** (~2.5 MiB/run × 45 runs + ~2.5 MiB TAR header indexes) — **< 2% of a 6 GiB budget** and **~7 minutes** wall-clock time.
- **Decision Metric:** Measure empirical distribution of $t_{\text{closest}}$, $d_{\min}$, 2D visibility across `ceiling` vs. `eye` views, and run-to-run variability before approving any multi-shard RGB download.

---

## 4. Phase 2 Readiness Recommendation: **CONDITIONAL GO**

- **What Is Proven (GO):**
  - Selective HTTP Range TAR extraction works cleanly on HF Hub (`64.4×` transfer savings), decoupling 3D annotation acquisition from RGB video acquisition.
  - 100% of clean `multi_camera_run` runs (1,642 / 1,642) map to `manifest_nearmiss_artifacts.json`, and nested run-grouped splits (`manifests/splits_nearmiss_v1.json`) pass zero-leakage assertions.
  - Physical units (meters), 3D OBBs, persistent IDs, camera intrinsics/extrinsics, and 10-camera synchronization are all verified and clean.
- **Condition Required Before Phase 2 Training / RGB Downloads:**
  - Approve and execute the **~115 MiB 45-run stratified eligibility audit (Phase 1B.2)** to confirm the dataset-wide distribution of $t_{\text{closest}}$ and $d_{\min}$ (and verify whether `nearmiss-artifacts-00000.tar` is the only 73 GiB outlier). Once confirmed, proceed directly to Phase 2 (E00/E01/E02 baselines on `pilot_30` → `small_100` → `research_500`).
