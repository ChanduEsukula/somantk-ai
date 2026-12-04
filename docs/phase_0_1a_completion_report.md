# Somantk AI — Phase 0 & Phase 1A Completion Report

**Date:** 2026-12-04  
**Scope:** Phase 0 (Repository & Engineering Foundation) and Phase 1A (Metadata-Only Dataset Audit & Research Protocol)  
**Status:** Complete — Ready for Phase 1B Approval Gate

---

## 1. Acceptance Criteria Checklist

| Criterion | Status | Evidence |
|---|---|---|
| No full dataset downloaded | PASS | Only `metadata/runs.parquet` (1.79 MB) and `metadata/clips.parquet` (4.37 MB) downloaded. |
| No unapproved large video downloads | PASS | `0` `.tar` or `.mp4` files downloaded; hard safety guardrail enforced in `downloader.py` and `configs/dataset.yaml`. |
| No invented dataset annotations | PASS | All numbers derived strictly from real Parquet indexes and official HF README; missing `t_event` explicitly flagged as a blocker. |
| Dataset revision and provenance recorded | PASS | Pinned to `d5b88d3abcf659f304a107f4336b71b4e2159133` with SHA-256 checksums in `manifests/dataset_provenance.json`. |
| Research blockers explicitly identified | PASS | Documented in `docs/dataset_audit_report.md` and `docs/research_protocol.md`. |
| All unit tests and lint checks pass | PASS | Verified via `pytest`, `ruff check`, and `ruff format --check`. |
| Commands documented and reproducible | PASS | Documented in `README.md` and enforced in `.github/workflows/ci.yml`. |

---

## 2. Key Dataset Findings (Pinned Revision `d5b88d3abcf659f304a107f4336b71b4e2159133`)

- **Scale:** 29,195 runs and 122,967 camera clips across 459 RGB shards (**2,246.05 GiB / 2.193 TiB** raw MP4 payloads; ~2.24 TiB RGB + ~16.33 TiB Artifacts = ~18.57 TiB total per NVIDIA README).
- **Schema Integrity:** 0 duplicate `run_id`, 0 duplicate `clip_key`, 0 orphan clips, 0 camera-count mismatches, 0 duplicate non-null `seed` values.
- **Legacy Sample Exclusion:** In `nearmiss` (`forklift_human_nearmiss`), **11,768 / 13,410 runs (87.8%)** are `extras_single_view` (null `seed`, null `source_run_s3`, single `cam_00` view). Excluding them yields **1,642 clean multi-camera runs** (16,171 clips, 51 RGB shards, **247.50 GiB**), with **1,566** full 10-camera runs (5 ceiling + 5 eye-level).
- **Documentation Discrepancy Found:** NVIDIA's README snippet filters `clips.scenario == "forklift_human_nearmiss"`, whereas the actual Parquet indexes store `scenario == "nearmiss"` and `hf_dir == "forklift_human_nearmiss"`.

---

## 3. Unresolved Risks & Research Blockers

1. **Missing Event Timestamps in Parquet:** Exact near-miss onset / closest-approach timestamp ($t_{\text{event}}$) is not in `runs.parquet` or `clips.parquet`. Must inspect `meta.json` and `object_detection.jsonl` in 1 approved shard in Phase 1B.
2. **Genuine Negative Examples:** Every `nearmiss` run stages a near-miss or contact event; `box_pickup` lacks forklifts. Naive cross-scenario classification would suffer from forklift-presence shortcut learning.
3. **Storage & Bandwidth Constraints:** Even a single RGB or artifact shard is ~5 GiB; multi-shard experiments must stream via WebDataset on Google Colab rather than materializing locally on the 16 GB MacBook Air.
4. **Sim-to-Real Gap:** All scenes are Isaac Sim synthetic renders from a single warehouse layout family.

---

## 4. Proposed Next Phase: Phase 1B (Requires Explicit User Approval)

Before downloading any video or artifact shard, we request approval to:
1. Download **1 single near-miss artifacts shard** (`artifacts/forklift_human_nearmiss/nearmiss-artifacts-00000.tar`, ~5 GiB) — which is self-contained and includes RGB MP4s, `meta.json`, `object_detection.jsonl`, and `camera_params.jsonl` — OR stream its `meta.json` + `object_detection.jsonl` entries in Google Colab.
2. Audit `meta.json` and 3D forklift–human separation curves $d_{\text{3D}}(t)$ to deterministically define $t_{\text{event}}$ and verify available pre-event negative window lengths.
3. Generate and freeze deterministic run-grouped split manifests (`train` / `val` / `test`) with automated anti-leakage unit tests.
