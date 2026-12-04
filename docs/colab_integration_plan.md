# Somantk AI — Google Colab CUDA GPU Integration Plan

## 1. Compute Split Strategy

| Workload | MacBook Air (Apple Silicon, 16 GB RAM) | Google Colab (CUDA GPU: T4 / L4 / A100) |
|---|---|---|
| Repo development, unit tests, linting | Primary | — |
| Parquet metadata audit & split generation | Primary (6.2 MB total) | Read-only via Git |
| Single-shard inspection & E01 geometric baseline | Optional (≤5 GiB pilot) | Primary for multi-shard runs |
| Video decoding, V-JEPA 2.1 embedding extraction, E03–E06 training | Never (RAM/storage bound) | Primary |
| FastAPI + React/Three.js demo UI | Primary | Optional backend export |

## 2. Storage & Data Access Architecture (No Full Downloads)

The full dataset is ~18.57 TiB (2.24 TiB RGB + 16.33 TiB Artifacts), and even the clean `nearmiss` `multi_camera_run` RGB subset is **247.50 GiB across 51 shards**. Colab local SSD space is typically 80–200 GB (ephemeral). Therefore:

1. **WebDataset Streaming (Default for E03–E06):**
   - Stream only the exact shard paths listed in our deterministic `manifests/splits_nearmiss_v1.json` (pinned to revision `d5b88d3abcf659f304a107f4336b71b4e2159133`).
   - Decode frames on-the-fly at reduced spatial/temporal resolution (e.g., 224×224 or 256×256 at 4–6 fps for world-model encoders instead of raw 1080p @ 30 fps) to minimize memory and I/O bottlenecks.
2. **Bounded Pilot Cache (Phase 1B / E01–E02):**
   - Cache at most 1–5 approved shards (~5–25 GiB) on Colab local NVMe (`/content/cache/`) or Google Drive for fast iterative debugging of trajectory extraction and baseline models.
3. **Precomputed Lightweight Feature Caches:**
   - Extract compact per-run trajectory JSON/Parquet tables (kilobytes per run) and frozen V-JEPA 2.1 clip embeddings (megabytes per shard) onto Google Drive so downstream E04/E05 head training and calibration sweeps run in minutes without re-decoding video.

## 3. Reproducibility & Credential Hygiene

- **Code Synchronization:** Colab notebooks clone or pull a specific Git commit of Somantk AI and install the package in editable mode (`pip install -e ".[ml]"`). All core logic lives in `src/somantk/`; notebooks are thin execution wrappers only.
- **Pinned Dataset Revision:** Every Colab run reads `configs/dataset.yaml` and asserts `revision == "d5b88d3abcf659f304a107f4336b71b4e2159133"`.
- **Secrets Management:** `HF_TOKEN` is stored exclusively in Google Colab Secrets (`google.colab.userdata.get("HF_TOKEN")`) and never written to notebooks, `.env` files in Git, or logs.
- **Deterministic Seeds:** All PyTorch, NumPy, and Python RNG seeds are fixed and logged per run.

## 4. Experiment Tracking & Artifact Sync Back to Git

- **MLflow Tracking:** Log hyperparameters, split manifest SHA-256, dataset revision SHA, validation/test metrics, and calibration curves to an MLflow tracking directory synced to Google Drive (`/content/drive/MyDrive/somantk_mlruns`).
- **What Goes into Git:** Only compact JSON/Markdown evaluation summaries (`reports/`), split manifests (`manifests/`), config YAML files (`configs/`), and source code (`src/`, `tests/`).
- **What NEVER Goes into Git:** Raw `.tar`/`.mp4` files, model weights (`.pt`, `.safetensors`), large embeddings (`.npy`, `.npz`), or credentials (enforced by `.gitignore`).

## 5. Planned Colab Notebooks (Phase 1B–3)

1. `notebooks/01_phase1b_shard_inspection.ipynb` — Inspect 1 approved near-miss shard (`meta.json` + `object_detection.jsonl`), measure $t_{\text{event}}$ distribution, and export trajectory manifest.
2. `notebooks/02_extract_vjepa_embeddings.ipynb` — Stream pinned split shards and cache frozen V-JEPA 2.1 embeddings + trajectory features.
3. `notebooks/03_train_and_calibrate.ipynb` — Run E02–E05 experiments, calibration sweeps, and export JSON evaluation reports.
