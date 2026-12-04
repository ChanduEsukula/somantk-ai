# Somantk AI — Google Colab Execution Guide (Expanded 1,642-Run Study)

This guide explains how to execute the expanded **Compact Google Drive Mode** dataset acquisition, architecture ablation (`h=16 / 32 / 64`), nested data-scaling curve (`18 / 100 / 300 / 500 / 1,068` runs), and end-to-end collision-prediction pipeline sequentially and resumably in Google Colab.

---

## 1. Mandatory Safeguards Enforced Across All Notebooks

1. **Global 15.0 GiB Network Transfer Cap:** `PersistentTransferLedger` (`/content/drive/MyDrive/somantk_artifacts/acquisition_ledger.json`) tracks cumulative bytes across all stages, retries, TAR header indexes, JSONLs, and RGB clips—refusing any request that would exceed 15.0 GiB.
2. **Resumable Execution:** `ResumableShardAcquirer` checkpoints completed shards to `acquisition_state.json` on Google Drive. If Colab disconnects, simply re-run the cell; already-completed shards are skipped automatically.
3. **Compact Google Drive Mode:** Raw JSONLs are compacted into `< 15 MB` of 10 Hz JSON trajectories immediately; temporary RGB MP4s are staged in Colab's ephemeral SSD (`/content/tmp_clips`) and pruned after extracting compact vision-derived tracks (`< 5 MB`).
4. **Exact Per-Camera Calibration:** `assert_camera_calibration_match` guarantees every RGB clip uses its own `{camera_alias}.camera_params.jsonl`—never another camera's calibration.
5. **100% Untouched Final Test Set:** Uses `manifests/splits_nearmiss_v2_untouched_test.json` (`1,068` train / `246` val / `328` untouched test runs; all 30 previously inspected Phase 1B–3 runs are excluded from `test`).

---

## 2. Sequential Execution Order (Click to Launch in Colab)

| Step | Notebook | Runtime | Resumable? | Expected Persistent Drive Artifacts |
|---|---|---|---|---|
| **1** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/01_dataset_acquisition.ipynb) `01_dataset_acquisition.ipynb` | CPU | Yes (`acquisition_state.json`) | `acquisition_ledger.json`, `stage_a_compact/trajectories_10hz/*.json` (~15 MB), ephemeral calibrated RGB clips |
| **2** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/02_perception_and_tracking.ipynb) `02_perception_and_tracking.ipynb` | **T4 / L4 GPU** | Yes (per-clip JSON) | `models/yolov8s-worldv2.pt`, `vision_derived_tracks/*.json` (<5 MB), measured CUDA ms/frame & VRAM |
| **3** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/03_physical_motion_forecasting.ipynb) `03_physical_motion_forecasting.ipynb` | CPU or T4 | Yes | E00 time-only shortcut vs. Constant-Velocity val metrics + 95% run-clustered CIs |
| **4** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/04_gru_training_and_evaluation.ipynb) `04_gru_training_and_evaluation.ipynb` | **T4 / L4 GPU** | Yes | **`models/gru_best_validated.pt`**, `reports/scaled_gru_benchmark_v2.json`, learning & scaling curves |
| **5** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/05_end_to_end_collision_prediction.ipynb) `05_end_to_end_collision_prediction.ipynb` | **T4 / L4 GPU** | Yes | **`outputs/colab_end_to_end_annotated.mp4`**, vision-derived CV vs. Best Validated GRU plots |

---

## 3. Secrets & Credentials

- Never hardcode tokens in notebooks.
- Optional: Store `HF_TOKEN` in **Colab Secrets** (left sidebar key icon) for higher Hugging Face Hub rate limits.
- All code is pulled from `https://github.com/ChanduEsukula/somantk-ai.git` (`main`).

---

## 4. AWS Deployment Compatibility

All core logic remains inside `src/somantk/` and packaged in [Dockerfile](Dockerfile) for Amazon ECR, EC2 GPU (`g5`/`g6`), and S3 batch/streaming execution without provisioning any cloud resources during Colab experimentation.
