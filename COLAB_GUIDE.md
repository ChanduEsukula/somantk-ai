# Somantk AI — Google Colab Execution Guide

This guide explains how to run the five self-contained Somantk AI Google Colab notebooks (`notebooks/colab/01_*.ipynb` through `05_*.ipynb`) on NVIDIA T4 / L4 / A100 Colab GPUs (with automatic MPS/CPU fallback).

All notebooks reuse the existing `src/somantk/` Python modules directly—zero duplicated logic, zero hardcoded credentials, and zero full-archive downloads.

---

## 1. Prerequisites & Colab Setup

1. **Push Somantk AI to GitHub** (if not already pushed):
   ```bash
   git remote add origin https://github.com/ChanduEsukula/somantk-ai.git
   git push -u origin main
   ```
2. **Open a notebook in Google Colab:** Upload any `.ipynb` from `notebooks/colab/` or open directly via `https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/01_dataset_acquisition.ipynb`.
3. **Select GPU Runtime:** `Runtime → Change runtime type → T4 GPU` (Free Tier) or `L4 GPU` (Colab Pro). All notebooks automatically fall back to CPU if no GPU is attached.
4. **Configure Repository URL & Optional Secrets (Never Hardcode Credentials):**
   - Set `REPO_URL` in Cell 1 (or `os.environ["SOMANTK_REPO_URL"]`) to your GitHub repo URL.
   - *(Optional, for higher Hugging Face rate limits)* Add `HF_TOKEN` in **Colab Secrets** (key icon on left sidebar) with notebook access enabled. The dataset is public (`gated: False`), so anonymous downloads also work.
5. **Google Drive Persistence:** When `USE_GOOGLE_DRIVE = True`, all extracted clips, JSONL trajectories, YOLO-World weights, GRU checkpoints, and annotated MP4s persist under `/content/drive/MyDrive/somantk_artifacts/`.

---

## 2. Notebook Execution Order & Expected Artifacts

| Order | Notebook | Recommended Runtime | Network Transfer | Expected Persistent Artifacts (Google Drive) |
|---|---|---|---|---|
| **1** | [01_dataset_acquisition.ipynb](notebooks/colab/01_dataset_acquisition.ipynb) | CPU or T4 | ~55 MiB (cap: 250 MiB) | `colab_sample_shard_00001/*.rgb.mp4`, `.object_detection.jsonl`, `.camera_params.jsonl`, `manifests/dataset_provenance.json` |
| **2** | [02_perception_and_tracking.ipynb](notebooks/colab/02_perception_and_tracking.ipynb) | **T4 / L4 GPU** | ~25 MiB (`yolov8s-worldv2.pt` + CLIP) | `models/yolov8s-worldv2.pt`, inline tracked frames & GPU latency plots |
| **3** | [03_physical_motion_forecasting.ipynb](notebooks/colab/03_physical_motion_forecasting.ipynb) | CPU or T4 | 0 MiB (reuses NB 01) | Ground-plane projection error summary, BEV trajectory & TTCA plots |
| **4** | [04_gru_training_and_evaluation.ipynb](notebooks/colab/04_gru_training_and_evaluation.ipynb) | **T4 / L4 GPU** (or CPU ~15s) | ~59 MiB (30 runs JSONL-only) | `phase3_trajectories/nearmiss/*.jsonl`, **`models/gru_trajectory_phase3.pt`**, CV vs. GRU ADE/FDE comparison plots |
| **5** | [05_end_to_end_collision_prediction.ipynb](notebooks/colab/05_end_to_end_collision_prediction.ipynb) | **T4 / L4 GPU** | 0 MiB (reuses NB 01 & 04) | **`outputs/colab_annotated_demo.mp4`**, `outputs/colab_annotated_summary.json`, vision-derived CV vs. GRU separation plot |

---

## 3. Locally Verified vs. Colab-Only Functionality

### Verified Locally (MacBook Air Apple Silicon + `pytest`)
- All 5 `.ipynb` files validated for JSON/nbformat structure, Python AST syntax across every code cell, and exact import resolution against `src/somantk/`.
- All underlying `somantk` modules (`download_metadata_indexes`, `RemoteTarRangeReader`, `TransferBudget`, `OpenVocabWarehouseDetector`, `ByteTracker`, `CalibratedCamera`, `CollisionRiskEngine`, `GRUTrajectoryPredictor`, `process_video`) are locally verified with **25 passing unit tests** and real end-to-end runs on Apple Silicon MPS.

### Must Be Executed in Google Colab (Cannot Be Verified Locally)
- `google.colab.drive.mount("/content/drive")` and `google.colab.files.upload()` / `google.colab.userdata.get("HF_TOKEN")`.
- Live NVIDIA **CUDA (T4 / L4 / A100)** inference and training latency benchmarks.
- Live `git clone` of your public/private GitHub repository inside `/content/somantk-ai`.

---

## 4. Preserving AWS Deployment Compatibility

Because all 5 notebooks are thin wrappers around `src/somantk/` (with zero business logic trapped inside notebooks), the exact same pipeline runs unchanged inside our AWS-ready [Dockerfile](Dockerfile) for **Amazon ECR / EC2 (g5/g6 GPU) / S3** batch or streaming deployment.
