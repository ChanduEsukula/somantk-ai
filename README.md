# Somantk AI

**Uncertainty-Aware Physical Interaction Forecasting Using Visual World Models**  
*Intelligence for the Physical World.*

[![CI](https://github.com/ChanduEsukula/somantk-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/ChanduEsukula/somantk-ai/actions/workflows/ci.yml)

Somantk AI is an open-source Physical AI research and video-intelligence platform that processes multi-view warehouse video, detects and tracks forklifts and human workers, projects observations onto a calibrated 3D ground plane, and forecasts short-horizon physical separation and collision risk 1–3 seconds ahead.

> **Research & Portfolio Scope:** Non-commercial MS in AI portfolio project built on NVIDIA's multi-view synthetic warehouse operations dataset (`nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes`, pinned revision `d5b88d3abcf659f304a107f4336b71b4e2159133`). All metrics below come strictly from actual local/Colab runs—zero fabricated results, zero full-dataset downloads.

---

## Run in Google Colab

All seven self-contained notebooks reuse `src/somantk/` directly, support NVIDIA T4 / L4 / A100 GPUs (with CPU fallback), and persist artifacts to Google Drive. See [COLAB_GUIDE.md](COLAB_GUIDE.md) for setup details.

| # | Notebook | Focus | Launch |
|---|---|---|---|
| **01** | `01_dataset_acquisition.ipynb` | Pinned metadata + HTTP Range selective MP4/JSONL extraction + playback | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/01_dataset_acquisition.ipynb) |
| **02** | `02_perception_and_tracking.ipynb` | CUDA verification + YOLO-World open-vocab detection + ByteTrack + FPS benchmark | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/02_perception_and_tracking.ipynb) |
| **03** | `03_physical_motion_forecasting.ipynb` | Camera calibration (`z=0` ray projection) + constant-velocity TTCA & risk | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/03_physical_motion_forecasting.ipynb) |
| **04** | `04_gru_training_and_evaluation.ipynb` | Scaled GRU architecture ablation (`h=16/32/64`) & nested scaling curve | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/04_gru_training_and_evaluation.ipynb) |
| **05** | `05_end_to_end_collision_prediction.ipynb` | Upload/select MP4 → detect → track → ground-plane GRU vs. CV → annotated MP4 | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/05_end_to_end_collision_prediction.ipynb) |
| **06** | `06_cv_transfer_learning_yolo.ipynb` | **Pipeline A:** Frame sampling, YOLO export, frozen-backbone vs. full fine-tuning (`human` + `forklift`) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/06_cv_transfer_learning_yolo.ipynb) |
| **07** | `07_trajectory_forecasting_mlp_lstm_gru.ipynb` | **Pipeline B:** Trajectory curation, Stationary vs. CV vs. Residual MLP / LSTM / GRU comparison | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ChanduEsukula/somantk-ai/blob/main/notebooks/colab/07_trajectory_forecasting_mlp_lstm_gru.ipynb) |

---

## System Architecture

```text
HF Hub (18.57 TiB WebDataset TAR Shards, Pinned SHA)
   │
   ▼  [1] Budget-Enforced HTTP Range TAR Reader (src/somantk/data/acquisition.py)
          512-byte ustar/PAX header jumping -> 50–780x network transfer reduction
   │
   ├──► RGB MP4 Clips (1080p @ 30fps)        ├──► Matched JSONL Ground Truth
   │       │                                 │    (object_detection.jsonl, camera_params.jsonl)
   │       ▼                                 │
   │  [2] Open-Vocab Perception              │
   │      Prompt-Ensembled YOLO-World        │
   │      + Class-Aware NMS (~25 ms MPS)     │
   │       │                                 │
   │       ▼                                 │
   │  [3] Two-Stage ByteTrack                │
   │      Hungarian IoU + Low-Conf Recovery  │
   │      + EMA Velocity Estimation          │
   │       │                                 │
   │       ▼                                 ▼
   │  [4] Calibrated Ray-Ground-Plane Projection (z=0, exact 0.000m round-trip)
   │       │
   │       ▼
   │  [5] Physical Forecasting Engine (1s / 2s / 3s Horizons)
   │      • Constant-Velocity TTCA & Scale-Normalized Heuristic Risk
   │      • 51.5K-Param Residual PyTorch GRU (CV prior + learned non-linear residual)
   │       │
   │       ▼
   │  [6] Playable Annotated MP4 & Side-by-Side BEV Comparison Renderer
   └──────────────────────────────────────────────────────────────────────────
```

---

## Actual Experimental Results (Phases 0–3)

### 1. Dataset Audit & Selective HTTP Range Acquisition
- **Indexed Scale (`runs.parquet` / `clips.parquet`):** 29,195 runs, 122,967 clips, 459 RGB shards (2,246.05 GiB RGB; ~18.57 TiB total with artifacts).
- **Clean Matched Benchmark Pool:** Excluded 11,768 unseeded legacy single-view runs (`extras_single_view`) → **1,642 clean `multi_camera_run` runs** (100% matched to `manifest_nearmiss_artifacts.json`), split deterministically into locked `val` (246), `test` (328), and nested training subsets (`pilot_30 ⊂ small_100 ⊂ research_500 ⊂ full_train_1068`).
- **HTTP Range TAR Savings:**
  - 1-shard annotation extraction (`nearmiss-artifacts-00001.tar`, 4.555 GiB): **72.44 MiB transferred** (**64.4× reduction**).
  - 6 playable 1080p RGB clips: **92.49 MiB transferred** (**50.4× reduction**).
  - 30-run JSONL trajectory set (10 shards, ~45 GiB total): **59.00 MiB transferred** (**~780× reduction**).

### 2. Detection, Tracking & Calibrated Ground-Plane Projection (3 Demo Clips, Apple Silicon MPS)
Standard COCO `yolo11n.pt` lacks a `forklift` class (`0` forklift detections). Prompt-ensembled open-vocabulary `yolov8s-worldv2.pt` (`["person", "forklift", "yellow forklift", "forklift truck", "industrial vehicle"]` + class-aware NMS) achieved **24–25 ms/frame** inference (**34–36 FPS** end-to-end):

| Demo Clip | `forklift` F1 / mIoU | `person` F1 / mIoU | Track Coverage / IDSW / Frags | Ground-Plane `z=0` Med Error (Person / Forklift / Pairwise Sep) |
|---|---|---|---|---|
| `run_10.ceiling_00` | `0.882` / `0.932` | `0.881` / `0.891` | `90.3%` / `1` / `8` | `0.198 m` / `1.588 m` / `1.032 m` |
| `run_2.ceiling_00` | `0.904` / `0.844` | `0.981` / `0.945` | **`95.8%` / `0` / `0`** | `0.176 m` / `1.076 m` / `0.693 m` |
| `run_25.eye_00` | `0.547` / `0.720` | `0.822` / `0.905` | `71.4%` / `5` / `12` | `0.278 m` / `0.662 m` / `0.636 m` |

### 3. Constant-Velocity vs. Residual PyTorch GRU (Held-Out Run-Grouped Split)
Evaluated on **6 strictly unseen test runs (366 windows; 18 train / 6 val / 6 test runs; 61 genuinely non-hazardous windows with $d_{\min} > 3.5\text{ m}$)**:

| Model | ADE 1s / 2s / 3s (m) | FDE 1s / 2s / 3s (m) | Closest-Approach MAE (m) | TTCA MAE (s) | Non-Hazardous FPR | Latency (ms/sample) |
|---|---|---|---:|---:|---:|---:|
| **Constant-Velocity** | **`0.048 / 0.128 / 0.229`** | `0.105 / 0.303 / 0.534` | `0.1730` | **`0.2421`** | `0.000` (0/61) | `0.0005` |
| **Residual GRU (51.5K params)** | `0.082 / 0.175 / 0.244` | `0.169 / 0.323` / **`0.437`** | **`0.1243`** | `0.7148` | `0.000` (0/61) | `0.2065` |

- Constant-velocity wins at 1 s (smooth short-horizon inertia); the residual GRU reduces **3 s FDE by 18.2%** (`0.437 m` vs. `0.534 m`) and **Closest-Approach MAE by 28.2%** (`0.124 m` vs. `0.173 m`), while training in **11.1 s** on Apple Silicon MPS.

---

## Local Quickstart & AWS Readiness

```bash
uv venv .venv && source .venv/bin/activate
uv pip install -e ".[dev]"

# Run unit tests & lint
ruff check src tests && ruff format --check src tests && pytest -v

# Metadata-only download & dataset audit
somantk download-metadata --config configs/dataset.yaml
somantk audit --dataset-config configs/dataset.yaml --audit-config configs/audit.yaml

# Run end-to-end video pipeline on any local MP4
somantk run-video --input <clip.mp4> --output outputs/annotated.mp4
```

- **AWS Deployment Compatibility:** Includes [Dockerfile](Dockerfile) and [.dockerignore](.dockerignore) ready for Amazon ECR, EC2 GPU (`g5`/`g6`), S3, and GitHub Actions CI (no cloud resources provisioned).

---

## Documentation & Learning Resources

- [COLAB_GUIDE.md](COLAB_GUIDE.md) — Google Colab execution guide for all 5 notebooks
- [FUNDAMENTALS.md](FUNDAMENTALS.md) — Mathematical & ML derivations for every module
- [INTERVIEW_GUIDE.md](INTERVIEW_GUIDE.md) — Technical interview prep & project pitch
- [docs/independent_research_review.md](docs/independent_research_review.md) — Independent scientific & engineering critique
- [docs/artifact_acquisition_analysis.md](docs/artifact_acquisition_analysis.md) — HTTP Range TAR retrieval analysis
- [docs/revised_research_protocol.md](docs/revised_research_protocol.md) — Revised research protocol & fallback dataset analysis
- [docs/phase_1b_feasibility_report.md](docs/phase_1b_feasibility_report.md) — Phase 1B physical annotation audit

---

## Licensing & Third-Party Attribution

- **Somantk AI Source Code:** [Apache-2.0](pyproject.toml).
- **NVIDIA PhysicalAI SDG-Warehouse Dataset:** Released by NVIDIA under [OpenMDW-1.1](https://openmdw.ai/). Not redistributed in this repository; accessed directly from Hugging Face Hub at runtime.
- **Ultralytics YOLO-World (`yolov8s-worldv2.pt`):** Subject to Ultralytics' AGPL-3.0 open-source license (weights are not committed to this repository; fetched at runtime solely for non-commercial academic/portfolio use).
- **Core Scientific Libraries:** PyTorch, NumPy, Pandas, PyArrow, SciPy, OpenCV, Pydantic (BSD / Apache-2.0 / MIT).
