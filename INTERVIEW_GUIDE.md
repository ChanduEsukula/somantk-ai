# Somantk AI — Technical Interview Preparation Guide (2027–2028)

Targeted at **Physical AI Research Engineering**, **Computer Vision Engineering**, **Robotics Perception**, and **ML Systems Engineering** interviews (NVIDIA, Google DeepMind, Tesla, Apple, Microsoft).

---

## 1. 60-Second Project Pitch

> "I built **Somantk AI**, an end-to-end Physical AI video intelligence platform for forecasting forklift–human collision risk 1–3 seconds ahead on NVIDIA's multi-view synthetic warehouse dataset. On the **systems side**, I discovered the 18.57 TiB WebDataset shards are uncompressed POSIX TAR archives on an HTTP Range-capable CDN and engineered a budget-enforced HTTP Range TAR reader that cut annotation and clip transfer by **50–64×** (extracting 6 1080p clips in 92 MiB instead of 4.55 GiB). On the **vision & physics side**, I empirically showed COCO YOLO fails on forklifts, implemented prompt-ensembled open-vocabulary YOLO-World running at ~30 FPS on Apple Silicon MPS, built a two-stage ByteTrack tracker from scratch, and implemented a deterministic constant-velocity TTCA / scale-normalized collision-risk baseline—explicitly separating uncalibrated 2D heuristics from 3D oracle ground truth and preparing for Phase 3 V-JEPA 2.1 world-model fusion and uncertainty calibration."

---

## 2. High-Frequency Technical Interview Questions & Strong Answers

### Q1 (ML Systems): How did you work with an 18.57 TiB dataset on a 16 GB MacBook Air without downloading it?
- **Strong Answer:** Explain metadata-first auditing (`runs.parquet` + `clips.parquet`, 6.2 MB total), pinning the HF commit SHA for provenance, catching the 11,768 unseeded legacy single-view runs (`extras_single_view`) and the 73.74 GiB outlier shard (`00000.tar`), and building `RemoteTarRangeReader` using 512-byte HTTP `206 Partial Content` header jumps + PAX extended header parsing under a hard `TransferBudget` cap. Contrast **sequential streaming** (saves disk, still transfers 100% network bytes) with **HTTP Range header jumping** (saves both disk AND 98.5% network bytes).

### Q2 (Computer Vision): Why did pretrained COCO YOLO fail, and how did you fix it without labeling a new dataset?
- **Strong Answer:** Standard COCO-80 has no `forklift` class (`yolo11n.pt` detected 0 forklifts, misclassifying them as `truck`/`suitcase`/`refrigerator`). I evaluated open-vocabulary `yolov8s-worldv2.pt` (CLIP region–text alignment) and discovered a single `"forklift"` prompt at `conf=0.20` had poor recall (2/18 frames), whereas **prompt ensembling** (`["person", "forklift", "yellow forklift", "forklift truck", "industrial vehicle"]`) + class canonicalization + class-aware NMS at `conf=0.08` boosted ceiling-view recall to 10/10 at ~30 ms/frame on MPS.

### Q3 (Multi-Object Tracking): Explain how ByteTrack differs from SORT / DeepSORT and why it helps here.
- **Strong Answer:** SORT drops detections below a single confidence threshold, causing ID switches whenever a forklift or worker is partially occluded by shelves. ByteTrack splits detections into **high-confidence** and **low-confidence** sets: Stage 1 matches high-conf detections to active tracks via Hungarian assignment over IoU; Stage 2 recovers unmatched active tracks using low-conf detections without spawning false-positive tracks from noise. Because open-vocab detectors can dip in confidence on eye-level views, Stage 2 recovery is critical.

### Q4 (Geometry & Physics): Derive Time to Closest Approach (TTCA) and explain why you didn't output distances in meters.
- **Strong Answer:** Write $D^2(\tau) = \|\Delta\mathbf{p} + \tau\Delta\mathbf{v}\|^2$, differentiate with respect to $\tau$, set to zero to get $t^* = -\frac{\Delta\mathbf{p}\cdot\Delta\mathbf{v}}{\|\Delta\mathbf{v}\|^2}$ clamped to $[0, H_{\max}]$ when $\Delta\mathbf{p}\cdot\Delta\mathbf{v} < 0$. Emphasize **scientific honesty**: an uncalibrated monocular 2D camera has depth ambiguity (perspective foreshortening). Reporting meters without camera extrinsics/homography would be fabricated; instead, we normalize pixel separation by combined agent bbox radii ($r_1 + r_2$) and clearly label outputs as `uncalibrated_2d_scale_normalized` heuristics—reserving metric meters strictly for 3D ground-truth evaluation (`oracle_simulator_3d`).

### Q5 (Scientific Rigor & Anti-Leakage): What leakage traps exist in multi-view video datasets?
- **Strong Answer:**
  1. **Cross-camera contamination:** Putting `ceiling_00` in train and `eye_00` from the same simulation run in test. Fix: group splits strictly by `run_id` and `seed` (`manifests/splits_nearmiss_v1.json`).
  2. **Temporal-position shortcut:** If all clips are 10 s and incidents cluster near the end, a model can cheat using frame index $t$. Fix: mandatory **E00 time-only baseline**.
  3. **Privileged simulator leakage:** Using Isaac Sim `metro_agent_data.current_task_name` or 3D GT boxes as camera-only inputs. Fix: explicit `KinematicsSource` provenance enum.

### Q6 (Uncertainty): Why is a heuristic risk score (`LOW`/`MEDIUM`/`HIGH`) NOT a probability, and how will you calibrate it?
- **Strong Answer:** A heuristic threshold on normalized separation has no frequentist coverage guarantee (`0.8` does not mean an 80% collision rate). In Phase 3, we move to learned models (V-JEPA 2.1 + kinematics) with **temperature scaling**, **multi-seed ensembles**, **ECE / Brier / NLL**, **AURC (risk–coverage)**, and **split conformal prediction** to guarantee finite-sample coverage.

### Q7 (AWS Deployment & MLOps): How would you deploy Somantk AI on AWS?
- **Strong Answer:** Package the inference CLI/service in the multi-stage `Dockerfile` → push to **Amazon ECR** via **GitHub Actions** → run batch or streaming video inference on **EC2 GPU instances** (`g5.xlarge` / `g6.xlarge` with NVIDIA L4/A10G) → read raw clips and write annotated MP4s + JSON risk telemetry to **Amazon S3** → track model metrics/artifacts in MLflow.

### Q8 (3D Geometry): Why did your 2D-to-ground-plane projection have ~0.2 m error for humans but ~1.0 m error for forklifts?
- **Strong Answer:** Our ray–ground-plane (`z=0`) intersection has `0.000000 m` round-trip mathematical error. The residual position error comes purely from the **2D bottom-center contact assumption**: a human's footprint is ~0.5 m wide, so the 2D box bottom-center lands close to their true 3D root; a forklift is **3.03 m long**, so its 2D bounding-box bottom-center projects onto the nearest visible corner/tire rather than its 3D chassis center. To eliminate this bias in production, use either 3D bounding-box regression (e.g., MonoDETR / BEVFormer) or multi-view triangulation.

### Q9 (Trajectory Forecasting): Why did you predict residuals over constant velocity in your PyTorch GRU, and how do you prevent overfitting on small run counts?
- **Strong Answer:** Predicting residuals ($\hat{\mathbf{y}} = \hat{\mathbf{y}}_{\text{CV}} + f_{\text{GRU}}$) builds physical inertia directly into the model so the GRU focuses its capacity on non-linear curvature (turns, braking, worker evasion) and starts from a strong physical prior. Using translation-invariant relative coordinates, a tiny ~45K-parameter 2-layer GRU with weight decay and dropout, and **strict run-grouped splits** (zero shared `run_id` between train, val, and test) ensures honest generalization measurement on ADE/FDE, closest-approach MAE, and non-hazardous false-alarm rate.

