# Somantk AI — Research Protocol & 30-Day Roadmap

**Project:** Somantk AI (*Intelligence for the Physical World*)  
**Initial Benchmark:** Forklift–Human Near-Miss Anticipation (1–3 s Horizon)  
**Target Dataset:** `nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes`  
**Pinned Revision:** `d5b88d3abcf659f304a107f4336b71b4e2159133`

---

## 1. Scientific Hypothesis

> **Primary Hypothesis (H1):** Pretrained visual world-model representations (e.g., V-JEPA 2.1) fused with explicit multi-object 2D/3D trajectory kinematics outperform purely geometric motion heuristics and standard supervised video backbones on anticipating forklift–human near-miss events 1–3 seconds ahead, particularly under partial occlusion, camera-viewpoint shifts (ceiling CCTV vs. eye-level), and abrupt trajectory changes.
>
> **Uncertainty Hypothesis (H2):** Post-hoc calibration and epistemic/aleatoric uncertainty estimation (deep ensembles, MC dropout, temperature scaling, conformal risk control) reduce high-confidence false alarms and identify out-of-distribution viewpoints or ambiguous trajectories, improving selective prediction (risk–coverage) over uncalibrated point predictions.

---

## 2. Benchmark Design & Anti-Leakage Protocol

### 2.1 Inclusion & Exclusion Criteria

Based on the Phase 1A metadata audit ([dataset_audit_report.md](dataset_audit_report.md)):

- **Included (Primary Pool):** `scenario == "nearmiss"` (`hf_dir == "forklift_human_nearmiss"`) with `source_kind == "multi_camera_run"` (**1,642 runs**, **16,171 clips**, **51 RGB shards**, **247.50 GiB**).
  - Full 10-camera rig (`ceiling_00..04` + `eye_00..04`): **1,566 runs**.
  - Partial rig (1–9 cameras): **76 runs** (tracked as a separate metadata attribute).
- **Excluded (Initial Benchmark):** `source_kind == "extras_single_view"` (**11,768 runs**, single `cam_00` view, `seed == null`, `source_run_s3 == null`). These lack simulation-seed provenance and multi-view synchronization.

### 2.2 Leakage Prevention Rules

1. **Run-Level & Seed-Level Grouping:** Every synchronized camera clip sharing a `run_id` (and `seed`) is assigned strictly to a single split (`train`, `val`, or `test`). Cross-camera contamination (e.g., `ceiling_00` in train and `eye_00` from the same run in test) is strictly prohibited and enforced by automated assertions.
2. **Deterministic Splits (70% / 15% / 15%):** Stratified by camera-rig completeness (full 10-camera vs. partial) using a fixed deterministic hash/seed over `run_id`:
   - `train`: ~1,149 runs
   - `val`: ~246 runs
   - `test`: ~247 runs (locked until final evaluation)
3. **Temporal Causal Windowing:** When forecasting from observation window $[t - W, t]$ for target horizon $\Delta t \in [1.0, 3.0]$ seconds, no frames, detections, tracks, or normalizers may access frames at $\tau > t$.
4. **Cross-View Generalization Slice:** In addition to pooled multi-view splits, evaluate **viewpoint transfer** (e.g., train on `ceiling_*`, test on `eye_*` from held-out test runs) to measure geometric robustness.

### 2.3 Event-Timestamp & Negative-Example Protocol (Phase 1B Gate)

Phase 1A revealed two critical dataset properties that must be resolved before any model training:

1. **Exact Event Timestamp ($t_{\text{event}}$):** Neither `runs.parquet` nor `clips.parquet` contains $t_{\text{event}}$. In Phase 1B, we will inspect a single approved `artifacts/` shard (`meta.json`, `metadata.txt`, and `object_detection.jsonl`) to verify whether $t_{\text{event}}$ is recorded in `meta.json` or must be **deterministically computed** from per-frame 3D world-space forklift–human bounding-box distance $d_{\text{3D}}(t)$:
   $$t_{\text{event}} = \arg\min_{t} d_{\text{3D}}(t) \quad \text{(or first entry into critical proximity radius } d_{\text{3D}}(t) \le d_{\text{crit}}\text{)}$$
2. **Preventing Scenario-Shortcut Negatives:** Per NVIDIA's official README, every staged `nearmiss` run contains a near-miss or contact event, whereas `box_pickup` contains only a human worker (no forklift).
   - **Primary In-Domain Negatives:** Pre-horizon temporal windows from `nearmiss` runs where $t_{\text{event}} - t > 3.0\text{ s}$ (verified once the empirical distribution of $t_{\text{event}}$ inside the 10-second clips is measured in Phase 1B), plus any `nearmiss` runs whose `dodge_distance` / minimum 3D clearance exceeds a safe threshold if such variation exists.
   - **Out-of-Scenario Negative Slices (Evaluated Separately):** `forklift_shelf_collision` pre-collision segments (forklift present, no human near-miss) and `box_pickup` (human present, no forklift) are reported as **separate false-alarm stress tests**, never mixed blindly into headline AUROC without reporting in-domain-only metrics.

---

## 3. Experimental Ladder (Baselines Before Foundation Models)

All experiments share the exact same run-grouped splits, observation window $W$, prediction horizon $\Delta t \in [1, 3]$ s, and evaluation harness:

| ID | Model Family | Inputs | Research Question |
|---|---|---|---|
| **E01** | Geometric Motion Baseline | 2D/3D detections + constant-velocity Time-to-Collision (TTC) / minimum predicted separation | What performance is achievable with zero learned parameters? |
| **E02** | Multi-Object Tracking + LSTM | Tracked forklift & human trajectories (position, velocity, heading, relative distance) | How much does learned sequence modeling over tracks improve over linear kinematics? |
| **E03** | Supervised Video Transformer | RGB clips (e.g., VideoMAE / TimeSformer / ViViT) | What do end-to-end visual features capture beyond bounding-box tracks (e.g., gaze, occlusion, posture)? |
| **E04** | Frozen V-JEPA 2.1 Encoder + Head | Frozen spatiotemporal world-model embeddings + linear/attentive probe | Do self-supervised world-model representations outperform supervised video baselines in sample efficiency and cross-view transfer? |
| **E05** | Hybrid World-Model + Trajectory + Uncertainty | V-JEPA 2.1 embeddings + trajectory kinematics + ensemble / calibration head | Does fusing implicit visual world state with explicit kinematics improve both accuracy and calibration? |
| **E06** | Latent Future-State Predictor (Feasibility-Gated) | Pretrained V-JEPA 2.1 predictor rollouts in latent space | Can latent rollout ahead of $t$ anticipate hazards before they become linearly extrapolateable? (Gated on Colab VRAM and checkpoint availability.) |

---

## 4. Evaluation Methodology

### 4.1 Discrimination & Early-Warning Metrics
- **PR-AUC (Average Precision)** (primary metric under class imbalance) and **ROC-AUC**.
- **Horizon-Stratified Recall @ Fixed False Alarm Rate** (e.g., Recall at 1% and 5% FPR across $\Delta t \in [1, 2]$ s and $[2, 3]$ s).
- **Mean Time-to-Event (mTTA):** Average lead time before $t_{\text{event}}$ at which the hazard score crosses the operating threshold, evaluated strictly on true-positive runs at a fixed clip-level FPR.

### 4.2 Predictive Uncertainty & Calibration Metrics
- **Expected Calibration Error (ECE)** and reliability diagrams (before and after validation temperature scaling).
- **Brier Score** and **Negative Log-Likelihood (NLL)**.
- **Selective Prediction / Risk–Coverage (AURC):** Error rate as a function of abstention coverage when deferring high-uncertainty predictions.

### 4.3 Failure Analysis & Slices
- Viewpoint breakdown (`ceiling_*` vs. `eye_*`).
- Occlusion & distance-to-camera slices (derived from `object_detection.jsonl` and `camera_params.jsonl`).
- Qualitative inspection of highest-confidence false positives and missed near-misses.

---

## 5. Known Limitations & Sim-to-Real Honesty

1. **100% Synthetic Imagery:** All clips are rendered in NVIDIA Isaac Sim. Appearance, lighting, materials, and procedural worker gaits exhibit a sim-to-real gap; **no synthetic benchmark result may be presented as validated real-world safety performance**.
2. **Single Warehouse Layout Family:** Per NVIDIA's README, v1.0 focuses on one warehouse layout family; cross-facility generalization is not measured by this dataset.
3. **Short 10-Second Clip Horizon:** Near-miss clips are 10 seconds long (300 frames at 30 fps), constraining how much pre-event negative history exists before $t_{\text{event}} - 3$ s.
4. **No Real-World Deployment Claim:** Somantk AI is an open-source research platform; real-world industrial safety deployment requires real warehouse validation, domain adaptation, and formal safety certification.

---

## 6. 30-Day Development Roadmap

| Phase | Days | Scope & Key Deliverables | Compute Environment |
|---|---|---|---|
| **Phase 0 & 1A** *(Complete)* | Days 1–3 | Repo scaffold, pinned metadata downloader, schema validation, audit CLI, JSON/MD audit reports, research protocol, Colab plan, CI & unit tests. | MacBook Air (CPU) |
| **Phase 1B** *(Next — Approval Required)* | Days 4–6 | Download **1 approved near-miss artifact/RGB shard (~5 GiB)**; inspect `meta.json` & `object_detection.jsonl`; derive deterministic $t_{\text{event}}$ distribution; lock leak-free split manifests (`train`/`val`/`test`). | MacBook Air + Colab |
| **Phase 2: Baselines (E01–E02)** | Days 7–12 | Implement Perception/Dynamics trajectory extraction from ground-truth/detector tracks; build E01 (TTC/kinematic) and E02 (Tracking + LSTM) baselines + evaluation harness. | MacBook Air + Colab |
| **Phase 3: Visual & World Models (E03–E05)** | Days 13–22 | Train E03 (Video Transformer), E04 (Frozen V-JEPA 2.1 + probe), and E05 (Hybrid + Uncertainty calibration); run cross-view & failure analyses; test E06 feasibility. | Google Colab (CUDA GPU) |
| **Phase 4: Demo & Release** | Days 23–30 | Build FastAPI inference/replay backend + React/TypeScript/Three.js interactive research viewer (timeline, risk curve, uncertainty band, 3D scene overlay); finalize scientific report and open-source release. | MacBook Air + Docker |
