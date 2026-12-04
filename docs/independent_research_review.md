# Somantk AI — Independent Scientific & Engineering Review

**Reviewer Role:** Principal Physical AI Research Scientist & Distinguished ML Systems Engineer  
**Review Date:** 2026-12-04  
**Review Scope:** Read-only scientific, architectural, dataset-engineering, compute, and career audit of the Somantk AI repository after Phase 0 & Phase 1A (`d5b88d3abcf659f304a107f4336b71b4e2159133`).  
**Verdict:** **CONDITIONAL GO** — *Strong engineering discipline and an exceptionally timely core thesis, but the current 30-day scope is overbuilt and the binary near-miss classification formulation has a fatal scientific flaw unless reformulated before Phase 1B.*

---

## 1. Executive Summary

Somantk AI's Phase 0 and Phase 1A execution is unusually disciplined for a graduate research project: pinned dataset provenance (`manifests/dataset_provenance.json`), strict metadata-only guardrails (`configs/dataset.yaml`), automated schema validation (`src/somantk/data/schema.py`), clean CI, and an honest audit that caught NVIDIA's own README schema discrepancy (`scenario == "nearmiss"` vs. `hf_dir == "forklift_human_nearmiss"`) as well as 11,768 legacy single-view runs (`extras_single_view`).

However, an independent review of the current strategy exposes **four major vulnerabilities** that would undermine scientific credibility or cause the 30-day MVP to stall:

1. **Fatal Formulation Risk ("All Clips Are Positives"):** In NVIDIA's `PhysicalAI SDG-Warehouse`, every staged `nearmiss` run is guaranteed to contain a near-miss or contact event inside a 10-second clip, while `box_pickup` has no forklifts. Framing the task as naive binary near-miss classification risks severe **temporal-position shortcuts** (late frames = positive) and **scenario shortcuts** (forklift present = positive).
2. **Severe Scope Creep for a 30-Day Solo MVP:** Attempting 7 software modules (including FastAPI + React + TypeScript + Three.js + Docker) and 6 model families (E01–E06) in 30 days on a 16 GB MacBook Air + Colab guarantees shallow science. Research hiring managers at NVIDIA, DeepMind, Tesla, Apple, and Microsoft evaluate **falsifiable hypotheses, clean ablations, failure analysis, and calibration rigor**—not Three.js dashboards.
3. **Unaccounted 10× Artifacts-Tier Transfer Bottleneck:** While the clean `nearmiss` RGB tier is compact (~154 MiB/run, ~33 runs/shard across 51 shards `00000..00050`), the `artifacts/` tier containing 3D world-space ground truth (`object_detection.jsonl`, `camera_params.jsonl`) is ~2.46 TiB across 547 shards (~1.53 GiB/run, **~3 runs/shard**). Pulling 500 runs from `artifacts/` requires streaming **~770 GiB** of tar archives.
4. **Underpowered Small Splits:** Because all 10 camera views of a simulation run are strongly correlated, the effective sample size is the number of **independent runs** ($N_{\text{runs}}$), not clips. A 100-run split (15 test runs) has ~±20% confidence intervals and cannot reliably distinguish competing models.

**Core Recommendation (CONDITIONAL GO):** Narrow Somantk AI's 30-day MVP to a sharp, publishable, **physics-grounded research study**: **Continuous-Time Multi-Agent Proximity & Time-to-Closest-Approach (TTCA) Forecasting with Calibrated Uncertainty**, comparing **E01 (Constant-Velocity 2D/3D Kinematic Baseline)**, **E02 (Tracked Trajectory Sequence Model)**, **E04 (Frozen V-JEPA 2.1 Dense Features + Attentive Probe)**, and **E05 (Hybrid World-Model + Kinematics + Conformal/Temperature Calibration)**—cutting E03, E06, and the React/Three.js/Docker web app from the 30-day MVP.

---

## 2. Research Relevance for 2027–2028

### 2.1 Current Frontier Landscape (2025–2026)

| Organization | Flagship 2025–2026 Work | Core Technical Direction | Relevance to Somantk AI |
|---|---|---|---|
| **Meta FAIR** | **V-JEPA 2** & **V-JEPA 2.1** (Mar 2026, arXiv:2603.14482, Mur-Labadia, LeCun, Bardes et al.) | Latent-space self-supervised video world models; V-JEPA 2.1 adds **dense predictive loss on all tokens** + **deep multi-layer self-supervision**, unlocking SOTA dense depth (0.307 RMSE NYUv2), Ego4D/EPIC-KITCHENS anticipation, and +20% robot grasping over V-JEPA 2-AC. | **Highest direct leverage.** Compact ViT-B (~110M, 4–6 GB VRAM) and ViT-L (~300M, 8–16 GB VRAM) run on Colab T4/L4 and directly test latent world-model representations vs. explicit kinematics. |
| **NVIDIA** | **Cosmos 1–3** (2025–2026), **PhysicalAI SDG-Warehouse** (2026, Cosmos 3 Appendix C.5), Isaac Sim Replicator | Omnimodal "mixture-of-transformers" World Foundation Models (Cosmos 3 Super 64B / Nano 16B / Edge 4B) coupling a Reasoner VLM + Diffusion Generator; synthetic multi-view Isaac Sim data pipelines (OpenMDW-1.1). | Dataset is directly from NVIDIA's Cosmos 3 ecosystem; **do not** try to train/fine-tune Cosmos 3 (too heavy for Colab), but mastering NVIDIA's WebDataset + Isaac Sim 3D annotation stack is high-signal for NVIDIA roles. |
| **Google DeepMind** | **Genie 2–4** (2024–2026), **Gemini Robotics 1.5–2.5** | Real-time steerable audiovisual world simulation (Genie 4, 720p 24–30 fps) paired with Embodied Reasoning / Vision-Language-Action (VLA) models for whole-body humanoid control and digital-twin edge-case testing. | Confirms **world models + safety edge-case simulation** as a core 2027–2028 paradigm, though closed/frontier scale puts training out of reach for a solo grad student. |
| **Apple ML Research** | **Normalized Coordinate Space (NCS)** world-consistent video diffusion, **MM-Spatial**, 3D Gaussian Splats (*DSplats*, CVPR/NeurIPS) | Explicit 3D geometric consistency anchored in video representations and spatial MLLMs for visionOS and multi-view understanding. | Validates **multi-view geometric consistency (`ceiling` ↔ `eye-level` transfer)** as a durable 2027–2028 research theme. |
| **Microsoft Research** | **Magma** (CVPR 2025, Set-of-Mark / Trace-of-Mark), **Muse** (WHAM, Nature 2025) | Cross-domain spatial-temporal grounding (SoM/ToM trajectory traces) and interactive World & Human Action Models. | Reinforces fusing **explicit visual motion traces/trajectories** with foundation-model representations. |
| **Hugging Face & Academic Labs** | **LeRobot**, **WebDataset**, **transformers** native V-JEPA support, conformal prediction for robotics/AVs | Open-source streaming robotics/video datasets, lightweight probes over frozen vision foundation models, and distribution-free uncertainty (conformal risk control). | Provides the exact open-source tooling needed to execute high-rigor research on graduate-student compute. |

### 2.2 Durable (2027–2028) vs. Speculative Directions

- **Established & Durable through 2027–2028 (Invest Here):**
  1. **Latent predictive representations (JEPA-style) vs. explicit 3D/kinematic geometry:** Understanding *when* dense self-supervised world-model features beat explicit tracking/physics—and how to fuse them—remains an open, high-value scientific question.
  2. **Cross-view & viewpoint-invariant spatiotemporal perception:** Multi-camera industrial/robotic safety (overhead CCTV + egocentric/eye-level views) directly mirrors warehouse robotics, AV perception, and Apple/Tesla spatial stacks.
  3. **Calibrated uncertainty & selective prediction for safety-critical Physical AI:** Conformal prediction, risk–coverage (AURC), and OOD abstention are mandatory whenever foundation models touch physical safety.
  4. **Streaming multi-terabyte dataset engineering & anti-leakage evaluation:** Knowing how to audit, slice, stream, and prevent leakage on multi-TB WebDataset corpora is an immediately hireable ML systems skill.
- **Speculative / Over-hyped for a Solo 30-Day Project (Avoid Here):**
  1. Pixel-space video diffusion rollouts for real-time hazard detection (too slow, hallucinates physics, massive VRAM).
  2. Unconditioned latent rollouts (E06) on passive multi-agent scenes without action inputs (high risk of mode collapse / blurry latent drift).
  3. End-to-end Vision-Language-Action (VLA) training without physical robot hardware or closed-loop sim control.

---

## 3. Project Direction Comparison

| Candidate Direction | Scientific Depth (30d) | Hardware Fit (16 GB Mac + Colab) | Portfolio Signal (2027–2028) | Verdict |
|---|---|---|---|---|
| **1. Warehouse Multi-Agent Hazard & Proximity Forecasting (Refined Somantk AI)** | **High** — clear physics baseline (TTC), multi-view transfer, calibrated uncertainty, rich 3D GT. | **High** — frozen V-JEPA 2.1 + lightweight heads + streaming RGB/JSONL. | **Very High** — spans CV, world models, 3D geometry, uncertainty, ML systems. | **RECOMMENDED (with continuous-time reformulation)** |
| 2. Action-Conditioned World Models | Medium–High | Low–Medium — requires action-labeled trajectories & heavy rollout compute. | High (robotics) | Defer (no forklift/human control actions in SDG-Warehouse). |
| 3. Vision-Language-Action (VLA) / Manipulation | Medium | Low — needs robot sim/hardware eval loop (e.g., LIBERO/SIMPLER) to avoid toy results. | High (robotics) | Better as a separate LeRobot project, not a 30-day pivot. |
| 4. Pure Video Future-State Generation | Low (at grad budget) | Very Low — cannot compete with Cosmos 3 / Genie 4. | Low (reproducing tiny diffusion models). | Reject. |
| 5. Pure Synthetic-to-Real Generalization | High | Medium — requires acquiring/labeling real warehouse incident footage (legally/logistically blocked). | Very High | Cannot be completed honestly in 30 days; document as future work. |
| 6. Physics-Informed Trajectory Forecasting (Standalone) | Medium | High | Medium — saturated in AV literature unless paired with modern visual world models. | Best **fused** into Direction #1 as E01/E02/E05. |

**Conclusion:** **Keep warehouse forklift–human interaction anticipation as Somantk AI's anchor problem**, because you already have a clean, reproducible, multi-view NVIDIA Isaac Sim dataset with 3D ground truth and a natural physics baseline—**but pivot the target formulation from naive binary clip classification to continuous-time physical proximity / TTCA forecasting + calibrated threshold risk.**

---

## 4. Dataset Engineering Review

### 4.1 Critical Shard-Packing & Transfer Findings (From Real `runs.parquet` Inspection)

Inspecting `raw/metadata/runs.parquet` and `metadata/manifests/manifest_nearmiss_artifacts.json` (read-only) revealed two major engineering facts missing from the Phase 1A report:

1. **Clean vs. Legacy Shards Are Perfectly Disjoint (0 Overlap):**
   - `nearmiss-rgb-00000.tar` → `nearmiss-rgb-00050.tar` (**51 shards**): **100%** of the 1,642 clean `multi_camera_run` runs (median **33 runs/shard**, median **4.92 GiB/shard**, mean **154.35 MiB/run**).
   - `nearmiss-rgb-00051.tar` → `nearmiss-rgb-00112.tar` (**62 shards**): **100%** of the 11,768 `extras_single_view` legacy runs.
   - *Engineering win:* You never need to download or stream a single byte of shards `00051..00112`.
2. **The 10× Artifacts-Tier Tax:**
   - Near-miss `artifacts/` spans **547 shards (~2.46 TiB, ~4.61 GiB/shard)**—matching `1,642 / 547 ≈ 3.00 runs/shard` (**~1.53 GiB/run**, 10× larger than RGB because each shard bundles 4 extra MP4 modalities + huge `instance_id_segmentation.npz` + repeated RGB).

### 4.2 Data Ingestion Strategy Comparison

| Strategy | Transfer Cost (500 Clean Runs) | Local Disk Usage | Complexity | Recommendation |
|---|---|---|---|---|
| **Full Local Download (RGB + Artifacts)** | ~850 GiB | ~850 GiB (exceeds MacBook SSD) | Low | **REJECT** |
| **HTTP Range Requests (Unindexed `.tar`)** | Cannot seek without pre-built `.tar.idx` byte offsets (HF does not ship `.tar.idx`) | Low | High (must scan tar headers once anyway) | **Not viable directly** on unindexed shards; only useful after building a sidecar index. |
| **Colab WebDataset Streaming (RGB Shards Only)** | **~78 GiB** (16 shards, ~10–15 min on Colab) | **< 2 GB** (cached V-JEPA 2.1 embeddings + 2D tracks on Drive) | **Low–Medium** | **PRIMARY STRATEGY** for visual feature extraction & RGB training. |
| **Colab Streaming JSONL-Only Extraction from `artifacts/`** | ~156 GiB (100 runs, 34 shards) to ~770 GiB (500 runs, 167 shards) | **< 500 MB** (keep only `meta.json`, `object_detection.jsonl`, `camera_params.jsonl`; drop depth/seg/NPZ in RAM!) | Medium | **RECOMMENDED FOR 3D GT**: Stream 100–200 runs (34–67 shards, ~15–45 min in Colab) to build a compact, reusable Parquet 3D-trajectory ground-truth table! |
| **Camera Subsampling (e.g., 2–4 views/run vs. all 10)** | Same shard transfer (all 10 cams are in the same tar sample), **but 2.5–5× faster video decoding & V-JEPA extraction!** | 2.5–5× smaller embedding cache | Low | **STRONGLY RECOMMENDED**: Extract e.g. `ceiling_00`, `ceiling_02`, `eye_00`, `eye_02` (4 views/run: 2 CCTV + 2 eye-level) during 30-day MVP; expand to all 10 only if time permits. |

### 4.3 Evaluation of Proposed Dataset Profiles (Statistical Power)

Because 10 synchronized camera clips from the same simulation run share identical physical trajectories, **effective sample size is governed by independent runs ($N_{\text{runs}}$), not clip count**:

| Profile | Clean Runs | RGB Shards / Size | Artifacts Shards / Stream Size | 70/15/15 Test Runs ($N_{\text{test}}$) | Approximate 95% Wilson CI Width (at 80% acc) | Scientific Verdict |
|---|---:|---:|---:|---:|---:|---|
| **Pilot** | 30 | 1 shard (4.9 GiB) | ~10 shards (~46 GiB) | 5 runs | ±35% | **Smoke-test & schema audit only.** Zero statistical power. |
| **Small** | 100 | 3–4 shards (~15–20 GiB) | ~34 shards (~156 GiB) | 15 runs | ±20% | **Too noisy for single-split comparison**; viable *only* with 5-fold run-grouped CV ($N_{\text{OOF}}=100$, ±8% CI). |
| **Research** | **500** | **16 shards (~78 GiB)** | ~167 shards (~770 GiB) | **75 runs** (or 125 with 60/15/25; or **500 OOF with 5-fold CV**) | **±9% (single split) / ±3.5% (5-fold CV)** | **MINIMUM SCIENTIFICALLY DEFENSIBLE BENCHMARK SIZE** for ablations and calibration curves. |
| **Full** | 1,642 | 51 shards (247.5 GiB) | 547 shards (~2.46 TiB) | 247 runs | ±5% | Ideal for RGB-only streaming if Colab units allow; **overkill** for `artifacts/` in 30 days. |

**Recommended Pragmatic Profile:** Use **Pilot (1 RGB shard = 33 runs + 1–2 Artifact shards = 3–6 runs)** in Days 4–5 to validate `meta.json` and `object_detection.jsonl`. Then build the **Research Benchmark** at **300–500 clean runs (10–16 RGB shards)** with **5-fold run-grouped cross-validation** (or 60/15/25 split with 100+ test runs), using a **2-tier annotation design**: exact 3D ground truth streamed from `artifacts/` JSONL on **100–200 runs** (34–67 shards, <200 MB stored) for physics-exact evaluation, or all 500 runs if Colab streaming throughput confirms >100 MB/s.

**Alternative Dataset Contingency (If Phase 1B Gate Fails):** If Phase 1B reveals that `nearmiss` `object_detection.jsonl` lacks consistent forklift/human 3D labels or `t_event` occurs too early (e.g., at $t=2\text{ s}$, leaving zero 1–3 s anticipation window), pivot cleanly to **DAD / CCD / DoTA (Dashcam Accident Anticipation)** or **nuScenes / Waymo Open Motion** for real-world traffic near-miss anticipation—retaining 100% of Somantk AI's codebase, E01–E05 architecture, and calibration harness.

---

## 5. Scientific Validity Critique

### 5.1 Strengths of Current Protocol
- Run-level & seed-level grouping prevents cross-camera leakage.
- Explicit exclusion of `extras_single_view` prevents unseeded legacy contamination.
- Explicit sim-to-real disclaimer avoids overclaiming.

### 5.2 Critical Weaknesses & Required Fixes

1. **The Guaranteed-Event & Temporal-Position Shortcut:**
   - Every `nearmiss` clip is 10 s long and guaranteed to contain an incident. If $t_{\text{event}}$ clusters tightly (e.g., $t \in [6.5, 8.5]\text{ s}$), any sequence model or even a dummy feature $f(t) = t$ will score high AUROC on binary sliding-window classification!
   - **Mandatory Diagnostic (Phase 1B):** Plot the empirical histogram of $t_{\text{event}}$ across inspected runs, and include a **Time-Only Dummy Baseline (E00: logistic regression on frame timestamp $t$)** in the evaluation table! Any legitimate visual or kinematic model must crush E00.
2. **Continuous Physical Target vs. Arbitrary Binary Labels:**
   - Define the primary target physically from 3D world coordinates (`object_detection.jsonl`):
     - Minimum future 3D forklift–human center/surface separation over horizon $H \in [1, 3]$ s: $d_{\min}(t; H) = \min_{\tau \in [t+1, t+3]} d_{\text{3D}}(\text{forklift}(\tau), \text{human}(\tau))$.
     - Time-to-Closest-Approach: $\text{TTCA}(t) = t_{\text{event}} - t$.
     - Calibrated hazard event at physically interpretable safety thresholds: $y_d(t) = \mathbb{I}[d_{\min}(t; H) \le d_{\text{crit}}]$ for $d_{\text{crit}} \in \{1.5\text{ m}, 2.5\text{ m}, 3.5\text{ m}\}$.
   - This directly measures *how close* and *when*, eliminating arbitrary binary label noise.
3. **Hard-Negative & Shortcut Controls:**
   - Never pool `box_pickup` (no forklift) with `nearmiss` into a single headline AUROC.
   - Report **three separate evaluation suites**:
     1. *In-domain temporal anticipation* (within `nearmiss` runs, controlling for E00 time-only baseline).
     2. *Cross-view transfer* (train on `ceiling_*`, test on held-out `eye_*` runs—impossible to solve with memorized camera geometry).
     3. *Out-of-scenario false-alarm stress tests* (`forklift_shelf_collision` pre-collision frames where a forklift moves without a human near-miss + `box_pickup` frames where a human moves without a forklift).
4. **Statistical Reliability:**
   - Always compute **bootstrap 95% confidence intervals resampled at the `run_id` level** (cluster bootstrap), never at the frame or clip level.

---

## 6. Model Architecture Review

### 6.1 Recommended Experimental Ladder (Lean, Falsifiable, 30-Day Executable)

| ID | Model | Role in Study | Compute Cost | Keep / Cut |
|---|---|---|---|---|
| **E00** | **Time-Only & Prior Dummy Baseline** | Shortcut detector (proves task isn't solved by clip-time bias). | Trivial (CPU) | **ADD (Mandatory)** |
| **E01** | **Geometric / Physics Kinematic Baseline** (Constant-velocity 2D/3D TTC & minimum predicted separation from tracked boxes) | Zero-parameter physics baseline; exposes linear vs. non-linear interaction regimes. | Trivial (CPU) | **KEEP (Core)** |
| **E02** | **Trajectory Sequence Model** (Lightweight 2-layer GRU/LSTM or Temporal Transformer over tracked forklift + human kinematics: $x, y, v_x, v_y, d, \dot{d}, \text{IoU}$) | Learned explicit-dynamics baseline; fast to train on CPU/T4 (<5 min). | Very Low (CPU/T4) | **KEEP (Core)** |
| **E03** | End-to-End Fine-Tuned Video Transformer (TimeSformer / VideoMAE) | Redundant with E04, expensive to fine-tune well on 300–500 runs, prone to overfitting synthetic backgrounds. | High (VRAM & hours) | **CUT from 30-day MVP** |
| **E04** | **Frozen V-JEPA 2.1 Dense Encoder + Attentive Probe** (`vjepa2.1-vitb-384` ~110M or `vjepa2.1-vitl-fpc64-384` ~300M, extracting dense spatial-temporal tokens) | Core world-model hypothesis test; fits on Colab T4/L4; precompute & cache compact pooled/ROI embeddings once. | Medium (one-time Colab T4/L4 extraction) | **KEEP (Core)** |
| **E05** | **Hybrid World-Model + Kinematics + Uncertainty** (V-JEPA 2.1 features + E02 trajectory features + Deep Ensemble (5 seeds) + Temperature Scaling / Conformal Risk Control) | Tests complementarity of implicit visual world state + explicit physics + calibrated abstention. | Low (trains on cached embeddings in <10 min!) | **KEEP (Core)** |
| **E06** | V-JEPA Latent Future-State Rollout Predictor | Unconditioned passive rollout on multi-agent warehouse scenes is speculative and under-constrained without agent actions. | High (engineering + debug risk) | **CUT / Defer to Post-MVP** |
| — | **NVIDIA Cosmos 3 (4B–64B)** | Generative diffusion + VLM simulation engine; wrong tool for lightweight discriminative forecasting on grad budget. | Very High | **EXCLUDE** |

### 6.2 Key Architectural Insight: ROI-Aligned Dense V-JEPA 2.1 Features

One reason V-JEPA 2.1 (March 2026) is far superior to V-JEPA 2 for Somantk AI is its **dense spatial feature quality**. Instead of naive global average pooling (which washes out a small human worker in a 1080p warehouse scene), extract **agent-centric / ROI-pooled dense tokens** around the forklift and human bounding boxes (plus global scene context). This directly bridges computer vision perception, world-model representation learning, and physical interaction reasoning—and is a genuinely interesting research contribution!

---

## 7. Compute & Budget Strategy

### 7.1 Realistic Cost & Resource Estimates (for 400–500 Clean Runs, 4 Camera Views/Run = 1,600–2,000 Clips)

- **Transfer (Colab Datacenter):** 16 RGB shards (~78 GiB) ≈ 10–15 min; 34–67 Artifact shards (100–200 runs JSONL-only streaming) ≈ 15–45 min.
- **Local MacBook Air Disk:** `< 2 GB` total (Parquet metadata 6 MB + extracted 3D/2D trajectory Parquet tables ~50–200 MB + cached V-JEPA 2.1 embeddings ~0.5–1.5 GB FP16).
- **Colab GPU VRAM:**
  - `vjepa2.1-vitb-384` (FP16/BF16, 16–32 frames): **~5–7 GB VRAM** (safe on Free T4 16 GB).
  - `vjepa2.1-vitl-fpc64-384` (FP16/BF16, 32–64 frames): **~10–15 GB VRAM** (tight on T4 16 GB; comfortable on L4 24 GB).
- **Feature Extraction Time:** ~2,000 10-second clips sampled at 3–4 windows/clip (~6,000–8,000 windows) at ~0.15–0.35 s/window on L4/T4 ≈ **0.5–1.0 hours** total (resumable shard-by-shard to Google Drive so Colab disconnects never lose work!).
- **Downstream Training (E02, E04 probes, E05 ensembles + 5-fold CV):** Once embeddings and trajectories are cached, **every training run takes 1–5 minutes** on a T4 or even Apple Silicon MPS!
- **Checkpoints:** Probe & ensemble checkpoints are `< 20 MB` each (never commit `.pt` weights to Git).

### 7.2 Three Budget Scenarios

| Scenario | Resource Plan | GPU Hours Available | Feasibility & Strategy |
|---|---|---|---|
| **\$0 Budget** | MacBook Air (MPS/CPU) + Google Colab Free (T4, ~90 min idle timeout, fluctuating quota) + Kaggle Free GPUs (30 hr/wk T4×2/P100) | ~20–40 hrs/mo across Colab Free + Kaggle | **Feasible with discipline.** Use `vjepa2.1-vitb-384` (fits T4 easily), shard-by-shard resumable extraction to Google Drive (1 shard = ~33 runs per 15-min checkpoint), train all probes/ensembles locally on MacBook MPS. |
| **\$50 Budget** *(Recommended Sweet Spot)* | **Colab Pro** (\$9.99/mo = 100 CU) + **100–300 Pay-As-You-Go CU** (\$10–\$30) + Google One 100 GB Drive (\$1.99/mo) | ~60–180 hrs L4 or ~25–50 hrs A100 | **Optimal.** Run `vjepa2.1-vitl-fpc64-384` cleanly on L4 (24 GB VRAM) without OOMs, stream 100–200 artifact shards + 16 RGB shards cleanly, keep resumable caches on 100 GB Drive, leaves \$10–\$20 buffer. |
| **\$100 Budget** | **Colab Pro+** (\$49.99/mo = 600 CU + 24-hr background execution) + 200 GB Drive (\$2.99/mo) + optional Lambda/RunPod spot L4/A100 (~$0.60–$1.20/hr) for bulk streaming | ~350+ hrs L4 / ~110 hrs A100 | **High comfort.** Enables full 1,642-run RGB streaming + 500-run artifact JSONL streaming + ViT-B vs. ViT-L scaling ablation without babysitting browser tabs. |

---

## 8. Research Contribution & What Makes This Scientifically Interesting

Anyone can fine-tune a classifier on pretrained video features. What makes **Somantk AI** genuinely interesting to a research scientist is testing a **sharp, falsifiable hypothesis** about *representations, geometry, and uncertainty*:

> **Refined Falsifiable Hypothesis:**
> On multi-view synthetic warehouse interactions, **agent-centric (ROI-pooled) dense V-JEPA 2.1 world-model features fused with explicit 2D/3D kinematics (E05)** significantly outperform both pure constant-velocity physics (E01) and trajectory-only sequence models (E02) on forecasting future minimum forklift–human separation $d_{\min}(t; H)$ and near-miss risk 1–3 seconds ahead—**specifically in non-linear/dodge and cross-viewpoint (`ceiling` → `eye-level`) regimes**—while **split conformal prediction + ensemble uncertainty** lowers high-confidence false alarms on out-of-scenario warehouse footage (`forklift_shelf_collision`, `box_pickup`) relative to uncalibrated point predictions.

### Required Experimental Matrix
1. **Baselines:** E00 (Time-only shortcut check), E01 (Constant-velocity TTC/min-distance), E02 (Trajectory GRU/Transformer).
2. **World-Model & Hybrid:** E04 (Frozen V-JEPA 2.1 global-pooled vs. ROI-pooled dense features), E05 (Hybrid V-JEPA 2.1 + Kinematics + 5-seed Ensemble + Conformal/Temperature Calibration).
3. **Mandatory Ablations:**
   - Global-pooled vs. ROI-aligned dense V-JEPA 2.1 tokens.
   - Horizon sweep: $\Delta t = 1.0\text{ s}$ vs. $2.0\text{ s}$ vs. $3.0\text{ s}$.
   - Cross-view generalization: train `ceiling_*` → test `eye_*` (held-out runs) vs. multi-view pooled.
   - Sample-efficiency curve: 50 vs. 150 vs. 350 training runs (does V-JEPA 2.1 beat E02 most strongly in low-data regimes?).
4. **Metrics (with Run-Clustered 95% Bootstrap CIs):**
   - Regression: MAE/RMSE on future $d_{\min}$ (meters) and TTCA (seconds).
   - Detection/Anticipation: PR-AUC, Recall @ 1% & 5% FPR, mean Time-to-Event (mTTA).
   - Uncertainty: ECE, Brier Score, NLL, **AURC (Area Under Risk–Coverage Curve)**, and empirical conformal coverage at $\alpha = 0.10$.
5. **Failure Analysis:** Quantitative error breakdown by (a) linear vs. non-linear forklift dodge curvature, (b) camera height/angle (`ceiling` vs. `eye`), (c) agent occlusion/pixel area, plus visual inspection of top-5 confident false positives and misses.

---

## 9. Career Relevance (NVIDIA, DeepMind, Tesla, Apple, Microsoft)

Completing this refined research MVP directly demonstrates high-signal competencies across five target engineering tracks:

- **Physical AI Research Engineering (NVIDIA, DeepMind):** World-model probing (V-JEPA 2.1), Isaac Sim synthetic data pipelines, 3D world-to-2D camera projection (`camera_params.jsonl`), sim-to-real critical reasoning.
- **Computer Vision Engineering (Apple, Tesla):** Multi-view geometry, cross-camera generalization, dense ViT token pooling, detection/tracking pipelines, occlusion failure analysis.
- **Applied AI Research (Microsoft, DeepMind):** Falsifiable hypothesis design, shortcut detection (E00), cluster-bootstrapped statistics, calibration & conformal selective prediction.
- **Robotics Perception Engineering (Tesla, NVIDIA, Boston Dynamics):** 3D bounding-box kinematics, TTC physics baselines, real-time latency/VRAM budgeting, OOD safety abstention.
- **ML Systems Engineering (All 5):** Streaming multi-TB WebDataset pipelines, deterministic provenance/splits, resumable feature caching, Pydantic schema validation, CI/CD with synthetic fixtures.

**Technical Interview Topics This Project Prepares You For:**
1. Spatiotemporal ViTs & JEPA vs. masked autoencoders (MAE) vs. pixel diffusion world models.
2. Multi-view camera geometry (intrinsics/extrinsics, 3D→2D projection, viewpoint shift).
3. Data leakage in video/multi-sensor datasets (temporal leakage, cross-camera contamination, cluster bootstrapping).
4. Uncertainty quantification (epistemic vs. aleatoric, ECE, temperature scaling, conformal prediction, risk–coverage tradeoffs).
5. Large-scale video I/O engineering (WebDataset streaming, shard locality, embedding caching, VRAM activation scaling).

---

## 10. Revised 30-Day Execution Roadmap

### Explicitly Excluded from 30-Day MVP (Defer to Post-MVP)
- React / TypeScript / Three.js frontend & FastAPI/Docker web server (replace with a clean static Markdown/HTML report + matplotlib/plotly replay figures).
- E03 (end-to-end supervised Video Transformer fine-tuning).
- E06 (V-JEPA latent future-state rollout).
- NVIDIA Cosmos 3 fine-tuning or pixel-level video generation.
- Full 18.57 TiB download or `extras_single_view` ingestion.

### Must-Have 30-Day Milestones & Validation Gates

| Phase | Days | Must-Have Deliverables | Scientific / Engineering Gate | Compute |
|---|---|---|---|---|
| **Phase 0 & 1A** *(Done)* | Days 1–3 | Repo scaffold, pinned metadata downloader, schema validation, audit CLI, reports, CI. | Schema PASS, 0 shards downloaded, 11/11 tests pass. | MacBook Air |
| **Phase 1B: Ground-Truth & Split Gate** | Days 4–6 | Approve & inspect **1 RGB shard (33 runs) + 2 Artifact shards (~6 runs)**; parse `meta.json`, `object_detection.jsonl`, `camera_params.jsonl`; verify $t_{\text{event}}$ distribution & 3D forklift–human distance curves; freeze 5-fold run-grouped split manifest for 300–500 clean runs. | **GO/NO-GO GATE:** Confirm $\ge 60\%$ of runs have $t_{\text{event}} \ge 4.0\text{ s}$ (so a 1–3 s anticipation window exists) and clean forklift+human 3D tracks. *Fallback:* If gate fails, pivot to DAD/CCD/nuScenes immediately on Day 6. | MacBook Air / Colab Free |
| **Phase 2: Streaming Extraction & Baselines (E00–E02)** | Days 7–13 | Stream JSONL-only 3D tracks for 100–200 runs (34–67 artifact shards) + RGB-based 2D tracks on 300–500 runs (10–16 RGB shards); implement evaluation harness with cluster bootstrap; run **E00 (Time-only)**, **E01 (Kinematic TTC)**, **E02 (Trajectory GRU/Transformer)**. | **GATE:** E01 and E02 must beat E00 by statistically significant margin (non-overlapping 95% run-clustered CIs); 0 leakage verified by unit tests. | Colab T4/L4 + MacBook |
| **Phase 3: V-JEPA 2.1 World Model & Hybrid (E04–E05)** | Days 14–22 | Resumable shard-by-shard extraction of frozen `vjepa2.1-vitb-384` (and `vitl` if \$50 budget) dense features (4 views/run: 2 ceiling + 2 eye-level); train **E04 (global vs. ROI-pooled probes)** and **E05 (Hybrid + 5-seed ensemble + temperature scaling & conformal risk control)**; run cross-view (`ceiling` → `eye`) and OOD stress tests (`forklift_shelf_collision`, `box_pickup`). | **GATE:** Quantify exact gain/loss of E04/E05 vs. E01/E02 across linear vs. non-linear regimes and cross-view transfer; verify calibrated ECE/AURC improvement. | Colab L4/T4 + MacBook MPS |
| **Phase 4: Failure Analysis & Research Release** | Days 23–30 | Run horizon (1s/2s/3s) and sample-efficiency ablations; produce qualitative failure gallery (top-5 confident FPs/FNs with risk + uncertainty curves); write technical paper/report (`docs/technical_report.md`), polish README, release reproducible code + split manifests + cached-feature reproduction scripts. | **GATE:** Full CI green, every table number traced to logged MLflow/JSON artifacts, zero fabricated metrics, explicit limitations section. | MacBook Air |

*Optional Post-MVP Extensions (Days 31+):* Lightweight Gradio/FastAPI replay viewer, ViT-B vs. ViT-L scaling study, all-10-camera multi-view fusion, real-world warehouse dashcam/CCTV zero-shot evaluation.

---

## 11. Final Assessment & Decision

### Strengths of Current Approach
- Exceptional dataset-first engineering hygiene (pinned SHA, SHA-256 provenance, zero unapproved downloads, Pydantic schema validation, clean CI).
- Honest identification of `extras_single_view` contamination, missing Parquet timestamps, and sim-to-real limits.
- Strong alignment with 2027–2028 Physical AI themes (world models + 3D geometry + safety uncertainty).

### Scientific & Engineering Weaknesses to Fix Immediately
- **Scientific:** Naive binary classification on guaranteed-event 10-second clips invites temporal and scenario shortcuts; 100-run single splits are statistically underpowered.
- **Engineering:** Unaccounted 10× `artifacts/` shard transfer tax (~3 runs/shard); severe 30-day scope overload (7 modules, Three.js/React/FastAPI/Docker, E03, E06).

### Research Novelty Assessment
- **As currently proposed:** *Low–Moderate* (reads like an engineering showcase of pretrained models on a synthetic dataset).
- **As revised in this review:** *Moderate–High (Workshop / Technical Report / Strong MS Portfolio Grade)* — systematically benchmarking **agent-centric dense V-JEPA 2.1 world-model features vs. explicit 3D/2D kinematics** on **cross-view multi-agent proximity forecasting** with **conformal uncertainty & OOD false-alarm control** on NVIDIA's 2026 SDG-Warehouse corpus is timely, falsifiable, and directly relevant to frontier Physical AI teams.

### Final Decision: **CONDITIONAL GO**

Proceed to **Phase 1B** if and only if you adopt four binding conditions:
1. **Cut scope:** Defer React/Three.js/FastAPI/Docker, E03, and E06 out of the 30-day MVP.
2. **Reformulate the target:** Predict continuous future 3D separation $d_{\min}(t; H)$ / TTCA + calibrated proximity risk, and always report the **E00 Time-Only Shortcut Baseline**.
3. **Pass the Day-6 Phase 1B Data Gate:** Inspect 1–2 `artifacts/` shards to confirm usable $t_{\text{event}}$ margins ($\ge 4\text{ s}$) and clean 3D forklift/human tracks before scaling to 300–500 runs.
4. **Use run-clustered statistics & streaming-first I/O:** 5-fold run-grouped CV (or $\ge 100$ test runs), JSONL-only streaming for `artifacts/`, and resumable shard-by-shard embedding caches on Google Colab.

---

## 12. Verifiable References & Sources

1. **NVIDIA PhysicalAI SDG-Warehouse Dataset (v1.0, 2026):** `nvidia/PhysicalAI-WorldModel-Synthetic-Warehouse-Operations-Scenes` (pinned revision `d5b88d3abcf659f304a107f4336b71b4e2159133`, OpenMDW-1.1 license, Appendix C.5 of NVIDIA Cosmos 3 technical report).
2. **Meta FAIR — V-JEPA 2.1 (March 2026):** Mur-Labadia, L., LeCun, Y., Bardes, A., et al., *"V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning"*, arXiv:2603.14482.
3. **Meta FAIR — V-JEPA 2 (2025):** Hugging Face `facebook/vjepa2-vitl-fpc64-256` & `transformers` `AutoVideoProcessor` / `AutoModel` documentation.
4. **NVIDIA Cosmos Platform & Cosmos 3 (2025–2026):** NVIDIA Technical Reports & GTC Taipei 2026 Cosmos 3 release (Super 64B / Nano 16B / Edge 4B omnimodal World Foundation Models).
5. **Google DeepMind (2024–2026):** Genie 2–4 World Models & Gemini Robotics (1.5–2.5) Embodied Reasoning / VLA publications (`deepmind.google`).
6. **Apple Machine Learning Research (2025–2026):** World-Consistent Video Diffusion with Normalized Coordinate Space (NCS), *MM-Spatial*, and 3D Gaussian Splatting (*DSplats*, `machinelearning.apple.com`).
7. **Microsoft Research (2025):** *Magma: A Foundation Model for Multimodal AI Agents* (CVPR 2025, Set-of-Mark / Trace-of-Mark) and *Muse: World and Human Action Models (WHAM)* (Nature 2025).
8. **Repository Artifacts Audited:** `configs/dataset.yaml`, `configs/audit.yaml`, `manifests/dataset_provenance.json`, `reports/dataset_audit_report.json`, `docs/dataset_audit_report.md`, `docs/research_protocol.md`, `docs/colab_integration_plan.md`, `src/somantk/data/{downloader,schema,audit}.py`, and `raw/metadata/runs.parquet`.
