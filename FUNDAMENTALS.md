# Somantk AI — Mathematical & Machine Learning Fundamentals

This document explains the core computer vision, kinematics, systems engineering, and machine learning mathematics behind every implemented module in Somantk AI.

---

## 1. Selective HTTP Range TAR Acquisition (`src/somantk/data/acquisition.py`)

### Why It Works
Standard WebDataset shards (`.tar`) are **uncompressed POSIX `ustar`** archives where each member consists of:
1. A 512-byte header block encoding filename, byte size $s$, and member type (regular file `0`, PAX extended header `x` for long paths, GNU longname `L`).
2. $\lceil s / 512 \rceil \times 512$ bytes of padded payload.

When the remote CDN advertises `Accept-Ranges: bytes` (HTTP `206 Partial Content`), we can jump directly from header to header:
$$\text{offset}_{k+1} = \text{offset}_k + 512 + \left\lceil \frac{s_k}{512} \right\rceil \cdot 512$$

- **Complexity:** $O(M)$ tiny 512-byte HTTP Range requests for $M$ members, transferring **0 bytes** of skipped `.mp4` or `.npz` payloads.
- **Empirical Impact on SDG-Warehouse:** Reduced 1-shard annotation transfer from **4.555 GiB → 72.44 MiB (64.4×)** and 6-clip MP4 extraction from **4.555 GiB → 92.49 MiB (50.4×)**.

---

## 2. Open-Vocabulary Object Detection (`src/somantk/perception/detector.py`)

### Why Standard COCO YOLO Fails on Warehouses
Standard COCO-80 detectors (e.g., `yolo11n.pt`) classify into 80 fixed categories (`person`, `car`, `truck`, etc.) and have **no `forklift` class**, causing forklifts to be missed or sporadically misclassified as `truck`, `suitcase`, or `refrigerator`.

### Vision-Language Open-Vocabulary Detection (YOLO-World)
YOLO-World replaces the fixed linear classification head with **region–text contrastive alignment**:
1. A frozen CLIP text encoder embeds prompt phrases $\{t_1, \dots, t_K\}$ into normalized text vectors $\mathbf{w}_k \in \mathbb{R}^d$.
2. For each candidate spatial region feature $\mathbf{f}_i \in \mathbb{R}^d$ from the vision backbone (YOLOv8 CSPDarknet + RepVL-PAN), the class logit is computed via scaled cosine similarity:
   $$s_{i,k} = \alpha \cdot \frac{\mathbf{f}_i^\top \mathbf{w}_k}{\|\mathbf{f}_i\|_2 \|\mathbf{w}_k\|_2} + \beta$$
3. **Prompt Ensembling & Class-Aware NMS:** Because zero-shot visual-text alignment is sensitive to phrasing, querying synonyms (`"forklift"`, `"yellow forklift"`, `"forklift truck"`, `"industrial vehicle"`) and canonicalizing them to `"forklift"` followed by **Non-Maximum Suppression (NMS)** with IoU threshold $\tau = 0.45$:
   $$\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|}$$
   dramatically boosts recall while merging overlapping synonym boxes.

---

## 3. Multi-Object Tracking — ByteTrack (`src/somantk/dynamics/tracker.py`)

### Two-Stage Association Principle
Conventional trackers discard low-confidence detections ($c < \tau_{\text{high}}$), causing track fragmentation during brief occlusion or motion blur. **ByteTrack** (Zhang et al., ECCV 2022) solves this with two-stage association:
1. **Prediction Step:** Advance each active track center by constant velocity:
   $$\hat{\mathbf{p}}_t = \mathbf{p}_{t-1} + \mathbf{v}_{t-1}\,\Delta t$$
2. **Stage 1 (High-Confidence Match):** Match high-confidence detections ($c \ge \tau_{\text{high}}$) to all active tracks by solving the **Linear Sum Assignment (Hungarian) problem** minimizing cost $C_{ij} = 1 - \text{IoU}(\hat{b}_i, d_j)$ subject to $\text{IoU} \ge \tau_{\text{IoU,high}}$ and matching class labels.
3. **Stage 2 (Low-Confidence Recovery):** Match *only remaining unmatched active tracks* to low-confidence detections ($\tau_{\text{low}} \le c < \tau_{\text{high}}$). New tracks are spawned **only** from unmatched high-confidence detections, suppressing background false positives.
4. **Exponential Moving Average (EMA) Velocity Estimation:**
   $$\mathbf{v}_t = \alpha \frac{\mathbf{p}_t - \mathbf{p}_{t-\Delta}}{\Delta t_{\text{elapsed}}} + (1 - \alpha)\,\mathbf{v}_{t-1}$$
   Smoothing with $\alpha = 0.35$ reduces single-frame bounding-box jitter while staying responsive to turns and acceleration.

---

## 4. Constant-Velocity Collision Risk & TTCA (`src/somantk/forecasting/collision_risk.py`)

### Analytical Time to Closest Approach (TTCA)
Given two tracked agents with image-plane positions $\mathbf{p}_1, \mathbf{p}_2 \in \mathbb{R}^2$ and velocities $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{R}^2$, define relative state $\Delta\mathbf{p} = \mathbf{p}_2 - \mathbf{p}_1$ and $\Delta\mathbf{v} = \mathbf{v}_2 - \mathbf{v}_1$. Under constant velocity, squared separation at future time $\tau \ge 0$ is:
$$D^2(\tau) = \|\Delta\mathbf{p} + \tau\,\Delta\mathbf{v}\|_2^2 = \|\Delta\mathbf{p}\|^2 + 2\tau(\Delta\mathbf{p}\cdot\Delta\mathbf{v}) + \tau^2\|\Delta\mathbf{v}\|^2$$

Setting $\frac{d}{d\tau} D^2(\tau) = 0$ gives the exact closed-form **Time to Closest Approach**:
$$t^* = \text{clip}\!\left(-\frac{\Delta\mathbf{p}\cdot\Delta\mathbf{v}}{\|\Delta\mathbf{v}\|^2 + \epsilon},\; 0,\; H_{\max}\right)$$

- If $\Delta\mathbf{p}\cdot\Delta\mathbf{v} \ge 0$, the agents are moving apart (or parallel); TTCA is undefined (`None`).
- **Closing Speed:** $v_{\text{close}} = -\frac{\Delta\mathbf{p}\cdot\Delta\mathbf{v}}{\|\Delta\mathbf{p}\|_2}$ (positive when approaching).

### Scale-Normalized Separation (Avoiding False Metric Claims)
Without calibrated camera extrinsics and ground-plane homography, pixel distance cannot be converted to meters. Instead, we normalize pixel separation by the sum of the two agents' bounding-box half-diagonals:
$$\tilde{d}(\tau) = \frac{\|\Delta\mathbf{p} + \tau\,\Delta\mathbf{v}\|_2}{r_1 + r_2}, \quad r_i = \frac{1}{2}\sqrt{w_i^2 + h_i^2}$$

This dimensionless ratio is approximately invariant to camera focal length and distance, while remaining explicitly labeled as **uncalibrated 2D pixel-scale heuristic risk (`LOW` / `MEDIUM` / `HIGH`) — NOT a calibrated probability**.

---

## 5. Continuous 3D Ground-Truth Targets (`src/somantk/data/annotations.py`)

When 3D simulator ground truth (`object_detection.jsonl`, `metersPerSceneUnit = 1.0`) is available for offline evaluation, we separate `KinematicsSource.ORACLE_SIMULATOR_3D` from `VISION_DERIVED_2D` and compute:
- **Minimum future 3D separation:** $d_{\min}(t; H) = \min_{\tau \in (t, t+H]} \|\mathbf{p}_{\text{fl}}(\tau) - \mathbf{p}_{\text{hu}}(\tau)\|_2$ for $H \in \{1, 2, 3\}$ s.
- **Exact TTCA:** $t_{\text{closest}} - t$.
- **Threshold-crossing indicator:** $\mathbb{I}[d_{\min}(t; H) \le d_{\text{crit}}]$ for $d_{\text{crit}} \in \{1.5, 2.5, 3.5\}$ m.

---

## 6. Camera Calibration & Ray–Ground-Plane Projection (`src/somantk/dynamics/projection.py`)

### Recovering Metric 3D Ground Coordinates from a Calibrated Monocular Camera
Given a 2D pixel $(u, v)$ (typically the bottom-center of a bounding box, where the agent contacts the warehouse floor $z = 0$) and camera matrices from `camera_params.jsonl`:
1. Convert pixel $(u, v)$ to Normalized Device Coordinates (NDC):
   $$x_{\text{ndc}} = \frac{2u}{W} - 1, \qquad y_{\text{ndc}} = 1 - \frac{2v}{H}$$
2. Form the unit camera-frame viewing ray using the pinhole focal scales $f_x = P_{0,0}, f_y = P_{1,1}$ (OpenGL/USD right-handed convention looking along $-Z$):
   $$\mathbf{r}_{\text{cam}} = \left[\frac{x_{\text{ndc}}}{f_x},\; \frac{y_{\text{ndc}}}{f_y},\; -1\right]^\top$$
3. Transform ray origin $\mathbf{o}_w$ and direction $\mathbf{r}_w$ into world coordinates via $V^{-1}$ (`cameraViewTransform` inverse), and solve for intersection with the ground plane $z = 0$:
   $$t = \frac{0 - o_{w,z}}{r_{w,z}}, \qquad \mathbf{p}_{\text{ground}} = \mathbf{o}_w + t\,\mathbf{r}_w \quad (t > 0)$$

- **Empirical Behavior:** Exact `0.000000 m` round-trip accuracy; monocular 2D bottom-center projection achieves **0.18–0.28 m** median error for humans (compact footprint), while forklifts exhibit **0.66–1.59 m** offset because a 3.03 m-long vehicle's 2D bottom-center projects to its nearest tire/bumper rather than its 3D chassis center.

---

## 7. Detection & Multi-Object Tracking Evaluation (`src/somantk/evaluation/metrics.py`)

- **Hungarian 1-to-1 Detection Matching:** Per frame and per class, match predicted boxes to ground-truth boxes by maximizing IoU via `linear_sum_assignment` with threshold $\text{IoU} \ge 0.50$:
  $$\text{Precision} = \frac{\text{TP}}{\text{TP}+\text{FP}}, \qquad \text{Recall} = \frac{\text{TP}}{\text{TP}+\text{FN}}, \qquad F_1 = \frac{2PR}{P+R}$$
- **Duplicate Detections:** Unmatched predictions overlapping an already-matched GT box ($\text{IoU} \ge 0.30$).
- **Tracking Consistency:**
  - **ID Switch (IDSW):** Number of times a ground-truth object's matched `track_id` changes from its previously matched `track_id`.
  - **Fragmentation:** Number of times a ground-truth object transitions from untracked back to tracked.
  - **Tracking Coverage:** Fraction of total GT object-frame observations matched to an active track.

---

## 8. Residual PyTorch GRU Trajectory Forecasting (`src/somantk/forecasting/gru_predictor.py`)

### Why Residual Prediction Over Constant Velocity?
Instead of forcing a neural network to re-learn straight-line inertia from scratch, our 2-layer GRU (`hidden_dim=64`, ~45K parameters) takes 1.0 s of translation-invariant relative kinematics (10 steps at 10 Hz: `[fl_dx, fl_dy, fl_vx, fl_vy, hu_dx, hu_dy, hu_vx, hu_vy, rel_x, rel_y]`) and predicts a **residual correction** $\Delta \hat{\mathbf{y}}_{\text{GRU}}$ over the deterministic constant-velocity rollout $\hat{\mathbf{y}}_{\text{CV}}$:
$$\hat{\mathbf{y}}_{1:30} = \hat{\mathbf{y}}_{\text{CV}} + f_{\text{GRU}}(\mathbf{X}_{-9:0})$$

### GRU Gating Equations
At each observation step $t$, the Gated Recurrent Unit updates hidden state $\mathbf{h}_t$ via reset gate $\mathbf{r}_t$ and update gate $\mathbf{z}_t$:
$$\mathbf{z}_t = \sigma(\mathbf{W}_z \mathbf{x}_t + \mathbf{U}_z \mathbf{h}_{t-1}), \qquad \mathbf{r}_t = \sigma(\mathbf{W}_r \mathbf{x}_t + \mathbf{U}_r \mathbf{h}_{t-1})$$
$$\tilde{\mathbf{h}}_t = \tanh(\mathbf{W}_h \mathbf{x}_t + \mathbf{U}_h (\mathbf{r}_t \odot \mathbf{h}_{t-1})), \qquad \mathbf{h}_t = (1 - \mathbf{z}_t) \odot \mathbf{h}_{t-1} + \mathbf{z}_t \odot \tilde{\mathbf{h}}_t$$

### Forecasting Metrics
- **ADE (Average Displacement Error):** $\frac{1}{H}\sum_{k=1}^{H} \|\hat{\mathbf{p}}_{t+k} - \mathbf{p}_{t+k}\|_2$ evaluated at $H \in \{1\text{ s}, 2\text{ s}, 3\text{ s}\}$.
- **FDE (Final Displacement Error):** $\|\hat{\mathbf{p}}_{t+H} - \mathbf{p}_{t+H}\|_2$ at the horizon endpoint.
- **Closest-Approach MAE:** $\frac{1}{N}\sum |\hat{d}_{\min} - d_{\min}|$ in meters.
- **False-Alarm Rate (FPR):** Fraction of genuinely non-hazardous windows ($d_{\min} > 3.5\text{ m}$) where a model falsely predicts $\hat{d}_{\min} \le 2.5\text{ m}$.

