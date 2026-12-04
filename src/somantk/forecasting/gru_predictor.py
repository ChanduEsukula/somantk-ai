"""Lightweight PyTorch GRU trajectory predictor, Constant-Velocity & E00 baselines.

Supports:
  - Architecture comparison over hidden dimensions 16, 32, and 64 (`GRUConfig`).
  - Training-only feature standardization (`FeatureNormalizer`).
  - Physically consistent 2D rigid-body augmentation (rotation + reflection).
  - Early stopping on validation loss, weight decay, and dropout.
  - Mandatory E00 time-only shortcut baseline.
  - Run-level cluster bootstrap 95% confidence intervals (resampling `run_id`).
  - Realistic vision-derived observation noise + missing-track dropout evaluation.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel
from torch import nn

from somantk.data.annotations import canonical_run_id_from_stem

OBS_STEPS = 10  # 1.0 s at 10 Hz
PRED_STEPS = 30  # 3.0 s at 10 Hz
DT_10HZ = 0.1  # seconds per step


@dataclass(frozen=True)
class GRUConfig:
    """Architecture and regularization profile for residual GRU ablation."""

    name: str
    hidden_dim: int
    num_layers: int
    dropout: float
    weight_decay: float = 5e-4


GRU_MODEL_CONFIGS: dict[str, GRUConfig] = {
    "tiny_h16": GRUConfig(name="tiny_h16", hidden_dim=16, num_layers=1, dropout=0.0),
    "small_h32": GRUConfig(name="small_h32", hidden_dim=32, num_layers=1, dropout=0.0),
    "medium_h64": GRUConfig(name="medium_h64", hidden_dim=64, num_layers=2, dropout=0.15),
}


@dataclass
class RunTrajectory:
    """10 Hz 2D ground-plane trajectories (meters) for forklift and human in one run."""

    run_id: str
    forklift_xy: np.ndarray  # [T, 2] meters
    human_xy: np.ndarray  # [T, 2] meters


@dataclass
class TrajectoryWindow:
    """Single supervised sliding window (1.0 s obs -> 3.0 s future)."""

    run_id: str
    start_step_10hz: int
    features: np.ndarray  # [OBS_STEPS, 10]
    cv_future: np.ndarray  # [PRED_STEPS, 4] relative displacements (fl_dx, fl_dy, hu_dx, hu_dy)
    gt_future: np.ndarray  # [PRED_STEPS, 4] relative displacements
    anchor_fl: np.ndarray  # [2] absolute world xy at t
    anchor_hu: np.ndarray  # [2] absolute world xy at t


class TrajectoryMetrics(BaseModel):
    """Comprehensive forecasting metrics for one model on held-out runs."""

    model_name: str
    n_test_runs: int
    n_test_windows: int
    ade_1s_m: float
    ade_2s_m: float
    ade_3s_m: float
    fde_1s_m: float
    fde_2s_m: float
    fde_3s_m: float
    closest_approach_mae_m: float
    ttca_mae_sec: float
    non_hazardous_windows: int
    false_alarm_rate_at_2p5m: float
    mean_inference_ms: float


class BootstrapCI(BaseModel):
    """Run-level cluster bootstrap 95% confidence interval."""

    metric: str
    point_estimate: float
    ci_low_95: float
    ci_high_95: float
    n_runs: int
    n_resamples: int


class TimeOnlyBaselineMetrics(BaseModel):
    """Mandatory E00 time-only shortcut baseline metrics (fit strictly on train)."""

    model_name: str = "e00_time_only_shortcut"
    n_eval_runs: int
    n_eval_windows: int
    closest_approach_mae_m: float
    ttca_mae_sec: float


class FeatureNormalizer:
    """Training-only Z-score feature normalizer (never fit on val or test)."""

    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean = mean.astype(np.float32)
        self.std = np.maximum(std.astype(np.float32), 1e-4)

    @classmethod
    def fit(cls, train_windows: list[TrajectoryWindow]) -> FeatureNormalizer:
        arr = np.stack([w.features for w in train_windows], axis=0)  # [N, T, F]
        return cls(mean=arr.mean(axis=(0, 1)), std=arr.std(axis=(0, 1)))

    def transform_tensor(self, x: torch.Tensor) -> torch.Tensor:
        mean_t = torch.as_tensor(self.mean, device=x.device, dtype=x.dtype)
        std_t = torch.as_tensor(self.std, device=x.device, dtype=x.dtype)
        return (x - mean_t) / std_t


def augment_batch_rigid_2d(
    obs_features: torch.Tensor,
    cv_future: torch.Tensor,
    gt_future: torch.Tensor,
    *,
    rng: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply physically consistent random 2D rotation + reflection identically to all xy vectors.

    Preserves all Euclidean distances, speeds, turning curvatures, and relative geometry.
    """
    bsz = obs_features.shape[0]
    dev = obs_features.device
    dtype = obs_features.dtype

    angles = torch.rand((bsz,), generator=rng, device=dev, dtype=dtype) * (2.0 * np.pi)
    flip = torch.where(
        torch.rand((bsz,), generator=rng, device=dev) < 0.5,
        torch.tensor(-1.0, device=dev, dtype=dtype),
        torch.tensor(1.0, device=dev, dtype=dtype),
    )
    cos_a = torch.cos(angles)
    sin_a = torch.sin(angles)

    # 2x2 orthogonal matrices R[b] for row-vectors: [x, y] @ R
    r00 = flip * cos_a
    r01 = flip * sin_a
    r10 = -sin_a
    r11 = cos_a
    rot = torch.stack(
        [torch.stack([r00, r01], dim=-1), torch.stack([r10, r11], dim=-1)], dim=-2
    )  # [B, 2, 2]

    def _rot_pairs(tensor: torch.Tensor, n_pairs: int) -> torch.Tensor:
        t = tensor.view(bsz, tensor.shape[1], n_pairs, 2)
        rotated = torch.einsum("btpi,bij->btpj", t, rot)
        return rotated.reshape_as(tensor)

    return _rot_pairs(obs_features, 5), _rot_pairs(cv_future, 2), _rot_pairs(gt_future, 2)


def degrade_windows_with_vision_noise(
    windows: list[TrajectoryWindow],
    *,
    position_noise_std_m: float = 0.25,
    missing_frame_prob: float = 0.12,
    seed: int = 42,
) -> list[TrajectoryWindow]:
    """Simulate realistic vision-derived ground-plane jitter & missing-track dropout.

    Only degrades observation features and CV prior; ground-truth future targets
    remain exact 3D physical coordinates for honest evaluation.
    """
    rng = np.random.default_rng(seed)
    t_future = np.arange(1, PRED_STEPS + 1, dtype=np.float64)[:, None] * DT_10HZ
    degraded: list[TrajectoryWindow] = []

    for w in windows:
        feats = w.features.copy()
        # Inject Gaussian position jitter into observed forklift & human positions (cols 0:2, 4:6)
        fl_pos = feats[:, 0:2] + rng.normal(0.0, position_noise_std_m, size=(OBS_STEPS, 2))
        hu_pos = feats[:, 4:6] + rng.normal(0.0, position_noise_std_m * 0.6, size=(OBS_STEPS, 2))

        # Simulate brief missing-track frames via last-observation hold (except step 0)
        for s in range(1, OBS_STEPS):
            if rng.random() < missing_frame_prob:
                fl_pos[s] = fl_pos[s - 1]
            if rng.random() < missing_frame_prob:
                hu_pos[s] = hu_pos[s - 1]

        # Re-anchor at final observed step and recompute finite-difference velocities
        fl_v = np.zeros_like(fl_pos)
        hu_v = np.zeros_like(hu_pos)
        fl_v[1:] = (fl_pos[1:] - fl_pos[:-1]) / DT_10HZ
        hu_v[1:] = (hu_pos[1:] - hu_pos[:-1]) / DT_10HZ
        fl_v[0] = fl_v[1]
        hu_v[0] = hu_v[1]

        rel_xy = (w.anchor_hu + hu_pos) - (w.anchor_fl + fl_pos)
        new_feats = np.concatenate(
            [fl_pos - fl_pos[-1], fl_v, hu_pos - hu_pos[-1], hu_v, rel_xy], axis=1
        ).astype(np.float32)

        v_fl_now = np.mean(fl_v[-3:], axis=0)
        v_hu_now = np.mean(hu_v[-3:], axis=0)
        cv_fut = np.concatenate(
            [t_future * v_fl_now[None, :], t_future * v_hu_now[None, :]], axis=1
        ).astype(np.float32)

        degraded.append(
            TrajectoryWindow(
                run_id=w.run_id,
                start_step_10hz=w.start_step_10hz,
                features=new_feats,
                cv_future=cv_fut,
                gt_future=w.gt_future,
                anchor_fl=w.anchor_fl,
                anchor_hu=w.anchor_hu,
            )
        )
    return degraded


def load_run_trajectory_from_jsonl(jsonl_path: Path, stride: int = 3) -> RunTrajectory | None:
    """Extract 10 Hz ground-plane (X, Y) trajectories for forklift and human from one JSONL.

    Strides raw text lines BEFORE calling `json.loads` (~20x faster than parsing all 300 frames).
    """
    raw_lines = [ln for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln]
    if len(raw_lines) < (OBS_STEPS + PRED_STEPS) * stride:
        return None

    fl_pts: list[np.ndarray] = []
    hu_pts: list[np.ndarray] = []
    for raw_ln in raw_lines[::stride]:
        agents = json.loads(raw_ln).get("agents", {})
        fl_xy = None
        hu_xy = None
        for prim, info in agents.items():
            cls = str(info.get("label", {}).get("class", ""))
            wpos = info.get("metro_agent_data", {}).get("world_position")
            if wpos is None:
                continue
            xy = np.array([float(wpos[0]), float(wpos[1])], dtype=np.float64)
            if "forklift" in prim.lower() or cls == "robot":
                fl_xy = xy
            elif cls == "character" or "worker" in prim.lower():
                hu_xy = xy
        if fl_xy is None or hu_xy is None:
            return None
        fl_pts.append(fl_xy)
        hu_pts.append(hu_xy)

    stem = jsonl_path.name.split(".")[0]
    return RunTrajectory(
        run_id=canonical_run_id_from_stem(stem),
        forklift_xy=np.stack(fl_pts, axis=0),
        human_xy=np.stack(hu_pts, axis=0),
    )


def load_compact_trajectory_json(path: Path) -> RunTrajectory:
    """Load a compact 10 Hz trajectory JSON produced by `ResumableShardAcquirer`."""
    data = json.loads(path.read_text(encoding="utf-8"))
    return RunTrajectory(
        run_id=str(data["run_id"]),
        forklift_xy=np.asarray(data["forklift_xy"], dtype=np.float64),
        human_xy=np.asarray(data["human_xy"], dtype=np.float64),
    )


def build_sliding_windows(
    runs: list[RunTrajectory],
    obs_steps: int = OBS_STEPS,
    pred_steps: int = PRED_STEPS,
    step_stride: int = 2,
) -> list[TrajectoryWindow]:
    """Build translation-invariant 1s->3s windows with constant-velocity baseline trajectories."""
    windows: list[TrajectoryWindow] = []
    t_future = np.arange(1, pred_steps + 1, dtype=np.float64)[:, None] * DT_10HZ

    for run in runs:
        n_steps = len(run.forklift_xy)
        fl_v = np.zeros_like(run.forklift_xy)
        hu_v = np.zeros_like(run.human_xy)
        fl_v[1:] = (run.forklift_xy[1:] - run.forklift_xy[:-1]) / DT_10HZ
        hu_v[1:] = (run.human_xy[1:] - run.human_xy[:-1]) / DT_10HZ
        fl_v[0] = fl_v[1]
        hu_v[0] = hu_v[1]

        for t0 in range(0, n_steps - obs_steps - pred_steps + 1, step_stride):
            t_now = t0 + obs_steps - 1
            anchor_fl = run.forklift_xy[t_now]
            anchor_hu = run.human_xy[t_now]

            obs_fl = run.forklift_xy[t0 : t_now + 1] - anchor_fl
            obs_hu = run.human_xy[t0 : t_now + 1] - anchor_hu
            obs_fl_v = fl_v[t0 : t_now + 1]
            obs_hu_v = hu_v[t0 : t_now + 1]
            rel_xy = run.human_xy[t0 : t_now + 1] - run.forklift_xy[t0 : t_now + 1]

            feats = np.concatenate([obs_fl, obs_fl_v, obs_hu, obs_hu_v, rel_xy], axis=1).astype(
                np.float32
            )

            v_fl_now = np.mean(obs_fl_v[-3:], axis=0)
            v_hu_now = np.mean(obs_hu_v[-3:], axis=0)
            cv_fl = t_future * v_fl_now[None, :]
            cv_hu = t_future * v_hu_now[None, :]
            cv_fut = np.concatenate([cv_fl, cv_hu], axis=1).astype(np.float32)

            gt_fl = run.forklift_xy[t_now + 1 : t_now + 1 + pred_steps] - anchor_fl
            gt_hu = run.human_xy[t_now + 1 : t_now + 1 + pred_steps] - anchor_hu
            gt_fut = np.concatenate([gt_fl, gt_hu], axis=1).astype(np.float32)

            windows.append(
                TrajectoryWindow(
                    run_id=run.run_id,
                    start_step_10hz=t0,
                    features=feats,
                    cv_future=cv_fut,
                    gt_future=gt_fut,
                    anchor_fl=anchor_fl.astype(np.float32),
                    anchor_hu=anchor_hu.astype(np.float32),
                )
            )
    return windows


class GRUTrajectoryPredictor(nn.Module):
    """Lightweight residual GRU predicting future displacements over constant velocity."""

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 64,
        num_layers: int = 2,
        pred_steps: int = PRED_STEPS,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.pred_steps = pred_steps
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, pred_steps * 4),
        )
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))

    def set_normalizer(self, normalizer: FeatureNormalizer) -> None:
        self.feat_mean.copy_(torch.as_tensor(normalizer.mean, dtype=self.feat_mean.dtype))
        self.feat_std.copy_(torch.as_tensor(normalizer.std, dtype=self.feat_std.dtype))

    def forward(self, obs_features: torch.Tensor, cv_future: torch.Tensor) -> torch.Tensor:
        """Predict future displacements `[B, pred_steps, 4]` = `cv_future + residual`."""
        x_norm = (obs_features - self.feat_mean) / self.feat_std
        _, h_n = self.gru(x_norm)
        residual = self.head(h_n[-1]).view(-1, self.pred_steps, 4)
        return cv_future + residual


def train_gru_predictor(
    train_windows: list[TrajectoryWindow],
    val_windows: list[TrajectoryWindow],
    *,
    config: GRUConfig | None = None,
    epochs: int = 80,
    batch_size: int = 64,
    lr: float = 2e-3,
    patience: int = 15,
    use_augmentation: bool = True,
    seed: int = 42,
    device: str | None = None,
) -> tuple[GRUTrajectoryPredictor, dict[str, list[float]]]:
    """Train GRUTrajectoryPredictor with training-only normalization, augmentation & early stopping."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    cfg = config or GRU_MODEL_CONFIGS["medium_h64"]
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))

    normalizer = FeatureNormalizer.fit(train_windows)

    x_tr = torch.tensor(np.stack([w.features for w in train_windows]), device=dev)
    c_tr = torch.tensor(np.stack([w.cv_future for w in train_windows]), device=dev)
    y_tr = torch.tensor(np.stack([w.gt_future for w in train_windows]), device=dev)

    x_va = torch.tensor(np.stack([w.features for w in val_windows]), device=dev)
    c_va = torch.tensor(np.stack([w.cv_future for w in val_windows]), device=dev)
    y_va = torch.tensor(np.stack([w.gt_future for w in val_windows]), device=dev)

    model = GRUTrajectoryPredictor(
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(dev)
    model.set_normalizer(normalizer)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}
    epochs_no_improve = 0
    aug_gen = torch.Generator(device=dev).manual_seed(seed + 1000)

    n = len(train_windows)
    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        tr_losses = []
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            bx, bc, by = x_tr[idx], c_tr[idx], y_tr[idx]
            if use_augmentation:
                bx, bc, by = augment_batch_rigid_2d(bx, bc, by, rng=aug_gen)
            opt.zero_grad()
            pred = model(bx, bc)
            loss = loss_fn(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_va, c_va), y_va).item())

        history["train_loss"].append(float(np.mean(tr_losses)))
        history["val_loss"].append(val_loss)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                break

    model.load_state_dict(best_state)
    model.eval()
    return model, history


def evaluate_time_only_baseline(
    train_windows: list[TrajectoryWindow],
    eval_windows: list[TrajectoryWindow],
) -> TimeOnlyBaselineMetrics:
    """Mandatory E00 shortcut detector: linear regression using ONLY normalized frame time."""

    def _extract_t_and_targets(
        ws: list[TrajectoryWindow],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        t_norm = np.array(
            [(w.start_step_10hz + OBS_STEPS - 1) / 100.0 for w in ws], dtype=np.float64
        )
        gt = np.stack([w.gt_future for w in ws], axis=0)
        anc_fl = np.stack([w.anchor_fl for w in ws], axis=0)[:, None, :]
        anc_hu = np.stack([w.anchor_hu for w in ws], axis=0)[:, None, :]
        sep = np.linalg.norm((anc_fl + gt[:, :, :2]) - (anc_hu + gt[:, :, 2:]), axis=-1)
        min_sep = np.min(sep, axis=1)
        ttca = (np.argmin(sep, axis=1) + 1) * DT_10HZ
        return np.column_stack([np.ones_like(t_norm), t_norm]), min_sep, ttca

    x_tr, y_sep_tr, y_ttca_tr = _extract_t_and_targets(train_windows)
    x_ev, y_sep_ev, y_ttca_ev = _extract_t_and_targets(eval_windows)

    w_sep, *_ = np.linalg.lstsq(x_tr, y_sep_tr, rcond=None)
    w_ttca, *_ = np.linalg.lstsq(x_tr, y_ttca_tr, rcond=None)

    pred_sep = x_ev @ w_sep
    pred_ttca = np.clip(x_ev @ w_ttca, DT_10HZ, PRED_STEPS * DT_10HZ)

    return TimeOnlyBaselineMetrics(
        n_eval_runs=len({w.run_id for w in eval_windows}),
        n_eval_windows=len(eval_windows),
        closest_approach_mae_m=round(float(np.mean(np.abs(pred_sep - y_sep_ev))), 4),
        ttca_mae_sec=round(float(np.mean(np.abs(pred_ttca - y_ttca_ev))), 4),
    )


def evaluate_predictions(
    windows: list[TrajectoryWindow],
    preds_future: np.ndarray,
    *,
    model_name: str,
    mean_inference_ms: float,
    hazard_threshold_m: float = 2.5,
    non_hazard_margin_m: float = 3.5,
) -> TrajectoryMetrics:
    """Compute ADE/FDE (1s/2s/3s), closest-approach MAE, TTCA MAE, and false-alarm rate."""
    gt = np.stack([w.gt_future for w in windows], axis=0)
    anc_fl = np.stack([w.anchor_fl for w in windows], axis=0)[:, None, :]
    anc_hu = np.stack([w.anchor_hu for w in windows], axis=0)[:, None, :]

    err_fl = np.linalg.norm(preds_future[:, :, :2] - gt[:, :, :2], axis=-1)
    err_hu = np.linalg.norm(preds_future[:, :, 2:] - gt[:, :, 2:], axis=-1)
    err_joint = 0.5 * (err_fl + err_hu)

    ade_1s = float(np.mean(err_joint[:, :10]))
    ade_2s = float(np.mean(err_joint[:, :20]))
    ade_3s = float(np.mean(err_joint[:, :30]))
    fde_1s = float(np.mean(err_joint[:, 9]))
    fde_2s = float(np.mean(err_joint[:, 19]))
    fde_3s = float(np.mean(err_joint[:, 29]))

    gt_sep = np.linalg.norm((anc_fl + gt[:, :, :2]) - (anc_hu + gt[:, :, 2:]), axis=-1)
    pr_sep = np.linalg.norm(
        (anc_fl + preds_future[:, :, :2]) - (anc_hu + preds_future[:, :, 2:]), axis=-1
    )

    gt_min_sep = np.min(gt_sep, axis=1)
    pr_min_sep = np.min(pr_sep, axis=1)
    ca_mae = float(np.mean(np.abs(pr_min_sep - gt_min_sep)))

    gt_ttca = (np.argmin(gt_sep, axis=1) + 1) * DT_10HZ
    pr_ttca = (np.argmin(pr_sep, axis=1) + 1) * DT_10HZ
    ttca_mae = float(np.mean(np.abs(pr_ttca - gt_ttca)))

    non_haz_mask = gt_min_sep > non_hazard_margin_m
    n_non_haz = int(np.sum(non_haz_mask))
    if n_non_haz > 0:
        false_alarms = int(np.sum(pr_min_sep[non_haz_mask] <= hazard_threshold_m))
        fpr = false_alarms / n_non_haz
    else:
        fpr = 0.0

    return TrajectoryMetrics(
        model_name=model_name,
        n_test_runs=len({w.run_id for w in windows}),
        n_test_windows=len(windows),
        ade_1s_m=round(ade_1s, 4),
        ade_2s_m=round(ade_2s, 4),
        ade_3s_m=round(ade_3s, 4),
        fde_1s_m=round(fde_1s, 4),
        fde_2s_m=round(fde_2s, 4),
        fde_3s_m=round(fde_3s, 4),
        closest_approach_mae_m=round(ca_mae, 4),
        ttca_mae_sec=round(ttca_mae, 4),
        non_hazardous_windows=n_non_haz,
        false_alarm_rate_at_2p5m=round(fpr, 4),
        mean_inference_ms=round(mean_inference_ms, 4),
    )


def compute_run_clustered_ci(
    windows: list[TrajectoryWindow],
    preds_future: np.ndarray,
    *,
    n_resamples: int = 1000,
    seed: int = 42,
) -> dict[str, BootstrapCI]:
    """Compute run-level cluster bootstrap 95% CIs for ADE@3s, FDE@3s, and Closest-Approach MAE."""
    gt = np.stack([w.gt_future for w in windows], axis=0)
    anc_fl = np.stack([w.anchor_fl for w in windows], axis=0)[:, None, :]
    anc_hu = np.stack([w.anchor_hu for w in windows], axis=0)[:, None, :]

    err_joint = 0.5 * (
        np.linalg.norm(preds_future[:, :, :2] - gt[:, :, :2], axis=-1)
        + np.linalg.norm(preds_future[:, :, 2:] - gt[:, :, 2:], axis=-1)
    )
    gt_sep = np.linalg.norm((anc_fl + gt[:, :, :2]) - (anc_hu + gt[:, :, 2:]), axis=-1)
    pr_sep = np.linalg.norm(
        (anc_fl + preds_future[:, :, :2]) - (anc_hu + preds_future[:, :, 2:]), axis=-1
    )

    per_win = {
        "ade_3s_m": np.mean(err_joint, axis=1),
        "fde_3s_m": err_joint[:, 29],
        "closest_approach_mae_m": np.abs(np.min(pr_sep, axis=1) - np.min(gt_sep, axis=1)),
    }

    run_ids = np.array([w.run_id for w in windows])
    unique_runs = sorted(set(run_ids.tolist()))
    n_runs = len(unique_runs)
    run_means = {
        m: np.array([float(np.mean(vals[run_ids == rid])) for rid in unique_runs])
        for m, vals in per_win.items()
    }

    rng = np.random.default_rng(seed)
    idx_samples = rng.integers(0, n_runs, size=(n_resamples, n_runs))
    out: dict[str, BootstrapCI] = {}
    for m, rvals in run_means.items():
        boot = np.mean(rvals[idx_samples], axis=1)
        out[m] = BootstrapCI(
            metric=m,
            point_estimate=round(float(np.mean(rvals)), 4),
            ci_low_95=round(float(np.percentile(boot, 2.5)), 4),
            ci_high_95=round(float(np.percentile(boot, 97.5)), 4),
            n_runs=n_runs,
            n_resamples=n_resamples,
        )
    return out


def benchmark_gru_inference(
    model: GRUTrajectoryPredictor,
    windows: list[TrajectoryWindow],
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """Run GRU inference on windows and measure per-sample latency (ms)."""
    dev = torch.device(device)
    model = model.to(dev).eval()
    x = torch.tensor(np.stack([w.features for w in windows]), device=dev)
    c = torch.tensor(np.stack([w.cv_future for w in windows]), device=dev)

    with torch.no_grad():
        n_bench = min(50, len(windows))
        t0 = time.perf_counter()
        for i in range(n_bench):
            _ = model(x[i : i + 1], c[i : i + 1])
        mean_ms = (time.perf_counter() - t0) / max(1, n_bench) * 1000.0
        preds = model(x, c).cpu().numpy()

    return preds, mean_ms
