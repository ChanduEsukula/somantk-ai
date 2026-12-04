"""Lightweight PyTorch GRU trajectory predictor and Constant-Velocity baseline.

Operates on 10 Hz (stride-3 from 30 fps) 2D ground-plane trajectories:
  - Observation history: 1.0 s (10 steps)
  - Prediction horizon:  3.0 s (30 steps -> exact 1s, 2s, 3s evaluation)

The GRU predicts residual displacements over a constant-velocity prior, focusing
model capacity on non-linear maneuvers (turns, braking, worker evasion) while
keeping parameter count tiny (~45K parameters) for fast training and inference.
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
    """Comprehensive forecasting metrics for one model on held-out test runs."""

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


def load_run_trajectory_from_jsonl(jsonl_path: Path, stride: int = 3) -> RunTrajectory | None:
    """Extract 10 Hz ground-plane (X, Y) trajectories for forklift and human from one JSONL."""
    lines = [json.loads(ln) for ln in jsonl_path.read_text(encoding="utf-8").splitlines() if ln]
    if len(lines) < (OBS_STEPS + PRED_STEPS) * stride:
        return None

    fl_pts: list[np.ndarray] = []
    hu_pts: list[np.ndarray] = []
    for idx in range(0, len(lines), stride):
        agents = lines[idx].get("agents", {})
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
        # Finite-difference velocities (m/s)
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

            # Constant-velocity prior using mean velocity over last 3 steps (0.3 s)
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
    """Lightweight 2-layer GRU predicting residual displacements over constant velocity."""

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
            nn.Linear(hidden_dim, pred_steps * 4),
        )

    def forward(self, obs_features: torch.Tensor, cv_future: torch.Tensor) -> torch.Tensor:
        """Predict future displacements `[B, pred_steps, 4]` = `cv_future + residual`."""
        _, h_n = self.gru(obs_features)
        residual = self.head(h_n[-1]).view(-1, self.pred_steps, 4)
        return cv_future + residual


def train_gru_predictor(
    train_windows: list[TrajectoryWindow],
    val_windows: list[TrajectoryWindow],
    *,
    epochs: int = 60,
    batch_size: int = 64,
    lr: float = 2e-3,
    seed: int = 42,
    device: str | None = None,
) -> tuple[GRUTrajectoryPredictor, dict[str, list[float]]]:
    """Train GRUTrajectoryPredictor with SmoothL1 loss and best-val checkpoint selection."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))

    x_tr = torch.tensor(np.stack([w.features for w in train_windows]), device=dev)
    c_tr = torch.tensor(np.stack([w.cv_future for w in train_windows]), device=dev)
    y_tr = torch.tensor(np.stack([w.gt_future for w in train_windows]), device=dev)

    x_va = torch.tensor(np.stack([w.features for w in val_windows]), device=dev)
    c_va = torch.tensor(np.stack([w.cv_future for w in val_windows]), device=dev)
    y_va = torch.tensor(np.stack([w.gt_future for w in val_windows]), device=dev)

    model = GRUTrajectoryPredictor().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    loss_fn = nn.SmoothL1Loss(beta=0.25)

    best_val = float("inf")
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    n = len(train_windows)
    for _epoch in range(epochs):
        model.train()
        perm = torch.randperm(n, device=dev)
        tr_losses = []
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            pred = model(x_tr[idx], c_tr[idx])
            loss = loss_fn(pred, y_tr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_va, c_va), y_va).item())

        history["train_loss"].append(float(np.mean(tr_losses)))
        history["val_loss"].append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model, history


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
    gt = np.stack([w.gt_future for w in windows], axis=0)  # [N, 30, 4]
    anc_fl = np.stack([w.anchor_fl for w in windows], axis=0)[:, None, :]  # [N, 1, 2]
    anc_hu = np.stack([w.anchor_hu for w in windows], axis=0)[:, None, :]  # [N, 1, 2]

    # Joint agent displacement errors [N, 30]
    err_fl = np.linalg.norm(preds_future[:, :, :2] - gt[:, :, :2], axis=-1)
    err_hu = np.linalg.norm(preds_future[:, :, 2:] - gt[:, :, 2:], axis=-1)
    err_joint = 0.5 * (err_fl + err_hu)

    ade_1s = float(np.mean(err_joint[:, :10]))
    ade_2s = float(np.mean(err_joint[:, :20]))
    ade_3s = float(np.mean(err_joint[:, :30]))
    fde_1s = float(np.mean(err_joint[:, 9]))
    fde_2s = float(np.mean(err_joint[:, 19]))
    fde_3s = float(np.mean(err_joint[:, 29]))

    # Reconstruct absolute world positions for pairwise separation & TTCA
    gt_sep = np.linalg.norm((anc_fl + gt[:, :, :2]) - (anc_hu + gt[:, :, 2:]), axis=-1)  # [N, 30]
    pr_sep = np.linalg.norm(
        (anc_fl + preds_future[:, :, :2]) - (anc_hu + preds_future[:, :, 2:]), axis=-1
    )

    gt_min_sep = np.min(gt_sep, axis=1)
    pr_min_sep = np.min(pr_sep, axis=1)
    ca_mae = float(np.mean(np.abs(pr_min_sep - gt_min_sep)))

    gt_ttca = (np.argmin(gt_sep, axis=1) + 1) * DT_10HZ
    pr_ttca = (np.argmin(pr_sep, axis=1) + 1) * DT_10HZ
    ttca_mae = float(np.mean(np.abs(pr_ttca - gt_ttca)))

    # False-alarm rate on genuinely non-hazardous windows (gt_min_sep > 3.5 m)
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
        # Single-sample latency measurement over up to 50 samples
        n_bench = min(50, len(windows))
        t0 = time.perf_counter()
        for i in range(n_bench):
            _ = model(x[i : i + 1], c[i : i + 1])
        mean_ms = (time.perf_counter() - t0) / max(1, n_bench) * 1000.0
        preds = model(x, c).cpu().numpy()

    return preds, mean_ms
