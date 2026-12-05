"""Comparable PyTorch trajectory forecasting models: Stationary, CV, MLP, LSTM, GRU.

All models share the exact same tensor contract:
  - Input `obs_features`: `[B, OBS_STEPS=10, 10]` (1.0 s @ 10 Hz)
  - Prior `cv_future`:    `[B, PRED_STEPS=30, 4]` (3.0 s constant-velocity displacements)
  - Output `pred_future`: `[B, PRED_STEPS=30, 4]` (3.0 s predicted displacements in meters)

Neural models normalize `obs_features` using training-only Z-score statistics
embedded as PyTorch buffers (`feat_mean`, `feat_std`) so checkpoints are
self-contained and free of validation/test leakage.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from pydantic import BaseModel
from torch import nn

from somantk.forecasting.gru_predictor import (
    OBS_STEPS,
    PRED_STEPS,
    FeatureNormalizer,
    GRUTrajectoryPredictor,
    TrajectoryMetrics,
    TrajectoryWindow,
    augment_batch_rigid_2d,
    evaluate_predictions,
)


@dataclass(frozen=True)
class TrainingConfig:
    """Hyperparameters for explicit PyTorch sequence model training."""

    epochs: int = 80
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 5e-4
    grad_clip_norm: float = 1.0
    huber_beta: float = 0.25
    patience: int = 12
    lr_factor: float = 0.5
    lr_patience: int = 5
    use_augmentation: bool = True
    seed: int = 42


class TrainingHistory(BaseModel):
    """Per-epoch training diagnostics for learning-curve plotting."""

    model_name: str
    total_params: int
    trainable_params: int
    train_loss: list[float]
    val_loss: list[float]
    learning_rates: list[float]
    best_epoch: int
    best_val_loss: float
    stopped_early: bool


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return `(total_params, trainable_params)` for a PyTorch module."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


class StationaryPredictor(nn.Module):
    """Zero-parameter baseline predicting zero future displacement."""

    def forward(self, obs_features: torch.Tensor, cv_future: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(cv_future)


class ConstantVelocityPredictor(nn.Module):
    """Zero-parameter physics baseline extrapolating recent velocity linearly."""

    def forward(self, obs_features: torch.Tensor, cv_future: torch.Tensor) -> torch.Tensor:
        return cv_future


class MLPTrajectoryPredictor(nn.Module):
    """Feedforward residual MLP baseline flattening the 1.0 s observation window.

    Tensor flow:
      `obs_features [B, 10, 10]` -> Z-score -> flatten `[B, 100]`
      -> `Linear(100, hidden_1) -> LayerNorm -> ReLU -> Dropout`
      -> `Linear(hidden_1, hidden_2) -> ReLU -> Dropout`
      -> `Linear(hidden_2, 120)` -> reshape `[B, 30, 4]`
      -> `+ cv_future` (when `residual=True`).
    """

    def __init__(
        self,
        obs_steps: int = OBS_STEPS,
        input_dim: int = 10,
        hidden_dims: tuple[int, int] = (128, 64),
        pred_steps: int = PRED_STEPS,
        dropout: float = 0.15,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.obs_steps = obs_steps
        self.input_dim = input_dim
        self.pred_steps = pred_steps
        self.residual = residual
        flat_dim = obs_steps * input_dim
        h1, h2 = hidden_dims

        self.net = nn.Sequential(
            nn.Linear(flat_dim, h1),
            nn.LayerNorm(h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, pred_steps * 4),
        )
        self.register_buffer("feat_mean", torch.zeros(input_dim))
        self.register_buffer("feat_std", torch.ones(input_dim))

    def set_normalizer(self, normalizer: FeatureNormalizer) -> None:
        self.feat_mean.copy_(torch.as_tensor(normalizer.mean, dtype=self.feat_mean.dtype))
        self.feat_std.copy_(torch.as_tensor(normalizer.std, dtype=self.feat_std.dtype))

    def forward(self, obs_features: torch.Tensor, cv_future: torch.Tensor) -> torch.Tensor:
        x_norm = (obs_features - self.feat_mean) / self.feat_std
        flat = x_norm.reshape(x_norm.shape[0], -1)
        out = self.net(flat).view(-1, self.pred_steps, 4)
        return cv_future + out if self.residual else out


class LSTMTrajectoryPredictor(nn.Module):
    """Multi-layer residual LSTM trajectory predictor with explicit cell state.

    Tensor flow:
      `obs_features [B, 10, 10]` -> Z-score -> `nn.LSTM(10, hidden_dim, num_layers)`
      -> final top-layer hidden state `h_n[-1] [B, hidden_dim]`
      -> `Linear -> ReLU -> Dropout -> Linear(hidden_dim, 120)` -> `[B, 30, 4]`
      -> `+ cv_future` (when `residual=True`).
    """

    def __init__(
        self,
        input_dim: int = 10,
        hidden_dim: int = 64,
        num_layers: int = 2,
        pred_steps: int = PRED_STEPS,
        dropout: float = 0.15,
        residual: bool = True,
    ) -> None:
        super().__init__()
        self.pred_steps = pred_steps
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.residual = residual

        self.lstm = nn.LSTM(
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
        x_norm = (obs_features - self.feat_mean) / self.feat_std
        _, (h_n, _c_n) = self.lstm(x_norm)
        out = self.head(h_n[-1]).view(-1, self.pred_steps, 4)
        return cv_future + out if self.residual else out


def train_trajectory_model(
    model: nn.Module,
    model_name: str,
    train_windows: list[TrajectoryWindow],
    val_windows: list[TrajectoryWindow],
    *,
    config: TrainingConfig | None = None,
    device: str | None = None,
) -> tuple[nn.Module, TrainingHistory]:
    """Train any trajectory model (MLP, LSTM, GRU) with explicit PyTorch loop.

    Features:
      - Training-only `FeatureNormalizer` embedded inside the model.
      - `SmoothL1Loss` (Huber loss), `AdamW`, `ReduceLROnPlateau`, gradient clipping.
      - Physically consistent 2D rigid-body augmentation (rotation + reflection).
      - Validation-only early stopping restoring the best validation checkpoint.
    """
    cfg = config or TrainingConfig()
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    dev = torch.device(
        device
        or (
            "cuda"
            if torch.cuda.is_available()
            else ("mps" if torch.backends.mps.is_available() else "cpu")
        )
    )

    normalizer = FeatureNormalizer.fit(train_windows)
    if hasattr(model, "set_normalizer"):
        model.set_normalizer(normalizer)
    model = model.to(dev)

    x_tr = torch.tensor(np.stack([w.features for w in train_windows]), device=dev)
    c_tr = torch.tensor(np.stack([w.cv_future for w in train_windows]), device=dev)
    y_tr = torch.tensor(np.stack([w.gt_future for w in train_windows]), device=dev)

    x_va = torch.tensor(np.stack([w.features for w in val_windows]), device=dev)
    c_va = torch.tensor(np.stack([w.cv_future for w in val_windows]), device=dev)
    y_va = torch.tensor(np.stack([w.gt_future for w in val_windows]), device=dev)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=cfg.lr_factor, patience=cfg.lr_patience
    )
    loss_fn = nn.SmoothL1Loss(beta=cfg.huber_beta)

    best_val = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_losses: list[float] = []
    val_losses: list[float] = []
    lrs: list[float] = []
    no_improve = 0
    stopped_early = False
    aug_gen = torch.Generator(device=dev).manual_seed(cfg.seed + 1000)
    n_train = len(train_windows)

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=dev)
        batch_losses: list[float] = []

        for start in range(0, n_train, cfg.batch_size):
            idx = perm[start : start + cfg.batch_size]
            bx, bc, by = x_tr[idx], c_tr[idx], y_tr[idx]
            if cfg.use_augmentation:
                bx, bc, by = augment_batch_rigid_2d(bx, bc, by, rng=aug_gen)

            optimizer.zero_grad()
            pred = model(bx, bc)
            loss = loss_fn(pred, by)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        model.eval()
        with torch.no_grad():
            val_loss = float(loss_fn(model(x_va, c_va), y_va).item())

        train_losses.append(float(np.mean(batch_losses)))
        val_losses.append(val_loss)
        lrs.append(float(optimizer.param_groups[0]["lr"]))
        scheduler.step(val_loss)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= cfg.patience:
                stopped_early = True
                break

    model.load_state_dict(best_state)
    model.eval()
    total_p, train_p = count_parameters(model)
    history = TrainingHistory(
        model_name=model_name,
        total_params=total_p,
        trainable_params=train_p,
        train_loss=train_losses,
        val_loss=val_losses,
        learning_rates=lrs,
        best_epoch=best_epoch,
        best_val_loss=round(best_val, 6),
        stopped_early=stopped_early,
    )
    return model, history


def predict_and_benchmark(
    model: nn.Module,
    windows: list[TrajectoryWindow],
    *,
    device: str = "cpu",
) -> tuple[np.ndarray, float]:
    """Run inference for any trajectory model and return `(preds [N, 30, 4], mean_ms)`."""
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


def build_default_model_suite() -> dict[str, nn.Module]:
    """Instantiate the 5 comparable Pipeline B models (Stationary, CV, MLP, LSTM, GRU)."""
    return {
        "stationary": StationaryPredictor(),
        "constant_velocity": ConstantVelocityPredictor(),
        "residual_mlp": MLPTrajectoryPredictor(hidden_dims=(128, 64), dropout=0.15, residual=True),
        "residual_lstm": LSTMTrajectoryPredictor(
            hidden_dim=64, num_layers=2, dropout=0.15, residual=True
        ),
        "residual_gru": GRUTrajectoryPredictor(hidden_dim=64, num_layers=2, dropout=0.15),
    }


def evaluate_model_suite(
    models: dict[str, nn.Module],
    windows: list[TrajectoryWindow],
    *,
    device: str = "cpu",
) -> tuple[dict[str, TrajectoryMetrics], dict[str, np.ndarray]]:
    """Evaluate all models on the same window set and return `(metrics, predictions)`."""
    metrics: dict[str, TrajectoryMetrics] = {}
    preds_map: dict[str, np.ndarray] = {}
    for name, model in models.items():
        preds, mean_ms = predict_and_benchmark(model, windows, device=device)
        preds_map[name] = preds
        metrics[name] = evaluate_predictions(
            windows, preds, model_name=name, mean_inference_ms=mean_ms
        )
    return metrics, preds_map


def select_best_model_on_val(
    val_metrics: dict[str, TrajectoryMetrics],
    *,
    primary_metric: str = "ade_3s_m",
) -> str:
    """Select the winning model strictly on validation metrics (never test)."""
    return min(
        val_metrics.keys(), key=lambda name: float(getattr(val_metrics[name], primary_metric))
    )
