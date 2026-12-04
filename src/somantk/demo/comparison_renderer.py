"""Side-by-side Constant-Velocity vs. PyTorch GRU trajectory comparison renderer.

Generates:
1. A playable side-by-side MP4 video showing the actual warehouse RGB frame
   alongside synchronized Bird's-Eye-View (BEV) ground-plane trajectory plots
   comparing Constant-Velocity (left) vs. PyTorch GRU (right) against actual
   ground-truth future paths over 1s, 2s, and 3s horizons.
2. A static high-resolution BEV comparison PNG figure for portfolio / reports.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from somantk.forecasting.gru_predictor import DT_10HZ, RunTrajectory


def _draw_bev_panel(
    ax: plt.Axes,
    title: str,
    hist_fl: np.ndarray,
    hist_hu: np.ndarray,
    gt_fl: np.ndarray,
    gt_hu: np.ndarray,
    pred_fl: np.ndarray,
    pred_hu: np.ndarray,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
) -> None:
    ax.clear()
    ax.set_facecolor("#12151a")
    ax.grid(True, color="#2a303c", linestyle="--", linewidth=0.6)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("World X (meters)", color="#d0d6e0", fontsize=9)
    ax.set_ylabel("World Y (meters)", color="#d0d6e0", fontsize=9)
    ax.tick_params(colors="#a8b0bc", labelsize=8)

    # Past 1.0s history
    ax.plot(hist_fl[:, 0], hist_fl[:, 1], color="#ff9f1c", lw=2.2, label="Forklift past (1s)")
    ax.plot(hist_hu[:, 0], hist_hu[:, 1], color="#2ec4b6", lw=2.2, label="Human past (1s)")
    ax.scatter(hist_fl[-1, 0], hist_fl[-1, 1], color="#ff9f1c", s=60, zorder=5)
    ax.scatter(hist_hu[-1, 0], hist_hu[-1, 1], color="#2ec4b6", s=60, zorder=5)

    # Actual GT future (3.0s)
    ax.plot(gt_fl[:, 0], gt_fl[:, 1], color="#ffffff", lw=2.0, ls="--", label="Actual future (3s)")
    ax.plot(gt_hu[:, 0], gt_hu[:, 1], color="#ffffff", lw=2.0, ls="--")

    # Predicted future (3.0s)
    ax.plot(pred_fl[:, 0], pred_fl[:, 1], color="#ff4d6d", lw=2.4, label="Predicted future (3s)")
    ax.plot(pred_hu[:, 0], pred_hu[:, 1], color="#72efdd", lw=2.4)

    # Mark 1s, 2s, 3s endpoints
    for idx in (9, 19, 29):
        ax.scatter(pred_fl[idx, 0], pred_fl[idx, 1], color="#ff4d6d", s=26, zorder=6)
        ax.scatter(gt_fl[idx, 0], gt_fl[idx, 1], color="#ffffff", s=18, marker="x", zorder=6)

    # Metrics for this frame
    ade_fl = float(np.mean(np.linalg.norm(pred_fl - gt_fl, axis=-1)))
    ade_hu = float(np.mean(np.linalg.norm(pred_hu - gt_hu, axis=-1)))
    ade = 0.5 * (ade_fl + ade_hu)
    gt_min_d = float(np.min(np.linalg.norm(gt_fl - gt_hu, axis=-1)))
    pr_min_d = float(np.min(np.linalg.norm(pred_fl - pred_hu, axis=-1)))

    ax.set_title(
        f"{title}\n3s ADE: {ade:.2f}m | Pred min-sep: {pr_min_d:.2f}m (GT: {gt_min_d:.2f}m)",
        color="#f0f4f8",
        fontsize=10,
        pad=8,
    )
    ax.legend(loc="upper right", fontsize=7, facecolor="#1a1e26", edgecolor="#333", labelcolor="w")


def render_static_bev_comparison(
    run: RunTrajectory,
    t_now_10hz: int,
    cv_pred_rel: np.ndarray,
    gru_pred_rel: np.ndarray,
    output_png: Path,
) -> None:
    """Save a publication-clean side-by-side BEV trajectory plot (CV vs. GRU)."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    hist_fl = run.forklift_xy[t_now_10hz - 9 : t_now_10hz + 1]
    hist_hu = run.human_xy[t_now_10hz - 9 : t_now_10hz + 1]
    gt_fl = run.forklift_xy[t_now_10hz + 1 : t_now_10hz + 31]
    gt_hu = run.human_xy[t_now_10hz + 1 : t_now_10hz + 31]

    anc_fl = run.forklift_xy[t_now_10hz]
    anc_hu = run.human_xy[t_now_10hz]
    cv_fl, cv_hu = anc_fl + cv_pred_rel[:, :2], anc_hu + cv_pred_rel[:, 2:]
    gru_fl, gru_hu = anc_fl + gru_pred_rel[:, :2], anc_hu + gru_pred_rel[:, 2:]

    all_pts = np.vstack([hist_fl, hist_hu, gt_fl, gt_hu, cv_fl, cv_hu, gru_fl, gru_hu])
    pad = 1.2
    xlim = (float(all_pts[:, 0].min() - pad), float(all_pts[:, 0].max() + pad))
    ylim = (float(all_pts[:, 1].min() - pad), float(all_pts[:, 1].max() + pad))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5.5), facecolor="#0d1014")
    _draw_bev_panel(
        ax1, "Constant-Velocity Baseline", hist_fl, hist_hu, gt_fl, gt_hu, cv_fl, cv_hu, xlim, ylim
    )
    _draw_bev_panel(
        ax2, "PyTorch GRU Predictor", hist_fl, hist_hu, gt_fl, gt_hu, gru_fl, gru_hu, xlim, ylim
    )
    fig.suptitle(
        f"Somantk AI Phase 3 — Run {run.run_id} @ t={t_now_10hz * DT_10HZ:.1f}s (1s history -> 3s forecast)",
        color="#ffffff",
        fontsize=12,
        y=0.98,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(output_png, dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_side_by_side_comparison_video(
    run: RunTrajectory,
    rgb_video_path: Path,
    cv_preds_by_step: dict[int, np.ndarray],
    gru_preds_by_step: dict[int, np.ndarray],
    output_mp4: Path,
) -> None:
    """Render a playable 10 FPS side-by-side MP4: RGB view (top) + CV vs. GRU BEV (bottom)."""
    output_mp4.parent.mkdir(parents=True, exist_ok=True)
    steps = sorted(set(cv_preds_by_step.keys()) & set(gru_preds_by_step.keys()))
    if not steps:
        raise ValueError("No overlapping steps between CV and GRU predictions")

    all_xy = np.vstack([run.forklift_xy, run.human_xy])
    xlim = (float(all_xy[:, 0].min() - 1.5), float(all_xy[:, 0].max() + 1.5))
    ylim = (float(all_xy[:, 1].min() - 1.5), float(all_xy[:, 1].max() + 1.5))

    cap = cv2.VideoCapture(str(rgb_video_path))
    out_w, out_h = 1280, 720
    writer = None
    for codec in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(output_mp4), cv2.VideoWriter_fourcc(*codec), 10.0, (out_w, out_h))
        if w.isOpened():
            writer = w
            break
        w.release()
    if writer is None:
        cap.release()
        raise RuntimeError(f"Could not open VideoWriter for {output_mp4}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 4.2), dpi=100, facecolor="#0d1014")
    try:
        for step in steps:
            f_rgb = step * 3
            cap.set(cv2.CAP_PROP_POS_FRAMES, f_rgb)
            ok, rgb = cap.read()
            if not ok:
                continue

            hist_fl = run.forklift_xy[step - 9 : step + 1]
            hist_hu = run.human_xy[step - 9 : step + 1]
            gt_fl = run.forklift_xy[step + 1 : step + 31]
            gt_hu = run.human_xy[step + 1 : step + 31]
            anc_fl = run.forklift_xy[step]
            anc_hu = run.human_xy[step]

            cv_rel = cv_preds_by_step[step]
            gru_rel = gru_preds_by_step[step]
            _draw_bev_panel(
                ax1,
                "Constant-Velocity Baseline",
                hist_fl,
                hist_hu,
                gt_fl,
                gt_hu,
                anc_fl + cv_rel[:, :2],
                anc_hu + cv_rel[:, 2:],
                xlim,
                ylim,
            )
            _draw_bev_panel(
                ax2,
                "PyTorch GRU Predictor",
                hist_fl,
                hist_hu,
                gt_fl,
                gt_hu,
                anc_fl + gru_rel[:, :2],
                anc_hu + gru_rel[:, 2:],
                xlim,
                ylim,
            )
            fig.tight_layout()
            fig.canvas.draw()
            bev_rgba = np.asarray(fig.canvas.buffer_rgba())
            bev_bgr = cv2.cvtColor(bev_rgba, cv2.COLOR_RGBA2BGR)
            bev_resized = cv2.resize(bev_bgr, (out_w, 420))

            # Top strip: centered 16:9 RGB frame (533x300) + dark telemetry side panel
            top = np.full((300, out_w, 3), (15, 18, 22), dtype=np.uint8)
            rgb_small = cv2.resize(rgb, (533, 300))
            top[:, :533] = rgb_small
            cv2.putText(
                top,
                "Somantk AI Phase 3 | Side-by-Side Trajectory Validation",
                (560, 55),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (245, 245, 245),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                top,
                f"Run: {run.run_id} | t = {step * DT_10HZ:04.1f}s (Frame {f_rgb:03d})",
                (560, 100),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (180, 210, 235),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                top,
                "White dashed = Actual 3s Ground-Truth Path",
                (560, 155),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                top,
                "Red/Cyan solid = Predicted 3s Path (1s / 2s / 3s dots)",
                (560, 190),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (120, 180, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.putText(
                top,
                "Calibrated Ground-Plane Coordinates (meters, Z=0)",
                (560, 240),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (150, 230, 180),
                1,
                cv2.LINE_AA,
            )

            composed = np.vstack([top, bev_resized])
            writer.write(composed)
    finally:
        cap.release()
        writer.release()
        plt.close(fig)
