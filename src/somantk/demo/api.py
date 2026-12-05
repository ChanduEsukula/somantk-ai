"""Single-container FastAPI web application for Somantk AI.

Supports:
  - Built-in NVIDIA warehouse sample clips (ceiling & eye-level, calibrated & uncalibrated)
  - Secure MP4 video uploads (+ optional camera_params.jsonl) with hard size & frame caps
  - Temporary upload cleanup, bounded job retention, and serialized GPU/MPS inference
  - Browser-compatible H.264 video streaming/download and JSON telemetry report download
  - Local storage in development with clean S3-ready storage settings for AWS EC2/ECR
"""

from __future__ import annotations

import json
import os
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from somantk.data.annotations import parse_camera_params_jsonl
from somantk.demo.renderer import DetectorProtocol, process_video

JOB_ID_RE = re.compile(r"^[a-f0-9]{12}$")
ALLOWED_VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv"}
WEB_DIR = Path(__file__).parent / "web"


@dataclass
class AppSettings:
    """Environment-configurable application limits and storage paths."""

    samples_dir: Path = Path(os.environ.get("SOMANTK_SAMPLES_DIR", "raw/phase2_clips"))
    calibration_dir: Path = Path(
        os.environ.get("SOMANTK_CAL_DIR", "raw/phase1b_smoke/nearmiss-artifacts-00001")
    )
    jobs_dir: Path = Path(os.environ.get("SOMANTK_JOBS_DIR", "outputs/web_jobs"))
    weights_path: Path = Path(os.environ.get("SOMANTK_WEIGHTS", "raw/models/yolov8s-worldv2.pt"))
    storage_backend: str = os.environ.get("SOMANTK_STORAGE_BACKEND", "local")
    max_upload_mb: int = int(os.environ.get("SOMANTK_MAX_UPLOAD_MB", "100"))
    max_frames: int = int(os.environ.get("SOMANTK_MAX_FRAMES", "900"))
    max_retained_jobs: int = int(os.environ.get("SOMANTK_MAX_RETAINED_JOBS", "25"))
    conf_threshold: float = float(os.environ.get("SOMANTK_CONF_THRESHOLD", "0.08"))


def _detect_device_label() -> str:
    try:
        import torch

        if torch.cuda.is_available():
            return f"CUDA ({torch.cuda.get_device_name(0)})"
        if torch.backends.mps.is_available():
            return "Apple Silicon MPS"
    except Exception:
        pass
    return "CPU"


def _discover_samples(settings: AppSettings) -> list[dict[str, Any]]:
    """Discover local sample MP4s and check whether exact per-camera calibration exists."""
    if not settings.samples_dir.exists():
        return []
    samples: list[dict[str, Any]] = []
    for idx, mp4 in enumerate(sorted(settings.samples_dir.glob("*.mp4"))):
        name = mp4.name
        parts = name.split(".")
        cam_alias = parts[1] if len(parts) >= 3 else "unknown"
        run_short = parts[0].split("_run_")[-1] if "_run_" in parts[0] else mp4.stem[:24]
        cp_name = name.replace(".rgb.mp4", ".camera_params.jsonl")
        cp_path = settings.calibration_dir / cp_name
        has_cal = cp_path.exists()
        samples.append(
            {
                "id": f"sample_{idx:02d}",
                "label": f"Run {run_short} — {cam_alias}",
                "view_type": "Ceiling CCTV" if "ceiling" in cam_alias else "Eye-Level",
                "filename": name,
                "path": str(mp4),
                "size_mb": round(mp4.stat().st_size / (1024**2), 2),
                "has_calibration": has_cal,
                "calibration_path": str(cp_path) if has_cal else None,
            }
        )
    return samples


async def _save_upload_with_limit(upload: UploadFile, dest: Path, max_bytes: int) -> int:
    """Stream upload to disk while enforcing hard byte cap (prevents disk/RAM exhaustion)."""
    written = 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("wb") as fh:
        while True:
            chunk = await upload.read(1024 * 1024)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                fh.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Upload exceeds maximum allowed size of {max_bytes // (1024**2)} MiB.",
                )
            fh.write(chunk)
    return written


def _prune_old_jobs(jobs_dir: Path, max_retained: int) -> None:
    if not jobs_dir.exists():
        return
    dirs = sorted(
        [d for d in jobs_dir.iterdir() if d.is_dir() and JOB_ID_RE.match(d.name)],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for stale in dirs[max_retained:]:
        shutil.rmtree(stale, ignore_errors=True)


def create_app(
    *,
    detector: DetectorProtocol | None = None,
    settings: AppSettings | None = None,
) -> FastAPI:
    """Create and configure the Somantk AI FastAPI application."""
    cfg = settings or AppSettings()
    cfg.jobs_dir.mkdir(parents=True, exist_ok=True)

    app = FastAPI(
        title="Somantk AI — Physical Interaction Forecasting",
        version="0.4.0",
        description="Warehouse forklift-human detection, tracking, and 1-3s collision-risk prototype.",
    )

    state_lock = threading.Lock()
    inference_lock = threading.Lock()
    cached_detector: list[DetectorProtocol | None] = [detector]

    def _get_detector() -> DetectorProtocol:
        with state_lock:
            if cached_detector[0] is None:
                from somantk.perception.detector import OpenVocabWarehouseDetector

                cached_detector[0] = OpenVocabWarehouseDetector(
                    weights_path=cfg.weights_path,
                    conf_threshold=cfg.conf_threshold,
                )
            return cached_detector[0]

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = WEB_DIR / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Dashboard UI assets not found.")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "Somantk AI",
            "version": "0.4.0",
            "device": _detect_device_label(),
            "storage_backend": cfg.storage_backend,
            "max_upload_mb": cfg.max_upload_mb,
            "max_frames": cfg.max_frames,
            "ffmpeg_available": shutil.which("ffmpeg") is not None,
            "samples_available": len(_discover_samples(cfg)),
        }

    @app.get("/api/samples")
    def list_samples() -> dict[str, Any]:
        # Omit internal filesystem paths from public response
        public_samples = [
            {k: v for k, v in s.items() if k not in ("path", "calibration_path")}
            for s in _discover_samples(cfg)
        ]
        return {"samples": public_samples}

    @app.post("/api/analyze")
    async def analyze_video(
        sample_id: Annotated[str | None, Form()] = None,
        mode: Annotated[str, Form()] = "auto",
        max_frames: Annotated[int | None, Form()] = None,
        video: Annotated[UploadFile | None, File()] = None,
        calibration_file: Annotated[UploadFile | None, File()] = None,
    ) -> JSONResponse:
        if mode not in ("auto", "calibrated", "uncalibrated"):
            raise HTTPException(
                status_code=400, detail="mode must be auto, calibrated, or uncalibrated."
            )
        if not sample_id and video is None:
            raise HTTPException(
                status_code=400, detail="Provide either sample_id or a video upload."
            )

        effective_max_frames = min(max_frames or cfg.max_frames, cfg.max_frames)
        job_id = uuid.uuid4().hex[:12]
        job_dir = cfg.jobs_dir / job_id
        job_dir.mkdir(parents=True, exist_ok=True)

        temp_files: list[Path] = []
        input_path: Path | None = None
        cal_path: Path | None = None

        try:
            if sample_id:
                samples = {s["id"]: s for s in _discover_samples(cfg)}
                if sample_id not in samples:
                    raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")
                input_path = Path(samples[sample_id]["path"])
                if mode in ("auto", "calibrated") and samples[sample_id]["calibration_path"]:
                    cal_path = Path(samples[sample_id]["calibration_path"])
            else:
                assert video is not None
                ext = Path(video.filename or "upload.mp4").suffix.lower()
                if ext not in ALLOWED_VIDEO_EXTS:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Unsupported video extension {ext!r}. Allowed: {sorted(ALLOWED_VIDEO_EXTS)}",
                    )
                input_path = job_dir / f"upload{ext}"
                await _save_upload_with_limit(video, input_path, cfg.max_upload_mb * 1024 * 1024)
                temp_files.append(input_path)

            if calibration_file is not None and calibration_file.filename:
                if not calibration_file.filename.lower().endswith(".jsonl"):
                    raise HTTPException(
                        status_code=400, detail="calibration_file must be a .jsonl file."
                    )
                cal_path = job_dir / "camera_params.jsonl"
                await _save_upload_with_limit(calibration_file, cal_path, 25 * 1024 * 1024)
                temp_files.append(cal_path)

            if mode == "uncalibrated":
                cal_path = None
            elif mode == "calibrated" and cal_path is None:
                raise HTTPException(
                    status_code=400,
                    detail="Calibrated mode requested, but no matching camera_params.jsonl was provided.",
                )

            camera_params = parse_camera_params_jsonl(cal_path) if cal_path is not None else None
            out_video = job_dir / "annotated.mp4"
            out_report = job_dir / "report.json"

            det = _get_detector()
            with inference_lock:
                summary = process_video(
                    input_video=input_path,
                    output_video=out_video,
                    detector=det,
                    camera_params=camera_params,
                    max_frames=effective_max_frames,
                    summary_json_path=out_report,
                    transcode_h264=True,
                )

            _prune_old_jobs(cfg.jobs_dir, cfg.max_retained_jobs)
            payload = summary.model_dump()
            payload["job_id"] = job_id
            payload["video_url"] = f"/api/jobs/{job_id}/video"
            payload["report_url"] = f"/api/jobs/{job_id}/report"
            out_report.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
            return JSONResponse(payload)
        except HTTPException:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise
        except Exception as exc:
            shutil.rmtree(job_dir, ignore_errors=True)
            raise HTTPException(status_code=500, detail=f"Inference failed: {exc}") from exc
        finally:
            for tf in temp_files:
                tf.unlink(missing_ok=True)

    def _validate_job_dir(job_id: str) -> Path:
        if not JOB_ID_RE.match(job_id):
            raise HTTPException(status_code=400, detail="Invalid job_id format.")
        jdir = cfg.jobs_dir / job_id
        if not jdir.exists():
            raise HTTPException(status_code=404, detail="Job not found.")
        return jdir

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> JSONResponse:
        jdir = _validate_job_dir(job_id)
        rep = jdir / "report.json"
        if not rep.exists():
            raise HTTPException(status_code=404, detail="Job report not found.")
        return JSONResponse(json.loads(rep.read_text(encoding="utf-8")))

    @app.get("/api/jobs/{job_id}/video")
    def get_job_video(job_id: str) -> FileResponse:
        jdir = _validate_job_dir(job_id)
        vid = jdir / "annotated.mp4"
        if not vid.exists():
            raise HTTPException(status_code=404, detail="Annotated video not found.")
        return FileResponse(
            path=str(vid),
            media_type="video/mp4",
            filename=f"somantk_{job_id}_annotated.mp4",
        )

    @app.get("/api/jobs/{job_id}/report")
    def download_job_report(job_id: str) -> FileResponse:
        jdir = _validate_job_dir(job_id)
        rep = jdir / "report.json"
        if not rep.exists():
            raise HTTPException(status_code=404, detail="JSON report not found.")
        return FileResponse(
            path=str(rep),
            media_type="application/json",
            filename=f"somantk_{job_id}_report.json",
        )

    return app


app = create_app()
