"""Command-line interface for Somantk AI Phase 0 / 1A workflows."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from somantk.config import load_audit_config, load_dataset_config
from somantk.data.acquisition import (
    DEFAULT_MAX_TRANSFER_BYTES,
    RemoteTarRangeReader,
    TransferBudget,
)
from somantk.data.annotations import audit_extracted_run
from somantk.data.audit import run_dataset_audit, write_audit_reports
from somantk.data.downloader import DatasetProvenance, download_metadata_indexes
from somantk.data.splits import build_matched_nested_splits, load_artifact_manifest_run_ids


def _cmd_download_metadata(args: argparse.Namespace) -> int:
    cfg = load_dataset_config(Path(args.config))
    provenance = download_metadata_indexes(
        config=cfg,
        workspace_root=Path(args.workspace),
        force=args.force,
    )
    print(f"Downloaded metadata indexes at pinned revision: {provenance.pinned_revision}")
    for key, rec in provenance.files.items():
        print(
            f"  - {key}: {rec.local_path} ({rec.size_bytes:,} bytes, sha256={rec.sha256[:12]}...)"
        )
    print(f"Provenance saved to: {cfg.local_paths.provenance_file}")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    root = Path(args.workspace)
    ds_cfg = load_dataset_config(Path(args.dataset_config))
    audit_cfg = load_audit_config(Path(args.audit_config))

    runs_path = root / ds_cfg.local_paths.raw_metadata_dir / Path(ds_cfg.metadata_files.runs).name
    clips_path = root / ds_cfg.local_paths.raw_metadata_dir / Path(ds_cfg.metadata_files.clips).name

    if not runs_path.exists() or not clips_path.exists():
        print(
            f"ERROR: Metadata Parquet files not found ({runs_path}, {clips_path}). "
            "Run `somantk download-metadata` first.",
            file=sys.stderr,
        )
        return 1

    provenance: DatasetProvenance | None = None
    prov_path = root / ds_cfg.local_paths.provenance_file
    if prov_path.exists():
        provenance = DatasetProvenance.model_validate(
            json.loads(prov_path.read_text(encoding="utf-8"))
        )

    runs_df = pd.read_parquet(runs_path)
    clips_df = pd.read_parquet(clips_path)

    report = run_dataset_audit(
        runs_df=runs_df,
        clips_df=clips_df,
        dataset_config=ds_cfg,
        audit_config=audit_cfg,
        provenance=provenance,
    )

    json_out = Path(args.json_out) if args.json_out else root / ds_cfg.local_paths.audit_json_path
    md_out = Path(args.md_out) if args.md_out else root / ds_cfg.local_paths.audit_markdown_path

    write_audit_reports(report, json_path=json_out, markdown_path=md_out)

    tb = report.target_benchmark
    print(f"Audit complete (revision={report.pinned_revision})")
    print(
        f"  Total: {report.total_runs:,} runs, {report.total_clips:,} clips, "
        f"{report.total_unique_rgb_shards:,} RGB shards ({report.total_rgb_gib:,.2f} GiB)"
    )
    print(
        f"  Target '{tb.target_scenario}': {tb.clean_multi_camera_runs:,} clean multi-camera runs "
        f"({tb.clean_rgb_gib:.2f} GiB across {tb.clean_unique_rgb_shards} shards); "
        f"{tb.excluded_legacy_runs:,} legacy runs excluded"
    )
    print(f"  JSON report:     {json_out}")
    print(f"  Markdown report: {md_out}")
    return 0


def _cmd_inspect_shard(args: argparse.Namespace) -> int:
    root = Path(args.workspace)
    ds_cfg = load_dataset_config(Path(args.dataset_config))
    max_bytes = int(float(args.max_gib) * (1024**3))
    url = (
        f"https://huggingface.co/datasets/{ds_cfg.repo_id}/resolve/"
        f"{ds_cfg.revision}/{args.shard_path}"
    )

    budget = TransferBudget(max_bytes=max_bytes)
    out_dir = root / args.out_dir
    with RemoteTarRangeReader(url=url, budget=budget) as reader:
        entries = reader.index_members()
        telemetry = reader.extract_matching_members(
            entries,
            output_dir=out_dir,
            allowed_suffixes=(
                ".meta.json",
                ".metadata.txt",
                ".camera_params.jsonl",
                ".object_detection.jsonl",
            ),
        )

    runs_path = root / ds_cfg.local_paths.raw_metadata_dir / Path(ds_cfg.metadata_files.runs).name
    clean_ids: set[str] | None = None
    if runs_path.exists():
        runs_df = pd.read_parquet(runs_path)
        clean_ids = set(
            runs_df[
                (runs_df["scenario"] == "nearmiss") & (runs_df["source_kind"] == "multi_camera_run")
            ]["run_id"]
        )

    stems = sorted(p.name.replace(".meta.json", "") for p in out_dir.glob("*.meta.json"))
    audits = []
    for stem in stems:
        audit, _ = audit_extracted_run(out_dir, stem, clean_run_ids=clean_ids)
        audits.append(audit.model_dump())

    report_path = root / args.report_out
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        json.dumps(
            {
                "shard_path": args.shard_path,
                "pinned_revision": ds_cfg.revision,
                "telemetry": telemetry.model_dump(),
                "runs": audits,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"Inspected {args.shard_path}: {telemetry.members_indexed} members indexed, "
        f"{telemetry.members_extracted} extracted, "
        f"{telemetry.network_bytes_transferred / (1024**2):.2f} MiB transferred "
        f"(budget={max_bytes / (1024**3):.2f} GiB)"
    )
    print(f"Report written to: {report_path}")
    return 0


def _cmd_make_splits(args: argparse.Namespace) -> int:
    root = Path(args.workspace)
    ds_cfg = load_dataset_config(Path(args.dataset_config))
    runs_path = root / ds_cfg.local_paths.raw_metadata_dir / Path(ds_cfg.metadata_files.runs).name
    manifest_path = root / args.artifact_manifest

    if not runs_path.exists() or not manifest_path.exists():
        print(
            f"ERROR: Missing required metadata ({runs_path}, {manifest_path}).",
            file=sys.stderr,
        )
        return 1

    runs_df = pd.read_parquet(runs_path)
    art_ids = load_artifact_manifest_run_ids(manifest_path)
    split_manifest = build_matched_nested_splits(
        runs_df=runs_df,
        artifact_run_ids=art_ids,
        pinned_revision=ds_cfg.revision,
        seed=int(args.seed),
    )
    out_path = root / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(split_manifest.model_dump(), indent=2) + "\n", encoding="utf-8")
    print(
        f"Generated nested splits ({split_manifest.total_matched_runs} matched runs): "
        f"val={len(split_manifest.val_run_ids)}, test={len(split_manifest.test_run_ids)}, "
        f"full_train={len(split_manifest.full_train_run_ids)} -> {out_path}"
    )
    return 0


def _cmd_run_video(args: argparse.Namespace) -> int:
    from somantk.demo.renderer import process_video
    from somantk.perception.detector import OpenVocabWarehouseDetector

    detector = OpenVocabWarehouseDetector(
        weights_path=args.weights,
        conf_threshold=float(args.conf),
        device=args.device,
    )
    summary = process_video(
        input_video=Path(args.input),
        output_video=Path(args.output),
        detector=detector,
        max_frames=args.max_frames,
        summary_json_path=Path(args.summary_out) if args.summary_out else None,
    )
    print(
        f"Processed {summary.total_frames} frames -> {summary.output_video}\n"
        f"  Detections: {summary.total_detections_by_class} | "
        f"Tracks created: {summary.total_unique_tracks_created}\n"
        f"  Heuristic risk frames: {summary.risk_frame_counts} | "
        f"Min TTCA: {summary.min_estimated_ttca_sec}s\n"
        f"  Latency: mean={summary.mean_inference_ms}ms (p95={summary.p95_inference_ms}ms), "
        f"effective FPS={summary.effective_fps}"
    )
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run(
        "somantk.demo.api:app",
        host=args.host,
        port=int(args.port),
        reload=bool(args.reload),
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    """Build the Somantk AI CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="somantk",
        description="Somantk AI — Physical AI dataset metadata & auditing CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_dl = sub.add_parser(
        "download-metadata",
        help="Download only pinned Parquet metadata indexes (no video shards).",
    )
    p_dl.add_argument(
        "--config",
        default="configs/dataset.yaml",
        help="Path to dataset YAML config (default: configs/dataset.yaml).",
    )
    p_dl.add_argument(
        "--workspace",
        default=".",
        help="Workspace root directory (default: current directory).",
    )
    p_dl.add_argument(
        "--force",
        action="store_true",
        help="Re-download metadata Parquet files even if already present locally.",
    )
    p_dl.set_defaults(func=_cmd_download_metadata)

    p_audit = sub.add_parser(
        "audit",
        help="Validate Parquet metadata schemas and generate JSON + Markdown audit reports.",
    )
    p_audit.add_argument(
        "--dataset-config",
        default="configs/dataset.yaml",
        help="Path to dataset YAML config (default: configs/dataset.yaml).",
    )
    p_audit.add_argument(
        "--audit-config",
        default="configs/audit.yaml",
        help="Path to audit YAML config (default: configs/audit.yaml).",
    )
    p_audit.add_argument(
        "--workspace",
        default=".",
        help="Workspace root directory (default: current directory).",
    )
    p_audit.add_argument(
        "--json-out",
        default=None,
        help="Optional override path for machine-readable JSON audit report.",
    )
    p_audit.add_argument(
        "--md-out",
        default=None,
        help="Optional override path for human-readable Markdown audit report.",
    )
    p_audit.set_defaults(func=_cmd_audit)

    p_inspect = sub.add_parser(
        "inspect-shard",
        help="Budget-enforced HTTP Range TAR inspection of a single artifact shard.",
    )
    p_inspect.add_argument(
        "--shard-path",
        default="artifacts/forklift_human_nearmiss/nearmiss-artifacts-00001.tar",
        help="Repo-relative path of the artifact TAR shard.",
    )
    p_inspect.add_argument(
        "--max-gib",
        type=float,
        default=DEFAULT_MAX_TRANSFER_BYTES / (1024**3),
        help="Hard transfer budget limit in GiB (default: 6.0).",
    )
    p_inspect.add_argument(
        "--dataset-config",
        default="configs/dataset.yaml",
        help="Path to dataset YAML config.",
    )
    p_inspect.add_argument(
        "--workspace",
        default=".",
        help="Workspace root directory.",
    )
    p_inspect.add_argument(
        "--out-dir",
        default="raw/phase1b_smoke/nearmiss-artifacts-00001",
        help="Local output directory for extracted JSONL/JSON annotations.",
    )
    p_inspect.add_argument(
        "--report-out",
        default="reports/phase_1b_smoke_audit.json",
        help="Output JSON report path.",
    )
    p_inspect.set_defaults(func=_cmd_inspect_shard)

    p_splits = sub.add_parser(
        "make-splits",
        help="Generate deterministic, nested, run-grouped splits over matched runs.",
    )
    p_splits.add_argument(
        "--dataset-config",
        default="configs/dataset.yaml",
        help="Path to dataset YAML config.",
    )
    p_splits.add_argument(
        "--artifact-manifest",
        default="raw/metadata/manifest_nearmiss_artifacts.json",
        help="Path to manifest_nearmiss_artifacts.json.",
    )
    p_splits.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Deterministic split seed (default: 42).",
    )
    p_splits.add_argument(
        "--workspace",
        default=".",
        help="Workspace root directory.",
    )
    p_splits.add_argument(
        "--out",
        default="manifests/splits_nearmiss_v1.json",
        help="Output split manifest path.",
    )
    p_splits.set_defaults(func=_cmd_make_splits)

    p_vid = sub.add_parser(
        "run-video",
        help="Run Detection -> ByteTrack -> Collision Risk -> Annotated MP4 pipeline.",
    )
    p_vid.add_argument("--input", required=True, help="Input MP4 video path.")
    p_vid.add_argument("--output", required=True, help="Output annotated MP4 path.")
    p_vid.add_argument(
        "--weights",
        default="raw/models/yolov8s-worldv2.pt",
        help="Path to YOLO-World weights.",
    )
    p_vid.add_argument("--conf", type=float, default=0.08, help="Detector confidence threshold.")
    p_vid.add_argument("--device", default=None, help="Torch device override (mps/cuda/cpu).")
    p_vid.add_argument("--max-frames", type=int, default=None, help="Optional frame cap.")
    p_vid.add_argument("--summary-out", default=None, help="Optional JSON summary output path.")
    p_vid.set_defaults(func=_cmd_run_video)

    p_srv = sub.add_parser(
        "serve",
        help="Launch the local Somantk AI FastAPI Physical AI dashboard.",
    )
    p_srv.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1).")
    p_srv.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000).")
    p_srv.add_argument("--reload", action="store_true", help="Enable Uvicorn auto-reload.")
    p_srv.set_defaults(func=_cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for `somantk` console script."""
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
