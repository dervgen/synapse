"""Generate / view subcommand handlers."""

from __future__ import annotations

from synapse.cli.common import (
    Any,
    AssetNotFoundError,
    Path,
    _run_with_json_mode,
    argparse,
)


def _cmd_generate(args: argparse.Namespace) -> dict[str, Any]:
    """Execute dataset generation and return structured summary dict."""
    from synapse.bench.dataset_gen import DatasetConfig, DatasetGenerator

    json_mode = bool(getattr(args, "json", False))
    allow_npz_only = bool(getattr(args, "allow_npz_only", False))
    cfg = DatasetConfig(
        model_name=args.model,
        trajectory_type=args.trajectory,
        num_frames=args.frames,
        width=args.res,
        height=args.res,
        fps=args.fps,
        radius=args.radius,
        val_ratio=args.val_ratio,
        output_dir=args.out,
        strict_exr=not allow_npz_only,
    )

    if not json_mode:
        print("[Synapse] Dataset Generator")
        print(f"   Model:      {cfg.model_name}")
        print(f"   Trajectory: {cfg.trajectory_type} ({cfg.num_frames} frames @ {cfg.fps} fps)")
        print(f"   Resolution: {cfg.width}x{cfg.height}")
        print(f"   Output:     {Path(cfg.output_dir).resolve()}")

    gen = DatasetGenerator(cfg)
    out_dir = gen.generate()

    if not json_mode:
        print(f"\n[OK] Dataset successfully generated at: {out_dir}")
        print(f"   Video:         {out_dir / 'video_all.mp4'}")
        print(f"   Contact Sheet: {out_dir / 'contact_sheet.png'}")
        print(f"   Manifest:      {out_dir / 'manifest.json'}")

    return {
        "status": "ok",
        "output_dir": str(out_dir),
        "frames_count": cfg.num_frames,
        "model": cfg.model_name,
        "trajectory": cfg.trajectory_type,
        "resolution": [cfg.width, cfg.height],
        "fps": cfg.fps,
        "strict_exr": cfg.strict_exr,
        "video_path": str(out_dir / "video_all.mp4"),
        "manifest_path": str(out_dir / "manifest.json"),
    }


def _cmd_view(args: argparse.Namespace) -> dict[str, Any]:
    """Handle 'synapse view' sub-command: export self-contained static HTML (zero persistent server)."""
    from synapse.viewer.server import export_static_html

    json_mode = bool(getattr(args, "json", False))
    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise AssetNotFoundError(
            f"Dataset directory '{dataset_path}' does not exist.",
            agent_fix_hint=f"Ensure '{dataset_path}' exists and contains manifest.json.",
        )

    out_path = getattr(args, "output", None)
    output_path = Path(out_path) if out_path else dataset_path / "viewer.html"
    result_path = export_static_html(dataset_path, output_path=output_path)

    if not json_mode:
        print(f"[Synapse Viewer] Exported self-contained HTML viewer to: {result_path}")

    return {
        "output_path": str(result_path),
        "dataset": str(dataset_path),
    }


def register_generate_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> None:
    """Register ``generate`` and ``view`` subcommands."""
    parents = [json_parent] if json_parent is not None else []
    gen_parser = subparsers.add_parser(
        "generate",
        help="Generate multi-angle video & FGPP datasets",
        parents=parents,
    )
    gen_parser.add_argument("--model", "-m", default="damaged_helmet")
    gen_parser.add_argument(
        "--trajectory",
        "-t",
        default="orbit",
        choices=["orbit", "spiral", "hemisphere", "dolly", "arc"],
    )
    gen_parser.add_argument(
        "--frames",
        "-n",
        type=int,
        default=17,
        help="Number of frames to render (T = 4k + 1, default: 17)",
    )
    gen_parser.add_argument(
        "--allow-npz-only",
        action="store_true",
        default=False,
        help="Allow NPZ-only export (strict_exr=False) when OpenEXR is unavailable.",
    )
    gen_parser.add_argument("--res", "-r", type=int, default=512)
    gen_parser.add_argument("--fps", type=float, default=24.0)
    gen_parser.add_argument("--radius", type=float, default=2.4)
    gen_parser.add_argument("--val-ratio", type=float, default=0.2)
    gen_parser.add_argument(
        "--out",
        "-o",
        default="./data/datasets/sample",
    )

    view_parser = subparsers.add_parser(
        "view",
        help="Export dataset to a self-contained static HTML viewer",
        parents=parents,
    )
    view_parser.add_argument(
        "dataset",
        nargs="?",
        default="./data/datasets/sample",
        help="Path to dataset directory (containing manifest.json)",
    )
    view_parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Output HTML path for static export (default: <dataset>/viewer.html)",
    )


def dispatch_generate(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse generate``."""
    parsed.json = json_mode
    return _run_with_json_mode(
        _cmd_generate,
        parsed,
        json_mode,
        trace_ctx,
    )


def dispatch_view(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
) -> int:
    """Dispatch ``synapse view``."""
    parsed.json = json_mode
    return _run_with_json_mode(
        _cmd_view,
        parsed,
        json_mode,
        trace_ctx,
    )
