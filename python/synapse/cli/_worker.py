"""Worker subcommand handlers: run."""

from __future__ import annotations

from typing import cast

from synapse.cli.common import (
    Any,
    ExitCode,
    SynapseError,
    argparse,
    json,
    sys,
)


def register_worker_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register the ``worker`` subcommand tree."""
    parents = [json_parent] if json_parent is not None else []
    worker_parser = subparsers.add_parser(
        "worker",
        help="Job bundle worker operations",
        parents=parents,
    )
    worker_sub = worker_parser.add_subparsers(dest="worker_command")

    worker_run = worker_sub.add_parser(
        "run",
        help="Execute a job bundle",
        parents=parents,
    )
    worker_run.add_argument(
        "--bundle",
        required=True,
        help="Path to bundle directory or manifest JSON file",
    )
    worker_run.add_argument(
        "--workspace-root",
        default=None,
        help="Optional workspace root for strict path sandboxing",
    )
    worker_pipes = worker_sub.add_parser(
        "pipelines",
        help="Inspect or resolve v9.0 canonical 4-pipeline AI-3D convergence catalog",
        parents=parents,
    )
    worker_pipes.add_argument(
        "--resolve",
        default=None,
        help="Optional legacy or canonical pipeline name to resolve",
    )
    return cast(argparse.ArgumentParser, worker_parser)


def dispatch_worker(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    worker_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse worker <sub-command>``."""
    worker_cmd = getattr(parsed, "worker_command", None)
    if worker_cmd == "run":
        from synapse.pipeline.bundle_worker import (
            run_worker_cli,
        )

        return run_worker_cli(
            bundle_path=parsed.bundle,
            json_mode=json_mode,
            trace_ctx=trace_ctx,
            workspace_root=getattr(parsed, "workspace_root", None),
        )
    if worker_cmd == "pipelines":
        from synapse.pipeline.hybrid_3d_pipelines import (
            DRIVE_COMMERCIAL_WEIGHT_CATALOG,
            LEGACY_PIPELINE_CONVERGENCE_MAP,
            resolve_canonical_pipeline,
        )

        target = getattr(parsed, "resolve", None)
        payload: dict[str, Any] = {
            "status": "ok",
            "exit_code": 0,
            "canonical_pipelines": sorted(set(LEGACY_PIPELINE_CONVERGENCE_MAP.values())),
            "legacy_convergence_map": dict(LEGACY_PIPELINE_CONVERGENCE_MAP),
            "commercial_weight_catalog": dict(DRIVE_COMMERCIAL_WEIGHT_CATALOG),
        }
        if target:
            payload["resolved_pipeline"] = resolve_canonical_pipeline(str(target))
        if json_mode:
            json.dump(payload, sys.stdout, default=str)
            print()
        else:
            if target:
                print(f"{target} -> {payload['resolved_pipeline']}")
            else:
                for p in payload["canonical_pipelines"]:
                    print(f"  - {p}")
        return 0
    else:
        if json_mode:
            err = SynapseError(
                "Missing worker sub-command (run)",
                ExitCode.CONTRACT_ERROR,
                "Use 'synapse worker run --bundle <path>'.",
            )
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
            return int(err.exit_code)
        worker_parser.print_help()
        return int(ExitCode.CONTRACT_ERROR)
