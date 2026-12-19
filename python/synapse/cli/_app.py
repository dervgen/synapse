"""Thin entry-point assembly for ``synapse`` and ``synapse-bench`` CLIs.

Imports ``register_*`` and ``dispatch_*`` from each domain module,
builds the argparse tree, and dispatches.
"""

from __future__ import annotations

import json
import os
import sys

from synapse.cli._audio_physio import (
    dispatch_audio_physio,
    register_audio_physio_subparser,
)
from synapse.cli._bench import (
    dispatch_bench,
    register_bench_subparser,
    register_bench_subparsers,
)
from synapse.cli._couture import (
    dispatch_couture_synth,
    register_couture_synth_subparser,
)
from synapse.cli._fgpp import dispatch_fgpp, register_fgpp_subparser
from synapse.cli._generate import (
    dispatch_generate,
    dispatch_view,
    register_generate_subparser,
)
from synapse.cli._inspect import (
    dispatch_inspect,
    register_inspect_subparser,
)
from synapse.cli._lora import dispatch_lora, register_lora_subparser
from synapse.cli._morph import dispatch_morph, register_morph_subparser
from synapse.cli._nb3_bridge import dispatch_nb3_bridge, register_nb3_bridge_subparser
from synapse.cli._recon import dispatch_recon, register_recon_subparser
from synapse.cli._refine import (
    dispatch_refine,
    register_refine_subparser,
)
from synapse.cli._reverse import dispatch_reverse, register_reverse_subparser
from synapse.cli._rl import dispatch_rl, register_rl_subparser
from synapse.cli._rsi import dispatch_rsi, register_rsi_subparser
from synapse.cli._terrain import dispatch_terrain, register_terrain_subparser
from synapse.cli._video_to_asset import (
    dispatch_video_to_asset,
    register_video_to_asset_subparser,
)
from synapse.cli._worker import (
    dispatch_worker,
    register_worker_subparser,
)
from synapse.cli.common import (
    SynapseArgumentParser,
    TraceContext,
    get_json_parent_parser,
)
from synapse.errors import ContractValidationError


def main_synapse(args: list[str] | None = None) -> int:
    """Entry point for the ``synapse`` CLI.

    Subcommands::

        synapse fgpp validate <dir>
        synapse fgpp inspect <dir>
        synapse bench list|export-fgpp|run|evaluate
        synapse generate [--model ...] [--trajectory ...] ...
        synapse view [dataset] [--port ...] [--no-browser]
        synapse worker run --bundle <path> [--json]
        synapse lora prepare-data|train|eval|merge [--json]
        synapse rl train-grpo|mine-pairs|construct-local|eval-reward|schedule [--json]
        synapse inspect mesh|align|eval|refine|export-rl-data [--json]
    """
    json_parent = get_json_parent_parser()
    parser = SynapseArgumentParser(
        prog="synapse",
        description="Synapse -- AI-Native 3D Asset Construction Algorithm Core CLI (v9.0)",
        parents=[json_parent],
    )
    subparsers = parser.add_subparsers(dest="command", parser_class=SynapseArgumentParser)

    # Register all domain subparsers with json_parent
    fgpp_parser = register_fgpp_subparser(subparsers, json_parent=json_parent)
    bench_parser = register_bench_subparser(subparsers, json_parent=json_parent)
    register_generate_subparser(subparsers, json_parent=json_parent)
    worker_parser = register_worker_subparser(subparsers, json_parent=json_parent)
    lora_parser = register_lora_subparser(subparsers, json_parent=json_parent)
    inspect_parser = register_inspect_subparser(subparsers, json_parent=json_parent)
    recon_parser = register_recon_subparser(subparsers, json_parent=json_parent)
    refine_parser = register_refine_subparser(subparsers, json_parent=json_parent)
    rsi_parser = register_rsi_subparser(subparsers, json_parent=json_parent)
    rl_parser = register_rl_subparser(subparsers, json_parent=json_parent)
    v2a_parser = register_video_to_asset_subparser(subparsers, json_parent=json_parent)
    couture_parser = register_couture_synth_subparser(subparsers, json_parent=json_parent)
    morph_parser = register_morph_subparser(subparsers, json_parent=json_parent)
    audio_physio_parser = register_audio_physio_subparser(subparsers, json_parent=json_parent)
    reverse_parser = register_reverse_subparser(subparsers, json_parent=json_parent)
    terrain_parser = register_terrain_subparser(subparsers, json_parent=json_parent)
    nb3_bridge_parser = register_nb3_bridge_subparser(subparsers, json_parent=json_parent)

    raw_args = list(args) if args is not None else list(sys.argv[1:])
    is_json_in_raw = "--json" in raw_args

    try:
        parsed = parser.parse_args(args)
    except ContractValidationError as exc:
        trace_ctx = TraceContext.from_env_or_dict(dict(os.environ))
        if is_json_in_raw:
            json.dump(exc.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
            print()
            return int(exc.exit_code)
        print(f"Error [{exc.exit_code}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)

    trace_ctx = TraceContext.from_env_or_dict(dict(os.environ))
    json_mode: bool = bool(getattr(parsed, "json", False)) or is_json_in_raw

    if parsed.command is None:
        if json_mode:
            json.dump(
                {
                    "status": "ok",
                    "exit_code": 0,
                    "trace_id": trace_ctx.trace_id,
                    "message": "No command specified. Use --help.",
                },
                sys.stdout,
                default=str,
            )
            print()
        else:
            parser.print_help()
        return 0

    tb_dir: str | None = getattr(parsed, "traceboard", None)
    tb_started = False
    exit_code = 1
    try:
        if tb_dir:
            from synapse.observability import init_traceboard

            cmd = str(parsed.command)
            sub_cmd = getattr(parsed, f"{cmd.replace('-', '_')}_command", None)
            run_suffix = f"{cmd}_{sub_cmd}" if sub_cmd else cmd
            init_traceboard(
                tb_dir,
                run_name=f"synapse_{run_suffix}",
                trace_id=trace_ctx.trace_id,
            )
            tb_started = True

        if parsed.command == "fgpp":
            exit_code = dispatch_fgpp(parsed, json_mode, trace_ctx, fgpp_parser)
        elif parsed.command == "bench":
            exit_code = dispatch_bench(parsed, json_mode, trace_ctx, bench_parser)
        elif parsed.command == "generate":
            exit_code = dispatch_generate(parsed, json_mode, trace_ctx)
        elif parsed.command == "view":
            exit_code = dispatch_view(parsed, json_mode, trace_ctx)
        elif parsed.command == "worker":
            exit_code = dispatch_worker(
                parsed,
                json_mode,
                trace_ctx,
                worker_parser,
            )
        elif parsed.command == "lora":
            exit_code = dispatch_lora(parsed, json_mode, trace_ctx, lora_parser)
        elif parsed.command == "inspect":
            exit_code = dispatch_inspect(
                parsed,
                json_mode,
                trace_ctx,
                inspect_parser,
            )
        elif parsed.command == "recon":
            exit_code = dispatch_recon(
                parsed,
                json_mode,
                trace_ctx,
                recon_parser,
            )
        elif parsed.command == "refine":
            exit_code = dispatch_refine(
                parsed,
                json_mode,
                trace_ctx,
                refine_parser,
            )
        elif parsed.command == "rsi":
            exit_code = dispatch_rsi(parsed, json_mode, trace_ctx, rsi_parser)
        elif parsed.command == "rl":
            exit_code = dispatch_rl(parsed, json_mode, trace_ctx, rl_parser)
        elif parsed.command == "video-to-asset":
            exit_code = dispatch_video_to_asset(parsed, json_mode, trace_ctx, v2a_parser)
        elif parsed.command == "couture-synth":
            exit_code = dispatch_couture_synth(parsed, json_mode, trace_ctx, couture_parser)
        elif parsed.command == "morph":
            exit_code = dispatch_morph(parsed, json_mode, trace_ctx, morph_parser)
        elif parsed.command == "audio-physio":
            exit_code = dispatch_audio_physio(parsed, json_mode, trace_ctx, audio_physio_parser)
        elif parsed.command == "reverse":
            exit_code = dispatch_reverse(parsed, json_mode, trace_ctx, reverse_parser)
        elif parsed.command == "terrain":
            exit_code = dispatch_terrain(parsed, json_mode, trace_ctx, terrain_parser)
        elif parsed.command == "nb3-bridge":
            exit_code = dispatch_nb3_bridge(parsed, json_mode, trace_ctx, nb3_bridge_parser)
        else:
            parser.print_help()
            exit_code = 0
        return exit_code
    finally:
        if tb_started:
            from synapse.observability import shutdown_traceboard

            shutdown_traceboard(status="finished" if exit_code == 0 else "failed")


def main_bench(args: list[str] | None = None) -> int:
    """Entry point for the ``synapse-bench`` CLI.

    Subcommands::

        synapse-bench list [--tier T1|T2|T3|T4|T5]
        synapse-bench export-fgpp --scenario <id> [--output <dir>]
    """
    json_parent = get_json_parent_parser()
    parser = SynapseArgumentParser(
        prog="synapse-bench",
        description="Synapse-Bench -- evaluation dataset & benchmark CLI",
        parents=[json_parent],
    )
    subparsers = parser.add_subparsers(dest="command", parser_class=SynapseArgumentParser)

    register_bench_subparsers(subparsers, json_parent=json_parent)

    raw_args = list(args) if args is not None else list(sys.argv[1:])
    is_json_in_raw = "--json" in raw_args

    try:
        parsed = parser.parse_args(args)
    except ContractValidationError as exc:
        trace_ctx = TraceContext.from_env_or_dict(dict(os.environ))
        if is_json_in_raw:
            json.dump(exc.to_json_dict(trace_ctx.trace_id), sys.stdout, default=str)
            print()
            return int(exc.exit_code)
        print(f"Error [{exc.exit_code}]: {exc}", file=sys.stderr)
        return int(exc.exit_code)

    trace_ctx = TraceContext.from_env_or_dict(dict(os.environ))
    json_mode: bool = bool(getattr(parsed, "json", False)) or is_json_in_raw

    if parsed.command is None:
        if json_mode:
            json.dump(
                {
                    "status": "ok",
                    "exit_code": 0,
                    "trace_id": trace_ctx.trace_id,
                    "message": "No command specified. Use --help.",
                },
                sys.stdout,
                default=str,
            )
            print()
        else:
            parser.print_help()
        return 0

    tb_dir: str | None = getattr(parsed, "traceboard", None)
    tb_started = False
    exit_code = 1
    try:
        if tb_dir:
            from synapse.observability import init_traceboard

            init_traceboard(
                tb_dir,
                run_name=f"synapse_bench_{parsed.command}",
                trace_id=trace_ctx.trace_id,
            )
            tb_started = True

        exit_code = dispatch_bench(parsed, json_mode, trace_ctx)
        return exit_code
    finally:
        if tb_started:
            from synapse.observability import shutdown_traceboard

            shutdown_traceboard(status="finished" if exit_code == 0 else "failed")
