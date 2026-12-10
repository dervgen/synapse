"""Shared CLI utilities: JSON-mode wrapper and common imports.

Every domain submodule imports ``_run_with_json_mode`` from here so that
error handling and structured-JSON output are consistent across all
``synapse`` and ``synapse-bench`` subcommands.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Literal, NoReturn

from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
    NotImplementedStageError,
    QualityGateError,
    SynapseError,
)
from synapse.telemetry import TraceContext

__all__ = [
    "Any",
    "AssetNotFoundError",
    "BackendUnavailableError",
    "ContractValidationError",
    "ExitCode",
    "Literal",
    "NotImplementedStageError",
    "Path",
    "QualityGateError",
    "SynapseArgumentParser",
    "SynapseError",
    "TraceContext",
    "_run_with_json_mode",
    "add_traceboard_args",
    "argparse",
    "get_common_parent_parser",
    "get_json_parent_parser",
    "json",
    "os",
    "sys",
]


class SynapseArgumentParser(argparse.ArgumentParser):
    """Custom ArgumentParser that converts argument parse errors to ContractValidationError(10)."""

    def error(self, message: str) -> NoReturn:
        raise ContractValidationError(
            f"Invalid CLI argument: {message}",
            agent_fix_hint="Check CLI arguments with --help.",
            details={"argument_error": message},
        )


def get_json_parent_parser() -> SynapseArgumentParser:
    """Return a shared parent parser defining common flags (``--json``, ``--traceboard``).

    Uses ``default=argparse.SUPPRESS`` so flags only appear in the namespace
    when explicitly specified, allowing placement before or after subcommands
    without clobbering parent values.
    """
    parent = SynapseArgumentParser(add_help=False)
    parent.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON to stdout (no log noise)",
    )
    add_traceboard_args(parent, suppress_default=True)
    return parent


def get_common_parent_parser() -> SynapseArgumentParser:
    """Alias for :func:`get_json_parent_parser` returning common CLI parent flags."""
    return get_json_parent_parser()


def add_traceboard_args(
    parser: argparse.ArgumentParser,
    *,
    suppress_default: bool = False,
) -> None:
    """Add the ``--traceboard`` flag to *parser*."""
    parser.add_argument(
        "--traceboard",
        metavar="LOG_DIR",
        default=argparse.SUPPRESS if suppress_default else None,
        help="Enable Traceboard observability; write .tbevt events to LOG_DIR",
    )


def _run_with_json_mode(
    func: Any,
    args: argparse.Namespace,
    json_mode: bool,
    trace_ctx: TraceContext,
) -> int:
    """Execute *func*, catch errors, and emit JSON when requested.

    Args:
        func: Callable that accepts *args* and returns a result dict
              (or ``None`` for side-effect-only commands).
        args: Parsed CLI namespace forwarded to *func*.
        json_mode: Whether to emit structured JSON to stdout.
        trace_ctx: W3C trace context for correlation.

    Returns:
        Process exit code (``0`` on success, error's ``exit_code``
        on ``SynapseError``, ``10`` on unexpected exceptions).
    """
    import warnings

    # Ensure args.json is always in sync with the caller's json_mode,
    # so that handler functions checking ``args.json`` see the correct value.
    args.json = json_mode

    try:
        if json_mode:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                result = func(args)
        else:
            result = func(args)
        if result is None:
            result = {}
        if json_mode:
            payload = {
                "status": "ok",
                "exit_code": 0,
                "trace_id": trace_ctx.trace_id,
                **result,
            }
            json.dump(payload, sys.stdout, default=str)
            print()  # trailing newline
        return 0
    except SynapseError as exc:
        if json_mode:
            json.dump(
                exc.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
        else:
            print(
                f"Error [{exc.exit_code}]: {exc}",
                file=sys.stderr,
            )
        return int(exc.exit_code)
    except SystemExit:
        # Re-raise argparse help / error exits
        raise
    except FileNotFoundError as exc:
        err = SynapseError(
            str(exc),
            ExitCode.RESOURCE_MISSING,
            "Verify the referenced file or asset path exists and retry.",
        )
        if json_mode:
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
        else:
            print(f"Error [{err.exit_code}]: {exc}", file=sys.stderr)
        return int(err.exit_code)
    except (ValueError, TypeError) as exc:
        err = SynapseError(
            str(exc),
            ExitCode.CONTRACT_ERROR,
            "Check input arguments and retry",
        )
        if json_mode:
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
        else:
            print(f"Error [{err.exit_code}]: {exc}", file=sys.stderr)
        return int(err.exit_code)
    except Exception as exc:
        err = SynapseError(
            f"Internal error ({type(exc).__name__}): {exc}",
            ExitCode.CONTRACT_ERROR,
            "Inspect the error detail and check input arguments or environment.",
        )
        if json_mode:
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
        else:
            print(f"Unexpected error ({type(exc).__name__}): {exc}", file=sys.stderr)
        return int(err.exit_code)
