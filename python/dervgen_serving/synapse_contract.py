# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Server-side implementation of the RFC 0155 ForgeKit <-> Synapse HTTP/RPC contract.

Aligns 1:1 with ``forgekit/server/forgekit-gateway/pkg/synapsecontract/contract.go``
and ``forgekit/packages/server/src/synapse-contract.ts`` (``dervgen.synapse_service.v1``).

Wave R (R274R-01 & R274R-09):
- Dispatches ``/v1/synapse/recon/blueprint/{validate,project,assemble}`` to real
  ``synapse.recon.blueprint.{ingest,guide_project,assembler}`` implementations (zero stubs).
- Tracks real job receipts in a thread-safe registry supporting both ``POST /v1/synapse/jobs``
  and ``GET /v1/synapse/jobs/{job_id}``.
- Enforces anti-distillation (ExitCode 42 -> HTTP 422) for ALL NB3 / closed-cloud job kinds
  including ``nb3_multiview_recon``, ``nb3``, ``nano_banana_3``, and ``gemini_nb3``.
"""

from __future__ import annotations

import hashlib
import json
import threading
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from synapse.errors import SynapseError

from dervgen_serving._studio.security import (
    UnsafeImagePathError,
    _allowed_input_roots_for_adapter,
    _resolve_safe_input_path,
    _resolve_safe_output_path,
)

SYNAPSE_CONTRACT_VERSION = "dervgen.synapse_service.v1"
HEADER_DERVGEN_CONTRACT = "X-DervGen-Contract"

ROUTE_BLUEPRINT_VALIDATE = "/v1/synapse/recon/blueprint/validate"
ROUTE_BLUEPRINT_PROJECT = "/v1/synapse/recon/blueprint/project"
ROUTE_BLUEPRINT_ASSEMBLE = "/v1/synapse/recon/blueprint/assemble"
ROUTE_SYNAPSE_JOBS = "/v1/synapse/jobs"
ROUTE_SYNAPSE_JOBS_PREFIX = "/v1/synapse/jobs/"

SYNAPSE_CONTRACT_ROUTES: frozenset[str] = frozenset(
    {
        ROUTE_BLUEPRINT_VALIDATE,
        ROUTE_BLUEPRINT_PROJECT,
        ROUTE_BLUEPRINT_ASSEMBLE,
        ROUTE_SYNAPSE_JOBS,
    }
)

_CLOSED_CLOUD_SUBSTRINGS: tuple[str, ...] = (
    "nb3",
    "nano_banana",
    "gemini_nb3",
    "gemini-nano-banana",
)


class SynapseJobRequest(BaseModel):
    """Canonical ``synapsecontract v1`` request envelope."""

    contract_version: str = SYNAPSE_CONTRACT_VERSION
    kind: str = ""
    args: list[str] = Field(default_factory=list)
    input_uri: str = ""
    pack_path: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    commercial_only: bool = False


class SynapseJobResponse(BaseModel):
    """Canonical ``synapsecontract v1`` response envelope."""

    contract_version: str = SYNAPSE_CONTRACT_VERSION
    job_id: str = ""
    kind: str = ""
    state: str = "succeeded"
    payload: dict[str, Any] = Field(default_factory=dict)
    output_uris: list[str] = Field(default_factory=list)
    error: str = ""
    agent_fix_hint: str = ""
    exit_code: int = 0
    training_allowed: bool = False


class SynapseContractJobStore:
    """Thread-safe in-memory receipt store backing POST /v1/synapse/jobs & GET /v1/synapse/jobs/{id}."""

    def __init__(self, max_entries: int = 512) -> None:
        self._lock = threading.Lock()
        self._max_entries = max(16, max_entries)
        self._jobs: dict[str, dict[str, Any]] = {}
        self._order: list[str] = []

    def put(self, job_id: str, receipt: dict[str, Any]) -> None:
        with self._lock:
            if job_id not in self._jobs:
                self._order.append(job_id)
            self._jobs[job_id] = dict(receipt)
            while len(self._order) > self._max_entries:
                evict = self._order.pop(0)
                self._jobs.pop(evict, None)

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._jobs.get(job_id)
            return dict(item) if item is not None else None

    def clear(self) -> None:
        with self._lock:
            self._jobs.clear()
            self._order.clear()


def map_exit_code_to_http_status(exit_code: int) -> int:
    """Map canonical Synapse ExitCode values to HTTP status codes (mirrors Go MapExitCodeToHTTPStatus)."""
    if exit_code == 0:
        return 200
    if exit_code == 10:
        return 400
    if exit_code == 20:
        return 404
    if exit_code == 30:
        return 503
    if exit_code in (40, 42, 43):
        return 422
    if exit_code == 50:
        return 501
    if exit_code == 60:
        return 409
    return 500


def _contains_path_traversal(value: str) -> bool:
    return ".." in value or "\x00" in value


def _is_closed_cloud_kind(kind: str) -> bool:
    norm = kind.strip().lower()
    return any(tok in norm for tok in _CLOSED_CLOUD_SUBSTRINGS)


def _extract_arg_value(args: list[str], *flags: str) -> str:
    for idx, tok in enumerate(args):
        for flag in flags:
            if tok == flag and idx + 1 < len(args):
                return args[idx + 1].strip()
            prefix = f"{flag}="
            if tok.startswith(prefix):
                return tok[len(prefix) :].strip()
    return ""


def _stable_job_id(path: str, req: SynapseJobRequest) -> str:
    digest = hashlib.sha256(
        json.dumps(
            {
                "path": path,
                "kind": req.kind,
                "input_uri": req.input_uri,
                "pack_path": req.pack_path,
                "args": req.args,
                "params": req.params,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    return f"synjob_{digest}"


def _error_response(
    *,
    kind: str,
    exit_code: int,
    error: str,
    agent_fix_hint: str = "",
) -> tuple[int, dict[str, Any]]:
    resp = SynapseJobResponse(
        kind=kind,
        state="failed",
        error=error,
        agent_fix_hint=agent_fix_hint,
        exit_code=exit_code,
        training_allowed=False,
    )
    return map_exit_code_to_http_status(exit_code), resp.model_dump()


def _validate_input_path(raw: str, *, label: str, cas_dir: Path | None) -> Path:
    if not raw or "\x00" in raw:
        raise UnsafeImagePathError(f"Invalid empty or NUL path in {label}")
    if cas_dir is not None:
        return _resolve_safe_input_path(raw, _allowed_input_roots_for_adapter(cas_dir))
    if _contains_path_traversal(raw):
        raise UnsafeImagePathError(f"Unsafe path traversal detected in {label}")
    return Path(raw)


def _validate_output_dir(raw: str, *, op_name: str, cas_dir: Path | None) -> Path:
    if cas_dir is not None:
        target = raw or str(cas_dir / "blueprint_outputs" / op_name)
        return _resolve_safe_output_path(target, (cas_dir,), allow_temp_root=False)
    target = raw or f"./output/blueprint_{op_name}"
    if _contains_path_traversal(target):
        raise UnsafeImagePathError(f"Unsafe path traversal detected in {op_name} output_dir")
    return Path(target)


def _execute_blueprint_validate(
    req: SynapseJobRequest, *, cas_dir: Path | None = None
) -> dict[str, Any]:
    from synapse.recon.blueprint.ingest import validate_blueprint_pack

    pack_str = (
        req.pack_path.strip()
        or str(req.params.get("pack_path", "")).strip()
        or _extract_arg_value(req.args, "--pack", "--pack-path", "--input")
    )
    if not pack_str:
        raise ValueError("pack_path is required for blueprint validate")
    pack_path = _validate_input_path(pack_str, label="pack_path", cas_dir=cas_dir)

    lock_raw = str(req.params.get("decontam_lock", "")).strip() or _extract_arg_value(
        req.args, "--decontam-lock"
    )
    lock_path = (
        _validate_input_path(lock_raw, label="decontam_lock", cas_dir=cas_dir) if lock_raw else None
    )
    max_view_drift = float(req.params.get("max_view_drift", 0.08))
    max_slice_drift = float(req.params.get("max_slice_drift", 0.10))
    enforce_res = bool(req.params.get("enforce_resolution_tier", False))

    report = validate_blueprint_pack(
        pack_path,
        decontam_lock_path=lock_path,
        max_view_drift=max_view_drift,
        max_slice_drift=max_slice_drift,
        enforce_resolution_tier=enforce_res,
    )
    payload = report.to_dict()
    payload["status"] = "ok"
    return payload


def _execute_blueprint_project(
    req: SynapseJobRequest, *, cas_dir: Path | None = None
) -> dict[str, Any]:
    from synapse.recon.blueprint.guide_project import project_blueprint_guides_onto_mesh

    part_str = (
        req.pack_path.strip()
        or str(req.params.get("part_path", "")).strip()
        or _extract_arg_value(req.args, "--part", "--part-path", "--pack")
    )
    mesh_str = (
        req.input_uri.strip()
        or str(req.params.get("mesh_path", "")).strip()
        or _extract_arg_value(req.args, "--mesh", "--input")
    )
    out_raw = str(req.params.get("output_dir", "")).strip() or _extract_arg_value(
        req.args, "--output", "-o"
    )
    if not part_str or not mesh_str:
        raise ValueError(
            "part_path/pack_path and mesh_path/input_uri are required for blueprint project"
        )
    part_path = _validate_input_path(part_str, label="part_path", cas_dir=cas_dir)
    mesh_path = _validate_input_path(mesh_str, label="mesh_path", cas_dir=cas_dir)
    out_dir = _validate_output_dir(out_raw, op_name="guides", cas_dir=cas_dir)

    res = project_blueprint_guides_onto_mesh(
        part_path,
        mesh_path,
        output_dir=out_dir,
        export_obj=not bool(req.params.get("no_obj", False)),
    )
    payload = res.to_summary_dict()
    payload["status"] = "ok"
    return payload


def _execute_blueprint_assemble(
    req: SynapseJobRequest, *, cas_dir: Path | None = None
) -> dict[str, Any]:
    from synapse.recon.blueprint.assembler import assemble_blueprint_pack
    from synapse.recon.blueprint.slice_sdf import SliceGrowthConfig

    asm_str = (
        req.pack_path.strip()
        or str(req.params.get("assembly_path", "")).strip()
        or _extract_arg_value(req.args, "--assembly", "--pack", "--pack-path")
    )
    out_raw = str(req.params.get("output_dir", "")).strip() or _extract_arg_value(
        req.args, "--output", "-o"
    )
    if not asm_str:
        raise ValueError("assembly_path/pack_path is required for blueprint assemble")
    asm_path = _validate_input_path(asm_str, label="assembly_path", cas_dir=cas_dir)
    out_dir = _validate_output_dir(out_raw, op_name="assembly", cas_dir=cas_dir)

    gcfg = SliceGrowthConfig(
        target_layers=int(req.params.get("layers", 256)),
        lateral_resolution=int(req.params.get("grid_res", 44)),
    )
    res = assemble_blueprint_pack(
        asm_path,
        output_dir=out_dir,
        growth_config=gcfg,
        sdf_union_grid_res=int(req.params.get("sdf_union_grid_res", 32)),
    )
    payload = res.to_summary_dict()
    payload["status"] = "ok"
    return payload


def _dispatch_blueprint_op(
    op_name: str,
    req: SynapseJobRequest,
    *,
    job_id: str,
    job_store: SynapseContractJobStore | None,
    cas_dir: Path | None = None,
    exec_lock: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    import contextlib

    kind = req.kind or f"blueprint_{op_name}"
    lock_ctx = exec_lock if exec_lock is not None else contextlib.nullcontext()
    try:
        with lock_ctx:
            if op_name == "validate":
                payload = _execute_blueprint_validate(req, cas_dir=cas_dir)
            elif op_name == "project":
                payload = _execute_blueprint_project(req, cas_dir=cas_dir)
            else:
                payload = _execute_blueprint_assemble(req, cas_dir=cas_dir)
    except SynapseError as exc:
        return _error_response(
            kind=kind,
            exit_code=int(exc.exit_code),
            error=str(exc),
            agent_fix_hint=exc.agent_fix_hint,
        )
    except (UnsafeImagePathError, ValueError) as exc:
        return _error_response(
            kind=kind,
            exit_code=10,
            error=str(exc),
            agent_fix_hint="Provide a canonical non-symlink path strictly inside the serving sandbox root.",
        )
    except FileNotFoundError as exc:
        return _error_response(
            kind=kind,
            exit_code=20,
            error=str(exc),
            agent_fix_hint="Stage the requested blueprint manifest inside cas_dir before retrying.",
        )
    except Exception as exc:
        return _error_response(
            kind=kind,
            exit_code=30,
            error=f"Blueprint {op_name} failed: {exc}",
            agent_fix_hint="Check serving runtime logs and blueprint asset integrity.",
        )

    resp = SynapseJobResponse(
        job_id=job_id,
        kind=kind,
        state="succeeded",
        payload=payload,
        exit_code=0,
        training_allowed=False,
    )
    dumped = resp.model_dump()
    if job_store is not None:
        job_store.put(job_id, dumped)
    return map_exit_code_to_http_status(0), dumped


_BLUEPRINT_KIND_TO_OP: dict[str, str] = {
    "blueprint_validate": "validate",
    "blueprint_project": "project",
    "blueprint_assemble": "assemble",
}


def dispatch_synapse_contract_request(
    path: str,
    raw_body: dict[str, Any],
    *,
    job_store: SynapseContractJobStore | None = None,
    adapters: dict[str, Any] | None = None,
    cas_dir: Path | None = None,
    commercial_only: bool | None = None,
    exec_lock: Any | None = None,
) -> tuple[int, dict[str, Any]]:
    """Validate and dispatch a ``dervgen.synapse_service.v1`` contract request to real Synapse executors."""
    try:
        req = SynapseJobRequest.model_validate(raw_body)
    except Exception as exc:
        return _error_response(
            kind="",
            exit_code=10,
            error=f"Invalid synapsecontract v1 request payload: {exc}",
            agent_fix_hint="Match dervgen.synapse_service.v1 JobRequest schema.",
        )

    if req.contract_version and req.contract_version != SYNAPSE_CONTRACT_VERSION:
        return _error_response(
            kind=req.kind,
            exit_code=10,
            error=f"Unsupported contract_version={req.contract_version!r}; expected {SYNAPSE_CONTRACT_VERSION!r}.",
            agent_fix_hint=f"Set contract_version={SYNAPSE_CONTRACT_VERSION!r}.",
        )

    if _contains_path_traversal(req.pack_path) or _contains_path_traversal(req.input_uri):
        return _error_response(
            kind=req.kind,
            exit_code=10,
            error="Unsafe path traversal detected in pack_path or input_uri.",
            agent_fix_hint="Provide canonical normalized paths or asset-vault URIs without '..'.",
        )

    # Anti-distillation firewall (NEG-EV03 / NEG-BP03 / ExitCode 42 — catches nb3, nb3_multiview_recon, etc.)
    if _is_closed_cloud_kind(req.kind) and bool(req.params.get("training_allowed")):
        return _error_response(
            kind=req.kind,
            exit_code=42,
            error="Anti-distillation violation (ExitCode 42): closed cloud NB3 outputs cannot set training_allowed=true.",
            agent_fix_hint="Remove training_allowed=true; NB3 outputs are inference/eval-only.",
        )

    if commercial_only is True:
        req.commercial_only = True

    if path in (ROUTE_BLUEPRINT_VALIDATE, ROUTE_BLUEPRINT_PROJECT, ROUTE_BLUEPRINT_ASSEMBLE):
        op_name = path.rsplit("/", 1)[-1]
        return _dispatch_blueprint_op(
            op_name,
            req,
            job_id=_stable_job_id(path, req),
            job_store=job_store,
            cas_dir=cas_dir,
            exec_lock=exec_lock,
        )

    if path == ROUTE_SYNAPSE_JOBS:
        norm_kind = req.kind.strip().lower()
        if not norm_kind:
            return _error_response(
                kind="",
                exit_code=10,
                error="Field 'kind' is required for POST /v1/synapse/jobs.",
                agent_fix_hint="Set kind to a blueprint operation ('blueprint_validate', 'blueprint_project', 'blueprint_assemble') or a registered serving adapter.",
            )

        job_id = _stable_job_id(path, req)
        if norm_kind in _BLUEPRINT_KIND_TO_OP:
            return _dispatch_blueprint_op(
                _BLUEPRINT_KIND_TO_OP[norm_kind],
                req,
                job_id=job_id,
                job_store=job_store,
                cas_dir=cas_dir,
                exec_lock=exec_lock,
            )

        if adapters is not None and norm_kind in adapters:
            import contextlib

            adapter = adapters[norm_kind]
            inputs: dict[str, Any] = dict(req.params.get("inputs") or {})
            if req.input_uri and "input_uri" not in inputs:
                inputs["input_uri"] = req.input_uri
            if req.pack_path and "pack_path" not in inputs:
                inputs["pack_path"] = req.pack_path
            exec_params = dict(req.params)
            if "worker_cmd" in exec_params and exec_params.get("worker_cmd"):
                return _error_response(
                    kind=req.kind,
                    exit_code=10,
                    error="Parameter 'worker_cmd' is forbidden on /v1/synapse/jobs.",
                    agent_fix_hint="Remove 'worker_cmd' from request params; subprocess commands are server-controlled.",
                )
            exec_params.pop("worker_cmd", None)
            if commercial_only is True:
                exec_params["commercial_only"] = True
                exec_params.pop("allow_non_commercial", None)
            else:
                exec_params["commercial_only"] = bool(req.commercial_only)
            if not getattr(adapter, "allow_mock", False):
                exec_params["allow_mock"] = False
            lock_ctx = exec_lock if exec_lock is not None else contextlib.nullcontext()
            try:
                if hasattr(adapter, "assert_commercial_policy"):
                    adapter.assert_commercial_policy(exec_params)
                with lock_ctx:
                    outputs = adapter.infer(inputs, exec_params)
                if (
                    isinstance(outputs, dict)
                    and outputs.get("is_mock") is True
                    and not getattr(adapter, "allow_mock", False)
                ):
                    return _error_response(
                        kind=req.kind,
                        exit_code=30,
                        error=f"Adapter '{norm_kind}' returned mock output while allow_mock is disabled.",
                        agent_fix_hint="Run with real materialized weights or explicitly enable allow_mock in isolated tests.",
                    )
            except SynapseError as exc:
                return _error_response(
                    kind=req.kind,
                    exit_code=int(exc.exit_code),
                    error=str(exc),
                    agent_fix_hint=exc.agent_fix_hint,
                )
            except Exception as exc:
                return _error_response(
                    kind=req.kind,
                    exit_code=30,
                    error=f"Synchronous adapter '{norm_kind}' execution failed: {exc}",
                    agent_fix_hint=f"Verify weights and runtime availability for adapter '{norm_kind}'.",
                )
            resp = SynapseJobResponse(
                job_id=job_id,
                kind=req.kind,
                state="succeeded",
                payload=outputs if isinstance(outputs, dict) else {"result": outputs},
                exit_code=0,
                training_allowed=False,
            )
            dumped = resp.model_dump()
            if job_store is not None:
                job_store.put(job_id, dumped)
            return map_exit_code_to_http_status(0), dumped

        return _error_response(
            kind=req.kind,
            exit_code=50,
            error=(
                f"No synchronous executor registered for job kind '{req.kind}'. "
                "Stateless dervgen_serving does not maintain an in-process async job queue."
            ),
            agent_fix_hint=(
                "Use a blueprint operation or registered serving adapter kind, or enqueue "
                "asynchronous jobs via Go foundary/render-farm."
            ),
        )

    return _error_response(
        kind=req.kind,
        exit_code=50,
        error=f"Unknown synapsecontract v1 route: {path}",
    )


__all__ = [
    "HEADER_DERVGEN_CONTRACT",
    "ROUTE_BLUEPRINT_ASSEMBLE",
    "ROUTE_BLUEPRINT_PROJECT",
    "ROUTE_BLUEPRINT_VALIDATE",
    "ROUTE_SYNAPSE_JOBS",
    "ROUTE_SYNAPSE_JOBS_PREFIX",
    "SYNAPSE_CONTRACT_ROUTES",
    "SYNAPSE_CONTRACT_VERSION",
    "SynapseContractJobStore",
    "SynapseJobRequest",
    "SynapseJobResponse",
    "dispatch_synapse_contract_request",
    "map_exit_code_to_http_status",
]
