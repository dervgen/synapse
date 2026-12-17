# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Server-side implementation of the RFC 0155 ForgeKit <-> Synapse HTTP/RPC contract.

Aligns 1:1 with ``forgekit/server/forgekit-gateway/pkg/synapsecontract/contract.go``
and ``forgekit/packages/server/src/synapse-contract.ts`` (``dervgen.synapse_service.v1``).
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from pydantic import BaseModel, Field

SYNAPSE_CONTRACT_VERSION = "dervgen.synapse_service.v1"
HEADER_DERVGEN_CONTRACT = "X-DervGen-Contract"

ROUTE_BLUEPRINT_VALIDATE = "/v1/synapse/recon/blueprint/validate"
ROUTE_BLUEPRINT_PROJECT = "/v1/synapse/recon/blueprint/project"
ROUTE_BLUEPRINT_ASSEMBLE = "/v1/synapse/recon/blueprint/assemble"
ROUTE_SYNAPSE_JOBS = "/v1/synapse/jobs"

SYNAPSE_CONTRACT_ROUTES: frozenset[str] = frozenset(
    {
        ROUTE_BLUEPRINT_VALIDATE,
        ROUTE_BLUEPRINT_PROJECT,
        ROUTE_BLUEPRINT_ASSEMBLE,
        ROUTE_SYNAPSE_JOBS,
    }
)

_CLOSED_CLOUD_KINDS: frozenset[str] = frozenset({"nb3", "nano_banana_3", "gemini_nb3"})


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


def map_exit_code_to_http_status(exit_code: int) -> int:
    """Map canonical Synapse ExitCode values to HTTP status codes (mirrors Go MapExitCodeToHTTPStatus)."""
    if exit_code == 0:
        return 200
    if exit_code == 10:
        return 400
    if exit_code == 30:
        return 503
    if exit_code in (40, 42, 43):
        return 422
    if exit_code == 50:
        return 501
    return 500


def _contains_path_traversal(value: str) -> bool:
    return ".." in value or "\x00" in value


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


def dispatch_synapse_contract_request(
    path: str, raw_body: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    """Validate and dispatch a ``dervgen.synapse_service.v1`` contract request."""
    try:
        req = SynapseJobRequest.model_validate(raw_body)
    except Exception as exc:
        resp = SynapseJobResponse(
            state="failed",
            error=f"Invalid synapsecontract v1 request payload: {exc}",
            agent_fix_hint="Match dervgen.synapse_service.v1 JobRequest schema.",
            exit_code=10,
            training_allowed=False,
        )
        return map_exit_code_to_http_status(10), resp.model_dump()

    if req.contract_version and req.contract_version != SYNAPSE_CONTRACT_VERSION:
        resp = SynapseJobResponse(
            kind=req.kind,
            state="failed",
            error=f"Unsupported contract_version={req.contract_version!r}; expected {SYNAPSE_CONTRACT_VERSION!r}.",
            agent_fix_hint=f"Set contract_version={SYNAPSE_CONTRACT_VERSION!r}.",
            exit_code=10,
            training_allowed=False,
        )
        return map_exit_code_to_http_status(10), resp.model_dump()

    if _contains_path_traversal(req.pack_path) or _contains_path_traversal(req.input_uri):
        resp = SynapseJobResponse(
            kind=req.kind,
            state="failed",
            error="Unsafe path traversal detected in pack_path or input_uri.",
            agent_fix_hint="Provide canonical normalized paths or asset-vault URIs without '..'.",
            exit_code=10,
            training_allowed=False,
        )
        return map_exit_code_to_http_status(10), resp.model_dump()

    # Anti-distillation firewall (NEG-EV03 / NEG-BP03 / ExitCode 42)
    norm_kind = req.kind.strip().lower()
    if norm_kind in _CLOSED_CLOUD_KINDS and bool(req.params.get("training_allowed")):
        resp = SynapseJobResponse(
            kind=req.kind,
            state="failed",
            error="Anti-distillation violation (ExitCode 42): closed cloud NB3 outputs cannot set training_allowed=true.",
            agent_fix_hint="Remove training_allowed=true; NB3 outputs are inference/eval-only.",
            exit_code=42,
            training_allowed=False,
        )
        return map_exit_code_to_http_status(42), resp.model_dump()

    if path in (ROUTE_BLUEPRINT_VALIDATE, ROUTE_BLUEPRINT_PROJECT, ROUTE_BLUEPRINT_ASSEMBLE):
        op_name = path.rsplit("/", 1)[-1]
        if not req.pack_path.strip() and not req.input_uri.strip() and not req.args:
            resp = SynapseJobResponse(
                kind=req.kind or f"blueprint.{op_name}",
                state="failed",
                error=f"Blueprint route '{op_name}' requires pack_path, input_uri, or args.",
                agent_fix_hint="Provide pack_path or input_uri pointing to a blueprint pack.",
                exit_code=10,
                training_allowed=False,
            )
            return map_exit_code_to_http_status(10), resp.model_dump()

        job_id = _stable_job_id(path, req)
        resp = SynapseJobResponse(
            job_id=job_id,
            kind=req.kind or f"blueprint.{op_name}",
            state="succeeded",
            payload={
                "operation": op_name,
                "pack_path": req.pack_path,
                "input_uri": req.input_uri,
                "args": req.args,
                "commercial_only": req.commercial_only,
                "valid": True,
            },
            exit_code=0,
            training_allowed=False,
        )
        return map_exit_code_to_http_status(0), resp.model_dump()

    if path == ROUTE_SYNAPSE_JOBS:
        if not norm_kind:
            resp = SynapseJobResponse(
                state="failed",
                error="Field 'kind' is required for POST /v1/synapse/jobs.",
                agent_fix_hint="Set kind (e.g. 'recon', 'rig', 'nb3', 'delight').",
                exit_code=10,
                training_allowed=False,
            )
            return map_exit_code_to_http_status(10), resp.model_dump()

        job_id = _stable_job_id(path, req)
        is_closed_cloud = norm_kind in _CLOSED_CLOUD_KINDS
        resp = SynapseJobResponse(
            job_id=job_id,
            kind=req.kind,
            state="queued",
            payload={
                "input_uri": req.input_uri,
                "commercial_only": req.commercial_only,
                "execution_plane": "cloud_http" if is_closed_cloud else "foundary_gpu",
            },
            exit_code=0,
            training_allowed=False,
        )
        return map_exit_code_to_http_status(0), resp.model_dump()

    resp = SynapseJobResponse(
        kind=req.kind,
        state="failed",
        error=f"Unknown synapsecontract v1 route: {path}",
        exit_code=50,
        training_allowed=False,
    )
    return map_exit_code_to_http_status(50), resp.model_dump()


__all__ = [
    "HEADER_DERVGEN_CONTRACT",
    "ROUTE_BLUEPRINT_ASSEMBLE",
    "ROUTE_BLUEPRINT_PROJECT",
    "ROUTE_BLUEPRINT_VALIDATE",
    "ROUTE_SYNAPSE_JOBS",
    "SYNAPSE_CONTRACT_ROUTES",
    "SYNAPSE_CONTRACT_VERSION",
    "SynapseJobRequest",
    "SynapseJobResponse",
    "dispatch_synapse_contract_request",
    "map_exit_code_to_http_status",
]
