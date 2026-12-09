"""HITL (Human-In-The-Loop) circuit breaker and CommandIR records.

Implements the 15-minute engineering circuit breaker from RFC 0044 §4.4:
any single asset or shot that exceeds the maximum manual-refinement
budget triggers a :class:`~synapse.errors.CircuitBreakerError` with a
domain-specific fallback recommendation.

.. note::

   ``evaluate_hitl_circuit_breaker`` has been moved to :mod:`synapse.errors`
   (Tier-0) to break the ``refine → bridge`` circular dependency.
   This module re-exports it for backward compatibility.
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from synapse.errors import (
    CircuitBreakerError,
    ContractValidationError,
    evaluate_hitl_circuit_breaker,
)

__all__ = [
    "CircuitBreakerError",
    "CommandIRRecord",
    "OperatorIdentity",
    "PersistentHitlLedger",
    "evaluate_hitl_circuit_breaker",
    "from_tecton_command_group_ir",
    "to_tecton_command_group_ir",
]

# -----------------------------------------------------------------------
# Operator identity
# -----------------------------------------------------------------------


@dataclass
class OperatorIdentity:
    """Identity of a human or agent operator.

    Attributes:
        kind: Operator tier — ``"human_l1"`` (basic QA),
            ``"human_l2"`` (senior artist), or ``"agent"`` (AI).
        operator_id: Unique operator identifier.
        model_urn: URN of the AI model, if ``kind == "agent"``.
    """

    kind: Literal["human_l1", "human_l2", "agent"]
    operator_id: str
    model_urn: str | None = None


# -----------------------------------------------------------------------
# CommandIR data record
# -----------------------------------------------------------------------


@dataclass
class CommandIRRecord:
    """A single Command Interaction Record for RSI data collection.

    Captures the intent, before/after state URIs, and timing of a
    manual or agent-driven refinement action so that the RSI flywheel
    can learn from operator behaviour.

    Attributes:
        intent_group_id: Grouping key for related intents.
        intent: Free-text description of the operator's goal.
        state_before_uri: URI pointing to the scene state snapshot
            before the action.
        actions: Ordered list of atomic action dicts.
        state_after_uri: URI pointing to the scene state snapshot
            after the action.
        feedback: Operator feedback or quality label.
        elapsed_seconds: Wall-clock time spent on this action.
    """

    intent_group_id: str
    intent: str
    state_before_uri: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    state_after_uri: str = ""
    feedback: str = ""
    elapsed_seconds: float = 0.0


def to_tecton_command_group_ir(
    record: CommandIRRecord,
    *,
    group_id: str | None = None,
    workspace_id: str = "default",
    domain: str = "stage",
    scope_path: str = "/",
    operator: OperatorIdentity | None = None,
    client_seq: int = 1,
    timestamp_ms: int | None = None,
    is_portable: bool = True,
    is_atomic_transaction: bool = True,
    input_channel: Literal[
        "command_headless", "interactive_pointer", "interactive_stylus", "script_macro"
    ] = "command_headless",
    dirty_prim_paths: list[str] | None = None,
    dirty_from_time: float | None = None,
) -> dict[str, Any]:
    """Serialize a ``CommandIRRecord`` into Tecton ``CommandGroupIR`` (RFC 0028 / 0067 / 0117 / 0123).

    Strictly aligned with ``tecton/packages/types/src/command-ir.ts``.
    """
    import time
    import uuid

    gid = group_id or str(uuid.uuid4())
    ts = int(timestamp_ms) if timestamp_ms is not None else int(time.time() * 1000)
    op = operator or OperatorIdentity(kind="agent", operator_id="synapse")
    op_type: Literal["human", "agent"] = "agent" if op.kind == "agent" else "human"
    tecton_op = {"id": op.operator_id, "type": op_type}

    children: list[dict[str, Any]] = []
    for idx, action in enumerate(record.actions):
        act = dict(action)
        verb = str(act.get("type") or act.get("verb") or f"{domain}.apply_edit")
        if "." not in verb:
            verb = f"{domain}.{verb}"
        child: dict[str, Any] = {
            "kind": "atomic",
            "id": str(act.get("id") or f"{gid}:child:{idx}"),
            "workspaceId": workspace_id,
            "domain": domain,
            "type": verb,
            "targetId": str(act.get("targetId") or act.get("target_id") or scope_path),
            "clientSeq": int(act.get("clientSeq", client_seq + idx)),
            "timestamp": int(act.get("timestamp", ts)),
            "operator": tecton_op,
            "forward": act.get("forward", act),
            "inverse": act.get("inverse", {"state_before_uri": record.state_before_uri}),
            "intentGroupId": record.intent_group_id,
            "parentGroupId": gid,
        }
        if "scopedTarget" in act:
            child["scopedTarget"] = act["scopedTarget"]
        if "sourceCallId" in act:
            child["sourceCallId"] = act["sourceCallId"]
        children.append(child)

    payload: dict[str, Any] = {
        "kind": "group",
        "id": gid,
        "workspaceId": workspace_id,
        "domain": domain,
        "scopePath": scope_path,
        "isPortable": bool(is_portable),
        "isAtomicTransaction": bool(is_atomic_transaction),
        "intentDescription": record.intent,
        "children": children,
        "intentGroupId": record.intent_group_id,
        "operator": tecton_op,
        "clientSeq": int(client_seq),
        "timestamp": ts,
        "inputChannel": input_channel,
        "metadata": {
            "description": record.intent,
            "intentGroupId": record.intent_group_id,
            "synapse_state_before_uri": record.state_before_uri,
            "synapse_state_after_uri": record.state_after_uri,
            "synapse_feedback": record.feedback,
            "synapse_elapsed_seconds": float(record.elapsed_seconds),
        },
    }
    if dirty_prim_paths is not None:
        payload["dirtyPrimPaths"] = [str(p) for p in dirty_prim_paths]
    if dirty_from_time is not None:
        payload["dirtyFromTime"] = float(dirty_from_time)
    return payload


def from_tecton_command_group_ir(payload: dict[str, Any]) -> CommandIRRecord:
    """Deserialize a Tecton ``CommandGroupIR`` dict back into a ``CommandIRRecord``."""
    if payload.get("kind") != "group":
        raise ContractValidationError(
            f"Expected Tecton CommandGroupIR with kind='group', got {payload.get('kind')!r}."
        )
    meta = payload.get("metadata") or {}
    intent_group_id = str(
        payload.get("intentGroupId") or meta.get("intentGroupId") or payload.get("id") or ""
    )
    if not intent_group_id:
        raise ContractValidationError("Tecton CommandGroupIR missing intentGroupId / id.")
    intent = str(payload.get("intentDescription") or meta.get("description") or "")
    children = payload.get("children") or []
    actions: list[dict[str, Any]] = []
    for child in children:
        if not isinstance(child, dict):
            continue
        act: dict[str, Any] = {
            "id": child.get("id", ""),
            "type": child.get("type", ""),
            "targetId": child.get("targetId", ""),
            "forward": child.get("forward"),
            "inverse": child.get("inverse"),
        }
        if "scopedTarget" in child:
            act["scopedTarget"] = child["scopedTarget"]
        if "sourceCallId" in child:
            act["sourceCallId"] = child["sourceCallId"]
        actions.append(act)

    return CommandIRRecord(
        intent_group_id=intent_group_id,
        intent=intent,
        state_before_uri=str(meta.get("synapse_state_before_uri", "")),
        actions=actions,
        state_after_uri=str(meta.get("synapse_state_after_uri", "")),
        feedback=str(meta.get("synapse_feedback", "")),
        elapsed_seconds=float(meta.get("synapse_elapsed_seconds", 0.0)),
    )


# -----------------------------------------------------------------------
# Fallback action literals
# -----------------------------------------------------------------------

FallbackAction = Literal[
    "FALLBACK_REBAKE_3D_FGPP",
    "FALLBACK_SINGLE_VIEW_DECAL_OR_PROCEDURAL",
]
"""Domain-specific fallback actions triggered by the circuit breaker.

- ``"FALLBACK_REBAKE_3D_FGPP"`` — for video shots: re-bake FGPP from
  updated 3D scene.
- ``"FALLBACK_SINGLE_VIEW_DECAL_OR_PROCEDURAL"`` — for 3D assets:
  fall back to single-view decal projection or procedural material.
"""


# -----------------------------------------------------------------------
# Circuit breaker — canonical implementation moved to synapse.errors
# -----------------------------------------------------------------------

_DEFAULT_MAX_SECONDS: float = 900.0  # 15 minutes (kept for backward compat)

# -----------------------------------------------------------------------
# Persistent HITL Ledger with cross-process file locking
# -----------------------------------------------------------------------


class PersistentHitlLedger:
    """Thread-safe and process-safe persistent ledger for HITL actions and timing.

    Uses file locking (fcntl on POSIX) and atomic tempfile replacement to guarantee
    consistent cross-process tracking across CLI worker invocations.
    """

    def __init__(self, ledger_path: str | Path | None = None) -> None:
        if ledger_path is None:
            ledger_path = os.environ.get(
                "SYNAPSE_HITL_LEDGER_PATH",
                str(Path.home() / ".cache" / "synapse" / "hitl_ledger.json"),
            )
        self.ledger_path = Path(ledger_path)

    def _lock_and_read(self) -> tuple[dict[str, Any], Any]:
        """Read state with exclusive file lock.

        Uses ``fcntl`` on POSIX and ``msvcrt`` on Windows for
        cross-platform file locking.

        Raises:
            ContractValidationError: If the existing ledger file contains
                corrupted / unparseable JSON (fail-closed).
        """
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        lock_file = self.ledger_path.with_suffix(".lock")
        f = open(lock_file, "a+", encoding="utf-8")  # noqa: SIM115
        try:
            import errno
            import fcntl

            while True:
                try:
                    fcntl.flock(f.fileno(), fcntl.LOCK_EX)
                    break
                except OSError as exc:
                    if exc.errno == errno.EINTR:
                        continue
                    f.close()
                    raise ContractValidationError(
                        f"Failed to acquire HITL ledger file lock '{lock_file}': {exc}",
                        agent_fix_hint="Place HITL ledger on a filesystem supporting flock (e.g. local NVMe, not Drive FUSE).",
                    ) from exc
        except ImportError:
            if sys.platform == "win32":
                try:
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)
                except OSError as exc:
                    f.close()
                    raise ContractValidationError(
                        f"Failed to acquire Windows HITL ledger lock '{lock_file}': {exc}",
                        agent_fix_hint="Retry once concurrent HITL worker releases the ledger lock.",
                    ) from exc

        data: dict[str, Any] = {}
        if self.ledger_path.is_file():
            raw_text = self.ledger_path.read_text(encoding="utf-8")
            if not raw_text.strip():
                self._unlock(f)
                raise ContractValidationError(
                    f"Empty/truncated HITL ledger file at '{self.ledger_path}'. "
                    "Refusing to reset timer to 0 (fail-closed).",
                    agent_fix_hint=(
                        f"Inspect and repair or remove the truncated ledger file "
                        f"at '{self.ledger_path}', then retry."
                    ),
                )
            try:
                parsed = json.loads(raw_text)
            except (json.JSONDecodeError, ValueError) as exc:
                self._unlock(f)
                raise ContractValidationError(
                    f"Corrupted HITL ledger file at '{self.ledger_path}': {exc}. "
                    "Refusing to reset timer to 0 (fail-closed).",
                    agent_fix_hint=(
                        f"Inspect and repair or delete the corrupted ledger file "
                        f"at '{self.ledger_path}', then retry."
                    ),
                ) from exc
            if not isinstance(parsed, dict):
                self._unlock(f)
                raise ContractValidationError(
                    f"Invalid HITL ledger root type ({type(parsed).__name__}) at '{self.ledger_path}'. "
                    "Expected JSON object (fail-closed).",
                    agent_fix_hint=f"Repair or remove '{self.ledger_path}' so it holds a JSON object.",
                )
            data = parsed
        return data, f

    def _unlock(self, lock_handle: Any) -> None:
        """Release lock without writing data."""
        try:
            import fcntl

            fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
        except ImportError:
            if sys.platform == "win32":
                try:
                    import msvcrt

                    lock_handle.seek(0)
                    msvcrt.locking(lock_handle.fileno(), msvcrt.LK_UNLCK, 1)
                except (ImportError, OSError):
                    pass
        except OSError:
            pass
        lock_handle.close()

    def _unlock_and_write(self, data: dict[str, Any], lock_handle: Any) -> None:
        """Write state via atomic replace and release lock."""
        tmp_path = None
        try:
            tmp_fd, tmp_path_str = tempfile.mkstemp(
                dir=str(self.ledger_path.parent),
                prefix="synapse_hitl_tmp_",
                suffix=".json",
            )
            tmp_path = Path(tmp_path_str)
            try:
                with os.fdopen(tmp_fd, "w", encoding="utf-8") as tf:
                    json.dump(data, tf, indent=2)
                    tf.flush()
                    os.fsync(tf.fileno())
                os.replace(str(tmp_path), str(self.ledger_path))
            except Exception:
                if tmp_path.is_file():
                    with contextlib.suppress(OSError):
                        tmp_path.unlink()
                raise
        finally:
            self._unlock(lock_handle)

    def record_action(
        self,
        record: CommandIRRecord,
        max_seconds: float = _DEFAULT_MAX_SECONDS,
        domain: Literal["video_shot", "asset_3d"] = "video_shot",
    ) -> float:
        """Record a CommandIR action and verify circuit breaker timeout."""
        elapsed = float(record.elapsed_seconds)
        if not math.isfinite(elapsed) or elapsed < 0.0:
            raise ContractValidationError(
                f"Invalid elapsed_seconds: {record.elapsed_seconds}. Must be finite and non-negative.",
                agent_fix_hint="Ensure elapsed_seconds >= 0.0 and is finite.",
            )

        data, handle = self._lock_and_read()
        try:
            group_id = record.intent_group_id
            entry = data.setdefault(group_id, {"elapsed_seconds": 0.0, "records": []})
            if not isinstance(entry, dict):
                raise ContractValidationError(
                    f"Corrupted HITL ledger entry for '{group_id}'.",
                    agent_fix_hint=f"Repair ledger entry '{group_id}' in '{self.ledger_path}'.",
                )
            prev_elapsed = float(entry.get("elapsed_seconds", 0.0))
            if not math.isfinite(prev_elapsed) or prev_elapsed < 0.0:
                raise ContractValidationError(
                    f"Tampered negative/non-finite elapsed_seconds ({prev_elapsed}) for '{group_id}'.",
                    agent_fix_hint=f"Inspect and repair '{self.ledger_path}' for group '{group_id}'.",
                )
            entry["elapsed_seconds"] = prev_elapsed + elapsed
            records = entry.setdefault("records", [])
            records.append(
                {
                    "intent": record.intent,
                    "elapsed_seconds": record.elapsed_seconds,
                    "feedback": record.feedback,
                    "actions": record.actions,
                    "state_before_uri": record.state_before_uri,
                    "state_after_uri": record.state_after_uri,
                }
            )
            total_elapsed = float(entry["elapsed_seconds"])
        except Exception:
            self._unlock(handle)
            raise
        self._unlock_and_write(data, handle)

        evaluate_hitl_circuit_breaker(total_elapsed, max_seconds=max_seconds, domain=domain)
        return total_elapsed

    def get_accumulated_elapsed(self, group_id: str) -> float:
        """Return total elapsed time for a given group/asset."""
        data, handle = self._lock_and_read()
        try:
            entry = data.get(group_id, {})
            if not isinstance(entry, dict):
                raise ContractValidationError(
                    f"Corrupted HITL ledger entry for '{group_id}'.",
                    agent_fix_hint=f"Repair ledger entry '{group_id}' in '{self.ledger_path}'.",
                )
            val = float(entry.get("elapsed_seconds", 0.0))
            if not math.isfinite(val) or val < 0.0:
                raise ContractValidationError(
                    f"Tampered negative/non-finite elapsed_seconds ({val}) for '{group_id}'.",
                    agent_fix_hint=f"Inspect and repair '{self.ledger_path}' for group '{group_id}'.",
                )
            return val
        finally:
            self._unlock(handle)
