# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Leaf exception types for ``dervgen_serving`` (breaks security <-> adapters cycle)."""

from __future__ import annotations


class ServiceWeightsUnavailableError(RuntimeError):
    """Raised when real model weights/CAS artifacts are unavailable and mock mode is off."""

    exit_code: int = 30
    error_code: str = "ERR_MODEL_WEIGHTS_INVALID"

    def __init__(self, message: str, *, agent_fix_hint: str = "") -> None:
        super().__init__(message)
        self.agent_fix_hint = agent_fix_hint


__all__ = ["ServiceWeightsUnavailableError"]
