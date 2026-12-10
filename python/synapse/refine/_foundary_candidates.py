# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Canonical Foundary serving candidate fetcher for Surgical Local Refinement (PR-M101-01)."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from synapse.errors import BackendUnavailableError, CircuitBreakerError

logger = logging.getLogger("synapse.refine.pipeline")

CANONICAL_REFINE_SERVICES: tuple[str, ...] = ("flux", "qwen_image_edit")


def query_foundary_refine_candidates(
    foundary_client: Any,
    *,
    region_name: str,
    frame_index: int,
    bbox_xyxy: Any,
    crop_acescg: np.ndarray,
    depth_crop: np.ndarray | None = None,
    normal_crop: np.ndarray | None = None,
    strict: bool = False,
    services: Sequence[str] = CANONICAL_REFINE_SERVICES,
) -> list[np.ndarray]:
    """Query canonical Foundary refinement services; fail closed (Exit 30) if all remote calls fail."""
    from synapse.bridge.foundary_client import (
        decode_foundary_ndarray,
        encode_foundary_ndarray,
    )

    remote_inputs: dict[str, Any] = {
        "region": region_name,
        "frame_index": frame_index,
        "bbox_xyxy": [float(v) for v in bbox_xyxy],
        "shape": list(crop_acescg.shape),
        "crop_acescg": encode_foundary_ndarray(np.asarray(crop_acescg, dtype=np.float32)),
    }
    if depth_crop is not None:
        remote_inputs["depth_crop"] = encode_foundary_ndarray(
            np.asarray(depth_crop, dtype=np.float32)
        )
    if normal_crop is not None:
        remote_inputs["normal_crop"] = encode_foundary_ndarray(
            np.asarray(normal_crop, dtype=np.float32)
        )

    remote_cands: list[np.ndarray] = []
    last_exc: Exception | None = None
    for svc in services:
        try:
            resp = foundary_client.infer(svc, inputs=remote_inputs)
            outs = getattr(resp, "outputs", {})
            if isinstance(outs, dict):
                raw_patch = (
                    outs.get("refined_patch")
                    if "refined_patch" in outs
                    else outs.get("image_acescg", outs.get("refined_image"))
                )
                if raw_patch is not None:
                    patch = (
                        decode_foundary_ndarray(raw_patch, dtype=np.float32)
                        if isinstance(raw_patch, dict)
                        else np.asarray(raw_patch, dtype=np.float32)
                    )
                    if patch.shape == crop_acescg.shape:
                        remote_cands.append(patch)
        except CircuitBreakerError:
            raise
        except Exception as exc:
            last_exc = exc
            logger.warning(
                "Foundary '%s' refinement candidate failed (region=%s, frame=%d): %s",
                svc,
                region_name,
                frame_index,
                exc,
            )
            if strict:
                raise

    if not remote_cands and last_exc is not None:
        raise BackendUnavailableError(
            f"All Foundary refinement services failed for region={region_name}: {last_exc}",
            agent_fix_hint="Verify Foundary 'flux'/'qwen_image_edit' serving endpoints are reachable.",
        ) from last_exc

    return remote_cands
