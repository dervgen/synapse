"""Typed Pydantic wire models and JSON array helpers for dervgen_serving."""

from __future__ import annotations

import base64
import zlib
from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, Field

SERVING_SERVICES: tuple[str, ...] = (
    "sam2",
    "human_parsing",
    "trellis",
    "wham",
    "unirig",
    "gvhmr",
    "hamer",
    "smirk",
    "multi_hmr",
    "buddi",
    "mv_adapter",
    "decloth",
)

ARKIT52_NAMES: tuple[str, ...] = (
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

# 15-class HumanApparelParser taxonomy (RFC 0093 DESIGN-0093-01 section 2.1)
WEARABLE_PART_LABELS: tuple[str, ...] = (
    "background",       # 0
    "body_skin",        # 1
    "hair_scalp",       # 2
    "hair_accessory",   # 3
    "apparel_inner",    # 4
    "apparel_mid",      # 5
    "apparel_outer",    # 6
    "hosiery",          # 7
    "footwear",         # 8
    "necklace",         # 9
    "bracelet",         # 10
    "anklet",           # 11
    "brooch",           # 12
    "earring_or_ring",  # 13
    "gloves",           # 14
)


class ServingRequest(BaseModel):
    """Unified request envelope consumed by ``POST /v1/{service}``."""

    service: str
    job_id: str = ""
    inputs: dict[str, Any] = Field(default_factory=dict)
    params: dict[str, Any] = Field(default_factory=dict)


class ServingResponse(BaseModel):
    """Unified response envelope returned by ``POST /v1/{service}``."""

    status: Literal["ok", "error"] = "ok"
    service: str = ""
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""
    elapsed_seconds: float = 0.0


class ServingJobStatus(BaseModel):
    """Asynchronous job state returned by ``/v1/{service}/jobs`` and ``/v1/jobs/{job_id}``."""

    job_id: str
    service: str
    state: Literal["queued", "running", "succeeded", "failed"] = "queued"
    progress: float = 0.0
    outputs: dict[str, Any] = Field(default_factory=dict)
    error_message: str = ""


def encode_ndarray(arr: np.ndarray) -> dict[str, Any]:
    """Encode a NumPy array as zlib-compressed base64 JSON envelope."""
    contiguous = np.ascontiguousarray(arr)
    compressed = zlib.compress(contiguous.tobytes(), level=3)
    return {
        "__ndarray__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "encoding": "zlib_b64",
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def decode_ndarray(value: Any, *, dtype: Any = None) -> np.ndarray:
    """Decode either a compact ``encode_ndarray`` envelope or raw nested list."""
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False) if dtype is not None else value
    if isinstance(value, dict) and value.get("__ndarray__"):
        raw_b64 = str(value["data"])
        raw_bytes = zlib.decompress(base64.b64decode(raw_b64.encode("ascii")))
        arr = np.frombuffer(raw_bytes, dtype=np.dtype(str(value["dtype"]))).reshape(
            tuple(int(d) for d in value["shape"])
        ).copy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(value, dtype=dtype)
