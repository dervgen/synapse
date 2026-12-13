# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Tier-0 shared wire codecs, W3C traceparent generation, and CUDA dtype selection."""

from __future__ import annotations

import base64
import math
import secrets
import zlib
from typing import Any

import numpy as np
from numpy.typing import NDArray

from synapse.errors import ContractValidationError

__all__ = [
    "MAX_WIRE_NDARRAY_BYTES",
    "decode_wire_ndarray",
    "encode_wire_ndarray",
    "generate_traceparent",
    "select_default_cuda_dtype",
    "select_torch_device_and_dtype",
]

MAX_WIRE_NDARRAY_BYTES: int = 256 * 1024 * 1024  # 256 MiB Zip-Bomb ceiling


def encode_wire_ndarray(arr: Any) -> dict[str, Any]:
    """Encode a NumPy ndarray as a compact zlib+base64 JSON envelope."""
    contiguous = np.ascontiguousarray(arr)
    compressed = zlib.compress(contiguous.tobytes(), level=3)
    return {
        "__ndarray__": True,
        "dtype": str(contiguous.dtype),
        "shape": list(contiguous.shape),
        "encoding": "zlib_b64",
        "data": base64.b64encode(compressed).decode("ascii"),
    }


def decode_wire_ndarray(
    value: Any,
    *,
    dtype: Any = None,
    max_bytes: int = MAX_WIRE_NDARRAY_BYTES,
) -> NDArray[Any]:
    """Decode either a compact ``__ndarray__`` envelope or nested list with Zip-Bomb protection."""
    if isinstance(value, np.ndarray):
        return value.astype(dtype, copy=False) if dtype is not None else value
    if isinstance(value, dict) and value.get("__ndarray__"):
        if max_bytes <= 0:
            raise ContractValidationError(
                "ERR_NDARRAY_DECOMPRESS_LIMIT: max_bytes must be positive.",
                agent_fix_hint="Provide a positive max_bytes ceiling for ndarray decoding.",
            )
        raw_shape = value.get("shape")
        if not isinstance(raw_shape, (list, tuple)):
            raise ContractValidationError(
                "ERR_NDARRAY_SHAPE_INVALID: 'shape' must be a list of non-negative ints.",
                agent_fix_hint="Encode ndarrays using encode_wire_ndarray().",
            )
        try:
            shape = tuple(int(d) for d in raw_shape)
        except (TypeError, ValueError) as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: invalid shape metadata {raw_shape!r}: {exc}",
                agent_fix_hint="Ensure shape entries are non-negative integers.",
            ) from exc
        if any(d < 0 for d in shape):
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: negative dimension in shape {shape}.",
                agent_fix_hint="Ensure all shape dimensions are non-negative.",
            )
        try:
            src_dtype = np.dtype(str(value["dtype"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_DTYPE_INVALID: invalid dtype metadata: {exc}",
                agent_fix_hint="Provide a valid NumPy dtype string.",
            ) from exc
        expected_bytes = int(math.prod(shape)) * int(src_dtype.itemsize)
        if expected_bytes > max_bytes:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECOMPRESS_LIMIT: declared array size {expected_bytes} bytes "
                f"exceeds ceiling {max_bytes} bytes.",
                agent_fix_hint="Reduce tensor payload size or split across chunks.",
            )
        try:
            compressed = base64.b64decode(str(value["data"]).encode("ascii"))
        except Exception as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECODE_INVALID: invalid base64 ndarray payload: {exc}",
                agent_fix_hint="Encode ndarrays using encode_wire_ndarray().",
            ) from exc
        try:
            decompressor = zlib.decompressobj()
            raw_bytes = decompressor.decompress(compressed, max_bytes + 1)
            if len(raw_bytes) > max_bytes or decompressor.unconsumed_tail:
                raise ContractValidationError(
                    f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed ndarray exceeds ceiling {max_bytes} bytes.",
                    agent_fix_hint="Reject malformed or zip-bomb ndarray payloads.",
                )
            tail = decompressor.flush()
            if len(raw_bytes) + len(tail) > max_bytes:
                raise ContractValidationError(
                    f"ERR_NDARRAY_DECOMPRESS_LIMIT: decompressed ndarray exceeds ceiling {max_bytes} bytes.",
                    agent_fix_hint="Reject malformed or zip-bomb ndarray payloads.",
                )
            raw_bytes += tail
        except ContractValidationError:
            raise
        except Exception as exc:
            raise ContractValidationError(
                f"ERR_NDARRAY_DECODE_INVALID: zlib decompression failed: {exc}",
                agent_fix_hint="Encode ndarrays using encode_wire_ndarray().",
            ) from exc
        if len(raw_bytes) != expected_bytes:
            raise ContractValidationError(
                f"ERR_NDARRAY_SHAPE_INVALID: decompressed size {len(raw_bytes)} bytes "
                f"does not match declared shape {shape} * dtype {src_dtype} ({expected_bytes} bytes).",
                agent_fix_hint="Ensure shape, dtype, and compressed payload match.",
            )
        arr: NDArray[Any] = np.frombuffer(raw_bytes, dtype=src_dtype).reshape(shape).copy()
        return arr.astype(dtype, copy=False) if dtype is not None else arr
    return np.asarray(value, dtype=dtype)


def generate_traceparent() -> str:
    """Generate a W3C Trace Context ``traceparent`` header value (``00-<32hex>-<16hex>-01``)."""
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def select_default_cuda_dtype(torch_mod: Any, device: str) -> Any:
    """Select ``bfloat16`` on Ampere+ (SM >= 8.0), ``float16`` on Turing/Volta (e.g. T4 SM 7.5), else ``float32``."""
    is_avail_fn = getattr(torch_mod.cuda, "is_available", None)
    cuda_ok = bool(is_avail_fn()) if callable(is_avail_fn) else True
    if str(device).startswith("cuda") and cuda_ok:
        try:
            bf16_supported = bool(torch_mod.cuda.is_bf16_supported())
        except Exception:
            bf16_supported = False
        if bf16_supported:
            try:
                cap = torch_mod.cuda.get_device_capability(0)
                if isinstance(cap, tuple) and len(cap) >= 1 and int(cap[0]) >= 8:
                    return torch_mod.bfloat16
            except Exception:
                return torch_mod.bfloat16
        return torch_mod.float16
    return torch_mod.float32


def select_torch_device_and_dtype(
    torch_mod: Any,
    device_str: str = "auto",
    dtype_str: str = "auto",
) -> tuple[Any, Any]:
    """Resolve ``(torch.device, torch.dtype)`` with safe T4 SM7.5 fp16 vs Ampere+ bf16 selection."""
    if device_str == "auto":
        dev_name = "cuda" if torch_mod.cuda.is_available() else "cpu"
    else:
        dev_name = device_str
    dev = torch_mod.device(dev_name)

    if dtype_str == "auto":
        dtype = select_default_cuda_dtype(torch_mod, dev_name)
    elif dtype_str in ("bf16", "bfloat16"):
        dtype = torch_mod.bfloat16
    elif dtype_str in ("fp16", "float16"):
        dtype = torch_mod.float16
    else:
        dtype = torch_mod.float32
    return dev, dtype
