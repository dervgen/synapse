"""Zero-GPU ctypes bridge to ``fulgur`` ``//bindings/c:fulgur_anim_c`` (PLAN-0253 PR-253-04).

Exposes canonical C++20 ``fulgur::animation::ProfileIKRetargeter`` and
``fulgur::animation::MotionDatabaseMultiIndex`` (FMDB v3 / ``FMD3``) directly to Python
without duplicating solver mathematics or pulling GPU/Vulkan shared libraries.

Strictly Fail-Closed (``NEG-253-03``): when ``libfulgur_anim_c`` is unavailable, calls raise
:class:`~synapse.errors.BackendUnavailableError` rather than falling back to a Python
approximation.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from synapse.errors import BackendUnavailableError, ContractValidationError

__all__ = [
    "cook_fmdb_v3_corpus_via_fulgur",
    "cook_fmdb_v3_via_fulgur",
    "has_fulgur_anim_capi",
    "reset_fulgur_anim_cache",
    "resolve_fulgur_anim_lib_path",
    "retarget_clip_via_fulgur_profile",
    "validate_fmdb_v3_via_fulgur",
]

_LIB_LOCK = threading.RLock()
_LIB_PROBED = False
_LIB_HANDLE: ctypes.CDLL | None = None
_LIB_PATH: Path | None = None


def _lib_filenames() -> tuple[str, ...]:
    if sys.platform == "darwin":
        return ("libfulgur_anim_c.dylib", "fulgur_anim_c.dylib")
    if sys.platform.startswith("win"):
        return ("fulgur_anim_c.dll", "libfulgur_anim_c.dll")
    return ("libfulgur_anim_c.so", "fulgur_anim_c.so")


def resolve_fulgur_anim_lib_path() -> Path | None:
    """Resolve ``libfulgur_anim_c`` from explicit environment overrides."""
    explicit = os.environ.get("FULGUR_ANIM_CAPI_LIB", "").strip()
    if explicit:
        p = Path(explicit).expanduser().resolve()
        return p if p.is_file() else None

    fulgur_root = os.environ.get("FULGUR_ROOT", "").strip()
    if fulgur_root:
        base = Path(fulgur_root).expanduser().resolve()
        for rel in ("bazel-bin/bindings/c", "bindings/c", "lib"):
            for fname in _lib_filenames():
                cand = base / rel / fname
                if cand.is_file():
                    return cand
    return None


def reset_fulgur_anim_cache() -> None:
    """Reset cached C-ABI shared library probe (thread-safe, for tests)."""
    global _LIB_PROBED, _LIB_HANDLE, _LIB_PATH
    with _LIB_LOCK:
        _LIB_PROBED = False
        _LIB_HANDLE = None
        _LIB_PATH = None


def _load_capi_lib() -> ctypes.CDLL | None:
    global _LIB_PROBED, _LIB_HANDLE, _LIB_PATH
    with _LIB_LOCK:
        if _LIB_PROBED:
            return _LIB_HANDLE
        _LIB_PROBED = True
        lib_path = resolve_fulgur_anim_lib_path()
        if lib_path is None:
            _LIB_HANDLE = None
            _LIB_PATH = None
            return None
        lib = ctypes.CDLL(str(lib_path))
        lib.fulgur_anim_free.argtypes = [ctypes.c_void_p]
        lib.fulgur_anim_free.restype = None

        lib.fulgur_anim_retarget_with_profile.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.fulgur_anim_retarget_with_profile.restype = ctypes.c_int

        lib.fulgur_anim_cook_fmdb_v3_from_json.argtypes = [
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_char_p,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.fulgur_anim_cook_fmdb_v3_from_json.restype = ctypes.c_int

        if hasattr(lib, "fulgur_anim_cook_fmdb_v3_corpus_from_json"):
            lib.fulgur_anim_cook_fmdb_v3_corpus_from_json.argtypes = [
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_char_p),
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_float,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.POINTER(ctypes.c_size_t),
                ctypes.POINTER(ctypes.c_void_p),
            ]
            lib.fulgur_anim_cook_fmdb_v3_corpus_from_json.restype = ctypes.c_int

        lib.fulgur_anim_validate_fmdb_v3.argtypes = [
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.fulgur_anim_validate_fmdb_v3.restype = ctypes.c_int

        _LIB_HANDLE = lib
        _LIB_PATH = lib_path
        return lib


def has_fulgur_anim_capi() -> bool:
    """Return ``True`` iff the native ``fulgur_anim_c`` C++ library is loadable."""
    return _load_capi_lib() is not None


def _require_capi_lib() -> ctypes.CDLL:
    lib = _load_capi_lib()
    if lib is None:
        raise BackendUnavailableError(
            "Native fulgur::animation C-ABI library (libfulgur_anim_c) is unavailable; "
            "silent Python retargeting fallback is forbidden (NEG-253-03).",
            agent_fix_hint=(
                "Build //bindings/c:fulgur_anim_c in fulgur and set "
                "FULGUR_ANIM_CAPI_LIB or FULGUR_ROOT."
            ),
        )
    return lib


def _consume_c_string(lib: ctypes.CDLL, ptr: ctypes.c_void_p) -> str:
    if not ptr.value:
        return ""
    try:
        raw = ctypes.cast(ptr, ctypes.c_char_p).value
        return raw.decode("utf-8", errors="replace") if raw is not None else ""
    finally:
        lib.fulgur_anim_free(ptr)


def retarget_clip_via_fulgur_profile(
    src_skel_ir: dict[str, Any] | str,
    dst_skel_ir: dict[str, Any] | str,
    src_clip_ir: dict[str, Any] | str,
    profile_ir: dict[str, Any] | str,
) -> dict[str, Any]:
    """Run canonical C++ ``fulgur::animation::retargetAnimationClipWithProfile``.

    Raises :class:`BackendUnavailableError` if native C++ library is unavailable,
    and :class:`ContractValidationError` on invalid skeleton/clip/profile IR.
    """
    lib = _require_capi_lib()
    src_s = (
        src_skel_ir if isinstance(src_skel_ir, str) else json.dumps(src_skel_ir, allow_nan=False)
    )
    dst_s = (
        dst_skel_ir if isinstance(dst_skel_ir, str) else json.dumps(dst_skel_ir, allow_nan=False)
    )
    clip_s = (
        src_clip_ir if isinstance(src_clip_ir, str) else json.dumps(src_clip_ir, allow_nan=False)
    )
    prof_s = profile_ir if isinstance(profile_ir, str) else json.dumps(profile_ir, allow_nan=False)

    out_ptr = ctypes.c_void_p()
    err_ptr = ctypes.c_void_p()
    rc = lib.fulgur_anim_retarget_with_profile(
        src_s.encode("utf-8"),
        dst_s.encode("utf-8"),
        clip_s.encode("utf-8"),
        prof_s.encode("utf-8"),
        ctypes.byref(out_ptr),
        ctypes.byref(err_ptr),
    )
    err_msg = _consume_c_string(lib, err_ptr)
    if rc != 0:
        if out_ptr.value:
            lib.fulgur_anim_free(out_ptr)
        raise ContractValidationError(
            f"fulgur::ProfileIKRetargeter rejected retarget request (rc={rc}): {err_msg}",
            agent_fix_hint="Verify SkeletonIR, AnimationIR, and RetargetProfileIR validity.",
        )
    out_json = _consume_c_string(lib, out_ptr)
    parsed: dict[str, Any] = json.loads(out_json)
    return parsed


def cook_fmdb_v3_via_fulgur(
    skel_ir: dict[str, Any] | str,
    clip_ir: dict[str, Any] | str,
    *,
    database_name: str = "default",
    sample_rate_hz: float = 30.0,
) -> bytes:
    """Cook canonical FMDB v3 (``FMD3``) bytes via ``fulgur::animation::MotionDatabaseMultiIndex``."""
    lib = _require_capi_lib()
    skel_s = skel_ir if isinstance(skel_ir, str) else json.dumps(skel_ir, allow_nan=False)
    clip_s = clip_ir if isinstance(clip_ir, str) else json.dumps(clip_ir, allow_nan=False)

    out_ptr = ctypes.c_void_p()
    out_size = ctypes.c_size_t(0)
    err_ptr = ctypes.c_void_p()
    rc = lib.fulgur_anim_cook_fmdb_v3_from_json(
        skel_s.encode("utf-8"),
        clip_s.encode("utf-8"),
        database_name.encode("utf-8"),
        ctypes.c_float(float(sample_rate_hz)),
        ctypes.byref(out_ptr),
        ctypes.byref(out_size),
        ctypes.byref(err_ptr),
    )
    err_msg = _consume_c_string(lib, err_ptr)
    if rc != 0 or not out_ptr.value or out_size.value == 0:
        if out_ptr.value:
            lib.fulgur_anim_free(out_ptr)
        raise ContractValidationError(
            f"fulgur FMDB v3 cooker failed (rc={rc}): {err_msg}",
            agent_fix_hint="Check SkeletonIR and positive finite AnimationIR duration.",
        )
    try:
        return ctypes.string_at(out_ptr.value, out_size.value)
    finally:
        lib.fulgur_anim_free(out_ptr)


def validate_fmdb_v3_via_fulgur(payload: bytes) -> tuple[int, int]:
    """Validate canonical FMDB v3 (``FMD3``) payload via ``fulgur::animation::loadFmdbV3FromBytes``.

    Returns ``(database_count, total_entry_count)`` or raises :class:`ContractValidationError`.
    """
    lib = _require_capi_lib()
    if not payload:
        raise ContractValidationError("FMDB v3 payload is empty (NEG-253-03).")
    buf = ctypes.create_string_buffer(payload, len(payload))
    db_count = ctypes.c_uint32(0)
    entry_count = ctypes.c_uint32(0)
    err_ptr = ctypes.c_void_p()
    rc = lib.fulgur_anim_validate_fmdb_v3(
        ctypes.cast(buf, ctypes.c_void_p),
        ctypes.c_size_t(len(payload)),
        ctypes.byref(db_count),
        ctypes.byref(entry_count),
        ctypes.byref(err_ptr),
    )
    err_msg = _consume_c_string(lib, err_ptr)
    if rc != 0:
        raise ContractValidationError(
            f"fulgur::MotionDatabaseMultiIndex rejected FMDB v3 payload (rc={rc}): {err_msg}",
            agent_fix_hint="Re-export .fmdb v3 via cook_fmdb_v3_via_fulgur without truncation.",
        )
    return int(db_count.value), int(entry_count.value)


def cook_fmdb_v3_corpus_via_fulgur(
    skel_ir: dict[str, Any] | str,
    clip_irs: Sequence[dict[str, Any] | str],
    *,
    database_name: str = "corpus",
    sample_rate_hz: float = 30.0,
) -> bytes:
    """Cook a multi-clip canonical FMDB v3 (``FMD3``) corpus via ``fulgur`` (R253R-05)."""
    lib = _require_capi_lib()
    if not clip_irs:
        raise ContractValidationError("FMDB v3 corpus requires at least one clip.")
    if not hasattr(lib, "fulgur_anim_cook_fmdb_v3_corpus_from_json"):
        raise BackendUnavailableError(
            "Loaded libfulgur_anim_c does not export fulgur_anim_cook_fmdb_v3_corpus_from_json.",
            agent_fix_hint="Rebuild //bindings/c:fulgur_anim_c from fulgur >= 1.28.1.",
        )
    skel_s = skel_ir if isinstance(skel_ir, str) else json.dumps(skel_ir, allow_nan=False)
    encoded_clips = [
        (c if isinstance(c, str) else json.dumps(c, allow_nan=False)).encode("utf-8")
        for c in clip_irs
    ]
    arr_type = ctypes.c_char_p * len(encoded_clips)
    c_clips = arr_type(*encoded_clips)

    out_ptr = ctypes.c_void_p()
    out_size = ctypes.c_size_t(0)
    err_ptr = ctypes.c_void_p()
    rc = lib.fulgur_anim_cook_fmdb_v3_corpus_from_json(
        skel_s.encode("utf-8"),
        c_clips,
        ctypes.c_size_t(len(encoded_clips)),
        database_name.encode("utf-8"),
        ctypes.c_float(float(sample_rate_hz)),
        ctypes.byref(out_ptr),
        ctypes.byref(out_size),
        ctypes.byref(err_ptr),
    )
    err_msg = _consume_c_string(lib, err_ptr)
    if rc != 0 or not out_ptr.value or out_size.value == 0:
        if out_ptr.value:
            lib.fulgur_anim_free(out_ptr)
        raise ContractValidationError(
            f"fulgur multi-clip FMDB v3 cooker failed (rc={rc}): {err_msg}",
            agent_fix_hint="Check SkeletonIR and every clip AnimationIR in corpus.",
        )
    try:
        return ctypes.string_at(out_ptr.value, out_size.value)
    finally:
        lib.fulgur_anim_free(out_ptr)
