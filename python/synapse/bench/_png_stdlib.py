# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Backward-compatible re-export of Tier-1 :mod:`synapse.io.png`."""

from __future__ import annotations

from synapse.io.png import (
    PNG_MAGIC,
    RESOLUTION_TIER_MIN_PX,
    DecodedPngImage,
    _paeth_predictor,
    _unfilter_scanlines,
    decode_png_strict,
    encode_png_stdlib,
)

__all__ = [
    "PNG_MAGIC",
    "RESOLUTION_TIER_MIN_PX",
    "DecodedPngImage",
    "_paeth_predictor",
    "_unfilter_scanlines",
    "decode_png_strict",
    "encode_png_stdlib",
]
