# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Deprecated re-export shim for geometry & material backend interfaces.

.. deprecated:: 8.0
   Import :class:`MockVgBackend` and :class:`VgBackend` directly from
   :mod:`synapse.bridge.backend`.
"""

from __future__ import annotations

from synapse.bridge.backend import MockVgBackend, VgBackend

__all__ = ["MockVgBackend", "VgBackend"]
