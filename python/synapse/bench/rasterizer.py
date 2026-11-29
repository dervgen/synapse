"""Backward-compatible re-exports — canonical code moved to synapse.render_core.

.. deprecated::
    Scheduled for removal in ``v7.0.0``. Import from
    ``synapse.render_core.rasterizer`` instead.
"""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from synapse.render_core.rasterizer import SoftwareRasterizer, entity_hash

SUNSET_VERSION = "7.0.0"


def __getattr__(name: str) -> Any:
    """Lazy deprecation warning — only fires when attributes are actually accessed."""
    if name in ("SoftwareRasterizer", "entity_hash"):
        warnings.warn(
            f"synapse.bench.rasterizer is deprecated (removal in v{SUNSET_VERSION}); "
            "use synapse.render_core.rasterizer instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from synapse.render_core import rasterizer as _canonical

        return getattr(_canonical, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = ["SUNSET_VERSION", "SoftwareRasterizer", "entity_hash"]
