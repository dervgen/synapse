"""Deprecated compatibility shim — moved to :mod:`synapse.mocap.flow_ingest` (PR-M95-02).

.. deprecated:: 8.0
   Import directly from :mod:`synapse.mocap.flow_ingest`. This compatibility shim will be
   retained for one major release cycle.
"""

from __future__ import annotations

import warnings
from typing import Any

from synapse.mocap import flow_ingest as _impl
from synapse.mocap.flow_ingest import *  # noqa: F403

warnings.warn(
    "Importing from 'synapse.recon.flow_ingest' is deprecated; use 'synapse.mocap.flow_ingest' instead.",
    DeprecationWarning,
    stacklevel=2,
)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(dir(_impl)))


__all__ = list(getattr(_impl, "__all__", [n for n in dir(_impl) if not n.startswith("_")]))
