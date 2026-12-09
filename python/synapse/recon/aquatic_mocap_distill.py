"""Deprecated compatibility shim — moved to :mod:`synapse.mocap.aquatic_mocap_distill` (PR-M95-02).

.. deprecated:: 8.0
   Import directly from :mod:`synapse.mocap.aquatic_mocap_distill`. This compatibility shim will be
   retained for one major release cycle.
"""

from __future__ import annotations

import warnings
from typing import Any

from synapse.mocap import aquatic_mocap_distill as _impl
from synapse.mocap.aquatic_mocap_distill import *  # noqa: F403

warnings.warn(
    "Importing from 'synapse.recon.aquatic_mocap_distill' is deprecated; use 'synapse.mocap.aquatic_mocap_distill' instead.",
    DeprecationWarning,
    stacklevel=2,
)


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(dir(_impl)))


__all__ = list(getattr(_impl, "__all__", [n for n in dir(_impl) if not n.startswith("_")]))
