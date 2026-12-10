"""LoRA forward-hook patcher for spatial mask-gated inference.

Provides ``LoRAPatchHook`` for attaching mask-aware LoRA hooks to
``nn.Linear`` modules, and ``patch_wan_adapter_with_lora`` for
integrating LoRA bundles with the ``WanAdapter``.

Heavy dependencies (``torch``) are lazy-imported inside methods.
"""

from __future__ import annotations

from typing import Any

from synapse.adapters.lora._hook import LoRAPatchHook as LoRAPatchHook
from synapse.adapters.lora.manager import MultiLoRAManager
from synapse.adapters.lora.manifest import LoRAManifest

# ---------------------------------------------------------------------------
# WanAdapter integration
# ---------------------------------------------------------------------------


def patch_wan_adapter_with_lora(
    wan_adapter: Any,
    lora_bundles: list[tuple[LoRAManifest, float]],
    *,
    test_synthetic: bool = False,
) -> MultiLoRAManager:
    """Connect a ``MultiLoRAManager`` to a WanAdapter's LoRA slot.

    Creates a ``MultiLoRAManager`` from the given bundles and assigns
    it to ``wan_adapter._lora_manager``.

    Args:
        wan_adapter: A ``WanAdapter`` instance.
        lora_bundles: List of ``(manifest, scale)`` tuples.
        test_synthetic: Forwarded to ``MultiLoRAManager``.

    Returns:
        The newly created ``MultiLoRAManager``.
    """
    manager = MultiLoRAManager(
        lora_bundles=lora_bundles,
        test_synthetic=test_synthetic,
    )
    wan_adapter._lora_manager = manager
    return manager
