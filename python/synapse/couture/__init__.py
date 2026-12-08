"""SYN-RFC-0073 / RFC 0120 Haute Couture Hero Asset Synthesis package."""

from synapse.couture.synth import (
    COUTURE_CATEGORIES,
    CouturePartSpec,
    CoutureSynthConfig,
    CoutureSynthResult,
    evaluate_roughness_microsurface,
    run_couture_synth,
)

__all__ = [
    "COUTURE_CATEGORIES",
    "CouturePartSpec",
    "CoutureSynthConfig",
    "CoutureSynthResult",
    "evaluate_roughness_microsurface",
    "run_couture_synth",
]
