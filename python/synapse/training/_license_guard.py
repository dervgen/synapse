"""Shared SPDX commercial license & non-commercial model guard for training pipelines.

Thin re-export facade over the single repo-wide SSOT :mod:`synapse.models.spdx`
(``PR-M92-02`` / ``NEG-V8-02``). All violations fail closed with
:class:`~synapse.errors.ContractValidationError` (ExitCode 10).
"""

from __future__ import annotations

from synapse.models.spdx import (
    COMMERCIAL_SPDX_ALLOWLIST,
    FORBIDDEN_LICENSE_PREFIXES,
    NO_CROSS_MODEL_TRAINING_LICENSES,
    NO_CROSS_MODEL_TRAINING_MODELS,
    NON_COMMERCIAL_SOURCE_MODELS,
    WEB_ANTI_DISTILLATION_PROVENANCE,
    assert_anti_distillation_policy,
    assert_commercial_training_license,
    is_anti_distillation_restricted_source,
    is_commercial_spdx_license,
    is_non_commercial_source_model,
)

__all__ = [
    "COMMERCIAL_SPDX_ALLOWLIST",
    "FORBIDDEN_LICENSE_PREFIXES",
    "NON_COMMERCIAL_SOURCE_MODELS",
    "NO_CROSS_MODEL_TRAINING_LICENSES",
    "NO_CROSS_MODEL_TRAINING_MODELS",
    "WEB_ANTI_DISTILLATION_PROVENANCE",
    "assert_anti_distillation_policy",
    "assert_commercial_training_license",
    "is_anti_distillation_restricted_source",
    "is_commercial_spdx_license",
    "is_non_commercial_source_model",
]
