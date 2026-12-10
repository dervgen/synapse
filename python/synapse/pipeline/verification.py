"""E1-E7 CPU verification suite (sunk from scripts/ in PR-M95-05)."""

from __future__ import annotations

from synapse.bridge.aether_bridge import has_aether_geo as has_aether_geo
from synapse.fgpp import import_fgpp as import_fgpp
from synapse.pipeline._verification.cli_entry import (
    main as main,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _FIXED_LIGHT_DIR as _FIXED_LIGHT_DIR,
)
from synapse.pipeline._verification.e1_to_e3 import (
    DEFAULT_DATASET_ROOT as DEFAULT_DATASET_ROOT,
)
from synapse.pipeline._verification.e1_to_e3 import (
    E5_REPRESENTATIVE_SCENARIOS as E5_REPRESENTATIVE_SCENARIOS,
)
from synapse.pipeline._verification.e1_to_e3 import (
    REPO_ROOT as REPO_ROOT,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _check_manifest_sha256 as _check_manifest_sha256,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _linear_to_srgb_u8 as _linear_to_srgb_u8,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _parse_and_validate_safetensors as _parse_and_validate_safetensors,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _render_lambertian_reference_srgb as _render_lambertian_reference_srgb,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _resolve_git_sha as _resolve_git_sha,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _safe_exists as _safe_exists,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _verify_e1_conditioning_ablation as _verify_e1_conditioning_ablation,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _verify_e2_style_and_composite as _verify_e2_style_and_composite,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _verify_e3_long_horizon_scheduler as _verify_e3_long_horizon_scheduler,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _verify_sha256 as _verify_sha256,
)
from synapse.pipeline._verification.e1_to_e3 import (
    _write_valid_safetensors as _write_valid_safetensors,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _build_kinematic_skeleton as _build_kinematic_skeleton,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _build_non_manifold_mesh as _build_non_manifold_mesh,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _build_unit_cube_mesh as _build_unit_cube_mesh,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _make_ring_cameras as _make_ring_cameras,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _render_sphere_multiview as _render_sphere_multiview,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _sample_fibonacci_sphere as _sample_fibonacci_sphere,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _verify_e4_feature_store_and_multi_lora as _verify_e4_feature_store_and_multi_lora,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _verify_e5_whitebox_and_synapse_bench as _verify_e5_whitebox_and_synapse_bench,
)
from synapse.pipeline._verification.e4_to_e6 import (
    _verify_e6_inverse_digital_twin as _verify_e6_inverse_digital_twin,
)
from synapse.pipeline._verification.e7_rl import (
    _evaluate_e7_policy_bench_report as _evaluate_e7_policy_bench_report,
)
from synapse.pipeline._verification.e7_rl import (
    _verify_e7_rl_augmented_lora as _verify_e7_rl_augmented_lora,
)
