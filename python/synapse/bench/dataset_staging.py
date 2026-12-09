"""Benchmark dataset staging & verification (sunk from scripts/ in PR-M95-05)."""

from __future__ import annotations

from synapse.bench._staging.part_1 import (
    ALLOWED_TIER_GIT_SPDX as ALLOWED_TIER_GIT_SPDX,
)
from synapse.bench._staging.part_1 import (
    CANONICAL_VBENCH_PROMPTS as CANONICAL_VBENCH_PROMPTS,
)
from synapse.bench._staging.part_1 import (
    DEFAULT_BENCHMARK_DIR as DEFAULT_BENCHMARK_DIR,
)
from synapse.bench._staging.part_1 import (
    DEFAULT_LOCAL_OPEN_DATA as DEFAULT_LOCAL_OPEN_DATA,
)
from synapse.bench._staging.part_1 import (
    E2E_CAMERA_RIG_V1 as E2E_CAMERA_RIG_V1,
)
from synapse.bench._staging.part_1 import (
    REPO_ROOT as REPO_ROOT,
)
from synapse.bench._staging.part_1 import (
    TIER_ALIASES as TIER_ALIASES,
)
from synapse.bench._staging.part_1 import (
    _calc_rel_path as _calc_rel_path,
)
from synapse.bench._staging.part_1 import (
    _ensure_dir as _ensure_dir,
)
from synapse.bench._staging.part_1 import (
    _load_assets_manifest as _load_assets_manifest,
)
from synapse.bench._staging.part_1 import (
    _sha256_file as _sha256_file,
)
from synapse.bench._staging.part_1 import (
    _win_long_path as _win_long_path,
)
from synapse.bench._staging.part_1 import (
    check_anti_contamination as check_anti_contamination,
)
from synapse.bench._staging.part_1 import (
    load_benchmarks_registry as load_benchmarks_registry,
)
from synapse.bench._staging.part_1 import (
    stage_e2e_recon_rig_bench as stage_e2e_recon_rig_bench,
)
from synapse.bench._staging.part_1 import (
    stage_from_local_open_data as stage_from_local_open_data,
)
from synapse.bench._staging.part_1 import (
    stage_vbench_prompts as stage_vbench_prompts,
)
from synapse.bench._staging.part_1 import (
    validate_spdx_tier_git_eligibility as validate_spdx_tier_git_eligibility,
)
from synapse.bench._staging.part_2 import (
    _fetch_optional_mirror_manifest as _fetch_optional_mirror_manifest,
)
from synapse.bench._staging.part_2 import (
    _find_staged_external_file as _find_staged_external_file,
)
from synapse.bench._staging.part_2 import (
    _is_loopback_url as _is_loopback_url,
)
from synapse.bench._staging.part_2 import (
    stage_from_remote_huggingface as stage_from_remote_huggingface,
)
from synapse.bench._staging.part_2 import (
    stage_procedural_synthetic as stage_procedural_synthetic,
)
from synapse.bench._staging.part_3 import (
    stage_external_scenarios as stage_external_scenarios,
)
from synapse.bench._staging.part_4 import (
    main as main,
)
