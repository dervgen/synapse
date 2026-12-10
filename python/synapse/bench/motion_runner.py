"""MotionBench-v1.1 runner & report generator (sunk from scripts/ in PR-M95-05)."""

from __future__ import annotations

from synapse.bench._motion_runner.evaluators import (
    _build_adversarial_neg_z_rig as _build_adversarial_neg_z_rig,
)
from synapse.bench._motion_runner.evaluators import (
    _camera_trajectory_to_mats as _camera_trajectory_to_mats,
)
from synapse.bench._motion_runner.evaluators import (
    _detect_git_sha as _detect_git_sha,
)
from synapse.bench._motion_runner.evaluators import (
    _evaluate_adversarial_d01 as _evaluate_adversarial_d01,
)
from synapse.bench._motion_runner.evaluators import (
    _evaluate_clip as _evaluate_clip,
)
from synapse.bench._motion_runner.evaluators import (
    _evaluate_dual_renderer_parity_d02 as _evaluate_dual_renderer_parity_d02,
)
from synapse.bench._motion_runner.evaluators import (
    _evaluate_multi_person_clip as _evaluate_multi_person_clip,
)
from synapse.bench._motion_runner.evaluators import (
    _load_camera_mats_from_json as _load_camera_mats_from_json,
)
from synapse.bench._motion_runner.evaluators import (
    _rasterize_skeleton_masks as _rasterize_skeleton_masks,
)
from synapse.bench._motion_runner.suite import (
    main as main,
)
from synapse.bench._motion_runner.suite import (
    run_benchmark_suite as run_benchmark_suite,
)
