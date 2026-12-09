"""OmniMorphController, route executors, and MorphDomainGateReport facade (decomposed in PR-M95-03)."""

from __future__ import annotations

from synapse.morph._controller_core import (
    SimulatedForgeKitExecutor as SimulatedForgeKitExecutor,
)
from synapse.morph._controller_core_4 import (
    OmniMorphController as OmniMorphController,
)
from synapse.morph._controller_gates import (
    _ESCALATION_HINTS as _ESCALATION_HINTS,
)
from synapse.morph._controller_gates import (
    FORGEKIT_MANIFEST_TOOL_COUNT as FORGEKIT_MANIFEST_TOOL_COUNT,
)
from synapse.morph._controller_gates import (
    LRU_PROFILE_CAP as LRU_PROFILE_CAP,
)
from synapse.morph._controller_gates import (
    MAX_ACTIVE_DOMAIN_PROFILES as MAX_ACTIVE_DOMAIN_PROFILES,
)
from synapse.morph._controller_gates import (
    MAX_CONSECUTIVE_NON_IMPROVING as MAX_CONSECUTIVE_NON_IMPROVING,
)
from synapse.morph._controller_gates import (
    MAX_ITERATIONS_HARD_CAP as MAX_ITERATIONS_HARD_CAP,
)
from synapse.morph._controller_gates import (
    MAX_WALL_CLOCK_SEC_HARD_CAP as MAX_WALL_CLOCK_SEC_HARD_CAP,
)
from synapse.morph._controller_gates import (
    ROUTE_ACTIVE_PROFILES as ROUTE_ACTIVE_PROFILES,
)
from synapse.morph._controller_gates import (
    ROUTE_MCP_TOOLS as ROUTE_MCP_TOOLS,
)
from synapse.morph._controller_gates import (
    DomainEvalProfile as DomainEvalProfile,
)
from synapse.morph._controller_gates import (
    DomainGateReport as DomainGateReport,
)
from synapse.morph._controller_gates import (
    DualLevelFreezeContract as DualLevelFreezeContract,
)
from synapse.morph._controller_gates import (
    ForgeKitRouteExecutor as ForgeKitRouteExecutor,
)
from synapse.morph._controller_gates import (
    IterationRecord as IterationRecord,
)
from synapse.morph._controller_gates import (
    MorphDomainGateReport as MorphDomainGateReport,
)
from synapse.morph._controller_gates import (
    MorphRouteId as MorphRouteId,
)
from synapse.morph._controller_gates import (
    MorphRunResult as MorphRunResult,
)
from synapse.morph._controller_gates import (
    MorphRunStatus as MorphRunStatus,
)
from synapse.morph._controller_gates import (
    Tier0AnatomyReport as Tier0AnatomyReport,
)
from synapse.morph._controller_gates import (
    Tier2OpticalReport as Tier2OpticalReport,
)
from synapse.morph._controller_gates import (
    TxStepOutcome as TxStepOutcome,
)
from synapse.morph._controller_gates import (
    _compute_primary_metric_score as _compute_primary_metric_score,
)
from synapse.morph._controller_gates import (
    category_to_eval_profile as category_to_eval_profile,
)
from synapse.morph._controller_sim import (
    SimulatedStepPlan as SimulatedStepPlan,
)
from synapse.morph._controller_sim import (
    evaluate_domain_gates as evaluate_domain_gates,
)

from synapse.inspect.face_jev_critic import FaceJevAuditReport as FaceJevAuditReport
from synapse.inspect.face_jev_critic import FaceJevCritic as FaceJevCritic
from synapse.inspect.face_jev_critic import FaceJevObservation as FaceJevObservation
from synapse.inspect.face_jev_critic import MockFaceJevTransport as MockFaceJevTransport
from synapse.metrics.face_texture import FaceTexMetricsReport as FaceTexMetricsReport
from synapse.morph.attribution import DualDomainFreezeResult as DualDomainFreezeResult
from synapse.morph.attribution import ExpressionAuDecouplingResult as ExpressionAuDecouplingResult
from synapse.morph.attribution import PoseBracketedIdResult as PoseBracketedIdResult
from synapse.morph.attribution import VisibilityBaResult as VisibilityBaResult
from synapse.morph.diff_engine import OmniDiffGateVerdict as OmniDiffGateVerdict
from synapse.morph.sanitizer import ReferenceSanitizer as ReferenceSanitizer
from synapse.morph.sanitizer import compile_dual_level_freeze as compile_dual_level_freeze
from synapse.morph.schemas import EXIT_BACKEND_UNAVAILABLE as EXIT_BACKEND_UNAVAILABLE
from synapse.morph.schemas import EXIT_BUDGET_CIRCUIT_BREAKER as EXIT_BUDGET_CIRCUIT_BREAKER
from synapse.morph.schemas import EXIT_CONFLICT_OR_GATE_ABORT as EXIT_CONFLICT_OR_GATE_ABORT
from synapse.morph.schemas import EXIT_CONTRACT_OR_SPDX_VIOLATION as EXIT_CONTRACT_OR_SPDX_VIOLATION
from synapse.morph.schemas import EXIT_INTERNAL_ERROR as EXIT_INTERNAL_ERROR
from synapse.morph.schemas import EXIT_OK as EXIT_OK
from synapse.morph.schemas import AssetCategory as AssetCategory
from synapse.morph.schemas import DonorAssetMetadata as DonorAssetMetadata
from synapse.morph.schemas import DualLevelFreezeSpec as DualLevelFreezeSpec
from synapse.morph.schemas import EvalLicenseLane as EvalLicenseLane
from synapse.morph.schemas import ImageInspectionSignal as ImageInspectionSignal
from synapse.morph.schemas import MeshInspectionSignal as MeshInspectionSignal
from synapse.morph.schemas import MorphTargetSpec as MorphTargetSpec
from synapse.morph.schemas import NormalizedTargetPack as NormalizedTargetPack
from synapse.morph.schemas import OmniDiffReport as OmniDiffReport
from synapse.morph.schemas import OmniMorphExitError as OmniMorphExitError
from synapse.morph.schemas import SpatialDiffHotspot as SpatialDiffHotspot
from synapse.morph.schemas import TopologySwitchHint as TopologySwitchHint

__all__ = [
    "FORGEKIT_MANIFEST_TOOL_COUNT",
    "LRU_PROFILE_CAP",
    "MAX_ACTIVE_DOMAIN_PROFILES",
    "MAX_CONSECUTIVE_NON_IMPROVING",
    "MAX_ITERATIONS_HARD_CAP",
    "MAX_WALL_CLOCK_SEC_HARD_CAP",
    "ROUTE_ACTIVE_PROFILES",
    "ROUTE_MCP_TOOLS",
    "DomainEvalProfile",
    "DomainGateReport",
    "DualLevelFreezeContract",
    "ForgeKitRouteExecutor",
    "IterationRecord",
    "MorphDomainGateReport",
    "MorphRouteId",
    "MorphRunResult",
    "MorphRunStatus",
    "OmniMorphController",
    "SimulatedForgeKitExecutor",
    "SimulatedStepPlan",
    "Tier0AnatomyReport",
    "Tier2OpticalReport",
    "TxStepOutcome",
    "category_to_eval_profile",
    "evaluate_domain_gates",
]
