"""Core data contracts and DomainPack protocol for unified multi-domain 3D reconstruction.

Implements the ``Common Backbone + Domain Packs`` Layer 1 & Layer 2/3 boundary defined in
``docs/DESIGN_DOMAIN_AWARE_3D_RECONSTRUCTION_PIPELINE.md``.

All domain specializations (``generic_rigid``, ``hair_groom``, ``apparel``, ``footwear``,
``jewelry``) plug into the shared 6-stage state machine and L0/L1/L2 self-healing loop
without duplicating pipeline orchestration, exit codes, or anti-cheat governance.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np
from pydantic import BaseModel, Field, field_validator

from synapse.errors import AssetNotFoundError, ContractValidationError
from synapse.metrics.recon_fidelity import ShadingMode, TopologyPolicyMode
from synapse.recon.preprocess import ReconStageContext

AssetDomain = Literal[
    "generic_rigid",
    "hair_groom",
    "apparel",
    "footwear",
    "jewelry",
    "face_pbr",
]

RepresentationType = Literal[
    "watertight_mesh",
    "open_shell_mesh",
    "part_assembly_glb",
    "strand_curves",
    "hair_cards",
    "uv_pbr_pack",
]

DomainTopologyPolicy = Literal[
    "strict",
    "open_surface_allowed",
    "thin_shell",
    "manifold_with_cavity",
    "curve_bundle",
]

TriageDecision = Literal["L0_PASS", "L1_REPAIRED_PASS", "L2_MANUAL_REFINE"]

ALLOWED_COMMERCIAL_SPDX: frozenset[str] = frozenset(
    {
        "CC0-1.0",
        "MIT",
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "CC-BY-4.0",
        "ODC-By-1.0",
    }
)


# ---------------------------------------------------------------------------
# Layer 1: Declarative AssetReconSpec v1
# ---------------------------------------------------------------------------


class MetricBoundsM(BaseModel):
    """Target metric bounding box extents in meters (Y-up right-handed)."""

    length: float | None = Field(default=None, gt=0.0)
    width: float | None = Field(default=None, gt=0.0)
    height: float | None = Field(default=None, gt=0.0)


class MetricConstraints(BaseModel):
    """Metric scale & coordinate-frame constraints."""

    unit: Literal["meter"] = "meter"
    up_axis: Literal["Y"] = "Y"
    target_bounds_m: MetricBoundsM = Field(default_factory=MetricBoundsM)
    bounds_tolerance_pct: float = Field(default=5.0, ge=0.1, le=50.0)


class AssetReconInputs(BaseModel):
    """Input media and reference proxy paths."""

    mode: Literal[
        "multi_view_images",
        "single_image",
        "turntable_video",
        "procedural_gt",
        "mesh_input",
    ] = "multi_view_images"
    views_dir: str | None = None
    camera_rig_json: str | None = None
    body_proxy_ref: str | None = None
    gt_mesh_path: str | None = None


class AssetReconExecution(BaseModel):
    """Execution recipe, backend, renderer, and L1 repair budget."""

    recipe_id: str = "domain_default"
    model_id: str = "replay"
    commercial_only: bool = True
    renderer_eval: Literal["fulgur", "caelum", "both", "software"] = "software"
    max_l1_repair_rounds: int = Field(default=2, ge=0, le=5)
    seed: int = Field(default=20261207, ge=0)


class AssetReconSpec(BaseModel):
    """Unified declarative asset reconstruction contract (``dervgen.asset_recon_spec.v1``)."""

    schema_version: Literal["dervgen.asset_recon_spec.v1"] = Field(
        default="dervgen.asset_recon_spec.v1",
        alias="schema",
    )
    asset_id: str = Field(min_length=1)
    domain: AssetDomain
    sub_category: str = "default"
    representation: RepresentationType
    topology_policy: DomainTopologyPolicy = "strict"
    wearable_slot: str | None = None
    spdx_license: str = "CC0-1.0"
    inputs: AssetReconInputs = Field(default_factory=AssetReconInputs)
    metric_constraints: MetricConstraints = Field(default_factory=MetricConstraints)
    domain_params: dict[str, Any] = Field(default_factory=dict)
    execution: AssetReconExecution = Field(default_factory=AssetReconExecution)

    model_config = {"populate_by_name": True}

    @field_validator("asset_id")
    @classmethod
    def _validate_asset_id(cls, value: str) -> str:
        clean = value.strip()
        if not clean or any(c in clean for c in ("/", "\\", "..", " ")):
            raise ValueError(f"Invalid asset_id {value!r}: must be a clean identifier.")
        return clean

    def to_spec_dict(self) -> dict[str, Any]:
        return self.model_dump(by_alias=True)

    @classmethod
    def from_file(cls, path: Path | str) -> AssetReconSpec:
        p = Path(path)
        if not p.is_file():
            raise AssetNotFoundError(
                f"AssetReconSpec file not found: {p}",
                agent_fix_hint="Provide a valid path to a dervgen.asset_recon_spec.v1 JSON file.",
            )
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Malformed JSON in AssetReconSpec '{p}': {exc}",
                agent_fix_hint="Fix JSON syntax in the AssetReconSpec file.",
            ) from exc
        try:
            return cls.model_validate(raw)
        except Exception as exc:
            raise ContractValidationError(
                f"AssetReconSpec schema validation failed for '{p}': {exc}",
                agent_fix_hint="Align the spec with schemas/asset_recon_spec.v1.schema.json.",
            ) from exc


# ---------------------------------------------------------------------------
# Domain Geometry / Material / Strand Containers
# ---------------------------------------------------------------------------


@dataclass
class BodyProxyGeometry:
    """Reference human body, scalp, or shoe-last proxy geometry for collision & fitting."""

    proxy_id: str
    proxy_kind: Literal["body", "scalp", "head", "shoe_last", "hat_crown", "anchor_ring"]
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int64
    anchor_origin: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PartGeometry:
    """Named semantic sub-mesh part with rigid/flexible tag and OpenPBR material override."""

    part_id: str
    vertices: np.ndarray  # (V, 3) float64
    faces: np.ndarray  # (F, 3) int64
    is_rigid: bool = True
    material_category: str = "generic"
    openpbr: dict[str, Any] = field(default_factory=dict)
    albedo_rgb: np.ndarray | None = None  # optional (H, W, 3) float32 in [0, 1]
    roughness_map: np.ndarray | None = None  # optional (H, W) float32 in [0, 1]


@dataclass
class StrandCurveBundle:
    """3D hair strand curve representation (Alembic Groom / guide-strand bundle)."""

    strands: np.ndarray  # (N_strands, N_pts_per_strand, 3) float64
    root_uvs: np.ndarray  # (N_strands, 2) float64 in [0, 1]
    strand_radius_m: float = 0.0004
    clump_ids: np.ndarray | None = None  # (N_strands,) int32
    openpbr_hair: dict[str, Any] = field(default_factory=dict)

    @property
    def num_strands(self) -> int:
        return int(self.strands.shape[0]) if self.strands.ndim == 3 else 0

    @property
    def points_per_strand(self) -> int:
        return int(self.strands.shape[1]) if self.strands.ndim == 3 else 0

    def clone(self) -> StrandCurveBundle:
        return StrandCurveBundle(
            strands=self.strands.copy(),
            root_uvs=self.root_uvs.copy(),
            strand_radius_m=self.strand_radius_m,
            clump_ids=self.clump_ids.copy() if self.clump_ids is not None else None,
            openpbr_hair=copy.deepcopy(self.openpbr_hair),
        )


# ---------------------------------------------------------------------------
# Gate Reports, Repair Records, and Domain Plan
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainGateCheck:
    """Single deterministic hard-gate check produced by a DomainPack."""

    gate_id: str
    name: str
    passed: bool
    value: float
    threshold: str
    veto: bool = True
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate_id": self.gate_id,
            "name": self.name,
            "passed": self.passed,
            "value": round(float(self.value), 6),
            "threshold": self.threshold,
            "veto": self.veto,
            "message": self.message,
        }


@dataclass(frozen=True)
class DomainGateReport:
    """Aggregated domain-specific evaluation & veto gate report."""

    domain: AssetDomain
    asset_id: str
    domain_score: float  # 0.0 .. 100.0
    passed: bool
    checks: tuple[DomainGateCheck, ...]
    metrics: dict[str, float] = field(default_factory=dict)
    failed_gate_ids: tuple[str, ...] = ()
    diagnostic_summary: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "asset_id": self.asset_id,
            "domain_score": round(float(self.domain_score), 3),
            "passed": self.passed,
            "failed_gate_ids": list(self.failed_gate_ids),
            "metrics": {k: round(float(v), 6) for k, v in sorted(self.metrics.items())},
            "checks": [c.to_dict() for c in self.checks],
            "diagnostic_summary": self.diagnostic_summary,
        }


@dataclass(frozen=True)
class RepairAction:
    """Deterministic L1 auto-repair operation triggered by a failed gate ID."""

    action_id: str
    target_gate_id: str
    description: str
    params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "target_gate_id": self.target_gate_id,
            "description": self.description,
            "params": self.params,
        }


@dataclass(frozen=True)
class RepairRoundRecord:
    """Audit record for one Tier-0 L1 auto-repair round."""

    round_index: int
    before_score: float
    after_score: float
    before_failed_gates: tuple[str, ...]
    after_failed_gates: tuple[str, ...]
    actions_applied: tuple[str, ...]
    improved: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_index": self.round_index,
            "before_score": round(float(self.before_score), 3),
            "after_score": round(float(self.after_score), 3),
            "before_failed_gates": list(self.before_failed_gates),
            "after_failed_gates": list(self.after_failed_gates),
            "actions_applied": list(self.actions_applied),
            "improved": self.improved,
        }


@dataclass(frozen=True)
class DomainReconPlan:
    """Stage 2-3 strategy resolved by a DomainPack."""

    primary_model: str
    part_refiner: str | None = None
    delighter: str | None = None
    requires_openpbr_injection: bool = False
    openpbr_defaults: dict[str, dict[str, Any]] = field(default_factory=dict)
    extra_params: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "primary_model": self.primary_model,
            "part_refiner": self.part_refiner,
            "delighter": self.delighter,
            "requires_openpbr_injection": self.requires_openpbr_injection,
            "openpbr_defaults": self.openpbr_defaults,
            "extra_params": self.extra_params,
        }


# ---------------------------------------------------------------------------
# Backward-compatible DomainReconContext
# ---------------------------------------------------------------------------


@dataclass
class DomainReconContext(ReconStageContext):
    """Backward-compatible extension of ``ReconStageContext`` for multi-domain pipelines."""

    domain: AssetDomain = "generic_rigid"
    representation: RepresentationType = "watertight_mesh"
    spec: AssetReconSpec | None = None
    body_proxy: BodyProxyGeometry | None = None
    aux_proxies: dict[str, BodyProxyGeometry] = field(default_factory=dict)
    part_semantic_masks: dict[str, list[np.ndarray]] = field(default_factory=dict)
    orientation_maps: list[np.ndarray] | None = None
    parts_registry: dict[str, PartGeometry] = field(default_factory=dict)
    strand_curves: StrandCurveBundle | None = None
    albedo_rgb: np.ndarray | None = None
    roughness_map: np.ndarray | None = None
    repair_history: list[RepairRoundRecord] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    def clone(self) -> DomainReconContext:
        return DomainReconContext(
            asset_id=self.asset_id,
            views_rgba=[v.copy() for v in self.views_rgba],
            camera_rig=copy.deepcopy(self.camera_rig),
            topology_policy=self.topology_policy,
            shading_mode=self.shading_mode,
            is_humanoid=self.is_humanoid,
            is_symmetric_x=self.is_symmetric_x,
            video_path=self.video_path,
            aux_depths=[d.copy() for d in self.aux_depths] if self.aux_depths is not None else None,
            aux_normals=(
                [n.copy() for n in self.aux_normals] if self.aux_normals is not None else None
            ),
            mesh_path=self.mesh_path,
            mesh_vertices=self.mesh_vertices.copy() if self.mesh_vertices is not None else None,
            mesh_faces=self.mesh_faces.copy() if self.mesh_faces is not None else None,
            stage_timings_sec=dict(self.stage_timings_sec),
            stage_metadata=copy.deepcopy(self.stage_metadata),
            domain=self.domain,
            representation=self.representation,
            spec=self.spec.model_copy(deep=True) if self.spec is not None else None,
            body_proxy=self.body_proxy,
            aux_proxies=dict(self.aux_proxies),
            part_semantic_masks={
                k: [m.copy() for m in v] for k, v in self.part_semantic_masks.items()
            },
            orientation_maps=(
                [o.copy() for o in self.orientation_maps]
                if self.orientation_maps is not None
                else None
            ),
            parts_registry={
                k: PartGeometry(
                    part_id=p.part_id,
                    vertices=p.vertices.copy(),
                    faces=p.faces.copy(),
                    is_rigid=p.is_rigid,
                    material_category=p.material_category,
                    openpbr=copy.deepcopy(p.openpbr),
                    albedo_rgb=p.albedo_rgb.copy() if p.albedo_rgb is not None else None,
                    roughness_map=p.roughness_map.copy() if p.roughness_map is not None else None,
                )
                for k, p in self.parts_registry.items()
            },
            strand_curves=self.strand_curves.clone() if self.strand_curves is not None else None,
            albedo_rgb=self.albedo_rgb.copy() if self.albedo_rgb is not None else None,
            roughness_map=self.roughness_map.copy() if self.roughness_map is not None else None,
            repair_history=list(self.repair_history),
            provenance=copy.deepcopy(self.provenance),
        )


def map_domain_topology_policy(policy: DomainTopologyPolicy) -> TopologyPolicyMode:
    """Map extended domain topology policy to ReconBench-v1 base policy."""
    if policy in ("open_surface_allowed", "thin_shell", "curve_bundle"):
        return "open_surface_allowed"
    return "strict"


# ---------------------------------------------------------------------------
# Layer 3: DomainPack Plugin Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class DomainPack(Protocol):
    """Pluggable domain specialization mounted onto the unified Common Backbone."""

    domain_id: AssetDomain
    supported_representations: tuple[RepresentationType, ...]
    default_topology_policy: DomainTopologyPolicy
    default_shading_mode: ShadingMode

    def validate_spec(self, spec: AssetReconSpec) -> None:
        """Stage 0: Validate domain-specific spec fields (raise ContractValidationError on error)."""
        ...

    def run_domain_preprocess(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        """Stage 1: Domain-specific preprocessing / prior extraction (e.g. hair orientation, macro crop)."""
        ...

    def resolve_recon_and_material_plan(self, spec: AssetReconSpec) -> DomainReconPlan:
        """Stage 2-3: Resolve generator backend, part decomposition, delighter & OpenPBR overrides."""
        ...

    def run_domain_postprocess_and_fit(
        self, ctx: DomainReconContext, spec: AssetReconSpec
    ) -> DomainReconContext:
        """Stage 4: Domain-specific geometry refinement, mirroring, cavity fit, or scalp snapping."""
        ...

    def evaluate_domain_gates(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gt_data: Mapping[str, Any] | None = None,
    ) -> DomainGateReport:
        """Stage 5: Compute domain metrics and veto hard gates (NEG-RB05 & NEG-DM08)."""
        ...

    def plan_l1_auto_repair(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        gate_report: DomainGateReport,
    ) -> Sequence[RepairAction]:
        """Tier-0 Self-Healing: Plan deterministic L1 repair actions from failed gate IDs."""
        ...

    def apply_l1_repair_actions(
        self,
        ctx: DomainReconContext,
        spec: AssetReconSpec,
        actions: Sequence[RepairAction],
    ) -> DomainReconContext:
        """Tier-0 Self-Healing: Execute planned L1 repair actions on context."""
        ...


@dataclass(frozen=True)
class DomainRunResult:
    """Structured result of running one asset through the unified domain orchestrator."""

    asset_id: str
    domain: AssetDomain
    representation: RepresentationType
    triage: TriageDecision
    exit_code: int
    passed: bool
    common_quality: dict[str, float]
    domain_report: DomainGateReport
    initial_domain_report: DomainGateReport
    plan: DomainReconPlan
    repair_history: tuple[RepairRoundRecord, ...]
    stage_timings_sec: dict[str, float]
    provenance: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "asset_id": self.asset_id,
            "domain": self.domain,
            "representation": self.representation,
            "triage": self.triage,
            "exit_code": self.exit_code,
            "passed": self.passed,
            "common_quality": {
                k: round(float(v), 6) for k, v in sorted(self.common_quality.items())
            },
            "domain_report": self.domain_report.to_dict(),
            "initial_domain_report": self.initial_domain_report.to_dict(),
            "plan": self.plan.to_dict(),
            "repair_history": [r.to_dict() for r in self.repair_history],
            "stage_timings_sec": {
                k: round(float(v), 6) for k, v in sorted(self.stage_timings_sec.items())
            },
            "provenance": self.provenance,
        }
