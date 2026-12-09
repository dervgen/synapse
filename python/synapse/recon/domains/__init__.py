"""synapse.recon.domains — Unified Common Backbone + Domain Packs architecture.

Auto-registers the 5 built-in DomainPacks on import (zero GPU/heavy dependencies):
- ``generic_rigid`` (``GenericRigidPack``, SYN-RFC-0071)
- ``hair_groom`` (``HairGroomPack``, SYN-RFC-0074)
- ``apparel`` (``ApparelPack``, SYN-RFC-0073)
- ``footwear`` (``FootwearPack``, SYN-RFC-0073)
- ``jewelry`` (``JewelryPack``, SYN-RFC-0073)
"""

from __future__ import annotations

from synapse.recon.domains.apparel import APPAREL_OPENPBR_PRESETS, ApparelPack
from synapse.recon.domains.base import (
    ALLOWED_COMMERCIAL_SPDX,
    AssetDomain,
    AssetReconExecution,
    AssetReconInputs,
    AssetReconSpec,
    BodyProxyGeometry,
    DomainGateCheck,
    DomainGateReport,
    DomainPack,
    DomainReconContext,
    DomainReconPlan,
    DomainRunResult,
    DomainTopologyPolicy,
    MetricBoundsM,
    MetricConstraints,
    PartGeometry,
    RepairAction,
    RepairRoundRecord,
    RepresentationType,
    StrandCurveBundle,
    TriageDecision,
    map_domain_topology_policy,
)
from synapse.recon.domains.face_pbr import FacePbrPack
from synapse.recon.domains.footwear import FOOTWEAR_OPENPBR_DEFAULTS, FootwearPack
from synapse.recon.domains.generic_rigid import GenericRigidPack
from synapse.recon.domains.geometry_ops import (
    apply_delight_soft_shoulder_repair,
    bake_strands_to_hair_cards,
    compute_signed_distances_to_proxy,
    compute_symmetric_chamfer_mm,
    compute_vertex_normals,
    evaluate_pbr_delight_purity,
    extract_hair_orientation_map,
    extract_open_boundary_loops,
    mirror_mesh_x,
    push_vertices_outside_proxy,
)
from synapse.recon.domains.hair_groom import DEFAULT_MARSCHNER_HAIR_PBR, HairGroomPack
from synapse.recon.domains.jewelry import JEWELRY_OPENPBR_DEFAULTS, JewelryPack
from synapse.recon.domains.orchestrator import (
    GeneratorCallback,
    run_domain_recon_pipeline,
    validate_asset_recon_spec,
)
from synapse.recon.domains.registry import (
    get_domain_pack,
    list_domain_packs,
    register_domain_pack,
)


def _register_builtin_domain_packs() -> None:
    register_domain_pack(GenericRigidPack())
    register_domain_pack(HairGroomPack())
    register_domain_pack(ApparelPack())
    register_domain_pack(FootwearPack())
    register_domain_pack(JewelryPack())
    register_domain_pack(FacePbrPack())


_register_builtin_domain_packs()

__all__ = [
    "ALLOWED_COMMERCIAL_SPDX",
    "APPAREL_OPENPBR_PRESETS",
    "DEFAULT_MARSCHNER_HAIR_PBR",
    "FOOTWEAR_OPENPBR_DEFAULTS",
    "JEWELRY_OPENPBR_DEFAULTS",
    "ApparelPack",
    "AssetDomain",
    "AssetReconExecution",
    "AssetReconInputs",
    "AssetReconSpec",
    "BodyProxyGeometry",
    "DomainGateCheck",
    "DomainGateReport",
    "DomainPack",
    "DomainReconContext",
    "DomainReconPlan",
    "DomainRunResult",
    "DomainTopologyPolicy",
    "FacePbrPack",
    "FootwearPack",
    "GeneratorCallback",
    "GenericRigidPack",
    "HairGroomPack",
    "JewelryPack",
    "MetricBoundsM",
    "MetricConstraints",
    "PartGeometry",
    "RepairAction",
    "RepairRoundRecord",
    "RepresentationType",
    "StrandCurveBundle",
    "TriageDecision",
    "apply_delight_soft_shoulder_repair",
    "bake_strands_to_hair_cards",
    "compute_signed_distances_to_proxy",
    "compute_symmetric_chamfer_mm",
    "compute_vertex_normals",
    "evaluate_pbr_delight_purity",
    "extract_hair_orientation_map",
    "extract_open_boundary_loops",
    "get_domain_pack",
    "list_domain_packs",
    "map_domain_topology_policy",
    "mirror_mesh_x",
    "push_vertices_outside_proxy",
    "register_domain_pack",
    "run_domain_recon_pipeline",
    "validate_asset_recon_spec",
]
