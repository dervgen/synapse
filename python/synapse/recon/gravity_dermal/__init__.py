# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Gravity-free rest pose inversion & cosmetics-bare-skin decoupling (SYN-RFC-0083)."""

from __future__ import annotations

from synapse.recon.gravity_dermal.contracts import (
    GRAVITY_LATERAL_MPS2,
    GRAVITY_REST_POSE_SCHEMA_VERSION,
    GRAVITY_STANDING_MPS2,
    GRAVITY_SUPINE_MPS2,
    MAKEUP_DECOUPLE_SCHEMA_VERSION,
    MAX_BARE_SKIN_FALSE_MAKEUP_PCT,
    MAX_GRAVITY_REPLAY_RMSE_MM,
    MAX_GRAVITY_VOLUME_DRIFT_PCT,
    MIN_MAKEUP_RECON_PSNR_DB,
    GravityFreeRestPosePack,
    GravityInversionConfig,
    MakeupDecoupleConfig,
    MakeupDecouplePack,
    MakeupLayerMeta,
    PostureForwardCheck,
)
from synapse.recon.gravity_dermal.gravity_inversion import (
    build_soft_tissue_phantom_tet_mesh,
    compute_tet_edge_matrices,
    invert_gravity_rest_pose,
    solve_forward_static_equilibrium,
)
from synapse.recon.gravity_dermal.makeup_decouple import (
    FITZPATRICK_SKIN_RGB,
    composite_makeup_layers,
    compute_psnr_db,
    decouple_makeup_layers,
    synthesize_face_makeup_probe,
)

__all__ = [
    "FITZPATRICK_SKIN_RGB",
    "GRAVITY_LATERAL_MPS2",
    "GRAVITY_REST_POSE_SCHEMA_VERSION",
    "GRAVITY_STANDING_MPS2",
    "GRAVITY_SUPINE_MPS2",
    "MAKEUP_DECOUPLE_SCHEMA_VERSION",
    "MAX_BARE_SKIN_FALSE_MAKEUP_PCT",
    "MAX_GRAVITY_REPLAY_RMSE_MM",
    "MAX_GRAVITY_VOLUME_DRIFT_PCT",
    "MIN_MAKEUP_RECON_PSNR_DB",
    "GravityFreeRestPosePack",
    "GravityInversionConfig",
    "MakeupDecoupleConfig",
    "MakeupDecouplePack",
    "MakeupLayerMeta",
    "PostureForwardCheck",
    "build_soft_tissue_phantom_tet_mesh",
    "composite_makeup_layers",
    "compute_psnr_db",
    "compute_tet_edge_matrices",
    "decouple_makeup_layers",
    "invert_gravity_rest_pose",
    "solve_forward_static_equilibrium",
    "synthesize_face_makeup_probe",
]
