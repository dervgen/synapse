"""LoRA training pipeline --- feature pre-encoding, losses, and trainer.

Submodules:
    feature_store   Offline latent pre-encoding and WebDataset shard builder
    losses          Flow-matching, edge alignment, and DPO loss functions
    trainer         Stateless DiT LoRA trainer with LoRA injection
    packager        LoRA bundle packager with quality gate enforcement
"""

from __future__ import annotations

from synapse.training.backbone import (
    CATEGORY_DEFAULT_TARGETS,
    DIFFUSERS_WAN_CATEGORY_TARGETS,
    build_mock_dit_backbone,
    load_real_dit_backbone,
    resolve_target_modules,
    resolve_training_backbone,
)
from synapse.training.bucketing import (
    AutoTuneRecommendation,
    FrameBucketBatch,
    FrameBucketKey,
    FrameBucketSample,
    FrameBucketSampler,
    auto_tune_lora_config,
    detect_cuda_vram_gb,
    snap_to_frame_bucket,
)
from synapse.training.dataset_ingestion import (
    EXTERNAL_CORPUS_CATALOG,
    CorpusIngestionResult,
    CorpusProvenanceRecord,
    ExternalCorpusIngestor,
    list_supported_external_sources,
)
from synapse.training.dense_dpo import (
    DenseDPOAlignedPair,
    DenseDPOAligner,
    DenseDPOConfig,
)
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LatentEncoderProtocol,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    TextEncoderProtocol,
    format_structured_caption,
    iter_feature_shards,
)
from synapse.training.local_dpo import (
    LocalCorruptConfig,
    LocalDPOPair,
    LocalDPOPairConstructor,
    generate_spatiotemporal_roi_masks,
    validate_roi_mask_coverage,
)
from synapse.training.losses import (
    DiffusionDPOLoss,
    EdgePreservingLoss,
    FlowMatchingLoss,
    LatentGeometryProbe,
    NormalReconstructionLoss,
    diffusion_dpo_loss,
    flow_matching_loss,
    latent_edge_alignment_loss,
    normal_reconstruction_loss,
)
from synapse.training.packager import (
    LoRAEvaluationReport,
    LoRAGateThresholds,
    package_and_gate_lora_bundle,
)
from synapse.training.qlora import (
    NF4_CODEBOOK,
    NF4QuantizedTensor,
    create_qlora_linear,
    dequantize_nf4_blockwise,
    quantize_nf4_blockwise,
)
from synapse.training.trainer import (
    LoRATrainConfig,
    StatelessLoRATrainer,
)
from synapse.training.ui_causal_distillation import (
    ALLOWED_CAUSAL_TRIGGERS,
    ALLOWED_PROVENANCES,
    COLAB_EPHEMERAL_WORKDIR,
    COLAB_RCLONE_TEMP_CONF,
    DRIVE_UI_DISTILLATION_ROOT,
    SCHEMA_VERSION_V3,
    CausalRationaleRecord,
    HumanAuditDecision,
    UiCausalGroupRecord,
    UiDistillationPackager,
    UiDistillationPackageStats,
    VlmCausalBacktranslator,
    apply_human_audit_promotions,
    build_colab_distillation_plan,
    sanitize_distillation_text,
)

__all__ = [
    "CATEGORY_DEFAULT_TARGETS",
    "DIFFUSERS_WAN_CATEGORY_TARGETS",
    "build_mock_dit_backbone",
    "load_real_dit_backbone",
    "resolve_target_modules",
    "resolve_training_backbone",
    "FeatureStoreBuilder",
    "LatentEncoderProtocol",
    "LinearProjectionEncoder",
    "LinearProjectionTextEncoder",
    "TextEncoderProtocol",
    "format_structured_caption",
    "iter_feature_shards",
    "FlowMatchingLoss",
    "LatentGeometryProbe",
    "EdgePreservingLoss",
    "NormalReconstructionLoss",
    "DiffusionDPOLoss",
    "DenseDPOAlignedPair",
    "DenseDPOAligner",
    "DenseDPOConfig",
    "LocalCorruptConfig",
    "LocalDPOPair",
    "LocalDPOPairConstructor",
    "generate_spatiotemporal_roi_masks",
    "validate_roi_mask_coverage",
    "flow_matching_loss",
    "latent_edge_alignment_loss",
    "normal_reconstruction_loss",
    "diffusion_dpo_loss",
    "NF4_CODEBOOK",
    "NF4QuantizedTensor",
    "quantize_nf4_blockwise",
    "dequantize_nf4_blockwise",
    "create_qlora_linear",
    "LoRATrainConfig",
    "StatelessLoRATrainer",
    "AutoTuneRecommendation",
    "FrameBucketBatch",
    "FrameBucketKey",
    "FrameBucketSample",
    "FrameBucketSampler",
    "auto_tune_lora_config",
    "detect_cuda_vram_gb",
    "snap_to_frame_bucket",
    "LoRAGateThresholds",
    "LoRAEvaluationReport",
    "package_and_gate_lora_bundle",
    "EXTERNAL_CORPUS_CATALOG",
    "CorpusIngestionResult",
    "CorpusProvenanceRecord",
    "ExternalCorpusIngestor",
    "list_supported_external_sources",
    "ALLOWED_CAUSAL_TRIGGERS",
    "ALLOWED_PROVENANCES",
    "COLAB_EPHEMERAL_WORKDIR",
    "COLAB_RCLONE_TEMP_CONF",
    "DRIVE_UI_DISTILLATION_ROOT",
    "SCHEMA_VERSION_V3",
    "CausalRationaleRecord",
    "HumanAuditDecision",
    "UiCausalGroupRecord",
    "UiDistillationPackageStats",
    "UiDistillationPackager",
    "VlmCausalBacktranslator",
    "apply_human_audit_promotions",
    "build_colab_distillation_plan",
    "sanitize_distillation_text",
]
