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
    "ALLOWED_CAUSAL_TRIGGERS",
    "ALLOWED_PROVENANCES",
    "CATEGORY_DEFAULT_TARGETS",
    "COLAB_EPHEMERAL_WORKDIR",
    "COLAB_RCLONE_TEMP_CONF",
    "DIFFUSERS_WAN_CATEGORY_TARGETS",
    "DRIVE_UI_DISTILLATION_ROOT",
    "EXTERNAL_CORPUS_CATALOG",
    "NF4_CODEBOOK",
    "SCHEMA_VERSION_V3",
    "AutoTuneRecommendation",
    "CausalRationaleRecord",
    "CorpusIngestionResult",
    "CorpusProvenanceRecord",
    "DenseDPOAlignedPair",
    "DenseDPOAligner",
    "DenseDPOConfig",
    "DiffusionDPOLoss",
    "EdgePreservingLoss",
    "ExternalCorpusIngestor",
    "FeatureStoreBuilder",
    "FlowMatchingLoss",
    "FrameBucketBatch",
    "FrameBucketKey",
    "FrameBucketSample",
    "FrameBucketSampler",
    "HumanAuditDecision",
    "LatentEncoderProtocol",
    "LatentGeometryProbe",
    "LinearProjectionEncoder",
    "LinearProjectionTextEncoder",
    "LoRAEvaluationReport",
    "LoRAGateThresholds",
    "LoRATrainConfig",
    "LocalCorruptConfig",
    "LocalDPOPair",
    "LocalDPOPairConstructor",
    "NF4QuantizedTensor",
    "NormalReconstructionLoss",
    "StatelessLoRATrainer",
    "TextEncoderProtocol",
    "UiCausalGroupRecord",
    "UiDistillationPackageStats",
    "UiDistillationPackager",
    "VlmCausalBacktranslator",
    "apply_human_audit_promotions",
    "auto_tune_lora_config",
    "build_colab_distillation_plan",
    "build_mock_dit_backbone",
    "create_qlora_linear",
    "dequantize_nf4_blockwise",
    "detect_cuda_vram_gb",
    "diffusion_dpo_loss",
    "flow_matching_loss",
    "format_structured_caption",
    "generate_spatiotemporal_roi_masks",
    "iter_feature_shards",
    "latent_edge_alignment_loss",
    "list_supported_external_sources",
    "load_real_dit_backbone",
    "normal_reconstruction_loss",
    "package_and_gate_lora_bundle",
    "quantize_nf4_blockwise",
    "resolve_target_modules",
    "resolve_training_backbone",
    "sanitize_distillation_text",
    "snap_to_frame_bucket",
    "validate_roi_mask_coverage",
]
