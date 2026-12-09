"""Offline 3D VAE / FGPP WebDataset Feature Store facade (decomposed in PR-M95-03)."""

from __future__ import annotations

import subprocess as subprocess

from synapse.errors import AssetNotFoundError as AssetNotFoundError
from synapse.errors import BackendUnavailableError as BackendUnavailableError
from synapse.errors import ContractValidationError as ContractValidationError
from synapse.training._feature_builder import (
    _BUFFERED_SAMPLE as _BUFFERED_SAMPLE,
)
from synapse.training._feature_builder import (
    FeatureStoreBuilder as FeatureStoreBuilder,
)
from synapse.training._feature_encoders import (
    _SAMPLE_ID_REGEX as _SAMPLE_ID_REGEX,
)
from synapse.training._feature_encoders import (
    LatentEncoderProtocol as LatentEncoderProtocol,
)
from synapse.training._feature_encoders import (
    LinearProjectionEncoder as LinearProjectionEncoder,
)
from synapse.training._feature_encoders import (
    LinearProjectionTextEncoder as LinearProjectionTextEncoder,
)
from synapse.training._feature_encoders import (
    TextEncoderProtocol as TextEncoderProtocol,
)
from synapse.training._feature_encoders import (
    UMT5TextEncoder as UMT5TextEncoder,
)
from synapse.training._feature_encoders import (
    WanCausalVAEEncoder as WanCausalVAEEncoder,
)
from synapse.training._feature_encoders import (
    _resolve_local_component_dir as _resolve_local_component_dir,
)
from synapse.training._feature_encoders import (
    _select_torch_device_and_dtype as _select_torch_device_and_dtype,
)
from synapse.training._feature_encoders import (
    format_structured_caption as format_structured_caption,
)
from synapse.training._feature_encoders import (
    logger as logger,
)
from synapse.training._feature_staging import (
    _STAGE_LOCKS_GUARD as _STAGE_LOCKS_GUARD,
)
from synapse.training._feature_staging import (
    _STAGE_TARGET_LOCKS as _STAGE_TARGET_LOCKS,
)
from synapse.training._feature_staging import (
    _assemble_sample as _assemble_sample,
)
from synapse.training._feature_staging import (
    _compute_sha256 as _compute_sha256,
)
from synapse.training._feature_staging import (
    _get_stage_lock as _get_stage_lock,
)
from synapse.training._feature_staging import (
    _is_under_drive_fuse as _is_under_drive_fuse,
)
from synapse.training._feature_staging import (
    _lookup_expected_sha256 as _lookup_expected_sha256,
)
from synapse.training._feature_staging import (
    is_drive_fuse_path as is_drive_fuse_path,
)
from synapse.training._feature_staging import (
    iter_feature_shards as iter_feature_shards,
)
from synapse.training._feature_staging import (
    stage_feature_shards_to_nvme as stage_feature_shards_to_nvme,
)
from synapse.training._license_guard import (
    assert_commercial_training_license as assert_commercial_training_license,
)
