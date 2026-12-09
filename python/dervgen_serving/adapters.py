"""Core multi-model GPU serving adapters facade (decomposed into dervgen_serving._adapters in PR-M95-03)."""

from __future__ import annotations

from synapse.recon.geometry.fauna_priors import (
    canonicalize_fauna_archetype as canonicalize_fauna_archetype,
)
from synapse.recon.geometry.fauna_priors import (
    resolve_fauna_open_surface_policy as resolve_fauna_open_surface_policy,
)
from synapse.recon.geometry.fauna_priors import (
    resolve_fauna_topology_guide as resolve_fauna_topology_guide,
)

from dervgen_serving._adapters.base import (
    _ARCFACE_WEIGHT_EXTENSIONS as _ARCFACE_WEIGHT_EXTENSIONS,
)
from dervgen_serving._adapters.base import (
    _COUTURE_WEIGHT_EXTENSIONS as _COUTURE_WEIGHT_EXTENSIONS,
)
from dervgen_serving._adapters.base import (
    _WEIGHT_EXTENSIONS as _WEIGHT_EXTENSIONS,
)
from dervgen_serving._adapters.base import (
    ADAPTER_RUNTIME_TIERS as ADAPTER_RUNTIME_TIERS,
)
from dervgen_serving._adapters.base import (
    AdapterMetadata as AdapterMetadata,
)
from dervgen_serving._adapters.base import (
    BaseServingAdapter as BaseServingAdapter,
)
from dervgen_serving._adapters.base import (
    RunnerCallable as RunnerCallable,
)
from dervgen_serving._adapters.base import (
    ServiceWeightsUnavailableError as ServiceWeightsUnavailableError,
)
from dervgen_serving._adapters.base import (
    _build_body_parsing_grid as _build_body_parsing_grid,
)
from dervgen_serving._adapters.base import (
    _decode_frames_input as _decode_frames_input,
)
from dervgen_serving._adapters.base import (
    _frames_to_nchw_tensor as _frames_to_nchw_tensor,
)
from dervgen_serving._adapters.base import (
    _unit_sphere_template as _unit_sphere_template,
)
from dervgen_serving._adapters.couture import (
    BuddiAdapter as BuddiAdapter,
)
from dervgen_serving._adapters.couture import (
    CoutureSynthAdapter as CoutureSynthAdapter,
)
from dervgen_serving._adapters.couture import (
    DeclothAdapter as DeclothAdapter,
)
from dervgen_serving._adapters.couture import (
    MotionExtractAdapter as MotionExtractAdapter,
)
from dervgen_serving._adapters.couture import (
    MultiHmrAdapter as MultiHmrAdapter,
)
from dervgen_serving._adapters.couture import (
    MvAdapterTextureAdapter as MvAdapterTextureAdapter,
)
from dervgen_serving._adapters.embed_registry import (
    _ADAPTER_CLASSES as _ADAPTER_CLASSES,
)
from dervgen_serving._adapters.embed_registry import (
    ArcfaceR100Adapter as ArcfaceR100Adapter,
)
from dervgen_serving._adapters.embed_registry import (
    Dinov2EmbedAdapter as Dinov2EmbedAdapter,
)
from dervgen_serving._adapters.embed_registry import (
    FaceLandmarkBaAdapter as FaceLandmarkBaAdapter,
)
from dervgen_serving._adapters.embed_registry import (
    _ensure_studio_adapters_registered as _ensure_studio_adapters_registered,
)
from dervgen_serving._adapters.embed_registry import (
    build_default_adapters as build_default_adapters,
)
from dervgen_serving._adapters.embed_registry import (
    get_adapter as get_adapter,
)
from dervgen_serving._adapters.rig_motion import (
    _HUMANOID_17_SPEC as _HUMANOID_17_SPEC,
)
from dervgen_serving._adapters.rig_motion import (
    GvhmrAdapter as GvhmrAdapter,
)
from dervgen_serving._adapters.rig_motion import (
    HamerAdapter as HamerAdapter,
)
from dervgen_serving._adapters.rig_motion import (
    SmirkAdapter as SmirkAdapter,
)
from dervgen_serving._adapters.rig_motion import (
    UnirigAdapter as UnirigAdapter,
)
from dervgen_serving._adapters.rig_motion import (
    _resolve_unirig_fauna_context as _resolve_unirig_fauna_context,
)
from dervgen_serving._adapters.rig_motion import (
    build_canonical_skeleton_layout as build_canonical_skeleton_layout,
)
from dervgen_serving._adapters.rig_motion import (
    export_rigged_glb as export_rigged_glb,
)
from dervgen_serving._adapters.rig_motion import (
    validate_skeleton_tree as validate_skeleton_tree,
)
from dervgen_serving._adapters.vision import (
    HumanParsingAdapter as HumanParsingAdapter,
)
from dervgen_serving._adapters.vision import (
    SAM2Adapter as SAM2Adapter,
)
from dervgen_serving._adapters.vision import (
    TrellisAdapter as TrellisAdapter,
)
from dervgen_serving._adapters.vision import (
    WhamAdapter as WhamAdapter,
)
from dervgen_serving.cas import resolve_cas_blob as resolve_cas_blob
from dervgen_serving.cas import resolve_cas_dir as resolve_cas_dir
from dervgen_serving.neural_models import build_adapter_module as build_adapter_module
from dervgen_serving.neural_models import export_reference_checkpoint as export_reference_checkpoint
from dervgen_serving.neural_models import validate_strict_state_dict as validate_strict_state_dict
from dervgen_serving.schemas import ARKIT52_NAMES as ARKIT52_NAMES
from dervgen_serving.schemas import WEARABLE_PART_LABELS as WEARABLE_PART_LABELS
from dervgen_serving.schemas import decode_ndarray as decode_ndarray
from dervgen_serving.schemas import encode_ndarray as encode_ndarray

__all__ = [
    "ADAPTER_RUNTIME_TIERS",
    "AdapterMetadata",
    "ArcfaceR100Adapter",
    "BaseServingAdapter",
    "BuddiAdapter",
    "CoutureSynthAdapter",
    "DeclothAdapter",
    "Dinov2EmbedAdapter",
    "FaceLandmarkBaAdapter",
    "GvhmrAdapter",
    "HamerAdapter",
    "HumanParsingAdapter",
    "MotionExtractAdapter",
    "MultiHmrAdapter",
    "MvAdapterTextureAdapter",
    "RunnerCallable",
    "SAM2Adapter",
    "ServiceWeightsUnavailableError",
    "SmirkAdapter",
    "TrellisAdapter",
    "UnirigAdapter",
    "WhamAdapter",
    "build_canonical_skeleton_layout",
    "build_default_adapters",
    "export_rigged_glb",
    "get_adapter",
    "validate_skeleton_tree",
]
