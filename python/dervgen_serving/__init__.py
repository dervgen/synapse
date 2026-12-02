"""DervGen lightweight multi-model serving runtime package (RFC 0093)."""

from __future__ import annotations

from dervgen_serving.adapters import (
    AdapterMetadata,
    BaseServingAdapter,
    BuddiAdapter,
    DeclothAdapter,
    GvhmrAdapter,
    HamerAdapter,
    HumanParsingAdapter,
    MultiHmrAdapter,
    MvAdapterTextureAdapter,
    SAM2Adapter,
    ServiceWeightsUnavailableError,
    SmirkAdapter,
    TrellisAdapter,
    UnirigAdapter,
    WhamAdapter,
    build_default_adapters,
    get_adapter,
)
from dervgen_serving.cas import (
    DEFAULT_CAS_DIR,
    compute_sha256,
    resolve_cas_blob,
    resolve_cas_dir,
    verify_blob_sha256,
)
from dervgen_serving.schemas import (
    ARKIT52_NAMES,
    SERVING_SERVICES,
    WEARABLE_PART_LABELS,
    ServingJobStatus,
    ServingRequest,
    ServingResponse,
    decode_ndarray,
    encode_ndarray,
)
from dervgen_serving.server import ServingEngine, ServingHTTPServer, create_http_server

__version__ = "0.2.0"

__all__ = [
    "ARKIT52_NAMES",
    "DEFAULT_CAS_DIR",
    "SERVING_SERVICES",
    "WEARABLE_PART_LABELS",
    "AdapterMetadata",
    "BaseServingAdapter",
    "BuddiAdapter",
    "DeclothAdapter",
    "GvhmrAdapter",
    "HamerAdapter",
    "HumanParsingAdapter",
    "MultiHmrAdapter",
    "MvAdapterTextureAdapter",
    "SAM2Adapter",
    "ServiceWeightsUnavailableError",
    "ServingEngine",
    "ServingHTTPServer",
    "ServingJobStatus",
    "ServingRequest",
    "ServingResponse",
    "SmirkAdapter",
    "TrellisAdapter",
    "UnirigAdapter",
    "WhamAdapter",
    "__version__",
    "build_default_adapters",
    "compute_sha256",
    "create_http_server",
    "decode_ndarray",
    "encode_ndarray",
    "get_adapter",
    "resolve_cas_blob",
    "resolve_cas_dir",
    "verify_blob_sha256",
]
