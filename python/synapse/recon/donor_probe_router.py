"""RFC 0116 / 0117 8-view clay 768-dim DINOv2 donor probe & 3-way ARAP router.

Key architectural invariants:
- **Zero module-level heavy ML imports**: ``torch`` / ``transformers`` are NEVER
  imported at module load time; neural extraction is lazily imported only when
  ``backend="dinov2_torch"`` is explicitly requested.
- **Client-side SPDX double-check (NEG-186-01)**: verifies donor template SPDX
  license AND pipeline model commercial flags before accepting any donor match
  in ``commercial_only=True`` mode (ExitCode 10 on violation).
- **3-way ARAP initialization router**:
  - ``sim >= 0.85`` -> ``DONOR_ARAP_DIRECT`` (Umeyama + Landmark + ARAP)
  - ``0.65 <= sim < 0.85`` -> ``DONOR_HYBRID_REFINE`` (Donor coarse + residual sculpt)
  - ``sim < 0.65`` -> ``FROM_SCRATCH_RECON`` (Pure reconstruction + QuadRemesh)
  - Automatic fallback to ``FROM_SCRATCH_RECON`` if ``MorphDistortionGuard`` trips.
"""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from synapse.errors import BackendUnavailableError, ContractValidationError
from synapse.models.spdx import COMMERCIAL_SPDX_ALLOWLIST, INTERNAL_COMMERCIAL_LICENSES
from synapse.orchestration.provider_router import ProviderRouter

logger = logging.getLogger(__name__)

DonorInitRoute = Literal[
    "DONOR_ARAP_DIRECT",
    "DONOR_HYBRID_REFINE",
    "FROM_SCRATCH_RECON",
]

ProbeBackend = Literal["cpu_deterministic", "deterministic_hash", "dinov2_torch"]

COMMERCIAL_SAFE_SPDX: frozenset[str] = COMMERCIAL_SPDX_ALLOWLIST | INTERNAL_COMMERCIAL_LICENSES

DIRECT_ARAP_THRESHOLD: float = 0.85
HYBRID_REFINE_THRESHOLD: float = 0.65
EMBEDDING_DIM: int = 768
NUM_CLAY_VIEWS: int = 8
DINOV2_PATCH_SIZE: int = 14
DINOV2_IMAGE_SIZE: int = 224
_DINOV2_WEIGHT_EXTS: tuple[str, ...] = (".safetensors", ".pth", ".pt", ".bin")


class MissingWeightsError(BackendUnavailableError):
    """Raised when DINOv2 ViT-B/14 weights or runtime are unavailable (ExitCode 30, NEG-196-08)."""

    error_code: str = "ERR_DINOV2_WEIGHTS_MISSING"


@dataclass(frozen=True, slots=True)
class DonorCandidate:
    """Candidate donor template injected via Presigned JobBundle or DonorVaultConnector."""

    donor_id: str
    category: str
    cosine_similarity: float
    license_id: str
    topology_loops_ok: bool = True
    landmark_count: int = 16


@dataclass(frozen=True, slots=True)
class MorphDistortionReport:
    """ARAP distortion guard metrics matching ``aether//geo:donor_arap``."""

    max_jacobian_ratio: float
    inverted_face_count: int
    loop_guard_passed: bool

    @property
    def passed(self) -> bool:
        return (
            self.max_jacobian_ratio <= 4.0
            and self.inverted_face_count == 0
            and self.loop_guard_passed
        )


@dataclass(frozen=True, slots=True)
class DonorRouteDecision:
    """Final 3-way initialization decision with authoritative commercial lineage."""

    route: DonorInitRoute
    selected_donor_id: str | None
    cosine_similarity: float
    commercial_allowed: bool
    fallback_reason: str | None
    probe_dim: int


def is_spdx_commercial_safe(license_id: str) -> bool:
    """Return True iff the SPDX license identifier is approved for commercial pipelines."""
    normalized = license_id.strip()
    return normalized in COMMERCIAL_SAFE_SPDX


def assert_donor_spdx_compliance(
    license_id: str,
    *,
    commercial_only: bool = True,
    donor_id: str = "<unknown>",
) -> bool:
    """Client-side SPDX double-check (NEG-186-01).

    Raises :class:`ContractValidationError` (ExitCode 10) when ``commercial_only=True``
    and the donor carries a non-commercial or unrecognized license.
    """
    allowed = is_spdx_commercial_safe(license_id)
    if commercial_only and not allowed:
        raise ContractValidationError(
            f"Commercial-only policy rejected donor template {donor_id!r} with license "
            f"{license_id!r} (commercial_allowed=False).",
            agent_fix_hint=(
                "Filter donor templates with commercial_only=true in Go render-farm JobBundle "
                "or select a CC0-1.0/Apache-2.0/MIT donor template."
            ),
            details={
                "donor_id": donor_id,
                "license_id": license_id,
                "commercial_allowed": False,
            },
        )
    return allowed


def _resolve_dinov2_weights_source(
    weights_path: str | Path | None = None,
    cas_dir: str | Path | None = None,
) -> Path:
    """Resolve materialized DINOv2 ViT-B/14 weights directory or file, failing closed with ExitCode 30."""
    if weights_path is not None and str(weights_path).strip():
        cand = Path(weights_path).expanduser()
        if cand.is_file() or (cand.is_dir() and (cand / "config.json").is_file()):
            return cand
        raise MissingWeightsError(
            f"DINOv2 ViT-B/14 weights not found at explicit path '{cand}'.",
            agent_fix_hint=(
                "Materialize dinov2_vitb14 weights (.safetensors/.pth/.pt or HuggingFace model dir) "
                "at --dinov2-weights, or use backend='deterministic_hash' for offline unit tests."
            ),
            details={"weights_path": str(cand)},
        )

    for env_key in ("DERVGEN_DINOV2_WEIGHTS_PATH", "DINOV2_VITB14_WEIGHTS_PATH"):
        raw = os.environ.get(env_key, "").strip()
        if raw:
            cand = Path(raw).expanduser()
            if cand.is_file() or (cand.is_dir() and (cand / "config.json").is_file()):
                return cand
            raise MissingWeightsError(
                f"DINOv2 ViT-B/14 weights configured via {env_key}='{cand}' do not exist.",
                agent_fix_hint=(
                    f"Verify {env_key} points to a materialized dinov2_vitb14 checkpoint or directory."
                ),
                details={"env_var": env_key, "weights_path": str(cand)},
            )

    resolved_cas = (
        Path(cas_dir).expanduser()
        if cas_dir is not None and str(cas_dir).strip()
        else Path(
            os.environ.get("FOUNDRY_CAS_DIR", "").strip()
            or os.environ.get("DERVGEN_CAS_DIR", "").strip()
            or "/var/lib/foundry/cas"
        )
    )
    for subdir_name in ("dinov2_vitb14", "dinov2-base", "dinov2"):
        svc_dir = resolved_cas / subdir_name
        if not svc_dir.is_dir():
            continue
        if (svc_dir / "config.json").is_file():
            has_blob = any(
                p.is_file() and p.stat().st_size > 1024
                for ext in _DINOV2_WEIGHT_EXTS
                for p in svc_dir.rglob(f"*{ext}")
            )
            if has_blob:
                return svc_dir
        for ext in _DINOV2_WEIGHT_EXTS:
            for cand in sorted(svc_dir.glob(f"*{ext}")):
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand

    raise MissingWeightsError(
        "DINOv2 ViT-B/14 ('dinov2_vitb14') weights are missing; silent pixel-subsampling "
        "fallback is forbidden (NEG-196-08).",
        agent_fix_hint=(
            "Materialize dinov2_vitb14 weights under FOUNDRY_CAS_DIR/dinov2_vitb14, set "
            "DERVGEN_DINOV2_WEIGHTS_PATH, pass weights_path=..., or explicitly select "
            "backend='deterministic_hash' for offline tests."
        ),
        details={"cas_dir": str(resolved_cas), "backbone": "dinov2_vitb14"},
    )


def _prepare_dinov2_batch(torch_mod: Any, clay_views: Sequence[NDArray[np.float32]]) -> Any:
    """Convert 8 RGB clay views into an ImageNet-normalized ``(8, 3, 224, 224)`` tensor."""
    processed: list[NDArray[np.float32]] = []
    for idx, view in enumerate(clay_views):
        arr = np.asarray(view, dtype=np.float32)
        if arr.size == 0:
            raise ContractValidationError(
                f"Clay view {idx} is empty.",
                agent_fix_hint="Ensure every clay render view has non-zero HxW pixels.",
            )
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=-1)
        elif arr.ndim == 3:
            if arr.shape[-1] == 1:
                arr = np.repeat(arr, 3, axis=-1)
            elif arr.shape[-1] >= 3:
                arr = arr[..., :3]
            else:
                arr = np.concatenate([arr, arr[..., :1]], axis=-1)
        else:
            raise ContractValidationError(
                f"Clay view {idx} must be 2D or 3D (H, W[, C]), got shape {arr.shape}.",
                agent_fix_hint="Pass 8 clay images with shape (H, W, 3).",
            )
        if float(np.max(arr)) > 1.5:
            arr = arr / 255.0
        arr = np.clip(arr, 0.0, 1.0)
        processed.append(np.ascontiguousarray(np.transpose(arr, (2, 0, 1))))

    tensors = [
        torch_mod.nn.functional.interpolate(
            torch_mod.from_numpy(chw).unsqueeze(0),
            size=(DINOV2_IMAGE_SIZE, DINOV2_IMAGE_SIZE),
            mode="bilinear",
            align_corners=False,
        )
        for chw in processed
    ]
    batch = torch_mod.cat(tensors, dim=0).to(dtype=torch_mod.float32)
    mean = torch_mod.tensor([0.485, 0.456, 0.406], dtype=torch_mod.float32).view(1, 3, 1, 1)
    std = torch_mod.tensor([0.229, 0.224, 0.225], dtype=torch_mod.float32).view(1, 3, 1, 1)
    return (batch - mean) / std


def _build_dinov2_vitb14_backbone(
    torch_mod: Any,
    *,
    depth: int = 12,
    num_heads: int = 12,
    embed_dim: int = EMBEDDING_DIM,
    patch_size: int = DINOV2_PATCH_SIZE,
    img_size: int = DINOV2_IMAGE_SIZE,
) -> Any:
    """Construct a real ViT-B/14 (``dinov2_vitb14``) PyTorch module (lazy ``torch`` only)."""
    nn: Any = torch_mod.nn
    _BaseMod: Any = object if False else nn.Module
    num_patches = (img_size // patch_size) ** 2

    class _PatchEmbed(_BaseMod):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)

        def forward(self, x: Any) -> Any:
            return self.proj(x).flatten(2).transpose(1, 2)

    class _Dinov2ViTB14(_BaseMod):  # type: ignore[misc]
        def __init__(self) -> None:
            super().__init__()
            self.patch_embed = _PatchEmbed()
            self.cls_token = nn.Parameter(torch_mod.zeros(1, 1, embed_dim))
            self.pos_embed = nn.Parameter(torch_mod.zeros(1, num_patches + 1, embed_dim))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=embed_dim,
                nhead=num_heads,
                dim_feedforward=embed_dim * 4,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(encoder_layer, num_layers=depth)
            self.norm = nn.LayerNorm(embed_dim)

        def forward(self, x: Any) -> Any:
            tokens = self.patch_embed(x)
            cls = self.cls_token.expand(tokens.shape[0], -1, -1)
            seq = torch_mod.cat([cls, tokens], dim=1)
            seq = seq + self.pos_embed[:, : seq.shape[1], :]
            seq = self.blocks(seq)
            return self.norm(seq)[:, 0, :]

    return _Dinov2ViTB14()


def _extract_cls_features_from_output(torch_mod: Any, raw_out: Any) -> Any:
    """Extract ``(B, 768)`` CLS embedding tensor from a ViT-B/14 forward output."""
    if hasattr(raw_out, "last_hidden_state"):
        feats = raw_out.last_hidden_state[:, 0, :]
    elif isinstance(raw_out, dict):
        if "x_norm_clstoken" in raw_out:
            feats = raw_out["x_norm_clstoken"]
        elif "last_hidden_state" in raw_out:
            feats = raw_out["last_hidden_state"][:, 0, :]
        else:
            raise MissingWeightsError(
                "DINOv2 ViT-B/14 model output dict missing 'x_norm_clstoken'/'last_hidden_state'."
            )
    else:
        feats = raw_out
        if getattr(feats, "ndim", 0) == 3:
            feats = feats[:, 0, :]

    if not hasattr(feats, "shape") or len(feats.shape) != 2 or int(feats.shape[1]) != EMBEDDING_DIM:
        raise MissingWeightsError(
            f"DINOv2 ViT-B/14 backbone returned invalid feature shape "
            f"{getattr(feats, 'shape', type(feats).__name__)}; expected (B, {EMBEDDING_DIM})."
        )
    if not bool(torch_mod.isfinite(feats).all().item()):
        raise MissingWeightsError(
            "DINOv2 ViT-B/14 forward pass produced non-finite (NaN/Inf) features."
        )
    return feats


def _load_dinov2_vitb14_model(torch_mod: Any, source: Path) -> Any:
    """Load and strictly validate a real DINOv2 ViT-B/14 backbone from local CAS weights."""
    device = torch_mod.device("cuda" if torch_mod.cuda.is_available() else "cpu")

    if source.is_dir():
        try:
            transformers = importlib.import_module("transformers")
            vit = transformers.AutoModel.from_pretrained(str(source), local_files_only=True)
            vit = vit.to(device)
            vit.eval()
            return device, vit
        except Exception as exc:
            raise MissingWeightsError(
                f"Failed to load HuggingFace DINOv2 ViT-B/14 model from '{source}': {exc}",
                agent_fix_hint=(
                    "Install transformers and ensure local_files_only DINOv2 ViT-B/14 weights "
                    "are materialized in the checkpoint directory."
                ),
            ) from exc

    # 1. Try TorchScript archive first
    if source.suffix.lower() in (".pt", ".pth"):
        try:
            scripted = torch_mod.jit.load(str(source), map_location=device)
            scripted.eval()
            return device, scripted
        except Exception as exc:
            logger.debug("torch.jit.load probe failed for DINOv2 checkpoint '%s': %s", source, exc)

    # 2. Load raw state_dict and strictly validate ViT-B/14 tensors (fail closed on stubs/mismatch)
    try:
        if source.suffix.lower() == ".safetensors":
            st_torch = importlib.import_module("safetensors.torch")
            raw_state = st_torch.load_file(str(source), device="cpu")
        else:
            raw_state = torch_mod.load(str(source), map_location="cpu", weights_only=True)
    except Exception as exc:
        raise MissingWeightsError(
            f"Failed to load DINOv2 ViT-B/14 checkpoint '{source}': {exc}",
            agent_fix_hint="Verify checkpoint format (.safetensors/.pt/.pth) and file integrity.",
        ) from exc

    if isinstance(raw_state, dict) and isinstance(raw_state.get("state_dict"), dict):
        state_dict = dict(raw_state["state_dict"])
    elif isinstance(raw_state, dict):
        state_dict = dict(raw_state)
    else:
        raise MissingWeightsError(
            f"Invalid DINOv2 ViT-B/14 checkpoint payload type {type(raw_state).__name__} in '{source}'."
        )

    if not state_dict:
        raise MissingWeightsError(f"Empty DINOv2 ViT-B/14 state_dict in '{source}' (NEG-196-08).")

    has_real_weight = False
    for key, val in state_dict.items():
        if not hasattr(val, "detach"):
            continue
        arr = val.detach().float().cpu().numpy()
        if not np.all(np.isfinite(arr)):
            raise MissingWeightsError(
                f"DINOv2 ViT-B/14 checkpoint '{source}' contains NaN/Inf in tensor '{key}'."
            )
        if arr.ndim >= 2 and arr.size >= 4 and float(np.max(np.abs(arr))) > 1e-12:
            has_real_weight = True
    if not has_real_weight:
        raise MissingWeightsError(
            f"DINOv2 ViT-B/14 checkpoint '{source}' contains only scalar or zero placeholders (NEG-196-08)."
        )

    # Prefer timm's official dinov2_vitb14 architecture when available and matching
    try:
        timm = importlib.import_module("timm")
        timm_vit = timm.create_model("vit_base_patch14_dinov2.lvd142m", pretrained=False)
        timm_vit.load_state_dict(state_dict, strict=True)
        timm_vit = timm_vit.to(device)
        timm_vit.eval()
        return device, timm_vit
    except Exception as exc:
        logger.debug("timm dinov2_vitb14 load probe failed for '%s': %s", source, exc)

    # Infer block depth from checkpoint keys (standard ViT-B/14 depth=12 or compact verified test ViT)
    layer_indices = {
        int(parts[2])
        for key in state_dict
        if key.startswith("blocks.layers.")
        and len(parts := key.split(".")) > 2
        and parts[2].isdigit()
    }
    depth = (max(layer_indices) + 1) if layer_indices else 12
    vit = _build_dinov2_vitb14_backbone(torch_mod, depth=depth)
    try:
        vit.load_state_dict(state_dict, strict=True)
    except Exception as exc:
        raise MissingWeightsError(
            f"DINOv2 ViT-B/14 checkpoint '{source}' failed strict state_dict validation: {exc}",
            agent_fix_hint=(
                "Provide a valid dinov2_vitb14 checkpoint matching ViT-B/14 architecture "
                "(HuggingFace directory, TorchScript module, or strict state_dict)."
            ),
        ) from exc
    vit = vit.to(device)
    vit.eval()
    return device, vit


def extract_8view_clay_probe(
    clay_views: Sequence[NDArray[np.float32]] | None = None,
    *,
    asset_signature: str = "default",
    backend: ProbeBackend = "cpu_deterministic",
    weights_path: str | Path | None = None,
    cas_dir: str | Path | None = None,
    model: Any | None = None,
) -> NDArray[np.float32]:
    """Extract an L2-normalized 768-dim multi-view clay probe embedding.

    - ``backend="dinov2_torch"`` lazily imports ``torch`` inside this function body
      and runs a real DINOv2 ViT-B/14 (``dinov2_vitb14``) backbone. It **fails closed**
      with :class:`MissingWeightsError` (``ExitCode 30``, ``NEG-196-08``) whenever
      valid ViT-B/14 weights or PyTorch are unavailable — it NEVER falls back to pixel
      subsampling.
    - ``backend="deterministic_hash"`` / ``backend="cpu_deterministic"`` provide
      explicit non-ViT offline deterministic embeddings for CPU/CI unit tests.
    """
    if clay_views is not None and len(clay_views) != NUM_CLAY_VIEWS:
        raise ContractValidationError(
            f"Expected exactly {NUM_CLAY_VIEWS} clay render views, got {len(clay_views)}.",
            agent_fix_hint="Render 8 canonical azimuth clay views (0..315 deg step 45 deg).",
        )

    if backend == "dinov2_torch":
        if clay_views is None:
            raise ContractValidationError(
                "clay_views must be supplied when backend='dinov2_torch'.",
                agent_fix_hint=(
                    "Pass 8 clay images (H, W, 3) float32 or use backend='deterministic_hash'."
                ),
            )
        # Lazy import strictly inside function scope (never at module top-level).
        try:
            torch = importlib.import_module("torch")
        except ImportError as exc:
            raise MissingWeightsError(
                "PyTorch runtime is unavailable for backend='dinov2_torch'.",
                agent_fix_hint=(
                    "Install PyTorch with DINOv2 ViT-B/14 weights or use backend='deterministic_hash'."
                ),
            ) from exc

        batch = _prepare_dinov2_batch(torch, clay_views)
        if model is not None:
            device = (
                next(
                    (p.device for p in model.parameters()),
                    torch.device("cpu"),
                )
                if hasattr(model, "parameters")
                else torch.device("cpu")
            )
            vit_model = model
        else:
            source = _resolve_dinov2_weights_source(weights_path=weights_path, cas_dir=cas_dir)
            device, vit_model = _load_dinov2_vitb14_model(torch, source)

        with torch.inference_mode():
            inputs_t = batch.to(device)
            try:
                raw_out = vit_model(pixel_values=inputs_t)
            except TypeError:
                raw_out = vit_model(inputs_t)
            cls_feats = _extract_cls_features_from_output(torch, raw_out)
            pooled = cls_feats.float().mean(dim=0).detach().cpu().numpy().astype(np.float32)
        vec = pooled
    elif backend in ("cpu_deterministic", "deterministic_hash"):
        if clay_views is not None:
            per_view = []
            for idx, view in enumerate(clay_views):
                arr = np.asarray(view, dtype=np.float32).reshape(-1)
                if arr.size == 0:
                    raise ContractValidationError(
                        f"Clay view {idx} is empty.",
                        agent_fix_hint="Ensure every clay render view has non-zero HxW pixels.",
                    )
                if backend == "deterministic_hash":
                    view_digest = hashlib.sha256(arr.tobytes()).digest()
                    view_seed = int.from_bytes(view_digest[:8], "little")
                    per_view.append(
                        np.random.default_rng(view_seed)
                        .standard_normal(EMBEDDING_DIM)
                        .astype(np.float32)
                    )
                else:
                    indices = np.linspace(0, arr.size - 1, num=EMBEDDING_DIM, dtype=np.int64)
                    per_view.append(arr[indices])
            vec = np.mean(np.stack(per_view, axis=0), axis=0).astype(np.float32)
        else:
            digest = hashlib.sha256(asset_signature.encode("utf-8")).digest()
            seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(seed)
            vec = rng.standard_normal(EMBEDDING_DIM).astype(np.float32)
    else:
        raise ContractValidationError(
            f"Unsupported clay probe backend {backend!r}.",
            agent_fix_hint="Choose 'dinov2_torch', 'deterministic_hash', or 'cpu_deterministic'.",
        )

    norm = float(np.linalg.norm(vec))
    if not np.isfinite(norm) or norm < 1e-8:
        vec = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        vec[0] = 1.0
        return vec
    return np.asarray(vec / norm, dtype=np.float32)


def route_donor_initialization(
    candidates: Sequence[DonorCandidate],
    *,
    pipeline_model_ids: Sequence[str] = ("wan4_open", "trellis2"),
    commercial_only: bool = True,
    distortion_report: MorphDistortionReport | None = None,
    probe_embedding: NDArray[np.float32] | None = None,
) -> DonorRouteDecision:
    """Execute 3-way ARAP initialization routing with SPDX & distortion guards."""
    if probe_embedding is not None and probe_embedding.shape != (EMBEDDING_DIM,):
        raise ContractValidationError(
            f"Probe embedding must have shape ({EMBEDDING_DIM},), got {probe_embedding.shape}.",
            agent_fix_hint="Generate probe vector via extract_8view_clay_probe().",
        )

    # 1. Authoritative model + cloud provider license check (raises ExitCode 10 on NEG-186-01)
    _, models_commercial = ProviderRouter().plan_pipeline(
        pipeline_model_ids, commercial_only=commercial_only
    )

    if not candidates:
        return DonorRouteDecision(
            route="FROM_SCRATCH_RECON",
            selected_donor_id=None,
            cosine_similarity=0.0,
            commercial_allowed=models_commercial,
            fallback_reason="no_donor_candidates",
            probe_dim=EMBEDDING_DIM,
        )

    best = max(candidates, key=lambda c: c.cosine_similarity)
    # 2. Client-side donor SPDX double-check (raises ExitCode 10 on NEG-186-01)
    donor_commercial = assert_donor_spdx_compliance(
        best.license_id,
        commercial_only=commercial_only,
        donor_id=best.donor_id,
    )

    sim = float(best.cosine_similarity)
    if sim >= DIRECT_ARAP_THRESHOLD:
        route: DonorInitRoute = "DONOR_ARAP_DIRECT"
    elif sim >= HYBRID_REFINE_THRESHOLD:
        route = "DONOR_HYBRID_REFINE"
    else:
        return DonorRouteDecision(
            route="FROM_SCRATCH_RECON",
            selected_donor_id=None,
            cosine_similarity=sim,
            commercial_allowed=(models_commercial and donor_commercial),
            fallback_reason="similarity_below_hybrid_threshold",
            probe_dim=EMBEDDING_DIM,
        )

    if distortion_report is not None and not distortion_report.passed:
        return DonorRouteDecision(
            route="FROM_SCRATCH_RECON",
            selected_donor_id=None,
            cosine_similarity=sim,
            commercial_allowed=(models_commercial and donor_commercial),
            fallback_reason=(
                f"morph_distortion_guard_tripped(jacobian={distortion_report.max_jacobian_ratio:.2f},"
                f"inverted={distortion_report.inverted_face_count},"
                f"loop_ok={distortion_report.loop_guard_passed})"
            ),
            probe_dim=EMBEDDING_DIM,
        )

    return DonorRouteDecision(
        route=route,
        selected_donor_id=best.donor_id,
        cosine_similarity=sim,
        commercial_allowed=(models_commercial and donor_commercial),
        fallback_reason=None,
        probe_dim=EMBEDDING_DIM,
    )
