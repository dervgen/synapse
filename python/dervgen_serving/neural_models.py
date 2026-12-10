"""Synthetic reference PyTorch nn.Module architectures for dervgen_serving test harnesses.

NOTE (TD-P0-02): These compact convolutional/GRU/MLP architectures are strictly
lightweight test-harness reference networks for deterministic CPU/CI contract
testing. Production inference MUST dispatch to real upstream checkpoints via
``ReconModelRunnerRegistry`` or ``DERVGEN_RECON_WORKER_*`` isolated workers.
"""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:

    class _BaseModule:
        def __init__(self, *args: Any, **kwargs: Any) -> None: ...
        def __call__(self, *args: Any, **kwargs: Any) -> Any: ...
        def __getattr__(self, name: str) -> Any: ...


IS_SYNTHETIC_REFERENCE_MODULE: bool = True

SYNTHETIC_REFERENCE_SERVICES: frozenset[str] = frozenset(
    {
        "sam2",
        "human_parsing",
        "trellis",
        "wham",
        "unirig",
        "gvhmr",
        "hamer",
        "smirk",
        "multi_hmr",
        "buddi",
        "mv_adapter",
        "decloth",
    }
)


def is_synthetic_reference_service(service_name: str) -> bool:
    """Return True if ``service_name`` has a synthetic test-harness net in this module."""
    return service_name.strip().lower() in SYNTHETIC_REFERENCE_SERVICES


def _mark_synthetic_module(module: Any) -> Any:
    """Stamp explicit synthetic-reference metadata on constructed test-harness modules."""
    module.is_synthetic_reference = True
    return module


def _require_torch() -> Any:
    return importlib.import_module("torch")


def build_adapter_module(service_name: str, torch_mod: Any | None = None) -> Any:
    """Construct the synthetic test-harness ``torch.nn.Module`` for a serving service."""
    return _mark_synthetic_module(_build_adapter_module_impl(service_name, torch_mod=torch_mod))


def _build_adapter_module_impl(service_name: str, torch_mod: Any | None = None) -> Any:
    """Internal builder for synthetic test-harness ``torch.nn.Module`` architectures."""
    torch = torch_mod if torch_mod is not None else _require_torch()
    nn: Any = torch.nn
    if not TYPE_CHECKING:
        _BaseModule = nn.Module
    key = service_name.strip().lower()

    if key == "sam2":

        class SAM2SegNet(_BaseModule):
            """Spatiotemporal 2D convolutional mask decoder conditioned on RGB + prompt coords."""

            def __init__(self) -> None:
                super().__init__()
                self.enc1 = nn.Conv2d(5, 16, kernel_size=3, padding=1)
                self.norm1 = nn.GroupNorm(4, 16)
                self.enc2 = nn.Conv2d(16, 24, kernel_size=3, padding=1)
                self.norm2 = nn.GroupNorm(4, 24)
                self.dec = nn.Conv2d(24, 16, kernel_size=3, padding=1)
                self.head = nn.Conv2d(16, 1, kernel_size=1)

            def forward(self, x: Any) -> Any:
                h = torch.nn.functional.silu(self.norm1(self.enc1(x)))
                h = torch.nn.functional.silu(self.norm2(self.enc2(h)))
                h = torch.nn.functional.silu(self.dec(h))
                return self.head(h)

        return SAM2SegNet()

    if key == "human_parsing":

        class HumanParsingNet(_BaseModule):
            """15-class wearable part segmentation + RoI + DWPose keypoint network."""

            def __init__(self) -> None:
                super().__init__()
                self.stem = nn.Conv2d(5, 24, kernel_size=3, padding=1)
                self.norm1 = nn.GroupNorm(4, 24)
                self.mid = nn.Conv2d(24, 32, kernel_size=3, padding=1)
                self.norm2 = nn.GroupNorm(4, 32)
                self.seg_head = nn.Conv2d(32, 15, kernel_size=1)
                self.roi_head = nn.Linear(32, 10)
                self.kpt_head = nn.Linear(32, 18)

            def forward(self, x: Any) -> tuple[Any, Any, Any]:
                h = torch.nn.functional.silu(self.norm1(self.stem(x)))
                h = torch.nn.functional.silu(self.norm2(self.mid(h)))
                logits = self.seg_head(h)
                pooled = h.mean(dim=(0, 2, 3))
                rois = torch.sigmoid(self.roi_head(pooled))
                kpts = torch.sigmoid(self.kpt_head(pooled))
                return logits, rois, kpts

        return HumanParsingNet()

    if key == "trellis":

        class TrellisGeoNet(_BaseModule):
            """Image-conditioned 3D canonical mesh deformation & PBR synthesis decoder."""

            def __init__(self) -> None:
                super().__init__()
                self.img_enc1 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
                self.img_enc2 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1)
                self.latent_proj = nn.Linear(32, 32)
                self.vert_fc1 = nn.Linear(3 + 32, 48)
                self.vert_fc2 = nn.Linear(48, 3)
                self.pbr_fc = nn.Linear(32, 8 * 8 * 5)

            def forward(self, img: Any, template_verts: Any) -> tuple[Any, Any]:
                feat = torch.nn.functional.silu(self.img_enc1(img))
                feat = torch.nn.functional.silu(self.img_enc2(feat))
                pooled = feat.mean(dim=(0, 2, 3))
                z = torch.tanh(self.latent_proj(pooled))
                z_exp = z.unsqueeze(0).expand(template_verts.shape[0], -1)
                v_in = torch.cat([template_verts, z_exp], dim=-1)
                delta = 0.12 * torch.tanh(
                    self.vert_fc2(torch.nn.functional.silu(self.vert_fc1(v_in)))
                )
                pbr = torch.sigmoid(self.pbr_fc(z)).view(8, 8, 5)
                return template_verts + delta, pbr

        return TrellisGeoNet()

    if key == "wham":

        class WhamKinematicsNet(_BaseModule):
            """Temporal CNN + GRU humanoid kinematics & world trajectory regressor."""

            def __init__(self) -> None:
                super().__init__()
                self.frame_enc = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
                self.frame_proj = nn.Linear(16, 32)
                self.temporal = nn.GRU(32, 48, batch_first=True)
                self.joint_pos_head = nn.Linear(48, 17 * 3)
                self.joint_rot_head = nn.Linear(48, 17 * 4)
                self.betas_head = nn.Linear(48, 10)
                self.contact_head = nn.Linear(48, 2)

            def forward(self, frames: Any) -> tuple[Any, Any, Any, Any]:
                feat = torch.nn.functional.silu(self.frame_enc(frames)).mean(dim=(2, 3))
                seq = torch.nn.functional.silu(self.frame_proj(feat)).unsqueeze(0)
                hid, _ = self.temporal(seq)
                hid = hid.squeeze(0)
                jp = self.joint_pos_head(hid).view(-1, 17, 3)
                rot = self.joint_rot_head(hid).view(-1, 17, 4)
                rot = torch.nn.functional.normalize(rot, dim=-1, eps=1e-6)
                betas = torch.tanh(self.betas_head(hid.mean(dim=0))) * 0.5
                contact = torch.sigmoid(self.contact_head(hid))
                return jp, rot, betas, contact

        return WhamKinematicsNet()

    if key == "unirig":

        class UniRigSkeletonSkinNet(_BaseModule):
            """PointNet-style per-vertex skinning weight + 3D joint-offset predictor (up to 65 bones)."""

            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(6, 48)
                self.ln1 = nn.LayerNorm(48)
                self.fc2 = nn.Linear(48, 48)
                self.ln2 = nn.LayerNorm(48)
                self.bone_logits = nn.Linear(48, 65)
                self.joint_offset_head = nn.Linear(48, 65 * 3)

            def forward(self, vertex_feats: Any) -> tuple[Any, Any]:
                h = torch.nn.functional.silu(self.ln1(self.fc1(vertex_feats)))
                h = torch.nn.functional.silu(self.ln2(self.fc2(h)))
                logits = self.bone_logits(h)
                pooled = h.mean(dim=0)
                joint_offsets = torch.tanh(self.joint_offset_head(pooled)).view(65, 3) * 0.04
                return logits, joint_offsets

        return UniRigSkeletonSkinNet()

    if key == "gvhmr":

        class GvhmrWorldMocapNet(_BaseModule):
            """Gravity-grounded 65-bone world mocap + camera trajectory temporal network."""

            def __init__(self) -> None:
                super().__init__()
                self.frame_enc = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
                self.frame_proj = nn.Linear(16, 32)
                self.temporal = nn.GRU(32, 48, batch_first=True)
                self.joint_pos_head = nn.Linear(48, 65 * 3)
                self.joint_rot_head = nn.Linear(48, 65 * 4)
                self.cam_trans_head = nn.Linear(48, 3)
                self.contact_head = nn.Linear(48, 2)

            def forward(self, frames: Any) -> tuple[Any, Any, Any, Any]:
                feat = torch.nn.functional.silu(self.frame_enc(frames)).mean(dim=(2, 3))
                seq = torch.nn.functional.silu(self.frame_proj(feat)).unsqueeze(0)
                hid, _ = self.temporal(seq)
                hid = hid.squeeze(0)
                jp = self.joint_pos_head(hid).view(-1, 65, 3)
                rot = torch.nn.functional.normalize(
                    self.joint_rot_head(hid).view(-1, 65, 4), dim=-1, eps=1e-6
                )
                cam_t = self.cam_trans_head(hid)
                contact = torch.sigmoid(self.contact_head(hid))
                return jp, rot, cam_t, contact

        return GvhmrWorldMocapNet()

    if key == "hamer":

        class HamerHandNet(_BaseModule):
            """Dexterous 15-bone bilateral hand pose network."""

            def __init__(self) -> None:
                super().__init__()
                self.frame_enc = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
                self.fc = nn.Linear(16, 32)
                self.left_head = nn.Linear(32, 15 * 3)
                self.right_head = nn.Linear(32, 15 * 3)
                self.conf_head = nn.Linear(32, 2)

            def forward(self, frames: Any) -> tuple[Any, Any, Any]:
                feat = torch.nn.functional.silu(self.frame_enc(frames)).mean(dim=(2, 3))
                h = torch.nn.functional.silu(self.fc(feat))
                lh = self.left_head(h).view(-1, 15, 3)
                rh = self.right_head(h).view(-1, 15, 3)
                conf = torch.sigmoid(self.conf_head(h))
                return lh, rh, conf

        return HamerHandNet()

    if key == "smirk":

        class SmirkFaceNet(_BaseModule):
            """Facial ARKit52 blendshape + jaw + gaze neural encoder."""

            def __init__(self) -> None:
                super().__init__()
                self.frame_enc = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
                self.fc = nn.Linear(16, 32)
                self.arkit_head = nn.Linear(32, 52)
                self.jaw_head = nn.Linear(32, 3)
                self.gaze_head = nn.Linear(32, 6)

            def forward(self, frames: Any) -> tuple[Any, Any, Any]:
                feat = torch.nn.functional.silu(self.frame_enc(frames)).mean(dim=(2, 3))
                h = torch.nn.functional.silu(self.fc(feat))
                arkit = torch.sigmoid(self.arkit_head(h))
                jaw = torch.tanh(self.jaw_head(h)) * 0.35
                gaze = torch.nn.functional.normalize(
                    self.gaze_head(h).view(-1, 2, 3), dim=-1, eps=1e-6
                )
                return arkit, jaw, gaze

        return SmirkFaceNet()

    if key == "multi_hmr":

        class MultiHmrNet(_BaseModule):
            """Multi-person 3D coordinated reconstruction network."""

            def __init__(self) -> None:
                super().__init__()
                self.frame_enc = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
                self.actor_fc = nn.Linear(16 + 4, 32)
                self.joint_head = nn.Linear(32, 65 * 3)
                self.root_head = nn.Linear(32, 3)

            def forward(self, frames: Any, actor_code: Any) -> tuple[Any, Any]:
                feat = torch.nn.functional.silu(self.frame_enc(frames)).mean(dim=(2, 3))
                t = feat.shape[0]
                code_exp = actor_code.unsqueeze(0).expand(t, -1)
                h = torch.nn.functional.silu(self.actor_fc(torch.cat([feat, code_exp], dim=-1)))
                jp = self.joint_head(h).view(t, 65, 3)
                root = self.root_head(h.mean(dim=0))
                return jp, root

        return MultiHmrNet()

    if key == "buddi":

        class BuddiInteractionNet(_BaseModule):
            """Two-person close-interaction refinement MLP."""

            def __init__(self) -> None:
                super().__init__()
                self.fc1 = nn.Linear(6, 32)
                self.fc2 = nn.Linear(32, 32)
                self.out = nn.Linear(32, 3)

            def forward(self, actor_states: Any) -> Any:
                h = torch.nn.functional.silu(self.fc1(actor_states))
                h = torch.nn.functional.silu(self.fc2(h))
                return torch.tanh(self.out(h)) * 0.25

        return BuddiInteractionNet()

    if key == "mv_adapter":

        class MvAdapterTextureNet(_BaseModule):
            """Multi-view consistent PBR texture synthesis network."""

            def __init__(self) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(3, 24, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(24, 24, kernel_size=3, padding=1)
                self.head = nn.Conv2d(24, 8, kernel_size=1)

            def forward(self, frames: Any) -> Any:
                h = torch.nn.functional.silu(self.conv1(frames))
                h = torch.nn.functional.silu(self.conv2(h))
                return self.head(h).mean(dim=0, keepdim=True)

        return MvAdapterTextureNet()

    if key == "decloth":

        class DeclothDecompNet(_BaseModule):
            """Layered garment segmentation + modesty base-layer completion network."""

            def __init__(self) -> None:
                super().__init__()
                self.conv1 = nn.Conv2d(3, 24, kernel_size=3, padding=1)
                self.conv2 = nn.Conv2d(24, 24, kernel_size=3, padding=1)
                self.mask_head = nn.Conv2d(24, 1, kernel_size=1)
                self.underlayer_head = nn.Conv2d(24, 3, kernel_size=1)

            def forward(self, frames: Any) -> tuple[Any, Any]:
                h = torch.nn.functional.silu(self.conv1(frames))
                h = torch.nn.functional.silu(self.conv2(h))
                mask_logits = self.mask_head(h)
                underlayer = torch.sigmoid(self.underlayer_head(h.mean(dim=0, keepdim=True)))
                return mask_logits, underlayer

        return DeclothDecompNet()

    raise KeyError(f"No PyTorch neural architecture registered for service {service_name!r}")


def export_reference_checkpoint(
    service_name: str,
    out_path: Path,
    *,
    seed: int = 42,
) -> Path:
    """Save a deterministic, non-zero strict ``state_dict`` checkpoint for ``service_name``."""
    torch = _require_torch()
    gen = torch.Generator().manual_seed(int(seed))
    model = build_adapter_module(service_name, torch_mod=torch)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if param.ndim >= 2:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.15)
            elif "bias" in name:
                param.copy_(torch.randn(param.shape, generator=gen, dtype=param.dtype) * 0.05)
            else:
                param.fill_(1.0)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), str(out_path))
    return out_path


def validate_strict_state_dict(
    state: dict[str, Any],
    service_name: str,
) -> list[str]:
    """Validate that a checkpoint state_dict contains real non-zero rank>=2 weight matrices.

    Returns a list of error strings (empty if valid). Explicitly rejects scalar-modulation
    stubs (R093-PL-01 / NEG-136-01), NaN/Inf tensors, and all-zero placeholder matrices.
    """
    errors: list[str] = []
    if not isinstance(state, dict) or not state:
        return [f"empty state_dict for {service_name}"]

    weight_matrix_count = 0
    for key, tensor in state.items():
        if not hasattr(tensor, "detach"):
            errors.append(f"non-tensor entry {key!r} ({type(tensor).__name__})")
            continue
        arr = tensor.detach().float().cpu().numpy()
        if not np.all(np.isfinite(arr)):
            errors.append(f"non-finite NaN/Inf values in tensor {key!r}")
            continue
        if key.endswith(".weight") or ".weight_" in key:
            if arr.ndim >= 2 and arr.size >= 4:
                weight_matrix_count += 1
                if float(np.max(np.abs(arr))) <= 1e-12:
                    errors.append(f"all-zero placeholder weight tensor {key!r}")
            elif arr.ndim < 1:
                errors.append(f"scalar stub tensor {key!r} (shape={arr.shape})")
    if weight_matrix_count == 0:
        errors.append(
            f"checkpoint for {service_name} contains zero rank>=2 weight matrices (scalar stub rejected)"
        )
    return errors
