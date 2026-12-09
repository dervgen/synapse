"""Internal I/O, ACEScg alignment, and adapter factory helpers for core JobBundle stages."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np


def _load_png_frames(
    frames_dir: Path,
    num_frames: int,
    *,
    dir_label: str = "frames_dir",
) -> np.ndarray:
    """Load up to *num_frames* sorted ``.png`` RGB images into ``[T, H, W, 3]`` uint8."""
    from synapse.errors import AssetNotFoundError, BackendUnavailableError

    png_paths = sorted(frames_dir.glob("*.png"))[:num_frames]
    frames: list[np.ndarray] = []
    for img_path in png_paths:
        try:
            from PIL import Image

            img = np.array(
                Image.open(img_path).convert("RGB"),
                dtype=np.uint8,
            )
            frames.append(img)
        except ImportError:
            raise BackendUnavailableError(
                "PIL (Pillow) is required for loading frame images but is not installed.",
                agent_fix_hint="Install Pillow: pip install 'Pillow>=9.0'",
            ) from None

    if not frames:
        raise AssetNotFoundError(
            f"No .png frame files found in {dir_label}: {frames_dir}",
            agent_fix_hint=f"Ensure {dir_label} contains .png frame files.",
        )

    return np.stack(frames, axis=0)


def _radiance_frames_to_srgb_u8(
    fgpp_frames: list[Any],
    *,
    strict: bool = True,
) -> np.ndarray:
    """Convert FGPP ``direct_radiance`` frames to sRGB uint8 via ACEScg soft-shoulder tonemap."""
    from synapse.errors import AssetNotFoundError
    from synapse.style.aces_color import (
        acescg_to_linear_srgb,
        linear_srgb_to_acescg,
        linear_to_srgb,
    )

    has_radiance = any(getattr(f, "direct_radiance", None) is not None for f in fgpp_frames)
    if not has_radiance:
        if not strict:
            has_base_color = any(getattr(f, "base_color", None) is not None for f in fgpp_frames)
            if has_base_color:
                srgb_fallback: list[np.ndarray] = []
                for f in fgpp_frames:
                    bc = getattr(f, "base_color", None)
                    if bc is None:
                        bc_arr = np.zeros((f.height, f.width, 3), dtype=np.float64)
                    else:
                        bc_arr = np.clip(np.asarray(bc, dtype=np.float64), 0.0, 1.0)
                    srgb_f = np.clip(linear_to_srgb(bc_arr), 0.0, 1.0)
                    srgb_fallback.append(np.rint(srgb_f * 255.0).astype(np.uint8))
                return np.stack(srgb_fallback, axis=0)

        raise AssetNotFoundError(
            "Cannot derive sRGB frames from FGPP sequence: no frames_dir provided and "
            "FGPP frames contain no direct_radiance channel.",
            agent_fix_hint=(
                "Provide manifest.inputs['frames_dir'] with .png frames or export "
                "DirectRadiance.{R,G,B} channels into fgpp_dir."
            ),
        )

    knee = 0.8
    headroom = 1.0 - knee
    srgb_list: list[np.ndarray] = []
    for f in fgpp_frames:
        rad = getattr(f, "direct_radiance", None)
        if rad is None:
            rad_arr = np.zeros((f.height, f.width, 3), dtype=np.float64)
        else:
            rad_arr = np.asarray(rad, dtype=np.float64)
            rad_arr = np.where(np.isfinite(rad_arr), np.maximum(rad_arr, 0.0), 0.0)

        aces = linear_srgb_to_acescg(rad_arr)
        aces_pos = np.maximum(aces, 0.0)
        shoulder = knee + headroom * np.tanh(np.maximum(aces_pos - knee, 0.0) / headroom)
        aces_mapped = np.where(aces_pos <= knee, aces_pos, shoulder)

        lin_srgb = np.clip(acescg_to_linear_srgb(aces_mapped), 0.0, 1.0)
        srgb_f = np.clip(linear_to_srgb(lin_srgb), 0.0, 1.0)
        srgb_list.append(np.rint(srgb_f * 255.0).astype(np.uint8))

    return np.stack(srgb_list, axis=0)


def _normalize_temporal_mask(
    arr: np.ndarray,
    t_len: int,
    height: int,
    width: int,
    *,
    label: str,
) -> np.ndarray:
    """Normalise a mask array to ``[T, H, W]`` float32 in ``[0, 1]``."""
    from synapse.errors import ContractValidationError

    data = np.asarray(arr, dtype=np.float32)
    if (data.ndim == 4 and data.shape[-1] in (1, 3, 4)) or (
        data.ndim == 3 and data.shape[-1] in (1, 3, 4) and data.shape[:2] == (height, width)
    ):
        data = data[..., 0]

    if data.ndim == 2:
        if data.shape != (height, width):
            raise ContractValidationError(
                f"{label} spatial shape {data.shape} does not match expected {(height, width)}.",
                agent_fix_hint=f"Resize {label} to {(height, width)}.",
            )
        data = np.broadcast_to(data[np.newaxis, :, :], (t_len, height, width)).copy()
    elif data.ndim == 3:
        if data.shape[1:] != (height, width):
            raise ContractValidationError(
                f"{label} spatial shape {data.shape[1:]} does not match expected {(height, width)}.",
                agent_fix_hint=f"Resize {label} frames to {(height, width)}.",
            )
        if data.shape[0] == 0:
            raise ContractValidationError(
                f"{label} contains zero frames.",
                agent_fix_hint=f"Provide at least one frame in {label}.",
            )
        if data.shape[0] >= t_len:
            data = data[:t_len].copy()
        else:
            pad = np.repeat(data[-1:], t_len - data.shape[0], axis=0)
            data = np.concatenate([data, pad], axis=0)
    else:
        raise ContractValidationError(
            f"{label} must be 2D [H, W] or 3D [T, H, W], got shape {data.shape}.",
            agent_fix_hint=f"Save {label} with shape [T, H, W] or [H, W].",
        )

    data = np.where(np.isfinite(data), data, 0.0)
    if data.size > 0 and float(np.max(data)) > 1.0:
        data = data / 255.0
    return np.clip(data, 0.0, 1.0).astype(np.float32)


def _load_mask_sequence(
    path: Path,
    t_len: int,
    height: int,
    width: int,
    *,
    label: str,
) -> np.ndarray:
    """Load a mask sequence from a ``.npy`` file, ``.png`` file, or directory of masks."""
    from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError

    if not path.exists():
        raise AssetNotFoundError(
            f"{label} path does not exist: {path}",
            agent_fix_hint=f"Ensure '{path}' points to an existing mask .npy/.png file or directory.",
        )

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".npy":
            loaded = np.load(path, allow_pickle=False)
            return _normalize_temporal_mask(loaded, t_len, height, width, label=label)
        if suffix in (".png", ".jpg", ".jpeg"):
            try:
                from PIL import Image
            except ImportError:
                raise BackendUnavailableError(
                    "PIL (Pillow) is required for loading image masks but is not installed.",
                    agent_fix_hint="Install Pillow: pip install 'Pillow>=9.0'",
                ) from None
            img = np.array(Image.open(path).convert("L"), dtype=np.float32) / 255.0
            return _normalize_temporal_mask(img, t_len, height, width, label=label)
        raise ContractValidationError(
            f"Unsupported mask file format for {label}: {path.suffix!r}",
            agent_fix_hint="Provide masks as .npy, .png, or a directory of .npy/.png files.",
        )

    if path.is_dir():
        npy_files = sorted(path.glob("*.npy"))[:t_len]
        if npy_files:
            frames = [np.load(f, allow_pickle=False) for f in npy_files]
            if len(frames) == 1 and np.asarray(frames[0]).ndim == 3:
                return _normalize_temporal_mask(frames[0], t_len, height, width, label=label)
            stacked = np.stack([np.asarray(f, dtype=np.float32) for f in frames], axis=0)
            return _normalize_temporal_mask(stacked, t_len, height, width, label=label)

        png_files = sorted(path.glob("*.png"))[:t_len]
        if png_files:
            try:
                from PIL import Image
            except ImportError:
                raise BackendUnavailableError(
                    "PIL (Pillow) is required for loading image masks but is not installed.",
                    agent_fix_hint="Install Pillow: pip install 'Pillow>=9.0'",
                ) from None
            imgs = [
                np.array(Image.open(f).convert("L"), dtype=np.float32) / 255.0 for f in png_files
            ]
            return _normalize_temporal_mask(
                np.stack(imgs, axis=0), t_len, height, width, label=label
            )

        raise AssetNotFoundError(
            f"No .npy or .png mask files found in {label} directory: {path}",
            agent_fix_hint=f"Populate '{path}' with mask .npy or .png files.",
        )

    raise AssetNotFoundError(
        f"{label} path is neither a file nor directory: {path}",
        agent_fix_hint=f"Provide a valid file or directory path for {label}.",
    )


def _load_fgpp_composite_channels(
    fgpp_dir_str: str,
    t_len: int,
    height: int,
    width: int,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Load ``(cryptomatte_ids, motion_vectors, direct_radiance)`` from an FGPP directory."""
    from synapse.errors import AssetNotFoundError, ContractValidationError
    from synapse.fgpp import import_fgpp

    fgpp_path = Path(fgpp_dir_str)
    if not fgpp_path.is_dir():
        raise AssetNotFoundError(
            f"FGPP directory does not exist: {fgpp_path}",
            agent_fix_hint="Ensure manifest.inputs['fgpp_dir'] points to a valid FGPP directory.",
        )

    fgpp_result = import_fgpp(fgpp_dir_str, lazy=False)
    assert not isinstance(fgpp_result, Iterator)
    fgpp_seq = fgpp_result
    if not fgpp_seq.frames:
        raise AssetNotFoundError(
            f"No FGPP frames found in directory: {fgpp_path}",
            agent_fix_hint="Ensure fgpp_dir contains frame_*.exr files alongside metadata.json.",
        )

    seq_frames = list(fgpp_seq.frames[:t_len])
    if len(seq_frames) < t_len:
        seq_frames.extend([seq_frames[-1]] * (t_len - len(seq_frames)))

    cryptomatte_ids: np.ndarray | None = None
    if all(f.cryptomatte_id is not None for f in seq_frames):
        cryptomatte_ids = np.stack(
            [np.asarray(f.cryptomatte_id, dtype=np.uint32) for f in seq_frames],
            axis=0,
        )
        if cryptomatte_ids.shape != (t_len, height, width):
            raise ContractValidationError(
                f"FGPP cryptomatte_id shape {cryptomatte_ids.shape} != expected {(t_len, height, width)}.",
                agent_fix_hint="Ensure FGPP resolution matches rendered_dir and neural_dir.",
            )

    motion_vectors: np.ndarray | None = None
    if all(f.motion_vector is not None for f in seq_frames):
        motion_vectors = np.stack(
            [np.asarray(f.motion_vector, dtype=np.float32) for f in seq_frames],
            axis=0,
        )
        if motion_vectors.shape != (t_len, height, width, 2):
            raise ContractValidationError(
                f"FGPP motion_vector shape {motion_vectors.shape} != expected {(t_len, height, width, 2)}.",
                agent_fix_hint="Ensure FGPP motion vectors match rendered_dir and neural_dir resolution.",
            )

    fgpp_radiance: np.ndarray | None = None
    if all(f.direct_radiance is not None for f in seq_frames):
        fgpp_radiance = np.stack(
            [np.asarray(f.direct_radiance, dtype=np.float32) for f in seq_frames],
            axis=0,
        )

    return cryptomatte_ids, motion_vectors, fgpp_radiance


def _normalize_temporal_aov(
    arr: np.ndarray,
    t_len: int,
    height: int,
    width: int,
    *,
    channels: int | None,
    label: str,
) -> np.ndarray:
    """Broadcast/slice an optical increment AOV array to ``[T, H, W]`` or ``[T, H, W, 3]``."""
    from synapse.errors import ContractValidationError

    data = np.asarray(arr, dtype=np.float32)
    if channels is None:
        if data.ndim == 2:
            if data.shape != (height, width):
                raise ContractValidationError(
                    f"{label} shape {data.shape} != expected {(height, width)}.",
                    agent_fix_hint=f"Match {label} resolution to {(height, width)}.",
                )
            return np.broadcast_to(data[np.newaxis], (t_len, height, width)).copy()
        if data.ndim == 3:
            if data.shape[1:] != (height, width) or data.shape[0] == 0:
                raise ContractValidationError(
                    f"{label} shape {data.shape} != expected [T, {height}, {width}].",
                    agent_fix_hint=f"Match {label} resolution to {(height, width)}.",
                )
            if data.shape[0] >= t_len:
                return data[:t_len].copy()
            pad = np.repeat(data[-1:], t_len - data.shape[0], axis=0)
            return np.concatenate([data, pad], axis=0)
        raise ContractValidationError(
            f"{label} must be [H, W] or [T, H, W], got {data.shape}.",
            agent_fix_hint=f"Export {label} with shape [T, H, W].",
        )

    if data.ndim == 3:
        if data.shape != (height, width, channels):
            raise ContractValidationError(
                f"{label} shape {data.shape} != expected {(height, width, channels)}.",
                agent_fix_hint=f"Match {label} resolution to {(height, width, channels)}.",
            )
        return np.broadcast_to(data[np.newaxis], (t_len, height, width, channels)).copy()
    if data.ndim == 4:
        if data.shape[1:] != (height, width, channels) or data.shape[0] == 0:
            raise ContractValidationError(
                f"{label} shape {data.shape} != expected [T, {height}, {width}, {channels}].",
                agent_fix_hint=f"Match {label} resolution to {(height, width, channels)}.",
            )
        if data.shape[0] >= t_len:
            return data[:t_len].copy()
        pad = np.repeat(data[-1:], t_len - data.shape[0], axis=0)
        return np.concatenate([data, pad], axis=0)
    raise ContractValidationError(
        f"{label} must be [H, W, {channels}] or [T, H, W, {channels}], got {data.shape}.",
        agent_fix_hint=f"Export {label} with shape [T, H, W, {channels}].",
    )


def _read_exr_aov_frame(exr_path: Path) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read optional contact shadow and caustics channels from a single OpenEXR AOV file."""
    from synapse.errors import BackendUnavailableError

    try:
        import Imath
        import OpenEXR
    except ImportError as exc:
        raise BackendUnavailableError(
            f"OpenEXR is required to read EXR Caelum AOV '{exr_path}' but is not installed.",
            agent_fix_hint="Install OpenEXR (`pip install 'synapse[image]'`) or pass .npy/.npz AOVs.",
        ) from exc

    exr_file = OpenEXR.InputFile(str(exr_path))
    try:
        header = exr_file.header()
        dw = header["dataWindow"]
        w = int(dw.max.x - dw.min.x + 1)
        h = int(dw.max.y - dw.min.y + 1)
        channels = set(header["channels"].keys())
        pt_float = Imath.PixelType(Imath.PixelType.FLOAT)

        def _read_ch(name: str) -> np.ndarray:
            raw = exr_file.channel(name, pt_float)
            return np.frombuffer(raw, dtype=np.float32).reshape((h, w)).copy()

        shadow: np.ndarray | None = None
        for cand in ("ContactShadow.A", "ContactShadow", "Shadow.R", "Shadow", "Y"):
            if cand in channels:
                shadow = _read_ch(cand)
                break

        caustics: np.ndarray | None = None
        for triplet in (
            ("Caustics.R", "Caustics.G", "Caustics.B"),
            ("R", "G", "B"),
        ):
            if all(ch in channels for ch in triplet):
                caustics = np.stack([_read_ch(ch) for ch in triplet], axis=-1)
                break
        return shadow, caustics
    finally:
        exr_file.close()


def _load_caelum_aov(
    path: Path,
    t_len: int,
    height: int,
    width: int,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Load optical increment AOVs (``contact_shadow_map``, ``caustics_map``) from file or dir."""
    from synapse.errors import AssetNotFoundError, ContractValidationError

    if not path.exists():
        raise AssetNotFoundError(
            f"Caelum AOV path does not exist: {path}",
            agent_fix_hint=f"Ensure '{path}' points to an existing .npz/.npy/.exr AOV file or directory.",
        )

    shadow: np.ndarray | None = None
    caustics: np.ndarray | None = None

    if path.is_file():
        suffix = path.suffix.lower()
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as data:
                keys = set(data.files)
                for s_key in ("contact_shadow_map", "contact_shadow", "shadow"):
                    if s_key in keys:
                        shadow = _normalize_temporal_aov(
                            data[s_key],
                            t_len,
                            height,
                            width,
                            channels=None,
                            label=f"caelum_aov[{s_key}]",
                        )
                        break
                for c_key in ("caustics_map", "caustics"):
                    if c_key in keys:
                        caustics = _normalize_temporal_aov(
                            data[c_key],
                            t_len,
                            height,
                            width,
                            channels=3,
                            label=f"caelum_aov[{c_key}]",
                        )
                        break
            if shadow is None and caustics is None:
                raise ContractValidationError(
                    f"Caelum AOV archive '{path}' contains neither shadow nor caustics arrays.",
                    agent_fix_hint=(
                        "Include 'contact_shadow_map'/'contact_shadow' and/or 'caustics_map'/'caustics'."
                    ),
                )
            return shadow, caustics

        if suffix == ".npy":
            arr = np.load(path, allow_pickle=False)
            if arr.ndim == 4 or (arr.ndim == 3 and arr.shape == (height, width, 3)):
                caustics = _normalize_temporal_aov(
                    arr, t_len, height, width, channels=3, label="caelum_aov"
                )
            else:
                shadow = _normalize_temporal_aov(
                    arr, t_len, height, width, channels=None, label="caelum_aov"
                )
            return shadow, caustics

        if suffix == ".exr":
            s_frame, c_frame = _read_exr_aov_frame(path)
            if s_frame is not None:
                shadow = _normalize_temporal_aov(
                    s_frame, t_len, height, width, channels=None, label="caelum_aov.shadow"
                )
            if c_frame is not None:
                caustics = _normalize_temporal_aov(
                    c_frame, t_len, height, width, channels=3, label="caelum_aov.caustics"
                )
            return shadow, caustics

        raise ContractValidationError(
            f"Unsupported Caelum AOV file format: {path.suffix!r}",
            agent_fix_hint="Provide caelum_aov as .npz, .npy, .exr, or a directory.",
        )

    if path.is_dir():
        for name in ("contact_shadow_map.npy", "contact_shadow.npy", "shadow.npy"):
            cand = path / name
            if cand.is_file():
                shadow = _normalize_temporal_aov(
                    np.load(cand, allow_pickle=False),
                    t_len,
                    height,
                    width,
                    channels=None,
                    label=f"caelum_aov/{name}",
                )
                break
        for name in ("caustics_map.npy", "caustics.npy"):
            cand = path / name
            if cand.is_file():
                caustics = _normalize_temporal_aov(
                    np.load(cand, allow_pickle=False),
                    t_len,
                    height,
                    width,
                    channels=3,
                    label=f"caelum_aov/{name}",
                )
                break
        if shadow is not None or caustics is not None:
            return shadow, caustics

        exr_files = sorted(path.glob("*.exr"))[:t_len]
        if exr_files:
            s_frames: list[np.ndarray] = []
            c_frames: list[np.ndarray] = []
            for exr_p in exr_files:
                sf, cf = _read_exr_aov_frame(exr_p)
                if sf is not None:
                    s_frames.append(sf)
                if cf is not None:
                    c_frames.append(cf)
            if s_frames:
                shadow = _normalize_temporal_aov(
                    np.stack(s_frames, axis=0),
                    t_len,
                    height,
                    width,
                    channels=None,
                    label="caelum_aov.shadow",
                )
            if c_frames:
                caustics = _normalize_temporal_aov(
                    np.stack(c_frames, axis=0),
                    t_len,
                    height,
                    width,
                    channels=3,
                    label="caelum_aov.caustics",
                )
            if shadow is not None or caustics is not None:
                return shadow, caustics

        raise AssetNotFoundError(
            f"No recognized Caelum AOV files found in directory: {path}",
            agent_fix_hint="Provide contact_shadow.npy, caustics.npy, or .exr files in caelum_aov dir.",
        )

    raise AssetNotFoundError(
        f"Invalid Caelum AOV path: {path}",
        agent_fix_hint="Provide a valid .npz/.npy/.exr file or directory.",
    )


def _load_style_profile(path: Path) -> dict[str, float]:
    """Load exposure/color-temperature parameters from a StyleProfile YAML or JSON file."""
    from synapse.errors import AssetNotFoundError, BackendUnavailableError, ContractValidationError

    if not path.is_file():
        raise AssetNotFoundError(
            f"Style profile file does not exist: {path}",
            agent_fix_hint=f"Ensure '{path}' points to a valid StyleProfile YAML or JSON file.",
        )

    raw_text = path.read_text(encoding="utf-8")
    parsed: Any
    if path.suffix.lower() == ".json":
        try:
            parsed = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ContractValidationError(
                f"Invalid JSON in style_profile '{path}': {exc}",
                agent_fix_hint="Fix JSON syntax in the style_profile file.",
            ) from exc
    else:
        try:
            import yaml

            parsed = yaml.safe_load(raw_text)
        except ImportError as exc:
            try:
                parsed = json.loads(raw_text)
            except json.JSONDecodeError:
                raise BackendUnavailableError(
                    f"PyYAML is required to load '{path}': {exc}",
                    agent_fix_hint="Install PyYAML (`pip install pyyaml`) or pass a .json style profile.",
                ) from exc
        except Exception as exc:
            raise ContractValidationError(
                f"Failed to parse style_profile YAML '{path}': {exc}",
                agent_fix_hint="Provide a valid StyleProfile v2.0.0 YAML/JSON file.",
            ) from exc

    if not isinstance(parsed, dict):
        raise ContractValidationError(
            f"Invalid style_profile root in '{path}': expected mapping, got {type(parsed).__name__}.",
            agent_fix_hint="Ensure style_profile contains a JSON/YAML object.",
        )

    post = parsed.get("post_process_config")
    cfg_src = post if isinstance(post, dict) else parsed

    return {
        "exposure_ev": float(cfg_src.get("exposure_ev", 0.0)),
        "color_temp_kelvin": float(cfg_src.get("color_temp_kelvin", 6500.0)),
        "tint": float(cfg_src.get("tint", 0.0)),
        "contrast": float(cfg_src.get("contrast", 1.0)),
        "saturation": float(cfg_src.get("saturation", 1.0)),
    }


def _cct_to_linear_srgb_white(kelvin: float) -> np.ndarray:
    """Compute linear sRGB white-point chromaticity vector for a Planckian CCT in Kelvin."""
    from synapse.style.aces_color import _M_XYZ_TO_SRGB

    t = float(np.clip(kelvin, 1667.0, 25000.0))
    if t <= 4000.0:
        x = -0.2661239e9 / (t**3) - 0.2343589e6 / (t**2) + 0.8776956e3 / t + 0.179910
    else:
        x = -3.0258469e9 / (t**3) + 2.1070379e6 / (t**2) + 0.2226347e3 / t + 0.240390

    if t <= 2222.0:
        y = -1.1063814 * (x**3) - 1.34811020 * (x**2) + 2.18555832 * x - 0.20219683
    elif t <= 4000.0:
        y = -0.9549476 * (x**3) - 1.37418593 * (x**2) + 2.09137015 * x - 0.16748867
    else:
        y = 3.0817580 * (x**3) - 5.87338670 * (x**2) + 3.75112997 * x - 0.37001483

    y_safe = max(float(y), 1e-6)
    xyz = np.array([x / y_safe, 1.0, max(1.0 - x - y_safe, 0.0) / y_safe], dtype=np.float64)
    rgb = np.maximum(xyz @ _M_XYZ_TO_SRGB.T, 1e-4)
    return np.asarray(rgb, dtype=np.float64)


def _align_frames_to_style_profile(
    frames_u8: np.ndarray,
    style_cfg: dict[str, float],
) -> np.ndarray:
    """Apply ACEScg exposure and color-temperature white-balance alignment from StyleProfile."""
    from synapse.style.aces_color import (
        acescg_to_linear_srgb,
        linear_srgb_to_acescg,
        linear_to_srgb,
        srgb_to_linear,
    )

    exposure_ev = float(np.clip(style_cfg.get("exposure_ev", 0.0), -10.0, 10.0))
    kelvin = float(np.clip(style_cfg.get("color_temp_kelvin", 6500.0), 1667.0, 25000.0))
    tint = float(np.clip(style_cfg.get("tint", 0.0), -100.0, 100.0))

    if abs(exposure_ev) < 1e-6 and abs(kelvin - 6500.0) < 1e-3 and abs(tint) < 1e-6:
        return frames_u8

    target_white_rgb = _cct_to_linear_srgb_white(kelvin)
    ref_white_rgb = _cct_to_linear_srgb_white(6500.0)
    wb_rgb_gains = target_white_rgb / np.maximum(ref_white_rgb, 1e-6)
    if abs(tint) >= 1e-6:
        wb_rgb_gains[1] *= float(2.0 ** (-tint / 200.0))

    wb_ap1 = np.maximum(linear_srgb_to_acescg(wb_rgb_gains), 1e-4)
    ref_ap1 = np.maximum(linear_srgb_to_acescg(np.ones(3, dtype=np.float64)), 1e-4)
    ap1_gains = (wb_ap1 / ref_ap1) * (2.0**exposure_ev)

    frames_f = frames_u8.astype(np.float64) / 255.0
    lin = srgb_to_linear(frames_f)
    aces = linear_srgb_to_acescg(lin)
    aligned_aces = aces * ap1_gains.reshape(1, 1, 1, 3)

    aligned_lin = np.clip(acescg_to_linear_srgb(aligned_aces), 0.0, 1.0)
    aligned_srgb = np.clip(linear_to_srgb(aligned_lin), 0.0, 1.0)
    return np.asarray(np.rint(aligned_srgb * 255.0), dtype=np.uint8)


def _build_neural_adapter(
    adapter_name: str,
    params: dict[str, Any],
    *,
    traceparent: str | None = None,
) -> Any:
    """Instantiate a real or mock video adapter according to ``manifest.params``."""
    from synapse.adapters import (
        DiffusersWanBackend,
        FoundaryHttpTransport,
        MockVideoAdapter,
        VaceAdapter,
        WanAdapter,
        create_adapter,
    )
    from synapse.adapters.vace import DiffusersVaceBackend, FoundaryVaceBackend

    key = adapter_name.strip().lower()
    if key == "mock":
        return MockVideoAdapter()

    serving_url = str(params.get("serving_url") or params.get("endpoint_url") or "").strip()
    model_path = str(params.get("model_path") or params.get("wan_model_path") or "").strip()
    timeout_s = float(params.get("timeout_s", 120.0))
    allow_loopback = bool(params.get("allow_loopback", True))
    enable_cpu_offload = bool(params.get("enable_cpu_offload", False))

    if key in ("wan", "wan2.1"):
        if serving_url:
            transport = FoundaryHttpTransport(
                endpoint_url=serving_url,
                timeout_s=timeout_s,
                traceparent=traceparent,
                allow_loopback=allow_loopback,
            )
            return WanAdapter(backend=transport)
        if model_path:
            wan_backend = DiffusersWanBackend(
                model_id_or_path=model_path,
                enable_cpu_offload=enable_cpu_offload,
                control_weights_path=params.get("control_weights_path"),
                allow_untrained_control=bool(params.get("allow_untrained_control", False)),
            )
            return WanAdapter(backend=wan_backend)
        return create_adapter("wan2.1")

    if key == "vace":
        task_mode = params.get("task_mode", params.get("mode", "r2v"))
        condition_mode = params.get("condition_mode", "vcu_unified")
        if serving_url:
            vace_http = FoundaryVaceBackend(
                endpoint_url=serving_url,
                timeout_s=timeout_s,
                traceparent=traceparent,
                allow_loopback=allow_loopback,
            )
            return VaceAdapter(
                backend=vace_http,
                task_mode=task_mode,
                condition_mode=condition_mode,
            )
        if model_path:
            vace_diffusers = DiffusersVaceBackend(
                model_path=model_path,
                enable_cpu_offload=enable_cpu_offload,
            )
            return VaceAdapter(
                backend=vace_diffusers,
                task_mode=task_mode,
                condition_mode=condition_mode,
            )
        return create_adapter(
            "vace",
            task_mode=task_mode,
            condition_mode=condition_mode,
        )

    return create_adapter(adapter_name)
