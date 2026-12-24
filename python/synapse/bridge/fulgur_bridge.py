"""Tier-0 lazy bridge to optional upstream ``fulgur`` real-time RHI / RenderGraph.

All imports of ``fulgur`` are strictly deferred until runtime use so cold
``import synapse`` never pulls GPU shared libraries. Explicitly fails closed
(exit 30 :class:`~synapse.errors.BackendUnavailableError`) whenever
``Backend.NULL`` is supplied or resolved.
"""

from __future__ import annotations

import contextlib
import importlib
from pathlib import Path
from typing import Any, Literal, TypedDict

import numpy as np

from synapse.errors import BackendUnavailableError, ContractValidationError

__all__ = [
    "FulgurHeadlessAovProvider",
    "compile_stage_for_fulgur_preview",
    "has_fulgur",
    "render_gaussian_splats",
    "render_multiview_pbr_aovs_via_fulgur",
    "show_program_via_fulgur",
    "verify_ground_contact_and_equilibrium_via_fulgur",
]

_NULL_BACKEND_INT = 3


def has_fulgur() -> bool:
    """Return ``True`` iff the upstream ``fulgur`` Python package is importable."""
    try:
        importlib.import_module("fulgur")
        return True
    except Exception:
        return False


def _is_null_backend(backend: Any) -> bool:
    """Return ``True`` if *backend* represents ``fulgur.types.Backend.NULL``."""
    if backend is None:
        return False
    name = getattr(backend, "name", None)
    if isinstance(name, str) and name.upper() == "NULL":
        return True
    if isinstance(backend, bool):
        return False
    if isinstance(backend, int):
        return int(backend) == _NULL_BACKEND_INT
    if isinstance(backend, str):
        norm = backend.strip().lower()
        return norm in {"null", "backend.null", "3"}
    val = getattr(backend, "value", None)
    if isinstance(val, int) and not isinstance(val, bool):
        return int(val) == _NULL_BACKEND_INT
    return False


def _resolve_device_backend(device: Any) -> Any:
    for attr in ("backend", "backend_type"):
        if hasattr(device, attr):
            val = getattr(device, attr)
            return val() if callable(val) else val
    config = getattr(device, "config", None)
    if config is not None and hasattr(config, "backend"):
        return config.backend
    return None


class FulgurHeadlessAovProvider:
    """Fail-closed wrapper around ``fulgur`` headless GPU Device & RenderGraph readback."""

    def __init__(
        self,
        *,
        backend: Any = None,
        device: Any = None,
        render_graph: Any = None,
        width: int = 256,
        height: int = 256,
        lazy: bool = False,
    ) -> None:
        if _is_null_backend(backend):
            raise BackendUnavailableError(
                "FulgurHeadlessAovProvider rejects Backend.NULL; offscreen AOV capture requires "
                "a non-NULL hardware or Lavapipe GPU backend.",
                agent_fix_hint=(
                    "Select Backend.VULKAN (or Lavapipe ICD), Backend.D3D12, or Backend.METAL."
                ),
            )
        if device is not None and _is_null_backend(_resolve_device_backend(device)):
            raise BackendUnavailableError(
                "Supplied fulgur Device uses Backend.NULL, which is forbidden for headless AOV export.",
                agent_fix_hint="Construct fulgur.Device with a non-NULL GPU/Lavapipe backend.",
            )

        self.width = int(width)
        self.height = int(height)
        self._requested_backend = backend
        self._device = device
        self._render_graph = render_graph
        self._owns_device = False

        if not lazy and self._device is None:
            self.connect()

    def connect(self) -> None:
        """Create or validate the underlying non-NULL ``fulgur.Device``."""
        if self._device is not None:
            if _is_null_backend(_resolve_device_backend(self._device)):
                raise BackendUnavailableError(
                    "Resolved fulgur Device uses Backend.NULL (forbidden).",
                    agent_fix_hint="Provide a non-NULL fulgur Device (Vulkan/Lavapipe/D3D12/Metal).",
                )
            return

        try:
            fulgur_mod = importlib.import_module("fulgur")
            types_mod = importlib.import_module("fulgur.types")
        except Exception as exc:
            raise BackendUnavailableError(
                f"Upstream 'fulgur' Python bindings are unavailable: {exc}",
                agent_fix_hint="Build/install fulgur Python bindings before running Track-B export.",
            ) from exc

        backend_cls = getattr(types_mod, "Backend", None)
        dev_cls = getattr(fulgur_mod, "Device", None)
        if dev_cls is None:
            raise BackendUnavailableError(
                "Imported 'fulgur' module does not expose Device.",
                agent_fix_hint="Ensure fulgur bindings match C-ABI v0.x/Horizon 15.",
            )

        chosen_backend = self._requested_backend
        if isinstance(chosen_backend, str) and backend_cls is not None:
            key = chosen_backend.strip().upper().removeprefix("BACKEND.")
            if hasattr(backend_cls, key):
                chosen_backend = getattr(backend_cls, key)
        if chosen_backend is None and backend_cls is not None:
            chosen_backend = getattr(backend_cls, "VULKAN", None)
        if _is_null_backend(chosen_backend):
            raise BackendUnavailableError(
                "FulgurHeadlessAovProvider rejects Backend.NULL.",
                agent_fix_hint="Use Vulkan, D3D12, or Metal backend.",
            )

        preflight = getattr(fulgur_mod, "preflight_check", None)
        if callable(preflight) and chosen_backend is not None:
            preflight(preferred_backend=chosen_backend)

        try:
            if chosen_backend is not None:
                dev = dev_cls(
                    preferred_backend=chosen_backend,
                    allow_software_adapter=False,
                )
            else:
                dev = dev_cls(allow_software_adapter=False)
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to initialize headless fulgur GPU Device: {exc}",
                agent_fix_hint=(
                    "Ensure a Vulkan/Lavapipe, D3D12, or Metal GPU driver is available."
                ),
            ) from exc

        if _is_null_backend(_resolve_device_backend(dev)):
            raise BackendUnavailableError(
                "Headless fulgur Device resolved to Backend.NULL, refusing silent fallback.",
                agent_fix_hint="Configure VK_ICD_FILENAMES for Lavapipe or a hardware GPU driver.",
            )

        self._device = dev
        self._owns_device = True

    def attach_render_graph(self, render_graph: Any) -> None:
        """Bind an active compiled ``fulgur.RenderGraph`` instance for readback."""
        self._render_graph = render_graph

    def _require_rg_and_device(self) -> tuple[Any, Any]:
        self.connect()
        if self._render_graph is None:
            raise BackendUnavailableError(
                "No compiled fulgur.RenderGraph attached to FulgurHeadlessAovProvider.",
                agent_fix_hint="Pass render_graph=... or call attach_render_graph(rg) first.",
            )
        return self._render_graph, self._device

    def readback_aov(self, aov_kind: int | str) -> np.ndarray:
        """Read back an AOV channel from the bound ``fulgur.RenderGraph``."""
        rg, dev = self._require_rg_and_device()
        kind_arg: Any = aov_kind
        if isinstance(aov_kind, str):
            norm = aov_kind.strip().upper()
            try:
                types_mod = importlib.import_module("fulgur.types")
                aov_enum = getattr(types_mod, "AovKind", None)
                if aov_enum is not None and hasattr(aov_enum, norm):
                    kind_arg = getattr(aov_enum, norm)
            except Exception:
                pass
        try:
            raw = rg.readback_aov_ex(kind_arg, dev)
        except TypeError:
            raw = rg.readback_aov_ex(kind_arg, dev, self.width, self.height)
        return np.asarray(raw)

    def readback_pin(self, pin_name: str, *, as_float: bool = True) -> np.ndarray:
        """Read back a named RenderGraph output pin."""
        rg, dev = self._require_rg_and_device()
        fn = rg.readback_pin_float if as_float else rg.readback_pin
        try:
            raw = fn(pin_name, dev)
        except TypeError:
            raw = fn(pin_name, dev, self.width, self.height)
        return np.asarray(raw)

    def readback_cryptomatte_r32u(self, pin_name: str = "Picking.entity_id") -> np.ndarray:
        """Read back a lossless ``R32_UINT`` Cryptomatte ID pin without float32 quantization."""
        rg, dev = self._require_rg_and_device()
        r32u_fn = getattr(rg, "readback_pin_r32u", None)
        if callable(r32u_fn):
            return np.asarray(r32u_fn(pin_name, dev), dtype=np.uint32)
        raise BackendUnavailableError(
            "Attached fulgur RenderGraph lacks readback_pin_r32u (C-ABI PR-RU07a required).",
            agent_fix_hint="Rebuild libfulgur_c.so / fulgur Python bindings from latest main.",
        )

    def export_fgpp_frame(
        self,
        camera_params: Any,
        output_exr_path: str | Path,
        *,
        pin_overrides: Any = None,
    ) -> Path:
        """Export a single 15-channel ``fgpp.v1.0`` OpenEXR frame via ``RenderGraph.export_fgpp_frame``."""
        rg, dev = self._require_rg_and_device()
        export_fn = getattr(rg, "export_fgpp_frame", None)
        if not callable(export_fn):
            raise BackendUnavailableError(
                "Attached fulgur RenderGraph lacks export_fgpp_frame (C-ABI PR-RU07a required).",
                agent_fix_hint="Rebuild libfulgur_c.so / fulgur Python bindings from latest main.",
            )
        return Path(
            export_fn(
                camera_params,
                str(output_exr_path),
                device=dev,
                pin_overrides=pin_overrides,
            )
        )

    def close(self) -> None:
        """Release owned device resources if initialized."""
        if self._owns_device and self._device is not None:
            destroy = getattr(self._device, "destroy", None) or getattr(self._device, "close", None)
            if callable(destroy):
                destroy()
        self._device = None
        self._owns_device = False

    def __enter__(self) -> FulgurHeadlessAovProvider:
        self.connect()
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def render_gaussian_splats(
    packed_points: np.ndarray,
    point_count: int,
    *,
    width: int = 48,
    height: int = 48,
    sh_degree: int = 3,
    camera_position: tuple[float, float, float] = (0.0, 0.0, 3.0),
    camera_rotation_xyzw: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
    fov_deg: float = 50.0,
    device: Any = None,
    backend: Any = None,
) -> np.ndarray:
    """Render external 256B-packed ``GaussianSplatPoint`` records via ``fulgur.GaussianSplatPass``.

    Fails closed with :class:`~synapse.errors.BackendUnavailableError` (exit 30)
    whenever ``fulgur`` or a non-NULL GPU/Lavapipe backend is unavailable.
    """
    packed = np.ascontiguousarray(packed_points, dtype=np.uint8)
    if point_count <= 0:
        return np.zeros((height, width, 3), dtype=np.float32)

    with FulgurHeadlessAovProvider(
        backend=backend,
        device=device,
        width=width,
        height=height,
    ) as prov:
        dev = prov._device
        try:
            from fulgur import RenderGraph
            from fulgur.buffer import Buffer
            from fulgur.scene import GpuScene
            from fulgur.types import BufferDesc, BufferUsage, MemoryUsage
        except Exception as exc:
            raise BackendUnavailableError(
                f"Upstream 'fulgur' bindings incomplete for 3DGS GPU preview: {exc}",
                agent_fix_hint="Ensure fulgur bindings match Horizon 15 PR-RU08a.",
            ) from exc

        ssbo: Any = None
        gpu_scene: Any = None
        graph: Any = None
        try:
            ssbo = Buffer(
                dev,
                BufferDesc(
                    size=max(256, int(packed.nbytes)),
                    usage=BufferUsage.STORAGE | BufferUsage.TRANSFER_DST,
                    memory_usage=MemoryUsage.CPU_TO_GPU,
                    debug_name="Synapse3DGSExternalSSBO",
                ),
            )
            ssbo.write(packed)

            # Aligned with aether::asset_ir::kSceneIRVersion (2) / kSceneIRMinorVersion (<=7)
            scene_ir = {
                "schemaVersion": 2,
                "schemaMinorVersion": 0,
                "name": "synapse_3dgs_preview",
                "cameraTracks": [
                    {
                        "name": "preview_cam",
                        "cameraIndex": -1,
                        "keyframes": [
                            {
                                "timeSec": 0.0,
                                "position": [float(x) for x in camera_position],
                                "rotationXYZW": [float(q) for q in camera_rotation_xyzw],
                                "fovDeg": float(fov_deg),
                            }
                        ],
                        "fps": 24.0,
                        "heroTimeSec": 0.0,
                    }
                ],
                "activeCameraTrack": 0,
            }
            gpu_scene = GpuScene.from_scene_ir(scene_ir, dev, auto_upload_gpu=True)
            graph = RenderGraph(enable_contract_audit=False)
            graph.add_pass(
                "Splat",
                "GaussianSplatPass",
                {
                    "point_count": int(point_count),
                    "sh_degree": int(sh_degree),
                    "depth_sort": True,
                    "antialiased": True,
                },
            )
            graph.mark_output("Splat.splat_color")
            graph.bind_external_gaussians("Splat", ssbo, int(point_count))
            graph.compile(dev)
            graph.execute(scene=gpu_scene, device=dev, width=width, height=height)
            prov.attach_render_graph(graph)
            rgba = prov.readback_pin("Splat.splat_color", as_float=True)
            return np.clip(np.asarray(rgba[..., :3], dtype=np.float32), 0.0, 1.0)
        finally:
            if graph is not None:
                if hasattr(graph, "bind_external_gaussians"):
                    with contextlib.suppress(Exception):
                        graph.bind_external_gaussians("Splat", None, 0)
                if hasattr(graph, "destroy"):
                    graph.destroy()
            if ssbo is not None and hasattr(ssbo, "destroy"):
                ssbo.destroy()
            if gpu_scene is not None and hasattr(gpu_scene, "destroy"):
                gpu_scene.destroy()


def render_multiview_pbr_aovs_via_fulgur(
    scene: Any,
    cameras: list[dict[str, Any]],
    *,
    width: int = 256,
    height: int = 256,
    device: Any = None,
    backend: Any = None,
    enable_ibl: bool = True,
) -> list[dict[str, Any]]:
    """Render batch multi-view PBR AOV frames via ``fulgur.headless.render_multiview_pbr_aovs``.

    Enforces ``NEG-239-05`` / ``NEG-239-10``: refuses ``Backend.NULL`` fail-closed with
    :class:`~synapse.errors.BackendUnavailableError` (Exit 30) and stamps each frame
    ``"renderer_provenance": "fulgur_headless_pbr"`` for downstream perceptual critics.
    """
    if not cameras:
        return []
    with FulgurHeadlessAovProvider(
        backend=backend,
        device=device,
        width=width,
        height=height,
    ) as prov:
        dev = prov._device
        try:
            headless_mod = importlib.import_module("fulgur.headless")
            cam_cls = getattr(headless_mod, "MultiviewCameraSpec", None)
            render_fn = getattr(headless_mod, "render_multiview_pbr_aovs", None)
        except Exception as exc:
            raise BackendUnavailableError(
                f"Upstream 'fulgur.headless' multi-view PBR bindings unavailable: {exc}",
                agent_fix_hint="Install fulgur>=1.20.3 (PLAN-0239 Wave R).",
            ) from exc
        if cam_cls is None or not callable(render_fn):
            raise BackendUnavailableError(
                "fulgur.headless is missing MultiviewCameraSpec / render_multiview_pbr_aovs.",
                agent_fix_hint="Upgrade fulgur Python bindings to >=1.20.3 (PLAN-0239 Wave R).",
            )
        _ = enable_ibl
        specs = []
        for idx, c in enumerate(cameras):
            pos_raw = c.get("position", c.get("eye", (0.0, 0.0, 2.5)))
            yfov = (
                float(c["yfov_rad"])
                if "yfov_rad" in c
                else float(np.deg2rad(float(c.get("fov_y_deg", 45.0))))
            )
            specs.append(
                cam_cls(
                    view_id=str(c.get("view_id", f"view_{idx}")),
                    position=tuple(float(v) for v in pos_raw),
                    target=tuple(float(v) for v in c.get("target", (0.0, 0.0, 0.0))),
                    up=tuple(float(v) for v in c.get("up", (0.0, 1.0, 0.0))),
                    yfov_rad=yfov,
                    znear=float(c.get("znear", c.get("z_near", 0.05))),
                    zfar=float(c.get("zfar", c.get("z_far", 50.0))),
                )
            )
        frames = render_fn(
            dev,
            scene,
            specs,
            width=int(width),
            height=int(height),
        )
        out: list[dict[str, Any]] = []
        for fr in frames:
            fw, fh = int(fr.width), int(fr.height)
            ldr_rgba = (
                np.frombuffer(fr.ldr_rgba8, dtype=np.uint8).reshape((fh, fw, 4)).astype(np.float32)
                / 255.0
            )
            aovs = getattr(fr, "aovs_rgba32f", None) or {}
            aov_by_name: dict[str, np.ndarray] = {}
            for kind_key, mv in aovs.items():
                k_name = getattr(kind_key, "name", str(kind_key)).upper()
                arr = np.frombuffer(mv, dtype=np.float32).reshape((fh, fw, 4)).copy()
                aov_by_name[k_name] = arr
            depth_arr = aov_by_name.get("STAGE1_LINEAR_DEPTH")
            normal_arr = aov_by_name.get("STAGE3_SHADING_NORMAL")
            albedo_orm = aov_by_name.get("STAGE4_ALBEDO_ORM")
            out.append(
                {
                    "view_id": str(fr.view_id),
                    "width": fw,
                    "height": fh,
                    "beauty_rgba": ldr_rgba,
                    "world_normal_xyz": (
                        normal_arr[..., :3]
                        if normal_arr is not None
                        else np.zeros((fh, fw, 3), dtype=np.float32)
                    ),
                    "linear_depth_m": (
                        depth_arr[..., 0]
                        if depth_arr is not None
                        else np.zeros((fh, fw), dtype=np.float32)
                    ),
                    "albedo_rgb": (
                        albedo_orm[..., :3] if albedo_orm is not None else ldr_rgba[..., :3].copy()
                    ),
                    "roughness_metallic": (
                        albedo_orm[..., 2:4]
                        if albedo_orm is not None
                        else np.zeros((fh, fw, 2), dtype=np.float32)
                    ),
                    "aovs_rgba32f": aov_by_name,
                    "renderer_provenance": "fulgur_headless_pbr",
                }
            )
        return out


def verify_ground_contact_and_equilibrium_via_fulgur(
    positions_xyz: np.ndarray,
    triangle_indices: np.ndarray | None = None,
    *,
    pinned_vertices: list[int] | None = None,
    ground_y_m: float = 0.0,
    max_ground_clearance_m: float = 0.02,
    max_penetration_m: float = 0.005,
    max_residual_disp_m: float = 0.015,
    solver_iterations: int = 12,
) -> dict[str, Any]:
    """Verify ground contact & sparse CSR VBD static equilibrium via ``fulgur.physics_verify``.

    Replaces dense 22.9 GB FEM equilibrium checks and catches 1 m floating poses fail-closed
    (``NEG-239-05`` / ``G239-10``).
    """
    try:
        phys_mod = importlib.import_module("fulgur.physics_verify")
        cfg_cls = getattr(phys_mod, "KinematicEquilibriumConfig", None)
        verify_fn = getattr(phys_mod, "verify_kinematic_ground_contact_and_equilibrium", None)
    except Exception as exc:
        raise BackendUnavailableError(
            f"Upstream 'fulgur.physics_verify' bindings unavailable: {exc}",
            agent_fix_hint="Install fulgur>=1.20.3 with libfulgur_c (PLAN-0239 Wave R).",
        ) from exc
    if cfg_cls is None or not callable(verify_fn):
        raise BackendUnavailableError(
            "fulgur.physics_verify lacks verify_kinematic_ground_contact_and_equilibrium.",
            agent_fix_hint="Upgrade fulgur Python bindings to >=1.20.3 (PLAN-0239 Wave R).",
        )
    cfg = cfg_cls(
        ground_plane_y_m=float(ground_y_m),
        max_ground_clearance_m=float(max_ground_clearance_m),
        max_ground_penetration_m=float(max_penetration_m),
        relaxation_steps=int(solver_iterations),
        max_mean_displacement_m=float(max_residual_disp_m),
    )
    pos_2d = np.ascontiguousarray(positions_xyz, dtype=np.float32)
    pos_flat = pos_2d.ravel().tolist()
    tris_flat = (
        np.ascontiguousarray(triangle_indices, dtype=np.uint32).ravel().tolist()
        if triangle_indices is not None
        else None
    )
    rep = verify_fn(pos_flat, tris_flat, pinned_vertices=pinned_vertices, config=cfg)
    signed_off = float(rep.signed_ground_offset_m)
    return {
        "passed": bool(rep.passed),
        "is_floating": bool(rep.floating_violation),
        "has_ground_penetration": bool(rep.penetration_violation),
        "floating_violation": bool(rep.floating_violation),
        "penetration_violation": bool(rep.penetration_violation),
        "min_vertex_y_m": float(rep.min_vertex_y_m),
        "signed_ground_offset_m": signed_off,
        "min_height_above_ground_m": max(0.0, signed_off),
        "max_penetration_depth_m": max(0.0, -signed_off),
        "mean_relaxation_disp_m": float(rep.mean_relaxation_disp_m),
        "max_relaxation_disp_m": float(rep.max_relaxation_disp_m),
        "equilibrium_max_disp_m": float(rep.max_relaxation_disp_m),
        "equilibrium_mean_disp_m": float(rep.mean_relaxation_disp_m),
        "equilibrium_score": float(rep.equilibrium_score),
        "self_intersection_count": int(rep.self_intersection_count),
    }


class FulgurPreviewTelemetry(TypedDict):
    """Structured telemetry returned by :func:`show_program_via_fulgur`."""

    frames_executed: int
    python_callback_invocations: int
    mean_frame_ms: float
    p99_frame_ms: float
    manifest_sha256: str
    renderer_provenance: Literal["fulgur_app_show_rfc0160"]


_VALID_HUD_MODES = frozenset({"none", "minimal", "showcase"})


def compile_stage_for_fulgur_preview(
    scene_or_program: Any,
    *,
    fps: float | None = None,
    duration_sec: float | None = None,
) -> Any:
    """Compile a declarative ``aether.scene.Stage`` / ``Scene`` / ASIR bytes into ``CompiledSceneProgram``.

    Lazy-imports ``aether.scene`` so cold ``import synapse`` stays free of native bindings.
    Tampered ``CompiledSceneProgram`` ASIR bytes fail closed (never silently recompiled).
    """
    try:
        scene_mod = importlib.import_module("aether.scene")
    except Exception as exc:
        raise BackendUnavailableError(
            f"Upstream 'aether.scene' bindings unavailable for RFC 0160 preview compilation: {exc}",
            agent_fix_hint="Install aether-py>=0.50.1 from https://pypi.dervgen.com/simple/.",
        ) from exc

    prog_cls = getattr(scene_mod, "CompiledSceneProgram", None)
    if prog_cls is None:
        raise BackendUnavailableError(
            "aether.scene lacks CompiledSceneProgram (aether-py>=0.50.1 required).",
            agent_fix_hint="Upgrade aether-py to >=0.50.1.",
        )

    eff_fps = 24.0 if fps is None else float(fps)
    eff_dur = 4.0 if duration_sec is None else float(duration_sec)
    if eff_fps <= 0.0 or eff_dur <= 0.0:
        raise ContractValidationError(
            f"fps and duration_sec must be positive (got fps={eff_fps}, duration_sec={eff_dur}).",
            agent_fix_hint="Pass strictly positive fps and duration_sec.",
        )

    if isinstance(scene_or_program, prog_cls):
        return scene_or_program
    if isinstance(scene_or_program, (str, Path)):
        return prog_cls.load(str(scene_or_program))
    if isinstance(scene_or_program, (bytes, bytearray, memoryview)):
        raw = bytes(scene_or_program)
        # Always verify via from_bytes() Fail-Closed first (rejects tampered SHA-256 / corrupt ASIR).
        loaded = prog_cls.from_bytes(raw)
        if getattr(loaded, "manifest_sha256", ""):
            return loaded
        return prog_cls.compile_from_scene_ir_bytes(raw, fps=eff_fps, duration_sec=eff_dur)
    compile_fn = getattr(scene_or_program, "compile", None)
    if callable(compile_fn):
        set_pb = getattr(scene_or_program, "set_playback", None)
        if callable(set_pb) and (fps is not None or duration_sec is not None):
            set_pb(fps=eff_fps, duration_sec=eff_dur)
        return compile_fn()
    to_bin = getattr(scene_or_program, "to_binary", None)
    if callable(to_bin):
        return prog_cls.compile_from_scene_ir_bytes(
            bytes(to_bin()), fps=eff_fps, duration_sec=eff_dur
        )
    raise BackendUnavailableError(
        f"Unsupported preview input type {type(scene_or_program).__name__}; expected "
        "CompiledSceneProgram, Stage, Scene, ASIR bytes, or .asir path.",
        agent_fix_hint="Build a scene with aether.scene.Stage or pass a CompiledSceneProgram.",
    )


def show_program_via_fulgur(
    program_or_scene: Any,
    *,
    title: str = "Synapse — Fulgur Live Preview",
    width: int = 1280,
    height: int = 720,
    backend: Any = None,
    device: Any = None,
    pipeline: str = "cinematic_pbr",
    interactive_camera: bool = True,
    hud: str = "showcase",
    max_frames: int = 0,
    headless: bool = False,
    fps: float | None = None,
    duration_sec: float | None = None,
    allow_null_for_test: bool = False,
) -> FulgurPreviewTelemetry:
    """Display a ``CompiledSceneProgram`` directly via ``fulgur.App.show()`` (RFC 0160).

    Fails closed with :class:`~synapse.errors.BackendUnavailableError` when ``fulgur`` is
    missing or ``Backend.NULL`` is supplied (directly or via ``device``) without
    ``allow_null_for_test=True``.
    """
    if int(width) <= 0 or int(height) <= 0:
        raise ContractValidationError(
            f"width and height must be positive integers (got {width}x{height}).",
            agent_fix_hint="Specify positive viewport dimensions, e.g. width=1280, height=720.",
        )
    if int(max_frames) < 0:
        raise ContractValidationError(
            f"max_frames must be >= 0 (got {max_frames}).",
            agent_fix_hint="Pass max_frames=0 for interactive or a positive frame count.",
        )
    if hud not in _VALID_HUD_MODES:
        raise ContractValidationError(
            f"Unsupported hud mode {hud!r}; expected one of {sorted(_VALID_HUD_MODES)}.",
            agent_fix_hint="Use hud='none', 'minimal', or 'showcase'.",
        )
    if _is_null_backend(backend) and not allow_null_for_test:
        raise BackendUnavailableError(
            "show_program_via_fulgur rejects Backend.NULL unless allow_null_for_test=True.",
            agent_fix_hint="Select Vulkan/D3D12/Metal backend for real-time preview.",
        )
    if (
        device is not None
        and not allow_null_for_test
        and _is_null_backend(_resolve_device_backend(device))
    ):
        raise BackendUnavailableError(
            "show_program_via_fulgur rejects caller-supplied Backend.NULL device unless allow_null_for_test=True.",
            agent_fix_hint="Pass a hardware GPU fulgur.Device (Vulkan/D3D12/Metal).",
        )

    program = compile_stage_for_fulgur_preview(program_or_scene, fps=fps, duration_sec=duration_sec)
    try:
        fulgur_mod = importlib.import_module("fulgur")
        types_mod = importlib.import_module("fulgur.types")
    except Exception as exc:
        raise BackendUnavailableError(
            f"Upstream 'fulgur' bindings unavailable for live preview: {exc}",
            agent_fix_hint="Install fulgur>=1.53.1 from https://pypi.dervgen.com/simple/.",
        ) from exc

    app_cls = getattr(fulgur_mod, "App", None)
    dev_cls = getattr(fulgur_mod, "Device", None)
    backend_enum = getattr(types_mod, "Backend", None)
    if app_cls is None or dev_cls is None or backend_enum is None:
        raise BackendUnavailableError(
            "Upstream 'fulgur' package is missing App/Device/Backend (fulgur>=1.53.1 required).",
            agent_fix_hint="Upgrade fulgur to >=1.53.1.",
        )

    chosen = backend
    if chosen is None:
        if device is not None:
            dev_backend = _resolve_device_backend(device)
            chosen = dev_backend if dev_backend is not None else backend_enum.VULKAN
        else:
            chosen = backend_enum.NULL if allow_null_for_test else backend_enum.VULKAN
    elif isinstance(chosen, str):
        key = chosen.strip().upper().removeprefix("BACKEND.")
        if not hasattr(backend_enum, key):
            raise BackendUnavailableError(
                f"Unknown fulgur backend {backend!r}.",
                agent_fix_hint="Use 'vulkan', 'd3d12', 'metal', or 'null' (test only).",
            )
        chosen = getattr(backend_enum, key)

    if _is_null_backend(chosen) and not allow_null_for_test:
        raise BackendUnavailableError(
            "show_program_via_fulgur refuses Backend.NULL without allow_null_for_test=True.",
            agent_fix_hint="Provide a hardware GPU backend (Vulkan/D3D12/Metal).",
        )

    owns_device = device is None
    active_dev = device
    if owns_device:
        try:
            active_dev = dev_cls(
                preferred_backend=chosen,
                allow_software_adapter=bool(allow_null_for_test and _is_null_backend(chosen)),
            )
        except Exception as exc:
            raise BackendUnavailableError(
                f"Failed to initialize fulgur.Device for preview: {exc}",
                agent_fix_hint="Ensure GPU driver or Lavapipe ICD is available.",
            ) from exc

    try:
        if not allow_null_for_test and _is_null_backend(_resolve_device_backend(active_dev)):
            raise BackendUnavailableError(
                "fulgur.Device resolved to Backend.NULL; refusing fake preview without allow_null_for_test=True.",
                agent_fix_hint="Provide a hardware GPU driver or Lavapipe ICD.",
            )
        eff_hud = "none" if headless else hud
        with app_cls(
            title=str(title),
            width=int(width),
            height=int(height),
            backend=chosen,
            max_frames=int(max_frames),
            headless=bool(headless),
            device=active_dev,
        ) as app:
            tel = app.show(
                program,
                pipeline=str(pipeline),
                interactive_camera=bool(interactive_camera and not headless),
                hud=eff_hud,
                max_frames=int(max_frames),
            )
    finally:
        if owns_device and active_dev is not None:
            close_fn = getattr(active_dev, "close", None) or getattr(active_dev, "destroy", None)
            if callable(close_fn):
                close_fn()

    callbacks = int(tel.python_callback_invocations)
    if callbacks != 0:
        raise BackendUnavailableError(
            f"RFC 0160 violation: show_program_via_fulgur observed {callbacks} Python callbacks.",
            agent_fix_hint="Ensure fulgur>=1.53.1 native C++ hot loop is active.",
        )
    return {
        "frames_executed": int(tel.frames_executed),
        "python_callback_invocations": callbacks,
        "mean_frame_ms": float(tel.mean_frame_ms),
        "p99_frame_ms": float(tel.p99_frame_ms),
        "manifest_sha256": str(program.manifest_sha256),
        "renderer_provenance": "fulgur_app_show_rfc0160",
    }
