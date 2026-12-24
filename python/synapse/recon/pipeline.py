"""Stage 3 Video-to-3D Inverse Reconstruction & Asset Distillation pipeline.

Orchestrates point tracking, camera trajectory estimation, quad remeshing,
zero-slip foot kinematics distillation, and intrinsic material de-lighting.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from synapse.mocap.kinematics import solve_zero_slip_ik
from synapse.observability import get_probe
from synapse.recon.delight import decompose_intrinsic
from synapse.recon.geometry import (
    compute_normals,
    quad_remesh,
    validate_recon_mesh_manifold,
)
from synapse.recon.tracking import solve_camera_trajectory, solve_point_tracks
from synapse.recon.types import (
    CameraExtrinsics,
    CameraTrajectory,
    MeshGeometry,
    MocapKinematics,
    ReconResult,
)

if TYPE_CHECKING:
    from synapse.fgpp.frame import CameraParams


@dataclass(frozen=True)
class FgppReconConditioning:
    """Extracted FGPP conditioning tensors ready for :class:`ReconPipeline`.

    Attributes:
        depths: Metric linear camera depth maps, shape ``(T, H, W)`` float32.
        normals: Optional world-space normal maps, shape ``(T, H, W, 3)`` float32.
        masks: Optional foreground silhouette masks (``cryptomatte_id > 0``),
            shape ``(T, H, W)`` float32.
        cameras: Per-frame OpenCV world-to-camera :class:`CameraExtrinsics`.
        channels_loaded: Sorted FGPP logical channel group names loaded from EXRs.
        intrinsics: Optional pinhole intrinsics dict from frame 0 camera.
    """

    depths: np.ndarray
    normals: np.ndarray | None
    masks: np.ndarray | None
    cameras: list[CameraExtrinsics]
    channels_loaded: tuple[str, ...]
    intrinsics: dict[str, float] | None = None

    @property
    def frame_count(self) -> int:
        """Number of frames loaded from the FGPP directory."""
        return len(self.cameras)


def fgpp_camera_to_extrinsics(
    cam: CameraParams,
    *,
    frame_index: int = 0,
) -> CameraExtrinsics:
    """Convert an FGPP OpenGL :class:`CameraParams` to OpenCV w2c :class:`CameraExtrinsics`.

    FGPP ``CameraParams.view_matrix`` follows the right-handed OpenGL convention
    (``+X`` right, ``+Y`` up, ``-Z`` forward), whereas ``synapse.recon`` uses
    the OpenCV world-to-camera convention (``+X`` right, ``+Y`` down, ``+Z`` forward).
    Multiplying on the left by ``diag(1, -1, -1, 1)`` (proper SO(3) 180° rotation
    around X, ``det = +1``) converts losslessly between the two conventions while
    preserving world-space camera position ``-R^T @ t``.
    """
    from synapse.errors import ContractValidationError

    view_gl = np.asarray(cam.view_matrix, dtype=np.float64)
    world_gl = np.asarray(cam.world_matrix, dtype=np.float64)
    if (
        view_gl.shape == (4, 4)
        and world_gl.shape == (4, 4)
        and np.allclose(view_gl, np.eye(4))
        and not np.allclose(world_gl, np.eye(4))
    ):
        try:
            view_gl = np.linalg.inv(world_gl)
        except np.linalg.LinAlgError as exc:
            raise ContractValidationError(
                f"Frame {frame_index}: singular FGPP camera world_matrix: {exc}",
                agent_fix_hint="Ensure FGPP camera matrices are valid invertible rigid transforms.",
            ) from exc

    if view_gl.shape != (4, 4) or not bool(np.all(np.isfinite(view_gl))):
        raise ContractValidationError(
            f"Frame {frame_index}: invalid FGPP view_matrix shape {view_gl.shape} or non-finite values.",
            agent_fix_hint="Provide finite 4x4 SO(3) view_matrix in FGPP metadata.json.",
        )

    from synapse.render_core.coord_bridge import canonical_w2c_to_opencv

    w2c_cv = canonical_w2c_to_opencv(view_gl)
    rot = w2c_cv[:3, :3].copy()
    trans = w2c_cv[:3, 3].copy()
    pos = -rot.T @ trans
    cam_z_world = rot.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
    yaw_rad = float(math.atan2(float(cam_z_world[0]), float(cam_z_world[2])))

    return CameraExtrinsics(
        frame=int(frame_index),
        transform=w2c_cv,
        position=pos,
        rotation_matrix=rot,
        yaw_rad=yaw_rad,
    )


def load_fgpp_recon_conditioning(
    fgpp_dir: str | Path,
    *,
    expected_frame_count: int | None = None,
) -> FgppReconConditioning:
    """Load an FGPP sequence directory fail-closed into :class:`ReconPipeline` inputs.

    Calls :func:`synapse.fgpp.io.import_fgpp` on the directory (which reads
    ``metadata.json`` and all referenced OpenEXR frames) and converts frames into
    ``depths``, ``normals``, foreground ``masks`` (from ``cryptomatte_id > 0``),
    and ``cameras`` (:class:`CameraExtrinsics`).

    Raises:
        AssetNotFoundError: Exit 20 if ``fgpp_dir`` does not exist or a referenced
            EXR frame is missing.
        ContractValidationError: Exit 10 if ``fgpp_dir`` is not a directory,
            ``metadata.json`` is missing/malformed, an EXR is corrupted, frames
            are empty/mismatched, or ``expected_frame_count`` mismatches.
        BackendUnavailableError: Exit 30 if ``OpenEXR``/``Imath`` is unavailable.
    """
    from synapse.errors import AssetNotFoundError, ContractValidationError, SynapseError
    from synapse.fgpp.frame import FGPPSequence
    from synapse.fgpp.io import import_fgpp

    fgpp_path = Path(fgpp_dir)
    if not fgpp_path.exists():
        raise AssetNotFoundError(
            f"FGPP conditioning directory does not exist: {fgpp_path!r}",
            agent_fix_hint="Provide an existing FGPP directory containing metadata.json and frame_*.exr files.",
        )
    if not fgpp_path.is_dir():
        raise ContractValidationError(
            f"FGPP conditioning path is not a directory: {fgpp_path!r}",
            agent_fix_hint="Pass the FGPP sequence directory path rather than an individual .exr file.",
        )

    meta_path = fgpp_path / "metadata.json"
    if not meta_path.is_file():
        raise ContractValidationError(
            f"FGPP directory {fgpp_path!r} is missing required metadata.json.",
            agent_fix_hint="Export FGPP sequences with export_fgpp() so metadata.json accompanies frame_*.exr.",
        )

    try:
        seq = import_fgpp(fgpp_path, lazy=False)
    except SynapseError:
        raise
    except (json.JSONDecodeError, KeyError, ValueError, TypeError, OSError) as exc:
        raise ContractValidationError(
            f"Failed to parse FGPP directory {fgpp_path!r}: {exc}",
            agent_fix_hint="Verify metadata.json and OpenEXR frame files in the FGPP directory are valid.",
        ) from exc

    if not isinstance(seq, FGPPSequence) or not seq.frames:
        raise ContractValidationError(
            f"FGPP directory {fgpp_path!r} contains 0 frames.",
            agent_fix_hint="Ensure FGPP metadata.json declares at least 1 valid frame.",
        )

    if expected_frame_count is not None and len(seq.frames) != expected_frame_count:
        raise ContractValidationError(
            f"FGPP sequence frame count ({len(seq.frames)}) does not match "
            f"input video frame count ({expected_frame_count}).",
            agent_fix_hint="Ensure the FGPP directory was rendered for the same frame sequence as video_frames.",
        )

    ref_hw = (seq.frames[0].height, seq.frames[0].width)
    for fr in seq.frames:
        if (fr.height, fr.width) != ref_hw:
            raise ContractValidationError(
                f"Inconsistent FGPP frame resolution at frame {fr.frame_index}: "
                f"{(fr.height, fr.width)} != {ref_hw}.",
                agent_fix_hint="All frames in an FGPP sequence must share identical resolution.",
            )

    depths = np.stack(
        [np.asarray(fr.depth, dtype=np.float32) for fr in seq.frames],
        axis=0,
    )
    normals: np.ndarray | None = None
    if all(fr.world_normal is not None for fr in seq.frames):
        normals = np.stack(
            [np.asarray(fr.world_normal, dtype=np.float32) for fr in seq.frames],
            axis=0,
        )

    masks: np.ndarray | None = None
    if all(fr.cryptomatte_id is not None for fr in seq.frames):
        masks = np.stack(
            [(np.asarray(fr.cryptomatte_id) > 0).astype(np.float32) for fr in seq.frames],
            axis=0,
        )

    cameras = [
        fgpp_camera_to_extrinsics(fr.camera, frame_index=fr.frame_index) for fr in seq.frames
    ]

    channels_set: set[str] = set()
    for fr in seq.frames:
        channels_set.update(fr.available_channels())

    cam0 = seq.frames[0].camera
    intrinsics: dict[str, float] | None = None
    if cam0.fx > 0.0 and cam0.fy > 0.0:
        intrinsics = {
            "fx": float(cam0.fx),
            "fy": float(cam0.fy),
            "cx": float(cam0.cx),
            "cy": float(cam0.cy),
        }

    return FgppReconConditioning(
        depths=depths,
        normals=normals,
        masks=masks,
        cameras=cameras,
        channels_loaded=tuple(sorted(channels_set)),
        intrinsics=intrinsics,
    )


class ReconPipeline:
    """Stage 3 Inverse Reconstruction Orchestrator.

    Extracts clean, production-ready 3D assets from raw neural video sequences:
    1. 4D surface point tracking (CoTracker3 protocol)
    2. 6-DoF camera trajectory & metric scale recovery (DROID-SLAM protocol)
    3. Watertight manifold verification & quad-dominant remeshing
    4. Anti-slide kinematic distillation (<0.3 cm/s foot velocity)
    5. Intrinsic albedo de-lighting (Spherical Harmonics cast-shadow removal)
    """

    def __init__(
        self,
        target_quad_faces: int = 1500,
        geometry_backend: Literal["native", "python"] = "native",
        voxel_size: float = 0.02,
        sdf_trunc: float = 0.04,
        volume_bounds: tuple[float, float, float] = (1.5, 1.5, 1.5),
        inverse_backend: Literal["classical", "diffusion_renderer", "dual_track"] = "classical",
        diffusion_renderer_transport: Any | None = None,
    ) -> None:
        """Initialize the reconstruction pipeline.

        Args:
            target_quad_faces: Desired target face count for quad remeshing.
            geometry_backend: Execution backend for topology gate validation
                ('native' in production, 'python' Oracle for dual-track testing).
            voxel_size: Edge length of a single voxel in metres for TSDF fusion.
            sdf_trunc: Truncation distance in metres for TSDF fusion.
            volume_bounds: (x, y, z) extent of reconstruction volume in metres.
            inverse_backend: Material/G-buffer decomposition backend:
                ``"classical"`` (SH de-lighting), ``"diffusion_renderer"``
                (neural inverse rendering via ``DiffusionRendererTransport``), or
                ``"dual_track"`` (run both and record agreement metrics).
            diffusion_renderer_transport: Optional injected transport implementing
                ``inverse_render`` (e.g. ``MockDiffusionRendererBackend``).
        """
        self.target_quad_faces = target_quad_faces
        self.geometry_backend = geometry_backend
        self.voxel_size = voxel_size
        self.sdf_trunc = sdf_trunc
        self.volume_bounds = volume_bounds
        self.inverse_backend = inverse_backend
        self.diffusion_renderer_transport = diffusion_renderer_transport

    def run(
        self,
        video_frames: np.ndarray | list[np.ndarray],
        initial_mesh: MeshGeometry | None = None,
        skeleton_template: dict[str, Any] | None = None,
        fps: float = 30.0,
        track: str = "track_b_whitebox",
        has_gen3d_highpoly: bool = False,
        depths: np.ndarray | None = None,
        masks: np.ndarray | None = None,
        cameras: list[CameraExtrinsics] | None = None,
        normals: np.ndarray | None = None,
        require_character_floor: bool = False,
        foundary_client: Any = None,
        ik_backend: Literal["auto", "native", "python"] = "auto",
        strict_slip_gate: bool = False,
        enable_jev_gate: bool = False,
        jev_critic: Any | None = None,
        hitl_ledger_path: Path | None = None,
        elapsed_seconds_override: float | None = None,
        inverse_backend: Literal["classical", "diffusion_renderer", "dual_track"] | None = None,
        diffusion_renderer_transport: Any | None = None,
        hybrid_surgery_solver: Any | None = None,
        hybrid_initial_hotspots: list[Any] | None = None,
        allow_classical_fallback: bool = False,
        max_surgery_iters: int = 6,
    ) -> ReconResult:
        """Execute the end-to-end reconstruction pipeline.

        Args:
            video_frames: Video frame sequence, shape (T, H, W, 3) or list.
            initial_mesh: Optional prior 3D geometry (whitebox or gen3d).
            skeleton_template: Optional skeleton joints dictionary.
            fps: Video frame rate.
            track: Distillation track identifier for the geometry gate
                (default ``"track_b_whitebox"``).
            has_gen3d_highpoly: Whether the mesh has passed through gen3d
                high-poly reconstruction.  Defaults to ``False`` — the
                caller **must** explicitly opt in after verified Gen-3D
                reconstruction (Redline #3 fail-closed).
            depths: Optional metric depth maps for multi-view TSDF reconstruction
                when ``initial_mesh is None``.
            masks: Optional silhouette masks for visual hull reconstruction
                when ``initial_mesh is None``.
            cameras: Optional explicit camera extrinsics overriding or supplementing
                solved trajectory when ``initial_mesh is None``.
            normals: Optional world-space normal maps, shape ``(T, H, W, 3)``,
                used for normal-guided TSDF reconstruction, vertex normal
                orientation/refinement, and Step 5 SH de-lighting.

        Returns:
            ReconResult containing mesh, camera trajectory, kinematics,
            albedo delight result, and evaluation telemetry.
        """
        frames = np.asarray(video_frames)
        t_pipeline_start = time.monotonic()
        if frames.ndim != 4:
            raise ValueError(f"Expected (T, H, W, 3) video frames, got {frames.shape}")

        num_frames, height, width, _ = frames.shape

        fgpp_normals: np.ndarray | None = None
        if normals is not None:
            fgpp_normals = np.asarray(normals, dtype=np.float32)
            if fgpp_normals.ndim != 4 or fgpp_normals.shape[-1] != 3:
                from synapse.errors import ContractValidationError

                raise ContractValidationError(
                    f"Expected (T, H, W, 3) world normals array, got shape {fgpp_normals.shape}.",
                    agent_fix_hint="Provide world-space normals with shape (T, H, W, 3) float32.",
                )

        # 1 & 2. 4D Point Tracking + Camera Trajectory Recovery
        # When authoritative external cameras (e.g. FGPP) are provided, preserve
        # them verbatim rather than overwriting with monocular estimation.
        if cameras is not None and len(cameras) > 0:
            camera_traj = CameraTrajectory(
                frame_count=len(cameras),
                intrinsics={
                    "fx": float(width),
                    "fy": float(width),
                    "cx": float(width) / 2.0,
                    "cy": float(height) / 2.0,
                },
                extrinsics=list(cameras),
                metric_scale=1.0,
                reprojection_error_px=0.0,
            )
        else:
            tracks_2d, visibility = solve_point_tracks(
                frames, num_points=256, foundary_client=foundary_client
            )
            camera_traj = solve_camera_trajectory(
                tracks_2d,
                frame_height=height,
                frame_width=width,
                visibility=visibility,
                foundary_client=foundary_client,
            )

        # 3. Surface Geometry & Quad Remeshing
        if initial_mesh is None:
            # Multi-view reconstruction from solved or explicit camera trajectory
            from synapse.recon.multiview import MultiViewInitializer

            cams = (
                cameras
                if cameras is not None
                else [ext for ext in (camera_traj.extrinsics if camera_traj else [])]
            )
            initializer = MultiViewInitializer(
                voxel_size=self.voxel_size,
                sdf_trunc=self.sdf_trunc,
                volume_bounds=self.volume_bounds,
            )
            active_mesh = initializer.reconstruct(
                frames=frames,
                cameras=cams,
                masks=masks,
                depths=depths,
                normals=fgpp_normals,
            )
            if require_character_floor or (
                track == "track_b_whitebox"
                and skeleton_template is not None
                and not has_gen3d_highpoly
            ):
                from synapse.bridge.backend import enforce_distillation_geometry_gate

                enforce_distillation_geometry_gate(
                    track=track,
                    has_gen3d_highpoly=has_gen3d_highpoly,
                    vertex_count=active_mesh.vertex_count,
                    has_articulated_limbs=(skeleton_template is not None),
                    is_character=(require_character_floor or skeleton_template is not None),
                )
        else:
            # Enforce Track-B distillation geometry gate (Redline #3):
            # coarse whitebox proxies must pass through gen3d reconstruction
            # before texture back-projection is permitted.
            from synapse.bridge.backend import enforce_distillation_geometry_gate

            # Redline #3 fail-closed: has_gen3d_highpoly must be
            # explicitly set True by the caller after verified Gen-3D
            # reconstruction.  Auto-inference from vertex_count is
            # forbidden — it would let every >=1500-vertex whitebox
            # proxy silently bypass the Track-B gate.
            enforce_distillation_geometry_gate(
                track=track,
                has_gen3d_highpoly=has_gen3d_highpoly,
                vertex_count=initial_mesh.vertex_count,
                has_articulated_limbs=(skeleton_template is not None),
                is_character=(require_character_floor or skeleton_template is not None),
            )
            active_mesh = initial_mesh

        # Quad remesh
        remeshed_v, remeshed_f, remeshed_uvs = quad_remesh(
            active_mesh.vertices, active_mesh.faces, target_faces=self.target_quad_faces
        )
        mesh_normals = compute_normals(remeshed_v, remeshed_f)
        # Validate surface manifoldness via Tier 0 geometry check (native or python oracle)
        is_manifold = validate_recon_mesh_manifold(
            remeshed_v, remeshed_f, backend=self.geometry_backend
        )
        if not is_manifold:
            from synapse.errors import ContractValidationError

            raise ContractValidationError(
                "Manifold validation failed: reconstructed mesh is non-manifold. "
                "Fail-closed per Redline #3 — texture back-projection on "
                "non-manifold geometry produces UV seam artefacts.",
                agent_fix_hint=(
                    "Increase target_quad_faces or improve input geometry "
                    "quality. Run quad_remesh with stricter watertight constraints."
                ),
            )

        fgpp_normal_alignment_cos: float | None = None
        if fgpp_normals is not None:
            from synapse.recon.multiview import refine_vertex_normals_from_multiview

            cams_for_nrm = (
                list(cameras)
                if (cameras is not None and len(cameras) > 0)
                else (list(camera_traj.extrinsics) if camera_traj else [])
            )
            if cams_for_nrm:
                mesh_normals, fgpp_normal_alignment_cos = refine_vertex_normals_from_multiview(
                    remeshed_v,
                    mesh_normals,
                    cams_for_nrm,
                    fgpp_normals,
                    depths=depths,
                    masks=masks,
                    depth_tol=max(0.2, 3.0 * self.sdf_trunc),
                )

        final_mesh = MeshGeometry(
            vertices=remeshed_v,
            faces=remeshed_f,
            normals=mesh_normals,
            uvs=remeshed_uvs,
        )

        # 4. Kinematics Distillation & Foot-Plant IK
        if skeleton_template is not None:
            from synapse.mocap.kinematics import detect_foot_contacts

            # Real velocity + ground-height foot contact detection (no hardcoded 15f cycle)
            contacts = detect_foot_contacts(skeleton_template, fps=fps)
            if contacts.shape != (num_frames, 2):
                resized = np.zeros((num_frames, 2), dtype=np.float32)
                n_copy = min(num_frames, len(contacts))
                if n_copy > 0:
                    resized[:n_copy] = contacts[:n_copy]
                contacts = resized

            solved_skel = solve_zero_slip_ik(
                skeleton_template,
                contacts,
                fps=fps,
                backend=ik_backend,
                strict_slip_gate=strict_slip_gate,
            )
            skel_telemetry = solved_skel.get("telemetry", {})

            kinematics = MocapKinematics(
                frame_count=num_frames,
                joint_positions=solved_skel.get("joint_positions", np.zeros((0, 0, 3))),
                foot_contacts=contacts,
                raw_foot_slip_cm_s=skel_telemetry.get("raw_foot_sliding_cm_per_sec", 0.0),
                clamped_foot_slip_cm_s=skel_telemetry.get("clamped_foot_sliding_cm_per_sec", 0.0),
                max_foot_slip_cm_s=skel_telemetry.get("max_foot_slip_cm_per_sec", 0.0),
            )
        else:
            # No skeleton template — skip kinematics entirely instead of
            # fabricating fake sine-wave joint trajectories. Record in
            # telemetry for upstream visibility.
            kinematics = None

        # 5. Intrinsic Albedo De-lighting / DiffusionRenderer Dual-Track (PR-220)
        active_inv_backend = (
            inverse_backend if inverse_backend is not None else self.inverse_backend
        )
        active_dr_transport = (
            diffusion_renderer_transport
            if diffusion_renderer_transport is not None
            else self.diffusion_renderer_transport
        )

        active_cams = (
            cameras
            if (cameras is not None and len(cameras) == num_frames)
            else (
                camera_traj.extrinsics
                if (camera_traj is not None and len(camera_traj.extrinsics) == num_frames)
                else None
            )
        )

        dual_track_telemetry: dict[str, Any] | None = None
        if active_inv_backend in ("diffusion_renderer", "dual_track"):
            from synapse.bridge.diffusion_renderer import (
                FoundaryDiffusionRendererBackend,
                compare_inverse_rendering_tracks,
            )
            from synapse.errors import BackendUnavailableError
            from synapse.recon.types import DelightResult

            dr_backend = active_dr_transport or FoundaryDiffusionRendererBackend()
            if not dr_backend.is_available():
                raise BackendUnavailableError(
                    "DiffusionRenderer backend is not available for inverse rendering.",
                    agent_fix_hint=(
                        "Provide an available DiffusionRendererTransport (or MockDiffusionRendererBackend) "
                        "or switch back to inverse_backend='classical'."
                    ),
                )
            frames_u8 = (
                np.clip(frames * 255.0, 0.0, 255.0).astype(np.uint8)
                if np.issubdtype(frames.dtype, np.floating)
                else frames.astype(np.uint8)
            )
            gbuf = dr_backend.inverse_render(frames_u8)
            keyframe_idx = num_frames // 2

            if active_inv_backend == "diffusion_renderer":
                albedo_kf = gbuf.albedo[keyframe_idx].astype(np.float32)
                shading_kf = np.ones_like(albedo_kf, dtype=np.float32)
                delight_result = DelightResult(
                    albedo=albedo_kf,
                    shading=shading_kf,
                    specular=np.zeros_like(albedo_kf, dtype=np.float32),
                    ambient_sh=np.zeros((9, 3), dtype=np.float32),
                    delta_e_residual=0.0,
                )
                dual_track_telemetry = {
                    "mode": "diffusion_renderer",
                    "gbuffer_depth_shape": list(gbuf.depth.shape),
                }
            else:
                # Dual-track: run classical SH path and compare against neural G-buffer
                if active_cams is not None:
                    from synapse.recon.delight import delight_multiview_albedo

                    delight_result = delight_multiview_albedo(
                        frames=frames,
                        cameras=active_cams,
                        mesh=final_mesh,
                        foundary_client=foundary_client,
                    )
                else:
                    lit_keyframe = frames[keyframe_idx]
                    kf_normal = (
                        fgpp_normals[keyframe_idx]
                        if (fgpp_normals is not None and keyframe_idx < fgpp_normals.shape[0])
                        else None
                    )
                    delight_result = decompose_intrinsic(lit_keyframe, normal=kf_normal)

                classical_alb = np.broadcast_to(
                    delight_result.albedo[np.newaxis, ...].astype(np.float32),
                    gbuf.albedo.shape,
                )
                if fgpp_normals is not None and fgpp_normals.shape == gbuf.normals.shape:
                    classical_nrm = fgpp_normals.astype(np.float32)
                else:
                    classical_nrm = np.zeros_like(gbuf.normals, dtype=np.float32)
                    if final_mesh.normals is not None and len(final_mesh.normals) > 0:
                        mean_n = np.mean(final_mesh.normals, axis=0).astype(np.float32)
                        n_len = float(np.linalg.norm(mean_n))
                        classical_nrm[..., :] = (
                            (mean_n / n_len) if n_len > 1e-8 else [0.0, 0.0, 1.0]
                        )
                    else:
                        classical_nrm[..., 2] = 1.0
                has_classical_depth = depths is not None and depths.shape == gbuf.depth.shape
                if has_classical_depth:
                    assert depths is not None
                    classical_dep = depths.astype(np.float32)
                    cmp_res = compare_inverse_rendering_tracks(
                        classical_alb,
                        classical_nrm,
                        classical_dep,
                        gbuf,
                    )
                    dual_track_telemetry = {
                        "mode": "dual_track",
                        "albedo_psnr": cmp_res.albedo_psnr,
                        "normal_cosine_sim": cmp_res.normal_cosine_sim,
                        "depth_rmse": cmp_res.depth_rmse,
                        "depth_compared": True,
                        "agreement_score": cmp_res.agreement_score,
                    }
                else:
                    # Do NOT self-compare gbuf.depth against gbuf.depth when classical depth is absent (R-GOV-03).
                    cmp_res = compare_inverse_rendering_tracks(
                        classical_alb,
                        classical_nrm,
                        np.zeros_like(gbuf.depth, dtype=np.float32),
                        gbuf,
                    )
                    albedo_n = min(1.0, max(0.0, cmp_res.albedo_psnr / 40.0))
                    normal_n = min(1.0, max(0.0, 0.5 * (cmp_res.normal_cosine_sim + 1.0)))
                    dual_track_telemetry = {
                        "mode": "dual_track",
                        "albedo_psnr": cmp_res.albedo_psnr,
                        "normal_cosine_sim": cmp_res.normal_cosine_sim,
                        "depth_rmse": None,
                        "depth_compared": False,
                        "agreement_score": round(0.5 * (albedo_n + normal_n), 4),
                    }
        else:
            if active_cams is not None:
                from synapse.recon.delight import delight_multiview_albedo

                delight_result = delight_multiview_albedo(
                    frames=frames,
                    cameras=active_cams,
                    mesh=final_mesh,
                    foundary_client=foundary_client,
                )
            else:
                keyframe_idx = num_frames // 2
                lit_keyframe = frames[keyframe_idx]
                kf_normal = (
                    fgpp_normals[keyframe_idx]
                    if (fgpp_normals is not None and keyframe_idx < fgpp_normals.shape[0])
                    else None
                )
                delight_result = decompose_intrinsic(lit_keyframe, normal=kf_normal)

        # 6. Optional Visual-JEV defect probe & HITL 15-min circuit breaker
        jev_summary: dict[str, Any] | None = None
        if enable_jev_gate:
            from synapse.bridge.hitl import CommandIRRecord, PersistentHitlLedger
            from synapse.errors import QualityGateError

            if jev_critic is not None:
                report = jev_critic.evaluate(
                    asset_id="recon_asset",
                    asset_name="ReconAsset",
                    image_uris=["view_0"],
                    mesh_vertices=final_mesh.vertices,
                )
                jev_score: float | None = float(report.overall_quality_score)
                jev_hitl = bool(report.requires_hitl)
                jev_defects: int | None = len(report.defects)
                jev_available = True
            else:
                # Fail-closed when Visual-JEV critic is not configured: never fabricate 1.0 pass (R-GOV-03).
                jev_score = None
                jev_hitl = True
                jev_defects = None
                jev_available = False

            jev_summary = {
                "overall_quality_score": jev_score,
                "requires_hitl": jev_hitl,
                "defect_count": jev_defects,
                "jev_critic_available": jev_available,
            }
            if hitl_ledger_path is not None or elapsed_seconds_override is not None:
                ledger = (
                    PersistentHitlLedger(ledger_path=hitl_ledger_path)
                    if hitl_ledger_path is not None
                    else PersistentHitlLedger()
                )
                elapsed_s = (
                    float(elapsed_seconds_override)
                    if elapsed_seconds_override is not None
                    else max(0.0, time.monotonic() - t_pipeline_start)
                )
                ledger.record_action(
                    CommandIRRecord(
                        intent_group_id="recon-jev-gate",
                        intent="visual-jev-quality-inspection",
                        elapsed_seconds=elapsed_s,
                    ),
                    domain="asset_3d",
                )
            if jev_score is not None and jev_score < 0.85 and jev_hitl:
                raise QualityGateError(
                    f"Visual-JEV quality gate failed (score={jev_score:.3f} < 0.85)",
                    agent_fix_hint="Route asset to grand-studio L2 refinement or re-run with cleaner views.",
                )

        # 6b. Optional Judge–Solver Hybrid (H3) bounded local quad surgery (PLAN-0160 PR-160-15)
        hybrid_summary: dict[str, Any] | None = None
        if hybrid_surgery_solver is not None:
            from synapse.recon.judge_solver_hybrid import (
                MeshSurgeryState,
                run_bounded_hybrid_surgery,
            )

            init_state = MeshSurgeryState(
                asset_id="recon_asset",
                quad_score=1.0 if final_mesh.is_quad_dominant else 0.65,
                hausdorff_p95=0.004,
                scaled_jacobian_min=0.45 if is_manifold else -0.1,
                is_manifold=is_manifold,
                hotspots=list(hybrid_initial_hotspots or []),
                mesh_payload=final_mesh,
            )
            hybrid_res = run_bounded_hybrid_surgery(
                init_state,
                hybrid_surgery_solver,
                jev_critic=jev_critic,
                max_surgery_iters=max_surgery_iters,
                allow_classical_fallback=allow_classical_fallback,
            )
            if isinstance(hybrid_res.best_state.mesh_payload, MeshGeometry):
                final_mesh = hybrid_res.best_state.mesh_payload
            hybrid_summary = {
                "initial_quad_score": hybrid_res.initial_quad_score,
                "final_quad_score": hybrid_res.final_quad_score,
                "iterations_executed": hybrid_res.iterations_executed,
                "applied_steps": hybrid_res.applied_steps,
                "rolled_back_steps": hybrid_res.rolled_back_steps,
                "requires_hitl": hybrid_res.requires_hitl,
                "degraded_no_jev": hybrid_res.degraded_no_jev,
            }

        # 7. Build consolidated result
        telemetry: dict[str, Any] = {
            "num_frames": num_frames,
            "mesh_vertex_count": final_mesh.vertex_count,
            "mesh_face_count": final_mesh.face_count,
            "is_manifold": is_manifold,
            "is_quad_dominant": final_mesh.is_quad_dominant,
            "inverse_backend": active_inv_backend,
            "kinematics": (
                kinematics.to_telemetry()
                if kinematics is not None
                else {"kinematics_status": "skipped_no_skeleton"}
            ),
            "albedo_delta_e_residual": delight_result.delta_e_residual,
        }
        if dual_track_telemetry is not None:
            telemetry["dual_track_comparison"] = dual_track_telemetry
        if jev_summary is not None:
            telemetry["jev_inspection"] = jev_summary
        if hybrid_summary is not None:
            telemetry["hybrid_surgery"] = hybrid_summary
        if fgpp_normals is not None:
            telemetry["fgpp_normals_applied"] = True
            if fgpp_normal_alignment_cos is not None:
                telemetry["fgpp_normal_alignment_cosine"] = fgpp_normal_alignment_cos

        # --- Traceboard instrumentation ---
        probe = get_probe()
        if probe is not None and probe.active:
            elapsed = time.monotonic() - t_pipeline_start
            probe.log_scalar("recon/pipeline/elapsed_s", elapsed)
            probe.log_scalar("recon/pipeline/num_frames", float(num_frames))
            probe.log_scalar("recon/pipeline/mesh_vertex_count", float(final_mesh.vertex_count))
            probe.log_scalar("recon/pipeline/mesh_face_count", float(final_mesh.face_count))
            probe.log_scalar("recon/pipeline/is_manifold", float(is_manifold))
            probe.log_scalar(
                "recon/pipeline/albedo_delta_e",
                delight_result.delta_e_residual,
            )
            if kinematics is not None:
                probe.log_scalar(
                    "recon/pipeline/foot_slip_cm_s",
                    kinematics.clamped_foot_slip_cm_s,
                )
            if jev_summary is not None:
                probe.log_scalar(
                    "recon/pipeline/jev_quality_score",
                    float(jev_summary["overall_quality_score"]),
                )
            if dual_track_telemetry is not None and "agreement_score" in dual_track_telemetry:
                probe.log_scalar(
                    "recon/pipeline/dual_track_agreement",
                    float(dual_track_telemetry["agreement_score"]),
                )

        return ReconResult(
            mesh=final_mesh,
            camera_trajectory=camera_traj,
            kinematics=kinematics,
            delight=delight_result,
            telemetry=telemetry,
        )
