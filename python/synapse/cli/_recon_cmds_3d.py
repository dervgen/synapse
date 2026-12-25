"""Recon subcommand handlers: invert-video, closed-loop."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Literal, cast

import numpy as np

from synapse.cli.common import (
    Any,
    AssetNotFoundError,
    ContractValidationError,
    Path,
    argparse,
    json,
)

if TYPE_CHECKING:
    from synapse.recon.pipeline import FgppReconConditioning

logger = logging.getLogger(__name__)


def _cmd_recon_invert_video(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run video-to-3D inverse reconstruction (RFC 0060)."""
    from synapse.bridge.hitl import CommandIRRecord, PersistentHitlLedger
    from synapse.recon import ReconPipeline

    t_start = time.monotonic()

    output_dir = Path(getattr(args, "output", "./output/recon"))
    output_dir.mkdir(parents=True, exist_ok=True)
    target_faces = int(getattr(args, "target_faces", 1500))

    video_path_raw = getattr(args, "video", None)
    if not video_path_raw or not Path(video_path_raw).exists():
        raise AssetNotFoundError(
            f"Video frames file not found: {video_path_raw!r}",
            agent_fix_hint=(
                "Provide '--video <path>' pointing to a valid .npy, image directory, "
                "or .mp4/.mov/.mkv video file."
            ),
        )

    from synapse.recon.io import export_recon_fgpp_sequence, load_video_frames

    frames, video_meta = load_video_frames(video_path_raw)

    # FGPP re-ingestion: read EXR conditioning from --fgpp-dir (fail-closed)
    fgpp_dir_raw = getattr(args, "fgpp_dir", None)
    fgpp_dir_str = str(fgpp_dir_raw).strip() if fgpp_dir_raw is not None else ""
    fgpp_cond: FgppReconConditioning | None = (
        _load_fgpp_exr_dir(Path(fgpp_dir_str), expected_frame_count=len(frames))
        if fgpp_dir_str
        else None
    )

    # Load skeleton template for Redline #3 fail-closed skeleton gate
    skeleton_template = None
    skeleton_path_raw = getattr(args, "skeleton", None)
    if skeleton_path_raw:
        if not Path(skeleton_path_raw).is_file():
            raise AssetNotFoundError(
                f"Skeleton template file not found: {skeleton_path_raw!r}",
                agent_fix_hint=(
                    "Provide '--skeleton <path>' pointing to a valid skeleton JSON file."
                ),
            )
        import json as _json_skel

        with open(skeleton_path_raw, encoding="utf-8") as _f_skel:
            skeleton_template = _json_skel.load(_f_skel)

    inverse_backend_raw = getattr(args, "inverse_backend", "classical")
    inverse_backend_choice = cast(
        Literal["classical", "diffusion_renderer", "dual_track"],
        inverse_backend_raw
        if inverse_backend_raw in ("classical", "diffusion_renderer", "dual_track")
        else "classical",
    )
    pipe = ReconPipeline(
        target_quad_faces=target_faces,
        inverse_backend=inverse_backend_choice,
    )
    result = pipe.run(
        frames,
        skeleton_template=skeleton_template,
        fps=video_meta.fps,
        depths=fgpp_cond.depths if fgpp_cond is not None else None,
        normals=fgpp_cond.normals if fgpp_cond is not None else None,
        masks=fgpp_cond.masks if fgpp_cond is not None else None,
        cameras=fgpp_cond.cameras if fgpp_cond is not None else None,
    )

    output_info: dict[str, Any] = {
        "output_dir": str(output_dir),
        "num_frames": len(frames),
        "video_codec": video_meta.codec,
        "has_trajectory": result.camera_trajectory is not None,
        "has_geometry": result.mesh is not None,
    }

    # Save trajectory
    if result.camera_trajectory:
        traj_path = output_dir / "camera_trajectory.json"
        traj_path.write_text(
            json.dumps(result.camera_trajectory.to_dict(), indent=2),
            encoding="utf-8",
        )
        output_info["trajectory_path"] = str(traj_path)

    # Persist mesh as .obj + OpenPBR textures
    if result.mesh is not None:
        obj_path = output_dir / "mesh.obj"
        _write_obj(obj_path, result.mesh.vertices, result.mesh.faces, result.mesh.uvs)
        output_info["mesh_obj"] = str(obj_path)

        # Save albedo texture as PNG if delight available
        if result.delight is not None and result.delight.albedo is not None:
            try:
                from synapse.recon.loop.texture_extractor import extract_and_pack_pbr_textures

                extract_and_pack_pbr_textures(
                    result.delight.albedo,
                    output_dir=str(output_dir / "textures"),
                )
                output_info["pbr_textures_dir"] = str(output_dir / "textures")
            except Exception as exc:
                logger.warning(
                    "PBR texture extraction failed (%s); falling back to raw albedo.npy.",
                    exc,
                )
                # Fallback: save raw albedo npy
                np.save(str(output_dir / "albedo.npy"), result.delight.albedo)
                output_info["albedo_npy"] = str(output_dir / "albedo.npy")

        # Write RFC 0058 OpenUSD + OpenPBR + UsdSkel package and validate
        from synapse.recon.composable_human import (
            ensure_pbr_png_textures,
            export_composable_human_glb,
        )
        from synapse.recon.usd_packager import (
            build_package_manifest_summary,
            build_rfc0058_usda,
            validate_usd_package,
        )

        tex_paths = ensure_pbr_png_textures(output_dir)
        if "albedo" in tex_paths:
            output_info["albedo_png"] = str(tex_paths["albedo"])

        usda_path = build_rfc0058_usda(
            result.mesh,
            output_dir,
            kinematics=result.kinematics,
            texture_paths=tex_paths or None,
            filename="mesh.usda",
        )
        usd_val = validate_usd_package(usda_path, strict=True)
        output_info["mesh_usda"] = str(usda_path)
        output_info["usd_validation"] = build_package_manifest_summary(usd_val)

        recon_mode = str(getattr(args, "mode", "standard") or "standard")
        output_info["mode"] = recon_mode
        if recon_mode == "composable_human":
            import os as _os

            from synapse.recon.composable_human import run_composable_human_video_pipeline

            require_srv = bool(getattr(args, "require_serving", False))
            priors_path_raw = getattr(args, "priors_json", None)
            precomputed_priors: dict[str, Any] | None = None
            if priors_path_raw:
                p_file = Path(str(priors_path_raw))
                if not p_file.is_file():
                    raise AssetNotFoundError(
                        f"Priors JSON file not found: {priors_path_raw!r}",
                        agent_fix_hint="Provide '--priors-json <path>' to a valid parsing JSON.",
                    )
                precomputed_priors = json.loads(p_file.read_text(encoding="utf-8"))

            has_serving_env = bool(
                _os.environ.get("FOUNDARY_URL", "").strip()
                or _os.environ.get("DERVGEN_SERVING_URL", "").strip()
            )
            if require_srv or precomputed_priors is not None or has_serving_env:
                comp_report = run_composable_human_video_pipeline(
                    frames=frames,
                    vertices=result.mesh.vertices,
                    faces=result.mesh.faces,
                    normals=result.mesh.normals,
                    uvs=result.mesh.uvs,
                    glb_path=output_dir / "character.glb",
                    manifest_path=output_dir / "wardrobe_manifest.json",
                    kinematics=result.kinematics,
                    camera_trajectory=result.camera_trajectory,
                    texture_paths=tex_paths or None,
                    fps=video_meta.fps,
                    precomputed_priors=precomputed_priors,
                    require_serving=require_srv,
                )
            else:
                # Self-contained vectorized MRF/manifold composable packaging fallback
                comp_report = export_composable_human_glb(
                    glb_path=output_dir / "character.glb",
                    manifest_path=output_dir / "wardrobe_manifest.json",
                    mesh=result.mesh,
                    kinematics=result.kinematics,
                    texture_paths=tex_paths or None,
                    fps=video_meta.fps,
                    require_skinning=True,
                    embed_textures=bool(tex_paths),
                    auto_synth_skinning=True,
                )
            output_info.update(comp_report.to_dict())

        fgpp_out_raw = getattr(args, "fgpp_out", None)
        if fgpp_out_raw:
            from synapse.render_core.coord_bridge import CoordConvention

            fgpp_cam_traj = (
                result.camera_trajectory.to_convention(CoordConvention.DERVGEN_CANONICAL)
                if result.camera_trajectory is not None
                else None
            )
            exr_paths = export_recon_fgpp_sequence(
                frames=frames,
                camera_trajectory=fgpp_cam_traj,
                mesh=result.mesh,
                output_dir=Path(fgpp_out_raw),
                fps=video_meta.fps,
            )
            output_info["fgpp_out"] = str(fgpp_out_raw)
            output_info["fgpp_exr_count"] = len(exr_paths)

    if fgpp_cond is not None:
        output_info["fgpp_dir"] = fgpp_dir_str
        output_info["fgpp_channels_loaded"] = list(fgpp_cond.channels_loaded)
        output_info["fgpp_frame_count"] = fgpp_cond.frame_count

    # Record HITL timing via PersistentHitlLedger (Redline #3 circuit breaker)
    elapsed = time.monotonic() - t_start
    ledger = PersistentHitlLedger()
    ledger.record_action(
        CommandIRRecord(
            intent_group_id=f"recon-invert-{output_dir.name}",
            intent="video-to-3d-inverse-reconstruction",
            elapsed_seconds=elapsed,
        ),
        domain="asset_3d",
    )

    if not getattr(args, "json", False):
        print("[Recon] Video-to-3D inverse reconstruction complete")
        for k, v in output_info.items():
            print(f"  {k}: {v}")

    return output_info


def _load_fgpp_exr_dir(
    fgpp_dir: Path,
    *,
    expected_frame_count: int | None = None,
) -> FgppReconConditioning:
    """Load an FGPP OpenEXR directory fail-closed for :class:`ReconPipeline`.

    Delegates to :func:`synapse.recon.pipeline.load_fgpp_recon_conditioning`,
    which calls ``import_fgpp(fgpp_dir, lazy=False)`` on the sequence directory
    and raises :class:`AssetNotFoundError` (20) or
    :class:`ContractValidationError` (10) on missing/corrupted inputs instead
    of silently falling back to ``{}``.
    """
    from synapse.recon.pipeline import load_fgpp_recon_conditioning

    return load_fgpp_recon_conditioning(
        fgpp_dir,
        expected_frame_count=expected_frame_count,
    )


def _write_obj(
    path: Path,
    vertices: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray | None = None,
) -> None:
    """Write a Wavefront OBJ file using vectorized NumPy serialization (zero Python loops)."""
    import io

    buf = io.StringIO()
    buf.write("# Synapse reconstructed mesh\n")
    v_arr = np.asarray(vertices, dtype=np.float64).reshape(-1, 3)
    if v_arr.size > 0:
        np.savetxt(buf, v_arr, fmt="v %.6f %.6f %.6f")
    has_uv = uvs is not None and np.asarray(uvs).size > 0
    if has_uv:
        uv_arr = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
        np.savetxt(buf, uv_arr, fmt="vt %.6f %.6f")
    f_arr = np.asarray(faces, dtype=np.int64)
    if f_arr.size > 0:
        f1 = f_arr + 1
        if f1.ndim == 2 and f1.shape[1] == 3:
            if has_uv:
                f_dup = np.repeat(f1, 2, axis=1)
                np.savetxt(buf, f_dup, fmt="f %d/%d %d/%d %d/%d")
            else:
                np.savetxt(buf, f1, fmt="f %d %d %d")
        elif f1.ndim == 2 and f1.shape[1] == 4:
            if has_uv:
                f_dup = np.repeat(f1, 2, axis=1)
                np.savetxt(buf, f_dup, fmt="f %d/%d %d/%d %d/%d %d/%d")
            else:
                np.savetxt(buf, f1, fmt="f %d %d %d %d")
    path.write_text(buf.getvalue(), encoding="utf-8")


def _cmd_recon_compress_3dgs(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Compress a 3D Gaussian Splat cloud (.npz) into a .s3dgs container (PR-200)."""
    from synapse.recon.gs_quantizer import GaussianSplatCloud, quantize_3dgs, save_s3dgs

    inp_raw = getattr(args, "input", None)
    if not inp_raw:
        raise ContractValidationError(
            "Missing required '--input' argument for compress-3dgs",
            agent_fix_hint="Provide '--input <cloud.npz>' containing xyz, sh_dc, scales, rotations, opacities.",
        )
    inp_path = Path(inp_raw)
    if not inp_path.is_file():
        raise AssetNotFoundError(
            f"Input 3DGS cloud file not found: {inp_path}",
            agent_fix_hint="Check the path passed to '--input'.",
        )

    out_path = Path(getattr(args, "output", "./output/cloud.s3dgs"))
    require_draco = bool(getattr(args, "require_draco", False))

    if inp_path.suffix.lower() != ".npz":
        raise ContractValidationError(
            f"Unsupported 3DGS input extension '{inp_path.suffix}'; expected '.npz'.",
            agent_fix_hint="Export 3DGS tensors using numpy.savez(..., xyz=..., sh_dc=..., scales=..., rotations=..., opacities=...).",
        )

    with np.load(inp_path, allow_pickle=False) as data:
        for req_key in ("xyz", "sh_dc", "scales", "rotations", "opacities"):
            if req_key not in data.files:
                raise ContractValidationError(
                    f"Missing required 3DGS array '{req_key}' in {inp_path}",
                    agent_fix_hint="Ensure archive defines xyz, sh_dc, scales, rotations, opacities.",
                )
        sh_rest = data["sh_rest"] if "sh_rest" in data.files else None
        cloud = GaussianSplatCloud(
            xyz=np.asarray(data["xyz"], dtype=np.float32),
            sh_dc=np.asarray(data["sh_dc"], dtype=np.float32),
            sh_rest=np.asarray(sh_rest, dtype=np.float32) if sh_rest is not None else None,
            scales=np.asarray(data["scales"], dtype=np.float32),
            rotations=np.asarray(data["rotations"], dtype=np.float32),
            opacities=np.asarray(data["opacities"], dtype=np.float32),
        )
    quantized = quantize_3dgs(cloud, require_draco=require_draco)
    saved_path = save_s3dgs(quantized, out_path)
    return {
        "output_path": str(saved_path),
        "num_gaussians": cloud.num_gaussians,
        "sh_band_count": cloud.sh_band_count,
        "raw_bytes": quantized.metrics.raw_bytes,
        "compressed_bytes": quantized.metrics.compressed_bytes,
        "compression_ratio": quantized.metrics.compression_ratio,
        "xyz_rmse": quantized.metrics.xyz_rmse,
        "psnr_delta_db": quantized.metrics.psnr_delta_db,
        "recon_vs_orig_psnr_db": quantized.metrics.recon_vs_orig_psnr_db,
        "draco_used": quantized.metrics.draco_used,
    }


def _cmd_recon_export_gltf_3dgs(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Export a 3DGS cloud (.ply/.npz/.s3dgs/.glb) into KHR_gaussian_splatting .glb."""
    from synapse.recon.gltf_splat import (
        export_gltf_gaussian_splat,
        load_any_3dgs_cloud,
    )

    inp_raw = getattr(args, "input", None)
    if not inp_raw:
        raise ContractValidationError(
            "Missing required '--input' argument for export-gltf-3dgs",
            agent_fix_hint="Provide '--input <cloud.ply|cloud.npz|cloud.s3dgs>'.",
        )
    out_path = Path(getattr(args, "output", "./output/cloud.glb"))
    compress_spz = bool(getattr(args, "compress_spz", False))
    cloud, _ = load_any_3dgs_cloud(inp_raw)
    resolved, report = export_gltf_gaussian_splat(
        cloud,
        out_path,
        compress_spz=compress_spz,
    )
    return {
        "output_path": str(resolved),
        "num_gaussians": report.num_gaussians,
        "sh_degree": report.sh_degree,
        "compressed_spz": report.compressed_spz,
        "raw_bytes": report.raw_bytes,
        "encoded_bytes": report.encoded_bytes,
        "compression_ratio": report.compression_ratio,
        "roundtrip_psnr_db": report.roundtrip_psnr_db,
    }


def _cmd_recon_convert_3dgs(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Convert bidirectionally between .ply, .glb (KHR_gaussian_splatting), .s3dgs, and .npz."""
    from synapse.recon.gltf_splat import convert_3dgs_asset

    inp_raw = getattr(args, "input", None)
    out_raw = getattr(args, "output", None)
    if not inp_raw or not out_raw:
        raise ContractValidationError(
            "Both '--input' and '--output' are required for convert-3dgs",
            agent_fix_hint="Run `synapse recon convert-3dgs --input in.ply --output out.glb`.",
        )
    compress_spz = bool(getattr(args, "compress_spz", False))
    report = convert_3dgs_asset(inp_raw, out_raw, compress_spz=compress_spz)
    return {
        "input_path": str(report.input_path),
        "output_path": str(report.output_path),
        "source_format": report.source_format,
        "target_format": report.target_format,
        "num_gaussians": report.num_gaussians,
        "sh_degree": report.sh_degree,
        "compressed_spz": report.compressed_spz,
        "input_bytes": report.input_bytes,
        "output_bytes": report.output_bytes,
        "compression_ratio": report.compression_ratio,
        "roundtrip_psnr_db": report.roundtrip_psnr_db,
    }


def _cmd_recon_export_glb(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Export skinned, multi-SubMesh composable human .glb and wardrobe_manifest.json."""
    from synapse.recon.composable_human import export_recon_dir_or_file_to_glb

    inp_raw = getattr(args, "input", None)
    if not inp_raw:
        raise ContractValidationError(
            "Missing required '--input' argument for recon export-glb",
            agent_fix_hint="Provide '--input <scene_or_mesh.json|.npz|recon_dir>' and '--output <character.glb>'.",
        )
    out_raw = getattr(args, "output", "./output/recon/character.glb")
    out_path = Path(out_raw)
    if out_path.suffix.lower() != ".glb":
        out_path = out_path / "character.glb"
    manifest_raw = getattr(args, "manifest_out", None)
    fps = float(getattr(args, "fps", 30.0))
    embed_textures = bool(getattr(args, "embed_textures", False))
    allow_unskinned = bool(getattr(args, "allow_unskinned", False))

    report = export_recon_dir_or_file_to_glb(
        inp_raw,
        out_path,
        manifest_path=manifest_raw,
        fps=fps,
        require_skinning=not allow_unskinned,
        embed_textures=embed_textures,
    )
    return report.to_dict()


def _cmd_recon_closed_loop(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run 5-step inverse rendering closed loop (RFC 0062).

    Orchestrates forward-guide -> target-video -> inverse-optimisation
    -> aligned-render -> scalpel-patch.
    """
    import numpy as np

    from synapse.recon.loop.closed_loop_runner import ClosedLoopRunner

    output_dir = Path(getattr(args, "output", "./output/closed-loop"))
    output_dir.mkdir(parents=True, exist_ok=True)
    max_iterations = int(getattr(args, "max_iterations", 5))
    n_preroll = int(getattr(args, "n_preroll", 0))
    backend_choice = str(getattr(args, "backend", "auto"))
    strict_backend = bool(getattr(args, "strict_backend", False))

    # Load frames — require real input (AUD-P0-01: no fake synthesis)
    video_path_raw = getattr(args, "video", None)
    if not video_path_raw:
        raise ContractValidationError(
            "Missing required '--video' argument for closed-loop",
            agent_fix_hint=(
                "Provide '--video <path>' pointing to a valid .npy "
                "file of shape (T, H, W, 3) float32."
            ),
        )
    if not Path(video_path_raw).is_file():
        raise AssetNotFoundError(
            f"Video frames file not found: {video_path_raw!r}",
            agent_fix_hint=(
                "Provide '--video <path>' pointing to an existing .npy "
                "file of shape (T, H, W, 3) float32."
            ),
        )
    frames = np.load(video_path_raw).astype(np.float32)

    t_count, h, w, _ = frames.shape

    # Real normals input required (H6-P1-05: no fake +Z synthesis)
    normals_path_raw = getattr(args, "normals", None)
    if not normals_path_raw:
        raise AssetNotFoundError(
            "Missing required '--normals' argument for closed-loop",
            agent_fix_hint=(
                "Provide '--normals <path>' pointing to an existing .npy "
                "file of shape (T, H, W, 3) float32."
            ),
        )
    if not Path(normals_path_raw).is_file():
        raise AssetNotFoundError(
            f"Normals file not found: {normals_path_raw!r}",
            agent_fix_hint=(
                "Provide '--normals <path>' pointing to an existing .npy "
                "file of shape (T, H, W, 3) float32."
            ),
        )
    normals = np.load(normals_path_raw).astype(np.float32)

    uv_maps_path_raw = getattr(args, "uv_maps", None)
    if uv_maps_path_raw:
        if not Path(uv_maps_path_raw).is_file():
            raise AssetNotFoundError(
                f"UV maps file not found: {uv_maps_path_raw!r}",
                agent_fix_hint=(
                    "Provide '--uv-maps <path>' pointing to an existing .npy "
                    "file of shape (T, H, W, 2) float32."
                ),
            )
        uv_maps = np.load(uv_maps_path_raw).astype(np.float32)
    else:
        uv_maps = np.zeros((t_count, h, w, 2), dtype=np.float32)
        u_lin = np.linspace(0.0, 1.0, w, dtype=np.float32)
        v_lin = np.linspace(0.0, 1.0, h, dtype=np.float32)
        uv_maps[:, :, :, 0] = u_lin[np.newaxis, np.newaxis, :]
        uv_maps[:, :, :, 1] = v_lin[np.newaxis, :, np.newaxis]

    from synapse.recon.loop.mitsuba_optimizer import InverseOptimConfig
    from synapse.recon.loop.types import LoopConfig

    loop_config = LoopConfig(
        n_preroll=n_preroll,
        max_iterations=max_iterations,
    )
    optim_config = InverseOptimConfig(
        max_iterations=max_iterations,
        renderer_backend=cast(
            Literal["auto", "mitsuba", "fulgur_slang_ad", "numpy_oracle"],
            backend_choice,
        ),
        strict_backend=strict_backend,
    )

    runner = ClosedLoopRunner(
        loop_config=loop_config,
        optim_config=optim_config,
    )
    result = runner.run(
        source_frames=frames,
        normals=normals,
        uv_maps=uv_maps,
    )

    # Save output
    np.save(str(output_dir / "output_frames.npy"), result.output_frames)
    diag = result.to_dict()
    diag_path = output_dir / "closed_loop_diagnostics.json"
    diag_path.write_text(
        json.dumps(diag, indent=2, default=str),
        encoding="utf-8",
    )

    output_info: dict[str, Any] = {
        "output_dir": str(output_dir),
        **diag,
    }

    if not getattr(args, "json", False):
        print("[Recon] Closed-loop inverse rendering complete")
        for k, v in output_info.items():
            if isinstance(v, dict):
                print(f"  {k}:")
                for sk, sv in v.items():
                    print(f"    {sk}: {sv}")
            else:
                print(f"  {k}: {v}")

    return output_info
