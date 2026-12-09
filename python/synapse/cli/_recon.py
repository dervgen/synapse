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
    ExitCode,
    Path,
    SynapseError,
    _run_with_json_mode,
    argparse,
    json,
    sys,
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
            exr_paths = export_recon_fgpp_sequence(
                frames=frames,
                camera_trajectory=result.camera_trajectory,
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


def _cmd_recon_run_interaction_experiment(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run RFC 0094 dual-actor interaction, tactile contact, and 65-bone GLB experiment CLI."""
    import hashlib
    import importlib
    import os

    from synapse.bridge.aether_bridge import has_aether_geo
    from synapse.bridge.foundary_client import (
        FoundaryRequest,
        FoundaryServiceName,
        HttpFoundaryTransport,
        encode_foundary_ndarray,
    )
    from synapse.errors import BackendUnavailableError
    from synapse.recon.composable_human import export_composable_human_glb
    from synapse.recon.flow_ingest import ingest_performance_video
    from synapse.recon.interaction_solver import solve_multi_actor_interaction
    from synapse.recon.io import load_video_frames
    from synapse.recon.tactile_solver import solve_tactile_contact_sequence

    prompt = str(getattr(args, "prompt", "Dramatic two-actor cheek touch in warm candlelight"))
    output_dir = Path(getattr(args, "output", "./output/interaction_experiment"))
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = float(getattr(args, "fps", 30.0))
    allow_mock = bool(getattr(args, "allow_mock", False))
    commercial_refused = bool(getattr(args, "commercial_refused", False))
    device_choice = str(getattr(args, "device", "auto"))
    cas_raw = getattr(args, "cas_dir", None)
    cas_dir = Path(str(cas_raw)) if cas_raw else None
    serving_url = str(
        getattr(args, "serving_url", None)
        or os.environ.get("DERVGEN_SERVING_URL", "")
        or os.environ.get("FOUNDARY_URL", "")
    ).strip()

    frames: np.ndarray | None = None
    video_raw = getattr(args, "video", None)
    if video_raw:
        vid_path = Path(str(video_raw))
        if not vid_path.exists():
            raise AssetNotFoundError(
                f"Video input not found: {video_raw!r}",
                agent_fix_hint="Pass a valid .npy/.mp4 path to '--video' or omit it to synthesize prompts.",
            )
        frames, vid_meta = load_video_frames(vid_path)
        if vid_meta.fps > 0:
            fps = float(vid_meta.fps)

    # 1. Policy routing + frame ingestion (explicit adult -> Exit 10; commercial refusal -> Wan+VACE)
    ingest_res = ingest_performance_video(
        prompt,
        frames=frames,
        fps=fps,
        commercial_refused=commercial_refused,
    )

    # 2. Query serving services via Foundary/HTTP data plane (zero reverse import of dervgen_serving)
    required_services: tuple[FoundaryServiceName, ...] = (
        "multi_hmr",
        "buddi",
        "hamer",
        "smirk",
    )
    serving_outputs: dict[str, Any] = {}
    if serving_url:
        transport = HttpFoundaryTransport(
            serving_url=serving_url,
            allow_loopback=True,
        )
        encoded_frames = encode_foundary_ndarray(ingest_res.frames)
        for svc in required_services:
            req = FoundaryRequest(
                service=svc,
                inputs={"frames": encoded_frames},
                params={"fps": fps},
            )
            resp = transport.submit(req)
            serving_outputs[svc] = dict(resp.outputs)
    elif allow_mock:
        for svc in required_services:
            serving_outputs[svc] = {
                "service": svc,
                "weights_loaded": False,
                "mode": "mock",
                "frame_count": int(ingest_res.frames.shape[0]),
            }
    else:
        raise BackendUnavailableError(
            "Interaction experiment requires a reachable dervgen_serving HTTP endpoint "
            "for multi_hmr/buddi/hamer/smirk, or --allow-mock for offline synthetic mode.",
            agent_fix_hint=(
                "Start dervgen-serving with CAS weights mounted and pass --serving-url "
                "(or set DERVGEN_SERVING_URL / FOUNDARY_URL), or pass --allow-mock in "
                "isolated test harnesses."
            ),
            details={
                "services": list(required_services),
                "cas_dir": str(cas_dir) if cas_dir is not None else "",
            },
        )

    # 3. Dual-actor SDF proxy de-penetration solver
    n_pts = 64
    theta = np.linspace(0.2, np.pi - 0.2, 8)
    phi = np.linspace(0.0, 2.0 * np.pi, 8, endpoint=False)
    tt, pp = np.meshgrid(theta, phi, indexing="ij")
    base_cloud = (
        np.stack(
            [
                0.18 * np.sin(tt) * np.cos(pp),
                0.85 + 0.75 * np.cos(tt),
                0.16 * np.sin(tt) * np.sin(pp),
            ],
            axis=-1,
        )
        .reshape(n_pts, 3)
        .astype(np.float32)
    )
    actor_a = base_cloud + np.array([-0.02, 0.0, 0.0], dtype=np.float32)
    actor_b = base_cloud + np.array([0.02, 0.0, 0.0], dtype=np.float32)
    inter_res = solve_multi_actor_interaction(
        actor_a,
        actor_b,
        max_iters=40,
        clearance_m=0.012,
        device=device_choice,
    )
    if inter_res.final_interpenetration_ratio >= 0.005:
        raise ContractValidationError(
            f"Dual-actor interpenetration {inter_res.final_interpenetration_ratio:.4f} >= 0.005.",
            agent_fix_hint="Increase solver iterations or actor separation clearance.",
        )

    # 4. Tactile surface contact tracking
    t_steps = max(4, int(ingest_res.frames.shape[0]))
    cheek_pts = np.stack(
        [
            np.linspace(-0.04, 0.06, 8, dtype=np.float32),
            np.full(8, 1.48, dtype=np.float32),
            np.full(8, 0.08, dtype=np.float32),
        ],
        axis=1,
    )
    cheek_nrm = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (8, 1))
    hand_traj = np.stack(
        [
            np.linspace(-0.03, 0.05, t_steps, dtype=np.float32),
            np.full(t_steps, 1.48, dtype=np.float32),
            np.concatenate(
                [
                    np.array([0.095], dtype=np.float32),
                    np.full(max(1, t_steps - 2), 0.077, dtype=np.float32),
                    np.array([0.092], dtype=np.float32),
                ]
            )[:t_steps],
        ],
        axis=1,
    )
    tactile_res = solve_tactile_contact_sequence(
        hand_traj,
        cheek_pts,
        cheek_nrm,
        fps=fps,
        zone_hint="cheek",
    )
    tactile_path = output_dir / "tactile_events.json"
    tactile_path.write_text(json.dumps(tactile_res.to_dict(), indent=2), encoding="utf-8")

    # 5. Export 65-bone + ARKit52 MorphTarget GLB when requested & @aether//geo is loaded
    want_glb = bool(getattr(args, "export_glb", True))
    glb_info: dict[str, Any] = {"glb_exported": False, "bone_count": 0, "morph_target_count": 0}
    if want_glb and has_aether_geo():
        n_lat, n_lon = 10, 12
        g_tt, g_pp = np.meshgrid(
            np.linspace(0.08, np.pi - 0.08, n_lat),
            np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False),
            indexing="ij",
        )
        verts = np.stack(
            [
                (0.28 * np.sin(g_tt) * np.cos(g_pp)).reshape(-1),
                (0.85 * np.cos(g_tt) + 0.90).reshape(-1),
                (0.24 * np.sin(g_tt) * np.sin(g_pp)).reshape(-1),
            ],
            axis=1,
        ).astype(np.float64)
        idx_g = np.arange(n_lat * n_lon, dtype=np.int32).reshape(n_lat, n_lon)
        r0, r1 = idx_g[:-1, :], idx_g[1:, :]
        f1 = np.stack([r0, r1, np.roll(r0, -1, axis=1)], axis=-1).reshape(-1, 3)
        f2 = np.stack([np.roll(r0, -1, axis=1), r1, np.roll(r1, -1, axis=1)], axis=-1).reshape(
            -1, 3
        )
        faces = np.concatenate([f1, f2], axis=0).astype(np.int32)
        report = export_composable_human_glb(
            glb_path=output_dir / "character.glb",
            manifest_path=output_dir / "wardrobe_manifest.json",
            vertices=verts,
            faces=faces,
            fps=fps,
            require_skinning=True,
            auto_synth_skinning=True,
            include_arkit52_morphs=True,
        )
        glb_info = {
            "glb_exported": True,
            "character_glb": str(report.glb_path),
            "wardrobe_manifest": str(report.manifest_path),
            "bone_count": report.bone_count,
            "morph_target_count": report.morph_target_count,
            "submesh_count": report.submesh_count,
            "has_u16_joints": report.has_u16_joints,
        }

    cuda_available = False
    try:
        torch_mod: Any = importlib.import_module("torch")
        cuda_available = bool(torch_mod.cuda.is_available())
    except ImportError:
        cuda_available = False

    weights_loaded = all(bool(v.get("weights_loaded", False)) for v in serving_outputs.values())
    payload: dict[str, Any] = {
        "status": "ok",
        "output_dir": str(output_dir),
        "policy_state": ingest_res.policy_state,
        "fallback_route": ingest_res.fallback_route,
        "shot_cuts": ingest_res.shot_cuts,
        "weights_mode": "real_cas" if weights_loaded else "mock",
        "cuda_available": cuda_available,
        "device": inter_res.device,
        "serving_services": sorted(serving_outputs.keys()),
        "interaction": inter_res.to_dict(),
        "tactile_events_path": str(tactile_path),
        "tactile_events_sha256": hashlib.sha256(tactile_path.read_bytes()).hexdigest(),
        "tactile_summary": tactile_res.to_dict(),
        **glb_info,
    }
    report_path = output_dir / "experiment_report.json"
    report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["experiment_report"] = str(report_path)
    return payload


def _cmd_recon_track_combat_weapons(
    args: argparse.Namespace,
) -> dict[str, Any]:
    """Run RFC 0096 high-speed martial-arts motion deblur and multi-weapon 6DoF tracking CLI."""
    from synapse.recon.combat_tracking import (
        SUPPORTED_WEAPON_KINDS,
        WeaponKind,
        deblur_combat_frames,
        estimate_multi_weapon_6dof,
    )
    from synapse.recon.io import load_video_frames

    output_dir = Path(getattr(args, "output", "./output/combat_tracking"))
    output_dir.mkdir(parents=True, exist_ok=True)
    fps = float(getattr(args, "fps", 60.0))
    subframe_factor = int(getattr(args, "subframe_factor", 2))
    device_choice = str(getattr(args, "device", "auto"))
    demo_mode = bool(getattr(args, "demo_sequence", False))

    weapon_raw = str(getattr(args, "weapon_kinds", "") or "").strip()
    requested_kinds: list[WeaponKind] | None = None
    if weapon_raw:
        parsed_kinds: list[WeaponKind] = []
        for item in weapon_raw.split(","):
            tok = item.strip()
            if tok:
                matched = next((w for w in SUPPORTED_WEAPON_KINDS if w == tok), None)
                if matched is None:
                    raise ContractValidationError(
                        f"Unsupported weapon kind {tok!r}; expected one of {SUPPORTED_WEAPON_KINDS}.",
                        agent_fix_hint="Pass valid comma-separated --weapon-kinds.",
                    )
                parsed_kinds.append(matched)
        requested_kinds = parsed_kinds

    if demo_mode:
        t_cnt, h, w = 8, 64, 64
        frames = np.zeros((t_cnt, h, w, 3), dtype=np.uint8)
        yy, xx = np.mgrid[:h, :w]
        for idx in range(t_cnt):
            cx = 16 + idx * 4
            cy = 32
            blade = (np.abs(yy - cy) <= 2) & (xx >= cx - 8) & (xx <= cx + 10)
            frames[idx, blade] = np.array([235, 240, 245], dtype=np.uint8)
        ts = np.arange(t_cnt, dtype=np.float32) / max(fps, 1.0)
        keypoints: dict[str, Any] = {}
        for k_i, wkind in enumerate(SUPPORTED_WEAPON_KINDS):
            angle = ts * (2.5 + 0.3 * k_i)
            hilt = np.stack(
                [
                    0.2 * np.cos(angle) + k_i * 0.4,
                    np.full(t_cnt, 1.2, dtype=np.float32),
                    0.2 * np.sin(angle),
                ],
                axis=1,
            )
            tip = hilt + np.stack(
                [
                    0.8 * np.cos(angle + 0.4),
                    np.full(t_cnt, 0.3, dtype=np.float32),
                    0.8 * np.sin(angle + 0.4),
                ],
                axis=1,
            )
            keypoints[wkind] = {
                "hilt": hilt.tolist(),
                "tip": tip.tolist(),
                "confidence": [0.95] * t_cnt,
            }
    else:
        video_raw = getattr(args, "video", None)
        if not video_raw:
            raise AssetNotFoundError(
                "Missing required '--video' argument for track-combat-weapons.",
                agent_fix_hint="Pass '--video <path>' or use '--demo-sequence' for synthetic martial-arts validation.",
            )
        vid_path = Path(str(video_raw))
        if not vid_path.exists():
            raise AssetNotFoundError(
                f"Video file not found: {video_raw!r}",
                agent_fix_hint="Provide existing '--video <path>'.",
            )
        frames, vid_meta = load_video_frames(vid_path)
        if vid_meta.fps > 0:
            fps = float(vid_meta.fps)

        kp_raw = getattr(args, "keypoints_json", None)
        if not kp_raw:
            raise ContractValidationError(
                "Missing required '--keypoints-json' for combat weapon tracking (NEG-133-02).",
                agent_fix_hint="Provide '--keypoints-json <path>' with weapon hilt/tip/confidence tracks.",
            )
        kp_path = Path(str(kp_raw))
        if not kp_path.is_file():
            raise AssetNotFoundError(
                f"Keypoints JSON not found: {kp_raw!r}",
                agent_fix_hint="Provide valid '--keypoints-json <path>'.",
            )
        keypoints = json.loads(kp_path.read_text(encoding="utf-8"))

    blur_kernel: np.ndarray | None = None
    kernel_raw = getattr(args, "blur_kernel_json", None)
    if kernel_raw:
        k_path = Path(str(kernel_raw))
        if not k_path.is_file():
            raise AssetNotFoundError(
                f"Blur kernel JSON not found: {kernel_raw!r}",
                agent_fix_hint="Provide valid '--blur-kernel-json <path>'.",
            )
        blur_kernel = np.asarray(json.loads(k_path.read_text(encoding="utf-8")), dtype=np.float32)

    deblur_res = deblur_combat_frames(
        frames,
        blur_kernel=blur_kernel,
        device=device_choice,
    )
    track_res = estimate_multi_weapon_6dof(
        deblur_res.frames,
        keypoints,
        weapon_kinds=requested_kinds,
        fps=fps,
        subframe_factor=subframe_factor,
    )

    tracks_path = output_dir / "combat_weapon_tracks.json"
    tracks_path.write_text(json.dumps(track_res.to_dict(), indent=2), encoding="utf-8")

    summary_tracks = {
        k: {
            "subframe_count": int(v.poses_se3.shape[0]),
            "is_continuous": bool(v.is_continuous),
            "max_position_jump_m": float(v.max_position_jump_m),
            "max_angular_jump_deg": float(v.max_angular_jump_deg),
            "peak_tip_speed_mps": float(v.peak_tip_speed_mps),
        }
        for k, v in track_res.tracks.items()
    }
    return {
        "status": "ok",
        "output_dir": str(output_dir),
        "tracks_json": str(tracks_path),
        "deblur": deblur_res.to_dict(),
        "fps": track_res.fps,
        "subframe_factor": track_res.subframe_factor,
        "used_aether_c2": track_res.used_aether_c2,
        "weapon_count": len(track_res.tracks),
        "tracks_summary": summary_tracks,
    }


def register_recon_subparser(
    subparsers: argparse._SubParsersAction,  # type: ignore[type-arg]
    json_parent: argparse.ArgumentParser | None = None,
) -> argparse.ArgumentParser:
    """Register the ``recon`` subcommand tree."""
    parents = [json_parent] if json_parent is not None else []
    recon_parser = subparsers.add_parser(
        "recon",
        help="3D reconstruction and inverse rendering commands",
        parents=parents,
    )
    recon_sub = recon_parser.add_subparsers(
        dest="recon_command",
    )

    recon_invert = recon_sub.add_parser(
        "invert-video",
        help="Inverse video-to-3D reconstruction (RFC 0060)",
        parents=parents,
    )
    recon_invert.add_argument(
        "--video",
        default=None,
        help="Path to .mp4/.mov/.mkv/.webm video, image directory, or .npy/.npz frames (T, H, W, 3)",
    )
    recon_invert.add_argument(
        "--fgpp-dir",
        default=None,
        help="Optional FGPP directory for re-ingestion",
    )
    recon_invert.add_argument(
        "--output",
        "-o",
        default="./output/recon",
        help="Output directory for reconstruction results",
    )
    recon_invert.add_argument(
        "--target-faces",
        type=int,
        default=1500,
        help="Target face count for quad mesh (default: 1500)",
    )
    recon_invert.add_argument(
        "--skeleton",
        default=None,
        help="Path to skeleton template JSON (Redline #3: fail-closed on missing)",
    )
    recon_invert.add_argument(
        "--fgpp-out",
        default=None,
        help="Optional output directory to re-export 15-channel FGPP EXR sequence",
    )
    recon_invert.add_argument(
        "--inverse-backend",
        choices=["classical", "diffusion_renderer", "dual_track"],
        default="classical",
        help="Inverse rendering backend for albedo/G-buffer decomposition (default: classical)",
    )
    recon_invert.add_argument(
        "--mode",
        choices=["standard", "default", "composable_human"],
        default="standard",
        help="Output packaging mode: standard or composable_human (character.glb + wardrobe_manifest.json)",
    )
    recon_invert.add_argument(
        "--priors-json",
        default=None,
        help="Optional precomputed 15-class human_parsing priors JSON file for composable_human mode",
    )
    recon_invert.add_argument(
        "--require-serving",
        action="store_true",
        help="Fail closed with Exit 30 if Foundary/dervgen_serving priors endpoint is unavailable",
    )

    recon_closed_loop = recon_sub.add_parser(
        "closed-loop",
        help="Run 5-step inverse rendering closed loop (RFC 0062)",
        parents=parents,
    )
    recon_closed_loop.add_argument(
        "--video",
        default=None,
        help="Path to video frames .npy file (T, H, W, 3) float32",
    )
    recon_closed_loop.add_argument(
        "--normals",
        default=None,
        help="Path to surface normals .npy file (T, H, W, 3) float32",
    )
    recon_closed_loop.add_argument(
        "--uv-maps",
        default=None,
        help="Path to UV maps .npy file (T, H, W, 2) float32",
    )
    recon_closed_loop.add_argument(
        "--output",
        "-o",
        default="./output/closed-loop",
        help="Output directory for closed-loop results",
    )
    recon_closed_loop.add_argument(
        "--max-iterations",
        type=int,
        default=5,
        help="Max inverse optimisation iterations (default: 5)",
    )
    recon_closed_loop.add_argument(
        "--n-preroll",
        type=int,
        default=0,
        choices=[0, 4, 8],
        help="Number of preroll frames (default: 0)",
    )
    recon_closed_loop.add_argument(
        "--backend",
        choices=["auto", "fulgur_slang_ad", "mitsuba", "numpy_oracle"],
        default="auto",
        help="Inverse rendering backend selector (default: auto)",
    )
    recon_closed_loop.add_argument(
        "--strict-backend",
        action="store_true",
        default=False,
        help="Fail closed with exit 30 if selected GPU/Slang backend is unavailable",
    )

    recon_compress = recon_sub.add_parser(
        "compress-3dgs",
        help="Quantize and compress 3DGS SH/covariance attributes into .s3dgs (PR-200)",
        parents=parents,
    )
    recon_compress.add_argument(
        "--input",
        "-i",
        default=None,
        help="Input .npz containing 3DGS tensors (xyz, sh_dc, [sh_rest], scales, rotations, opacities)",
    )
    recon_compress.add_argument(
        "--output",
        "-o",
        default="./output/cloud.s3dgs",
        help="Output .s3dgs container path",
    )
    recon_compress.add_argument(
        "--require-draco",
        action="store_true",
        default=False,
        help="Require @aether//compress Draco encoder and exit 30 if unavailable",
    )

    recon_export_gltf = recon_sub.add_parser(
        "export-gltf-3dgs",
        help="Export 3DGS cloud (.ply/.npz/.s3dgs) to KHR_gaussian_splatting .glb (M59)",
        parents=parents,
    )
    recon_export_gltf.add_argument(
        "--input",
        "-i",
        default=None,
        help="Input 3DGS path (.ply, .npz, .s3dgs, or .glb)",
    )
    recon_export_gltf.add_argument(
        "--output",
        "-o",
        default="./output/cloud.glb",
        help="Output .glb path",
    )
    recon_export_gltf.add_argument(
        "--compress-spz",
        action="store_true",
        default=False,
        help="Encode with compact SPZ v2 payload (KHR_gaussian_splatting_compression_spz_2)",
    )

    recon_convert = recon_sub.add_parser(
        "convert-3dgs",
        help="Bidirectional conversion between .ply, .glb (KHR_gaussian_splatting), .s3dgs, and .npz",
        parents=parents,
    )
    recon_convert.add_argument(
        "--input",
        "-i",
        default=None,
        help="Source 3DGS file (.ply, .glb, .s3dgs, .npz)",
    )
    recon_convert.add_argument(
        "--output",
        "-o",
        default=None,
        help="Target 3DGS file (.glb, .ply, .s3dgs, .npz)",
    )
    recon_convert.add_argument(
        "--compress-spz",
        action="store_true",
        default=False,
        help="Use compact SPZ v2 payload when targeting .glb",
    )
    recon_export_glb = recon_sub.add_parser(
        "export-glb",
        help="Export skinned multi-SubMesh composable human .glb + wardrobe_manifest.json (PR-125-06)",
        parents=parents,
    )
    recon_export_glb.add_argument(
        "--input",
        "-i",
        default=None,
        help="Input payload (.json SceneIR/mesh dict, .npz mesh bundle, or recon dir)",
    )
    recon_export_glb.add_argument(
        "--output",
        "-o",
        default="./output/recon/character.glb",
        help="Output .glb path (or directory)",
    )
    recon_export_glb.add_argument(
        "--manifest-out",
        default=None,
        help="Optional explicit wardrobe_manifest.json output path",
    )
    recon_export_glb.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Animation clip frame rate (default: 30.0)",
    )
    recon_export_glb.add_argument(
        "--embed-textures",
        action="store_true",
        default=False,
        help="Embed resolved PNG PBR textures inside binary .glb",
    )
    recon_export_glb.add_argument(
        "--allow-unskinned",
        action="store_true",
        default=False,
        help="Allow unskinned export (disabled by default for composable human contract)",
    )

    recon_inter = recon_sub.add_parser(
        "run-interaction-experiment",
        help="Run RFC 0094 dual-actor interaction, tactile tracking, and GLB experiment",
        parents=parents,
    )
    recon_inter.add_argument(
        "--prompt",
        default="Dramatic two-actor cheek touch in warm candlelight",
        help="Dramatic staging prompt for flow_ingest policy router",
    )
    recon_inter.add_argument(
        "--video",
        default=None,
        help="Optional input video or .npy/.npz frame array",
    )
    recon_inter.add_argument(
        "--output",
        "-o",
        default="./output/interaction_experiment",
        help="Output artifact directory",
    )
    recon_inter.add_argument(
        "--cas-dir",
        default=None,
        help="Override CAS weights root directory",
    )
    recon_inter.add_argument(
        "--serving-url",
        default=None,
        help="Optional dervgen_serving HTTP endpoint URL (or set DERVGEN_SERVING_URL / FOUNDARY_URL)",
    )
    recon_inter.add_argument(
        "--allow-mock",
        action="store_true",
        default=False,
        help="Permit deterministic synthetic serving outputs in isolated CPU tests",
    )
    recon_inter.add_argument(
        "--commercial-refused",
        action="store_true",
        default=False,
        help="Simulate commercial API safety refusal to test Wan+VACE fallback routing",
    )
    recon_inter.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Execution device for interaction solver",
    )
    recon_inter.add_argument(
        "--export-glb",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Export 65-bone + ARKit52 GLB when aether_geo is available",
    )
    recon_inter.add_argument(
        "--fps",
        type=float,
        default=30.0,
        help="Sequence frame rate (default: 30.0)",
    )

    recon_combat = recon_sub.add_parser(
        "track-combat-weapons",
        help="Run RFC 0096 high-speed combat motion deblur and multi-weapon 6DoF tracking",
        parents=parents,
    )
    recon_combat.add_argument(
        "--video",
        default=None,
        help="Input .npy/.mp4 martial-arts video frames",
    )
    recon_combat.add_argument(
        "--keypoints-json",
        default=None,
        help="JSON file mapping weapon kind to hilt/tip/confidence arrays",
    )
    recon_combat.add_argument(
        "--blur-kernel-json",
        default=None,
        help="Optional 2D PSF blur kernel JSON override",
    )
    recon_combat.add_argument(
        "--weapon-kinds",
        default="",
        help="Comma-separated weapon kinds (sword,flexible_sword,spear,nunchaku,firearm)",
    )
    recon_combat.add_argument(
        "--fps",
        type=float,
        default=60.0,
        help="Source camera FPS (default: 60.0)",
    )
    recon_combat.add_argument(
        "--subframe-factor",
        type=int,
        default=2,
        help="Sub-frame temporal resampling factor (default: 2)",
    )
    recon_combat.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default="auto",
        help="Execution device for directional deblurring",
    )
    recon_combat.add_argument(
        "--demo-sequence",
        action="store_true",
        default=False,
        help="Run on built-in synthetic blurred martial-arts sequence with 5 weapons",
    )
    recon_combat.add_argument(
        "--output",
        "-o",
        default="./output/combat_tracking",
        help="Output directory for combat weapon tracks",
    )

    # PLAN-0141 PR-141-06: synapse recon eval-e2e
    recon_e2e = recon_sub.add_parser(
        "eval-e2e",
        help="Run PLAN-0141 E2E-ReconRig-Bench Stage 1->5 evaluation with Delta Attribution",
        parents=parents,
    )
    recon_e2e.add_argument("--task-id", default="T-E2E-CLI", help="Evaluation task ID")
    recon_e2e.add_argument(
        "--suite",
        choices=["E1", "E2", "E3", "E4"],
        default="E2",
        help="E2E-ReconRig-Bench bucket (E1..E4)",
    )
    recon_e2e.add_argument("--model-id", default="trellis2", help="Stage 1 recon model ID")
    recon_e2e.add_argument(
        "--oracle-injection",
        choices=["none", "stage1_gt", "stage2_gt", "stage3_gt", "stage4_gt"],
        default="none",
        help="Optional GT stage injection for Delta Attribution",
    )
    recon_e2e.add_argument(
        "--pred-mesh", default=None, help="Predicted mesh path (.glb/.fmesh.bin)"
    )
    recon_e2e.add_argument("--gt-mesh", default=None, help="Ground-truth mesh path")
    recon_e2e.add_argument("--pred-rig", default=None, help="Predicted rig JSON/GLB path")
    recon_e2e.add_argument("--gt-rig", default=None, help="Ground-truth rig JSON/GLB path")
    recon_e2e.add_argument(
        "--stage-metrics-json",
        default=None,
        help="Optional JSON file containing precomputed per-stage metrics",
    )
    recon_e2e.add_argument(
        "--output-dir", "-o", default=None, help="Output directory for JSON/HTML report"
    )
    recon_e2e.add_argument(
        "--html", action="store_true", default=False, help="Emit HTML summary report"
    )
    recon_e2e.add_argument(
        "--fail-on-gate",
        action="store_true",
        default=False,
        help="Exit with code 40 (QualityGateError) when any E2E gate fails",
    )

    recon_motion = recon_sub.add_parser(
        "extract-motion",
        help="Extract world-grounded 3D human motion from video with optional dual GLB+UsdSkel export",
        parents=parents,
    )
    recon_motion.add_argument(
        "--video",
        required=True,
        help="Input .mp4/.mov/.npy video or image sequence directory",
    )
    recon_motion.add_argument(
        "--backend",
        choices=["gvhmr", "prompthmr", "wham", "sam3d_body"],
        default="gvhmr",
        help="World-grounded 3D motion capture backend (default: gvhmr)",
    )
    recon_motion.add_argument(
        "--camera-mode",
        choices=["auto", "static", "moving"],
        default="auto",
        help="Camera motion assumption for SLAM / world alignment (default: auto)",
    )
    recon_motion.add_argument(
        "--hero-glb",
        default=None,
        help="Optional rigged Hero .glb to retarget and export synchronized .glb + .usda UsdSkel",
    )
    recon_motion.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional FPS override",
    )
    recon_motion.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame count cap",
    )
    recon_motion.add_argument(
        "--output",
        "-o",
        default="./output/motion_extract",
        help="Output directory for motion.npz, camera_trajectory.json, and animated assets",
    )
    recon_motion.add_argument(
        "--allow-mock",
        action="store_true",
        default=False,
        help="Permit synthetic oracle motion in isolated CPU tests when no GPU worker is set",
    )
    recon_motion.add_argument(
        "--strict-slip-gate",
        action="store_true",
        default=False,
        help="Fail with exit 40 if post-IK foot sliding exceeds 0.5 cm",
    )

    recon_t2m = recon_sub.add_parser(
        "text-to-motion",
        help="Generate grounded SMPL22 3D human motion from text via HY-Motion 1.0 (SYN-RFC-0075)",
        parents=parents,
    )
    recon_t2m.add_argument("--prompt", required=True, help="Text description of target motion")
    recon_t2m.add_argument(
        "--model",
        choices=["hy_motion_1_0", "hy_motion_1_0_lite"],
        default="hy_motion_1_0_lite",
        help="HY-Motion 1.0 model variant (default: hy_motion_1_0_lite)",
    )
    recon_t2m.add_argument(
        "--duration",
        type=float,
        default=4.0,
        help="Clip duration in seconds [0.67..12.0] at 30 fps (default: 4.0)",
    )
    recon_t2m.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    recon_t2m.add_argument(
        "--serving-url",
        default=None,
        help="dervgen_serving base URL (e.g. http://127.0.0.1:8080)",
    )
    recon_t2m.add_argument(
        "--stats-dir",
        default=None,
        help="Optional directory containing Mean.npy and Std.npy",
    )
    recon_t2m.add_argument(
        "--territory",
        default=None,
        help="Explicit ISO-3166-1 alpha-2 territory (EU-27/UK/GB/KR excluded per License §5(c))",
    )
    recon_t2m.add_argument(
        "--allow-restricted-community",
        action="store_true",
        default=False,
        help="Explicitly opt into Tencent HY-Motion 1.0 Community License terms",
    )
    recon_t2m.add_argument(
        "--commercial-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce commercial-only policy (default: True; blocks community-only HY-Motion)",
    )
    recon_t2m.add_argument(
        "--mau-estimate",
        type=int,
        default=None,
        help="Optional product MAU estimate checked against 1,000,000 License §4 ceiling",
    )
    recon_t2m.add_argument(
        "--output",
        "-o",
        default="./output/text_to_motion",
        help="Output directory for motion.npz and metadata.json",
    )
    recon_t2m.add_argument(
        "--strict-slip-gate",
        action="store_true",
        default=False,
        help="Fail with exit 40 if post-IK foot sliding exceeds 0.5 cm",
    )
    recon_t2m.add_argument(
        "--allow-mock",
        action="store_true",
        default=False,
        help="Permit synthetic o6dp fixture in offline CPU unit tests",
    )

    recon_face_tex = recon_sub.add_parser(
        "face-texture",
        help="Reconstruct facial OpenPBR MaterialIR v2 texture pack from image, multi-view, or video (SYN-RFC-0072)",
        parents=parents,
    )
    recon_face_tex.add_argument(
        "--input",
        "-i",
        required=True,
        help="Input portrait image (.png/.jpg/.npy), multi-view directory, or video (.mp4/.mov)",
    )
    recon_face_tex.add_argument(
        "--mode",
        choices=["single_image", "multi_view", "video"],
        default="single_image",
        help="Input modality (default: single_image)",
    )
    recon_face_tex.add_argument(
        "--recipe",
        choices=[
            "cpu_classical",
            "cpu_gnm",
            "gpu_commercial",
            "gpu_commercial_gnm",
            "gpu_sota_research",
        ],
        default="cpu_classical",
        help="Facial texture reconstruction recipe lane (default: cpu_classical)",
    )
    recon_face_tex.add_argument(
        "--uv-space",
        choices=["dervgen_head_v1", "gnm_v3", "flame_2023", "mpfb2_head", "metahuman_compat"],
        default="dervgen_head_v1",
        help="Target canonical head UV layout (default: dervgen_head_v1)",
    )
    recon_face_tex.add_argument(
        "--fitting-backend",
        default=None,
        help="Optional explicit 3D head fitting backend override (e.g. gnm_ba, face_gnm_fit)",
    )
    recon_face_tex.add_argument(
        "--gnm-weights",
        default=None,
        help="Optional path to official gnm_head.npz weights (Apache-2.0)",
    )
    recon_face_tex.add_argument(
        "--resolution",
        type=int,
        default=2048,
        help="Output UV texture resolution (power of two in 64..4096, default: 2048)",
    )
    recon_face_tex.add_argument(
        "--normal-convention",
        choices=["opengl_plus_y", "directx_minus_y"],
        default="opengl_plus_y",
        help="Tangent-space normal Y convention (default: opengl_plus_y)",
    )
    recon_face_tex.add_argument(
        "--commercial-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enforce commercial-only license gate (NEG-FT01, default: True)",
    )
    recon_face_tex.add_argument(
        "--extract-wrinkles",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extract dynamic ARKit52 wrinkle normal maps (default: True)",
    )
    recon_face_tex.add_argument(
        "--extract-eye",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Extract de-glinted iris sub-pack (default: True)",
    )
    recon_face_tex.add_argument(
        "--export-exr",
        action="store_true",
        help="Also export linear 16F OpenEXR albedo and displacement maps",
    )
    recon_face_tex.add_argument(
        "--attach-glb",
        default=None,
        help="Optional ComposableHuman .glb to attach reconstructed facial MaterialIR v2 metadata",
    )
    recon_face_tex.add_argument(
        "--serving-url",
        default=None,
        help="Optional dervgen_serving URL for GPU facial inference",
    )
    recon_face_tex.add_argument(
        "--output",
        "-o",
        default="./output/face_texture",
        help="Output directory for PNG/EXR textures, material_ir_v2.json, and manifest",
    )

    recon_sub.add_parser(
        "list-domains",
        help="List registered 3D reconstruction DomainPacks (Common Backbone + Domain Packs)",
        parents=parents,
    )

    recon_domain = recon_sub.add_parser(
        "run-domain",
        help="Run unified 6-stage domain-aware 3D reconstruction & L1 self-healing from an AssetReconSpec JSON",
        parents=parents,
    )
    recon_domain.add_argument(
        "--spec",
        required=True,
        help="Path to dervgen.asset_recon_spec.v1 JSON file",
    )
    recon_domain.add_argument(
        "--input-dir",
        default=None,
        help="Path to real input mesh (.obj/.npz) or directory containing mesh/views",
    )
    recon_domain.add_argument(
        "--mesh",
        default=None,
        help="Optional path to a real input mesh (.obj/.npz) for domain evaluation & L1 repair",
    )
    recon_domain.add_argument(
        "--views-dir",
        default=None,
        help="Optional directory of multi-view RGBA/RGB images (.png/.npy)",
    )
    recon_domain.add_argument(
        "--serving-url",
        default="",
        help="Optional dervgen_serving HTTP URL for real S2 3D generation (or DERVGEN_SERVING_URL)",
    )
    recon_domain.add_argument(
        "--procedural-smoke",
        action="store_true",
        default=False,
        help="Explicitly allow deterministic procedural fixture context for smoke/CI verification",
    )
    recon_domain.add_argument(
        "--inject-degradation",
        action="store_true",
        default=False,
        help="Inject domain-specific defects on procedural inputs to exercise Tier-0 L1 self-healing",
    )
    recon_domain.add_argument(
        "--output-dir",
        "-o",
        default=None,
        help="Optional output directory to write domain_run_result.json",
    )
    return cast(argparse.ArgumentParser, recon_parser)


def _cmd_recon_text_to_motion(args: argparse.Namespace) -> dict[str, Any]:
    """Generate grounded SMPL22 3D human motion from text via HY-Motion 1.0 (SYN-RFC-0075)."""
    from synapse.recon.hymotion_client import (
        HyMotionModelId,
        TextToMotionConfig,
        generate_text_to_motion,
    )

    model_raw = str(getattr(args, "model", "hy_motion_1_0_lite")).strip().lower()
    model_id: HyMotionModelId = (
        "hy_motion_1_0" if model_raw == "hy_motion_1_0" else "hy_motion_1_0_lite"
    )
    cfg = TextToMotionConfig(
        model_id=model_id,
        duration_sec=float(getattr(args, "duration", 4.0)),
        seed=int(getattr(args, "seed", 42)),
        serving_url=getattr(args, "serving_url", None),
        stats_dir=getattr(args, "stats_dir", None),
        output_dir=Path(str(getattr(args, "output", "./output/text_to_motion"))),
        commercial_only=bool(getattr(args, "commercial_only", True)),
        allow_restricted_community=bool(getattr(args, "allow_restricted_community", False)),
        territory=getattr(args, "territory", None),
        mau_estimate=getattr(args, "mau_estimate", None),
        strict_slip_gate=bool(getattr(args, "strict_slip_gate", False)),
        allow_mock=bool(getattr(args, "allow_mock", False)),
    )
    res = generate_text_to_motion(str(getattr(args, "prompt", "")), config=cfg)
    summary = res.to_summary_dict()
    summary["status"] = "ok"
    return summary


def _cmd_recon_extract_motion(args: argparse.Namespace) -> dict[str, Any]:
    """Extract world-grounded 3D skeleton motion and optionally export dual GLB + UsdSkel."""
    from synapse.recon.glb_anim_injector import inject_motion_into_glb
    from synapse.recon.motion_extract import (
        CameraMode,
        MotionBackendName,
        MotionExtractionConfig,
        extract_video_motion,
    )
    from synapse.recon.retargeting import (
        RetargetConfig,
        extract_glb_skeleton_spec,
        retarget_motion_to_rig,
    )
    from synapse.recon.usd_packager import export_hero_glb_motion_to_usda, validate_usd_package

    out_dir = Path(str(getattr(args, "output", "./output/motion_extract")))
    backend_val = cast(MotionBackendName, str(getattr(args, "backend", "gvhmr")))
    cam_mode_val = cast(CameraMode, str(getattr(args, "camera_mode", "auto")))
    cfg = MotionExtractionConfig(
        backend=backend_val,
        camera_mode=cam_mode_val,
        fps_override=getattr(args, "fps", None),
        max_frames=getattr(args, "max_frames", None),
        apply_zero_slip_ik=True,
        strict_slip_gate=bool(getattr(args, "strict_slip_gate", False)),
        allow_mock=bool(getattr(args, "allow_mock", False)),
    )
    ext = extract_video_motion(Path(str(args.video)), output_dir=out_dir, config=cfg)
    payload = ext.to_summary_dict()

    hero_raw = getattr(args, "hero_glb", None)
    if hero_raw:
        hero_path = Path(str(hero_raw))
        target_rig = extract_glb_skeleton_spec(hero_path)
        rt_res = retarget_motion_to_rig(
            ext.kinematics,
            target_rig,
            config=RetargetConfig(
                apply_zero_slip_ik=True,
                strict_slip_gate=bool(getattr(args, "strict_slip_gate", False)),
            ),
        )
        rt_npz = rt_res.kinematics.to_npz(out_dir / "retargeted_motion.npz")
        glb_info = inject_motion_into_glb(
            hero_path, rt_res.kinematics, out_dir / "animated_hero.glb"
        )
        usda_path = export_hero_glb_motion_to_usda(
            hero_path,
            rt_res.kinematics,
            out_dir,
            camera_trajectory=ext.camera_trajectory,
            filename="animated_hero.usda",
            include_studio_stage=True,
        )
        usd_val = validate_usd_package(usda_path, strict=True)
        payload["retargeting"] = {
            "retargeted_npz": str(rt_npz),
            "target_convention": target_rig.convention,
            "mapped_joint_count": len(rt_res.mapped_joint_pairs),
            "leg_scale_ratio": round(rt_res.leg_scale_ratio, 4),
            "max_bone_length_drift_m": round(rt_res.max_bone_length_drift_m, 6),
        }
        payload["dual_export"] = {
            **glb_info,
            "output_usda": str(usda_path),
            "usd_valid": bool(usd_val.valid and usd_val.has_usd_skel),
        }
    return payload


def _cmd_recon_eval_e2e(args: argparse.Namespace) -> dict[str, Any]:
    """Run PLAN-0141 E2E-ReconRig-Bench Stage 1->5 evaluation."""
    from synapse.pipeline.recon_e2e_eval import E2EEvalRequest, run_e2e_eval

    overrides: dict[str, dict[str, Any]] = {}
    metrics_json = getattr(args, "stage_metrics_json", None)
    if metrics_json:
        p = Path(metrics_json)
        if not p.is_file():
            raise AssetNotFoundError(f"stage-metrics-json file not found: {p}")
        overrides = json.loads(p.read_text(encoding="utf-8"))

    req = E2EEvalRequest(
        task_id=str(getattr(args, "task_id", "T-E2E-CLI")),
        suite_bucket=str(getattr(args, "suite", "E2")),
        model_id=str(getattr(args, "model_id", "trellis2")),
        oracle_injection=str(getattr(args, "oracle_injection", "none")),
        pred_mesh_path=Path(args.pred_mesh) if getattr(args, "pred_mesh", None) else None,
        gt_mesh_path=Path(args.gt_mesh) if getattr(args, "gt_mesh", None) else None,
        pred_rig_path=Path(args.pred_rig) if getattr(args, "pred_rig", None) else None,
        gt_rig_path=Path(args.gt_rig) if getattr(args, "gt_rig", None) else None,
        stage_metrics_override=overrides,
        output_dir=Path(args.output_dir) if getattr(args, "output_dir", None) else None,
        emit_html=bool(getattr(args, "html", False)),
        fail_on_gate=bool(getattr(args, "fail_on_gate", False)),
    )
    return run_e2e_eval(req)


def _cmd_recon_face_texture(args: argparse.Namespace) -> dict[str, Any]:
    """Run FaceTexRecon-v1 facial PBR texture reconstruction (SYN-RFC-0072 / PR-FT11)."""
    from synapse.recon.face_tex.pipeline import FaceTexturePipeline
    from synapse.recon.face_tex.schemas import FaceTexConfig

    input_raw = str(getattr(args, "input", "") or "")
    if not input_raw or not Path(input_raw).exists():
        raise AssetNotFoundError(
            f"Facial texture input path not found: {input_raw!r}",
            agent_fix_hint="Provide '--input <path>' pointing to an image, multi-view directory, or video.",
        )

    cfg = FaceTexConfig(
        modality=getattr(args, "mode", "single_image"),
        recipe=getattr(args, "recipe", "cpu_classical"),
        uv_space=getattr(args, "uv_space", "dervgen_head_v1"),
        resolution=int(getattr(args, "resolution", 2048)),
        normal_convention=getattr(args, "normal_convention", "opengl_plus_y"),
        commercial_only=bool(getattr(args, "commercial_only", True)),
        extract_wrinkles=bool(getattr(args, "extract_wrinkles", True)),
        extract_eye=bool(getattr(args, "extract_eye", True)),
        export_exr=bool(getattr(args, "export_exr", False)),
        fitting_backend=getattr(args, "fitting_backend", None),
        gnm_weights_path=getattr(args, "gnm_weights", None),
        serving_url=getattr(args, "serving_url", None),
    )
    out_dir = Path(str(getattr(args, "output", "./output/face_texture")))
    attach_glb_raw = getattr(args, "attach_glb", None)

    pipe = FaceTexturePipeline(cfg)
    result = pipe.run(
        Path(input_raw),
        output_dir=out_dir,
        attach_glb=Path(attach_glb_raw) if attach_glb_raw else None,
    )
    qr = result.quality_report
    payload: dict[str, Any] = {
        "uv_space": result.pbr_pack.uv_space,
        "resolution": result.pbr_pack.resolution,
        "recipe": cfg.recipe,
        "modality": cfg.modality,
        "neutral_keyframes": result.neutral_keyframe_count,
        "expression_keyframes": result.expr_keyframe_count,
        "wrinkle_source": result.pbr_pack.wrinkle_bank.source,
        "has_eye_subpack": result.pbr_pack.eye_subpack is not None,
        "toksvig_variance": result.pbr_pack.toksvig_variance,
        "stage_timings_sec": result.stage_timings_sec,
        "quality_passed": qr.passed if qr is not None else True,
        "output_paths": result.output_paths,
        "warnings": result.warnings,
    }
    if qr is not None and not qr.passed:
        from synapse.errors import QualityGateError

        raise QualityGateError(
            f"face-texture quality gate failed (warnings={result.warnings}).",
            agent_fix_hint=(
                "Inspect face-texture quality_report metrics (visible_protect_delta_e00, "
                "albedo physical range, normal unit error) and re-run with higher-quality inputs."
            ),
            details=payload,
        )
    return payload


def _cmd_recon_list_domains(args: argparse.Namespace) -> dict[str, Any]:
    """List registered DomainPacks in the Common Backbone + Domain Packs architecture."""
    from synapse.recon.domains import list_domain_packs

    packs = list_domain_packs()
    if not getattr(args, "json", False):
        for p in packs:
            print(
                f"  - {p['domain_id']}: reps={p['supported_representations']} policy={p['default_topology_policy']}"
            )
    return {"domains": packs, "count": len(packs)}


def _cmd_recon_run_domain(args: argparse.Namespace) -> dict[str, Any]:
    """Run unified 6-stage domain-aware 3D reconstruction + Tier-0 L1 self-healing."""
    import os

    from synapse.bench.domain_recon_bench import build_procedural_domain_context
    from synapse.errors import BackendUnavailableError, QualityGateError
    from synapse.recon.domains import AssetReconSpec, DomainReconContext, run_domain_recon_pipeline
    from synapse.recon.domains.orchestrator import (
        GeneratorCallback,
        build_serving_domain_generator,
        load_domain_recon_context_from_inputs,
    )

    spec = AssetReconSpec.from_file(Path(str(args.spec)))
    input_dir_raw = getattr(args, "input_dir", None)
    mesh_raw = getattr(args, "mesh", None)
    views_dir_raw = getattr(args, "views_dir", None)
    serving_url = str(
        getattr(args, "serving_url", "") or os.environ.get("DERVGEN_SERVING_URL", "")
    ).strip()
    procedural_smoke = bool(getattr(args, "procedural_smoke", False))
    has_real_input = bool(
        input_dir_raw
        or mesh_raw
        or views_dir_raw
        or spec.inputs.gt_mesh_path
        or spec.inputs.views_dir
    )

    gt_data: dict[str, Any] | None = None
    generator_fn: GeneratorCallback | None = None
    allow_procedural_fallback = False

    if has_real_input:
        ctx = load_domain_recon_context_from_inputs(
            spec,
            input_dir=str(input_dir_raw) if input_dir_raw else None,
            mesh_path=str(mesh_raw) if mesh_raw else None,
            views_dir=str(views_dir_raw) if views_dir_raw else None,
        )
        if serving_url:
            generator_fn = build_serving_domain_generator(serving_url)
    elif serving_url:
        ctx = DomainReconContext(
            asset_id=spec.asset_id,
            views_rgba=[],
            camera_rig={},
            domain=spec.domain,
            representation=spec.representation,
            spec=spec,
        )
        generator_fn = build_serving_domain_generator(serving_url)
    elif procedural_smoke:
        ctx, gt_data = build_procedural_domain_context(
            spec,
            inject_degradation=bool(getattr(args, "inject_degradation", False)),
        )
        ctx.provenance["procedural_smoke"] = True
        ctx.provenance["execution_mode"] = "procedural_smoke"
        allow_procedural_fallback = True
    else:
        raise BackendUnavailableError(
            f"synapse recon run-domain for '{spec.asset_id}' ({spec.domain}) requires real input "
            "(--input-dir / --mesh / --views-dir), a reachable --serving-url / DERVGEN_SERVING_URL, "
            "or explicit --procedural-smoke.",
            agent_fix_hint=(
                "Pass --input-dir <mesh_or_dir>, --serving-url http://host:8080, or "
                "--procedural-smoke for synthetic smoke testing."
            ),
            details={"asset_id": spec.asset_id, "domain": spec.domain},
        )

    result = run_domain_recon_pipeline(
        spec,
        ctx,
        generator_fn=generator_fn,
        gt_data=gt_data,
        allow_procedural_fallback=allow_procedural_fallback,
    )
    payload = result.to_dict()

    out_raw = getattr(args, "output_dir", None)
    if out_raw:
        out_dir = Path(str(out_raw))
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "domain_run_result.json"
        out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        payload["result_json"] = str(out_file)

    if not getattr(args, "json", False):
        print(
            f"  [{result.domain}/{result.asset_id}] triage={result.triage} "
            f"score={result.domain_report.domain_score:.2f} passed={result.passed}"
        )

    if not result.passed:
        raise QualityGateError(
            f"Domain reconstruction gate failed for '{result.asset_id}' "
            f"({result.domain_report.failed_gate_ids}).",
            agent_fix_hint="Inspect failed_gate_ids and repair_history; export L2 refinement bundle.",
            details=payload,
        )
    return payload


def dispatch_recon(
    parsed: argparse.Namespace,
    json_mode: bool,
    trace_ctx: Any,
    recon_parser: argparse.ArgumentParser,
) -> int:
    """Dispatch ``synapse recon <sub-command>``."""
    recon_cmd = getattr(parsed, "recon_command", None)
    if recon_cmd == "invert-video":
        return _run_with_json_mode(
            _cmd_recon_invert_video,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "closed-loop":
        return _run_with_json_mode(
            _cmd_recon_closed_loop,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "compress-3dgs":
        return _run_with_json_mode(
            _cmd_recon_compress_3dgs,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "export-gltf-3dgs":
        return _run_with_json_mode(
            _cmd_recon_export_gltf_3dgs,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "convert-3dgs":
        return _run_with_json_mode(
            _cmd_recon_convert_3dgs,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "export-glb":
        return _run_with_json_mode(
            _cmd_recon_export_glb,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "run-interaction-experiment":
        return _run_with_json_mode(
            _cmd_recon_run_interaction_experiment,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "track-combat-weapons":
        return _run_with_json_mode(
            _cmd_recon_track_combat_weapons,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "eval-e2e":
        return _run_with_json_mode(
            _cmd_recon_eval_e2e,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "extract-motion":
        return _run_with_json_mode(
            _cmd_recon_extract_motion,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "text-to-motion":
        return _run_with_json_mode(
            _cmd_recon_text_to_motion,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "face-texture":
        return _run_with_json_mode(
            _cmd_recon_face_texture,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "list-domains":
        return _run_with_json_mode(
            _cmd_recon_list_domains,
            parsed,
            json_mode,
            trace_ctx,
        )
    elif recon_cmd == "run-domain":
        return _run_with_json_mode(
            _cmd_recon_run_domain,
            parsed,
            json_mode,
            trace_ctx,
        )
    else:
        if json_mode:
            err = SynapseError(
                "Missing recon sub-command (invert-video|closed-loop|compress-3dgs)",
                ExitCode.CONTRACT_ERROR,
                "Use 'synapse recon invert-video --help', 'closed-loop --help', or 'compress-3dgs --help'.",
            )
            json.dump(
                err.to_json_dict(trace_ctx.trace_id),
                sys.stdout,
                default=str,
            )
            print()
            return int(err.exit_code)
        recon_parser.print_help()
        return int(ExitCode.CONTRACT_ERROR)
