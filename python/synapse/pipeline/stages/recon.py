# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""Pipeline stage adapters for 3D reconstruction and inverse rendering.

Registers ``video_to_3d_invert``, ``inverse_render_loop``, and
``delight_albedo`` stages with the
:func:`~synapse.pipeline.registry.register_stage` decorator so
they are discoverable by the ``JobBundleWorker``.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np

from synapse.pipeline.registry import BundleManifest, register_stage
from synapse.pipeline.sandbox import resolve_stage_optional_path, resolve_stage_output_path

logger = logging.getLogger(__name__)


@register_stage("video_to_3d_invert")
def handle_video_to_3d_invert(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Execute the Video-to-3D inverse reconstruction stage (RFC 0060).

    Expects:
        - ``manifest.inputs["video_frames"]``: Path to ``(T,H,W,3)`` ``.npy``.
        - ``manifest.params["fgpp_dir"]``: Optional FGPP directory for re-ingestion.

    Returns:
        Dict with ``output_paths`` to the reconstruction outputs.
    """
    import time

    from synapse.bridge.hitl import CommandIRRecord, PersistentHitlLedger
    from synapse.recon.delight import delight_multiview_albedo
    from synapse.recon.pipeline import ReconPipeline, load_fgpp_recon_conditioning

    t_start = time.monotonic()

    params = dict(manifest.params)
    target_faces = int(params.get("target_faces", 1500))

    # Load skeleton template — Redline #3 fail-closed
    skeleton_template = None
    skeleton_path_str = params.get("skeleton", "") or manifest.inputs.get("skeleton", "")
    if skeleton_path_str and Path(skeleton_path_str).is_file():
        skeleton_template = json.loads(Path(skeleton_path_str).read_text(encoding="utf-8"))

    # Load input frames via unified video I/O — no synthetic fallback
    video_path = manifest.inputs.get("video_frames", "")
    if not video_path or not Path(video_path).exists():
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"Video frames file not found: {video_path!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['video_frames'] pointing to "
                "a valid .npy/.npz, image directory, or .mp4/.mov video file."
            ),
        )
    from synapse.recon.io import export_recon_fgpp_sequence, load_video_frames

    frames, video_meta = load_video_frames(video_path)

    # Load FGPP conditioning fail-closed if explicitly provided
    fgpp_dir_raw = params.get("fgpp_dir") or manifest.inputs.get("fgpp_dir")
    fgpp_dir_str = str(fgpp_dir_raw).strip() if fgpp_dir_raw is not None else ""
    fgpp_cond = (
        load_fgpp_recon_conditioning(fgpp_dir_str, expected_frame_count=len(frames))
        if fgpp_dir_str
        else None
    )

    pipe_kwargs: dict[str, Any] = {"target_quad_faces": target_faces}
    if "voxel_size" in params:
        pipe_kwargs["voxel_size"] = float(params["voxel_size"])
    if "sdf_trunc" in params:
        pipe_kwargs["sdf_trunc"] = float(params["sdf_trunc"])
    if "volume_bounds" in params:
        vb = params["volume_bounds"]
        if isinstance(vb, (list, tuple)) and len(vb) == 3:
            pipe_kwargs["volume_bounds"] = (float(vb[0]), float(vb[1]), float(vb[2]))
    pipe = ReconPipeline(**pipe_kwargs)
    result = pipe.run(
        frames,
        skeleton_template=skeleton_template,
        fps=video_meta.fps,
        depths=fgpp_cond.depths if fgpp_cond is not None else None,
        normals=fgpp_cond.normals if fgpp_cond is not None else None,
        masks=fgpp_cond.masks if fgpp_cond is not None else None,
        cameras=fgpp_cond.cameras if fgpp_cond is not None else None,
    )

    output_paths: dict[str, str] = {}

    # Save mesh
    p_mesh = resolve_stage_output_path(
        manifest,
        "mesh",
        Path("output") / "reconstructed_mesh.npy",
    )
    p_mesh.parent.mkdir(parents=True, exist_ok=True)
    if result.mesh is not None:
        # Save full mesh geometry: vertices, faces, and uvs (if available)
        npz_path = str(p_mesh).rsplit(".", 1)[0] + ".npz"
        if result.mesh.uvs is not None:
            np.savez(
                npz_path,
                vertices=result.mesh.vertices,
                faces=result.mesh.faces,
                uvs=result.mesh.uvs,
            )
        else:
            np.savez(
                npz_path,
                vertices=result.mesh.vertices,
                faces=result.mesh.faces,
            )
        output_paths["mesh"] = npz_path

    # Save trajectory
    p_traj = resolve_stage_output_path(
        manifest,
        "trajectory",
        Path("output") / "camera_trajectory.json",
    )
    p_traj.parent.mkdir(parents=True, exist_ok=True)
    if result.camera_trajectory:
        with open(p_traj, "w", encoding="utf-8") as f:
            json.dump(result.camera_trajectory.to_dict(), f, indent=2)
        output_paths["trajectory"] = str(p_traj)

    # Persist de-lit albedo — reuse result.delight already computed in ReconPipeline.run
    albedo_res = result.delight
    if albedo_res is None and result.mesh is not None and result.mesh.normals is not None:
        albedo_res = delight_multiview_albedo(
            frames=frames,
            cameras=result.camera_trajectory.extrinsics if result.camera_trajectory else [],
            mesh=result.mesh,
        )
    if albedo_res is not None and albedo_res.albedo is not None:
        p_albedo = resolve_stage_output_path(manifest, "albedo", Path("output") / "albedo.npy")
        p_albedo.parent.mkdir(parents=True, exist_ok=True)
        np.save(str(p_albedo), albedo_res.albedo)
        output_paths["albedo"] = str(p_albedo)

    fgpp_out_raw = params.get("fgpp_out", "") or manifest.outputs.get("fgpp_dir", "")
    fgpp_out_path = resolve_stage_optional_path(manifest, fgpp_out_raw, label="fgpp_dir")
    if fgpp_out_path is not None and result.mesh is not None:
        from synapse.render_core.coord_bridge import CoordConvention

        ct = result.camera_trajectory
        fgpp_cam = ct.to_convention(CoordConvention.DERVGEN_CANONICAL) if ct is not None else None
        exr_paths = export_recon_fgpp_sequence(
            frames=frames,
            camera_trajectory=fgpp_cam,
            mesh=result.mesh,
            output_dir=fgpp_out_path,
            fps=video_meta.fps,
        )
        output_paths["fgpp_dir"] = str(fgpp_out_path)
        output_paths["fgpp_exr_count"] = str(len(exr_paths))

    # HITL circuit breaker — enforce 15-min ceiling via PersistentHitlLedger
    # (Redline #3: fail-closed persistent tracking across CLI invocations)
    elapsed = time.monotonic() - t_start
    ledger = PersistentHitlLedger()
    ledger.record_action(
        CommandIRRecord(
            intent_group_id=f"recon-stage-{manifest.job_id if hasattr(manifest, 'job_id') else 'default'}",
            intent="video-to-3d-inverse-reconstruction-stage",
            elapsed_seconds=elapsed,
        ),
        domain="asset_3d",
    )

    stage_result: dict[str, Any] = {"output_paths": output_paths}
    if fgpp_cond is not None:
        stage_result["fgpp_dir"] = fgpp_dir_str
        stage_result["fgpp_channels_loaded"] = list(fgpp_cond.channels_loaded)
        stage_result["fgpp_frame_count"] = fgpp_cond.frame_count
    return stage_result


@register_stage("kinematic_distill")
def handle_kinematic_distill(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Execute kinematic distillation: solve zero-slip foot IK (RFC 0060).

    Expects:
        - ``manifest.inputs["skeleton"]``: Path to skeleton JSON.
        - ``manifest.inputs["foot_contacts"]``: Path to ``(T,2)`` ``.npy``.

    Returns:
        Dict with ``output_paths`` to the IK-solved skeleton data.
    """
    from synapse.errors import AssetNotFoundError
    from synapse.mocap.kinematics import solve_zero_slip_ik

    params = dict(manifest.params)
    fps = float(params.get("fps", 30.0))

    # Load skeleton template — fail closed (Exit 20) when input is absent
    skeleton_path = manifest.inputs.get("skeleton", "")
    if skeleton_path:
        if not Path(skeleton_path).is_file():
            raise AssetNotFoundError(
                f"kinematic_distill skeleton file not found: {skeleton_path!r}",
                agent_fix_hint="Provide an existing skeleton JSON via manifest.inputs['skeleton'].",
            )
        with open(skeleton_path, encoding="utf-8") as f:
            skeleton_data = json.loads(f.read())
    elif isinstance(params.get("skeleton_template"), dict) and params["skeleton_template"]:
        skeleton_data = dict(params["skeleton_template"])
    else:
        raise AssetNotFoundError(
            "kinematic_distill requires manifest.inputs['skeleton'] (or non-empty params['skeleton_template']).",
            agent_fix_hint="Provide manifest.inputs['skeleton'] pointing to a skeleton JSON file.",
        )

    # Load foot contacts — fail closed (Exit 20) unless file or explicit array provided
    contacts_path = manifest.inputs.get("foot_contacts", "")
    if contacts_path:
        if not Path(contacts_path).is_file():
            raise AssetNotFoundError(
                f"kinematic_distill foot_contacts file not found: {contacts_path!r}",
                agent_fix_hint="Provide an existing (T, 2) .npy file via manifest.inputs['foot_contacts'].",
            )
        contacts = np.load(contacts_path)
    elif params.get("foot_contacts") is not None:
        contacts = np.asarray(params["foot_contacts"], dtype=np.float32)
    else:
        raise AssetNotFoundError(
            "kinematic_distill requires manifest.inputs['foot_contacts'] (.npy) or params['foot_contacts'].",
            agent_fix_hint="Provide manifest.inputs['foot_contacts'] pointing to a (T, 2) .npy file.",
        )

    ik_backend_raw = str(params.get("ik_backend", "auto"))
    ik_backend: Any = ik_backend_raw if ik_backend_raw in ("auto", "native", "python") else "auto"
    strict_slip_gate = bool(params.get("strict_slip_gate", False))
    solved = solve_zero_slip_ik(
        skeleton_data,
        contacts,
        fps=fps,
        backend=ik_backend,
        strict_slip_gate=strict_slip_gate,
    )

    output_paths: dict[str, str] = {}
    p_out = resolve_stage_output_path(
        manifest,
        "ik_skeleton",
        Path("output") / "ik_solved_skeleton.json",
    )
    p_out.parent.mkdir(parents=True, exist_ok=True)

    # Serialise — joint_positions are ndarray → convert to list
    serialisable = {}
    for k, v in solved.items():
        if isinstance(v, np.ndarray):
            serialisable[k] = v.tolist()
        else:
            serialisable[k] = v
    with open(p_out, "w", encoding="utf-8") as f:
        json.dump(serialisable, f, indent=2, default=str)
    output_paths["ik_skeleton"] = str(p_out)

    return {"output_paths": output_paths}


@register_stage("inverse_render_loop")
def handle_inverse_render_loop(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Execute the 5-step inverse rendering closed loop (RFC 0062).

    Expects:
        - ``manifest.inputs["video_frames"]``: Path to ``(T,H,W,3)`` ``.npy``.
        - ``manifest.params["max_iterations"]``: Max optimisation iterations.
        - ``manifest.params["n_preroll"]``: Preroll frame count (0, 4, or 8).

    Returns:
        Dict with ``output_paths`` and ``diagnostics``.
    """
    from synapse.recon.loop.closed_loop_runner import ClosedLoopRunner
    from synapse.recon.loop.mitsuba_optimizer import InverseOptimConfig
    from synapse.recon.loop.types import LoopConfig

    params = dict(manifest.params)
    max_iters = int(params.get("max_iterations", 5))
    n_preroll = int(params.get("n_preroll", 0))

    # Load input frames via unified video I/O — no synthetic fallback
    video_path = manifest.inputs.get("video_frames", "")
    if not video_path or not Path(video_path).exists():
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"Video frames file not found: {video_path!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['video_frames'] pointing to "
                "a valid .npy/.npz, image directory, or .mp4/.mov video file."
            ),
        )
    from synapse.recon.io import load_video_frames

    raw_frames, _ = load_video_frames(video_path)
    frames = raw_frames.astype(np.float32)

    # Load normals — no synthetic fallback
    normals_path = manifest.inputs.get("normals", "")
    if not normals_path or not Path(normals_path).is_file():
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"Normals file not found: {normals_path!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['normals'] pointing to "
                "a valid .npy file of shape (T, H, W, 3) float32."
            ),
        )
    normals = np.load(normals_path).astype(np.float32)

    # Load UV maps — no synthetic fallback
    uv_path = manifest.inputs.get("uv_maps", "")
    if not uv_path or not Path(uv_path).is_file():
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"UV maps file not found: {uv_path!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['uv_maps'] pointing to "
                "a valid .npy file of shape (T, H, W, 2) float32."
            ),
        )
    uv_maps = np.load(uv_path).astype(np.float32)

    loop_config = LoopConfig(
        n_preroll=n_preroll,
        max_iterations=max_iters,
    )
    optim_config = InverseOptimConfig(max_iterations=max_iters)

    runner = ClosedLoopRunner(
        loop_config=loop_config,
        optim_config=optim_config,
    )
    result = runner.run(
        source_frames=frames,
        normals=normals,
        uv_maps=uv_maps,
    )

    output_paths: dict[str, str] = {}

    # Save output frames
    p_out = resolve_stage_output_path(
        manifest,
        "output_frames",
        Path("output") / "closed_loop_frames.npy",
    )
    p_out.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(p_out), result.output_frames)
    output_paths["output_frames"] = str(p_out)

    # Save diagnostics
    p_diag = resolve_stage_output_path(
        manifest,
        "diagnostics",
        Path("output") / "closed_loop_diagnostics.json",
    )
    p_diag.parent.mkdir(parents=True, exist_ok=True)
    diag = result.to_dict()
    with open(p_diag, "w", encoding="utf-8") as f:
        json.dump(diag, f, indent=2, default=str)
    output_paths["diagnostics"] = str(p_diag)

    return {"output_paths": output_paths, "diagnostics": diag}


@register_stage("delight_albedo")
def handle_delight_albedo(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """De-light multiview frames to recover intrinsic albedo (ClosureType.DELIGHTING).

    Expects:
        - ``manifest.inputs["video_frames"]``: Path to ``(T,H,W,3)`` ``.npy``.
        - ``manifest.params["target_faces"]``: Optional target face count for
          mesh reconstruction (default 1500).

    Normals are reconstructed internally via :class:`ReconPipeline` rather
    than taken from an external input.

    Returns:
        Dict with ``output_paths`` to the delighted albedo.
    """
    from synapse.recon import ReconPipeline
    from synapse.recon.delight import delight_multiview_albedo
    from synapse.recon.types import MeshGeometry

    # Load input frames — no synthetic fallback
    video_path = manifest.inputs.get("video_frames", "")
    if not video_path or not Path(video_path).is_file():
        from synapse.errors import AssetNotFoundError

        raise AssetNotFoundError(
            f"Video frames file not found: {video_path!r}",
            agent_fix_hint=(
                "Provide manifest.inputs['video_frames'] pointing to "
                "a valid .npy file of shape (T, H, W, 3)."
            ),
        )
    frames = np.load(video_path)

    params = dict(manifest.params)
    mesh_input = manifest.inputs.get("mesh", "")
    if mesh_input and Path(mesh_input).is_file() and Path(mesh_input).suffix.lower() == ".npz":
        with np.load(mesh_input, allow_pickle=False) as mesh_npz:
            mesh_geom = MeshGeometry(
                vertices=np.asarray(mesh_npz["vertices"], dtype=np.float64),
                faces=np.asarray(mesh_npz["faces"], dtype=np.int64),
                normals=(
                    np.asarray(mesh_npz["normals"], dtype=np.float64)
                    if "normals" in mesh_npz.files
                    else None
                ),
            )
        cameras_path = manifest.inputs.get("cameras", "")
        if cameras_path and Path(cameras_path).is_file():
            cameras_list = list(np.load(cameras_path))
        else:
            from synapse.recon.types import CameraExtrinsics

            n_frames = int(np.asarray(frames).shape[0])
            ident_tf = np.eye(4, dtype=np.float64)
            ident_tf[:3, 3] = np.array([0.0, 0.0, 2.0], dtype=np.float64)
            cameras_list = [
                CameraExtrinsics(
                    frame=i,
                    transform=ident_tf.copy(),
                    position=np.array([0.0, 0.0, 2.0], dtype=np.float64),
                    rotation_matrix=np.eye(3, dtype=np.float64),
                )
                for i in range(max(n_frames, 1))
            ]
        albedo_arr = delight_multiview_albedo(
            frames=frames,
            cameras=cameras_list,
            mesh=mesh_geom,
        ).albedo
    else:
        # Reconstruct mesh once via ReconPipeline and reuse its delighted albedo directly
        target_faces = int(params.get("target_faces", 1500))
        pipe = ReconPipeline(target_quad_faces=target_faces)
        result = pipe.run(frames)

        if result.mesh is None or result.mesh.normals is None:
            from synapse.errors import BackendUnavailableError

            raise BackendUnavailableError(
                "Mesh reconstruction produced no normals — cannot delight.",
                agent_fix_hint=(
                    "Check input video frames quality and ensure "
                    "ReconPipeline can triangulate valid geometry."
                ),
            )

        if result.delight is not None and result.delight.albedo is not None:
            albedo_arr = result.delight.albedo
        else:
            albedo_arr = delight_multiview_albedo(
                frames=frames,
                cameras=(result.camera_trajectory.extrinsics if result.camera_trajectory else []),
                mesh=result.mesh,
            ).albedo

    p_albedo = resolve_stage_output_path(
        manifest,
        "albedo",
        Path("output") / "delighted_albedo.npy",
    )
    # Normalize suffix — np.save auto-appends .npy if missing, so ensure
    # output_paths matches the actual file on disk.
    if p_albedo.suffix != ".npy":
        p_albedo = p_albedo.with_suffix(".npy")
    p_albedo.parent.mkdir(parents=True, exist_ok=True)
    with open(p_albedo, "wb") as f_out:
        np.save(f_out, albedo_arr)

    return {"output_paths": {"albedo": str(p_albedo)}}


@register_stage("composable_human_export")
def handle_composable_human_export(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Export a reconstructed mesh or recon directory as a composable human GLB (RFC 0093)."""
    from synapse.errors import AssetNotFoundError
    from synapse.recon.composable_human import export_recon_dir_or_file_to_glb

    params = dict(manifest.params)
    src_path_str = (
        manifest.inputs.get("recon_input")
        or manifest.inputs.get("mesh")
        or str(params.get("input_path", ""))
    )
    if not src_path_str or not Path(src_path_str).exists():
        raise AssetNotFoundError(
            f"Composable human input not found: {src_path_str!r}",
            agent_fix_hint="Provide manifest.inputs['recon_input'] pointing to a .json/.npz or recon directory.",
        )

    out_glb = resolve_stage_output_path(
        manifest,
        "glb",
        Path("output") / "composable_human.glb",
    )
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    manifest_out = resolve_stage_optional_path(
        manifest,
        manifest.outputs.get("wearable_manifest"),
        label="wearable_manifest",
    )
    report = export_recon_dir_or_file_to_glb(
        input_path=Path(src_path_str),
        glb_path=out_glb,
        manifest_path=manifest_out,
        fps=float(params.get("fps", 30.0)),
        require_skinning=bool(params.get("require_skinning", True)),
        embed_textures=bool(params.get("embed_textures", False)),
    )
    output_paths = {"glb": str(report.glb_path)}
    if report.manifest_path:
        output_paths["wearable_manifest"] = str(report.manifest_path)
    return {
        "output_paths": output_paths,
        "submesh_count": int(report.submesh_count),
        "bone_count": int(report.bone_count),
    }


@register_stage("judge_solver_hybrid")
def handle_judge_solver_hybrid(
    manifest: BundleManifest,
) -> dict[str, Any]:
    """Run H1 Best-of-N physical + capped Visual-JEV candidate reranking (RFC 0105 / PLAN-0160)."""
    from synapse.errors import ContractValidationError
    from synapse.recon.judge_solver_hybrid import (
        HybridMeshCandidate,
        rerank_best_of_n_candidates,
    )

    params = dict(manifest.params)
    raw_cands = params.get("candidates")
    cand_file = manifest.inputs.get("candidates_json")
    if raw_cands is None and cand_file and Path(cand_file).is_file():
        raw_cands = json.loads(Path(cand_file).read_text(encoding="utf-8"))
    if not isinstance(raw_cands, list) or not raw_cands:
        raise ContractValidationError(
            "judge_solver_hybrid stage requires non-empty 'candidates' list in params or inputs['candidates_json'].",
            agent_fix_hint="Provide candidate dicts with candidate_id, is_manifold, scaled_jacobian_min, hausdorff_p95, quad_score.",
        )

    candidates = [
        HybridMeshCandidate(
            candidate_id=str(c["candidate_id"]),
            is_manifold=bool(c["is_manifold"]),
            scaled_jacobian_min=float(c["scaled_jacobian_min"]),
            hausdorff_p95=float(c["hausdorff_p95"]),
            quad_score=float(c["quad_score"]),
            rig_stress_score=float(c.get("rig_stress_score", 0.85)),
            uv_bake_score=float(c.get("uv_bake_score", 0.85)),
            view_uris=tuple(str(u) for u in c.get("view_uris", ())),
        )
        for c in raw_cands
    ]
    res = rerank_best_of_n_candidates(
        candidates,
        w_jev=float(params.get("w_jev", 0.0)),
        allow_classical_fallback=bool(params.get("allow_classical_fallback", True)),
    )
    payload = {
        "selected_id": res.selected.candidate_id,
        "ranked_ids": list(res.ranked_ids),
        "scores": dict(res.scores),
        "degraded_no_jev": res.degraded_no_jev,
    }
    output_paths: dict[str, str] = {}
    out_target = manifest.outputs.get("selection_report")
    if out_target:
        p_out = Path(out_target)
        p_out.parent.mkdir(parents=True, exist_ok=True)
        p_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        output_paths["selection_report"] = str(p_out)
    return {
        "output_paths": output_paths,
        **payload,
    }


@register_stage("recon_bench_eval")
def handle_recon_bench_eval(manifest: BundleManifest) -> dict[str, Any]:
    """Execute stateless ReconBench-v1 evaluation & ablation stage (SYN-RFC-0071 / PR-RB12)."""
    from synapse.bench.recon_runner import ReconBenchRunConfig, run_recon_bench

    params = dict(manifest.params)
    manifest_p = Path(
        str(
            params.get("manifest_path")
            or manifest.inputs.get("manifest")
            or "benchmarks/recon_bench/manifest_v1.json"
        )
    )
    recipes_p = Path(
        str(
            params.get("recipes_path")
            or manifest.inputs.get("recipes")
            or "benchmarks/recon_bench/recipes_v1.yaml"
        )
    )
    out_dir_raw = manifest.outputs.get("report_dir") or params.get("output_dir")
    out_dir_resolved = resolve_stage_optional_path(manifest, out_dir_raw, label="report_dir")
    models_raw = params.get("models", ["replay"])
    recipes_raw = params.get("recipes", ["raw_baseline", "post_meshopt_game"])
    tiers_raw = params.get("tiers", [])

    cfg = ReconBenchRunConfig(
        manifest_path=manifest_p,
        recipes_path=recipes_p,
        mode=params.get("mode", "fast"),
        renderer=params.get("renderer", "fulgur"),
        shading_mode=params.get("shading_mode", "clay_matte"),
        models=tuple(str(m) for m in models_raw),
        recipes=tuple(str(r) for r in recipes_raw),
        tiers=tuple(str(t) for t in tiers_raw),
        commercial_only=bool(params.get("commercial_only", False)),
        data_dir=Path(str(params["data_dir"])) if params.get("data_dir") else None,
        baseline_path=Path(str(params["baseline_path"])) if params.get("baseline_path") else None,
        output_dir=out_dir_resolved,
        serving_url=str(params.get("serving_url", "")),
        eval_resolution=int(params.get("eval_resolution", 64)),
        allow_synthetic_replay=bool(params.get("allow_synthetic_replay", False)),
        export_traceboard=bool(params.get("export_traceboard", False)),
    )
    return {"output_paths": {}, **run_recon_bench(cfg)}


@register_stage("face_texture_recon")
def handle_face_texture_recon(manifest: BundleManifest) -> dict[str, Any]:
    """Execute stateless FaceTexRecon-v1 facial PBR texture reconstruction stage (SYN-RFC-0072)."""
    from synapse.errors import AssetNotFoundError
    from synapse.recon.face_tex.pipeline import FaceTexturePipeline
    from synapse.recon.face_tex.schemas import FaceTexConfig

    params = dict(manifest.params)
    input_path = str(
        manifest.inputs.get("face_input")
        or manifest.inputs.get("video_frames")
        or manifest.inputs.get("image")
        or params.get("input")
        or ""
    )
    if not input_path or not Path(input_path).exists():
        raise AssetNotFoundError(
            f"Facial texture stage input not found: {input_path!r}",
            agent_fix_hint="Provide manifest.inputs['face_input'] pointing to an image, directory, or video.",
        )

    cfg = FaceTexConfig(
        modality=params.get("modality", "single_image"),
        recipe=params.get("recipe", "cpu_classical"),
        uv_space=params.get("uv_space", "dervgen_head_v1"),
        resolution=int(params.get("resolution", 512)),
        normal_convention=params.get("normal_convention", "opengl_plus_y"),
        commercial_only=bool(params.get("commercial_only", True)),
        extract_wrinkles=bool(params.get("extract_wrinkles", True)),
        extract_eye=bool(params.get("extract_eye", True)),
        export_exr=bool(params.get("export_exr", False)),
        fitting_backend=params.get("fitting_backend"),
        gnm_weights_path=params.get("gnm_weights_path") or manifest.inputs.get("gnm_weights"),
        serving_url=params.get("serving_url"),
    )
    out_dir = resolve_stage_output_path(
        manifest,
        "face_texture_dir",
        Path("output") / "face_texture",
        param_keys=("output_dir",),
    )
    attach_glb_raw = manifest.inputs.get("human_glb") or params.get("attach_glb")

    pipe = FaceTexturePipeline(cfg)
    result = pipe.run(
        Path(input_path),
        output_dir=out_dir,
        attach_glb=Path(str(attach_glb_raw)) if attach_glb_raw else None,
    )
    return {
        "output_paths": result.output_paths,
        "uv_space": result.pbr_pack.uv_space,
        "resolution": result.pbr_pack.resolution,
        "recipe": cfg.recipe,
        "wrinkle_source": result.pbr_pack.wrinkle_bank.source,
        "stage_timings_sec": result.stage_timings_sec,
        "quality_passed": result.quality_report.passed if result.quality_report else True,
    }


@register_stage("domain_recon_run")
def handle_domain_recon_run(manifest: BundleManifest) -> dict[str, Any]:
    """Execute unified 6-stage domain-aware 3D reconstruction stage (DESIGN-RECON-DOMAIN-UNIFIED-v1)."""
    import os

    from synapse.bench.domain_recon_bench import build_procedural_domain_context
    from synapse.errors import BackendUnavailableError
    from synapse.recon.domains import AssetReconSpec, DomainReconContext, run_domain_recon_pipeline
    from synapse.recon.domains.orchestrator import (
        GeneratorCallback,
        build_serving_domain_generator,
        load_domain_recon_context_from_inputs,
    )

    params = dict(manifest.params)
    spec_path_raw = str(manifest.inputs.get("spec") or params.get("spec_path") or "")
    if spec_path_raw:
        spec = AssetReconSpec.from_file(Path(spec_path_raw))
    else:
        spec = AssetReconSpec.model_validate(params["spec"])

    mesh_raw = manifest.inputs.get("mesh") or params.get("mesh") or params.get("mesh_path")
    input_dir_raw = manifest.inputs.get("input_dir") or params.get("input_dir")
    views_dir_raw = manifest.inputs.get("views_dir") or params.get("views_dir")
    serving_url = str(
        params.get("serving_url") or os.environ.get("DERVGEN_SERVING_URL", "")
    ).strip()
    procedural_smoke = bool(params.get("procedural_smoke", False))
    has_real_input = bool(
        mesh_raw
        or input_dir_raw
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
            inject_degradation=bool(params.get("inject_degradation", False)),
        )
        ctx.provenance["procedural_smoke"] = True
        ctx.provenance["execution_mode"] = "procedural_smoke"
        allow_procedural_fallback = True
    else:
        raise BackendUnavailableError(
            f"domain_recon_run stage for '{spec.asset_id}' ({spec.domain}) requires real input "
            "geometry/views (inputs['mesh'] / inputs['views_dir'] / params['input_dir']), "
            "a reachable params['serving_url'] / DERVGEN_SERVING_URL, or explicit "
            "params['procedural_smoke']=True.",
            agent_fix_hint=(
                "Provide manifest.inputs['mesh'] or manifest.inputs['views_dir'] + "
                "params['serving_url'], or set params['procedural_smoke']=True for smoke runs."
            ),
            details={"asset_id": spec.asset_id, "domain": spec.domain},
        )

    res = run_domain_recon_pipeline(
        spec,
        ctx,
        generator_fn=generator_fn,
        gt_data=gt_data,
        allow_procedural_fallback=allow_procedural_fallback,
    )
    out_dir = resolve_stage_output_path(
        manifest,
        "domain_recon_dir",
        Path("output") / "domain_recon" / spec.asset_id,
        param_keys=("output_dir",),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / "domain_run_result.json"
    payload = res.to_dict()
    result_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    payload["output_paths"] = {"result_json": str(result_path)}
    return payload


@register_stage("domain_recon_bench")
def handle_domain_recon_bench(manifest: BundleManifest) -> dict[str, Any]:
    """Execute stateless multi-domain 3D reconstruction benchmark stage."""
    from synapse.bench.domain_recon_bench import run_domain_recon_bench

    params = dict(manifest.params)
    suite_paths = [Path(str(p)) for p in params.get("suite_paths", [])]
    if not suite_paths:
        sdir = Path(str(params.get("suites_dir", Path("benchmarks") / "recon_bench" / "domains")))
        suite_paths = [
            sdir / f"{n}_suite_v1.json" for n in ("hair", "apparel", "footwear", "jewelry")
        ]
    out_dir = resolve_stage_output_path(
        manifest,
        "domain_bench_dir",
        Path("output") / "domain_recon_bench",
        param_keys=("output_dir",),
    )
    return {
        "output_paths": {},
        **run_domain_recon_bench(
            suite_paths,
            mode=str(params.get("mode", "fast")),
            inject_degradation=bool(params.get("inject_degradation", False)),
            output_dir=out_dir,
        ),
    }


@register_stage("text_to_motion")
def handle_text_to_motion(manifest: BundleManifest) -> dict[str, Any]:
    """Execute stateless HY-Motion 1.0 Text-to-Motion generation stage (SYN-RFC-0075)."""
    from synapse.mocap.hymotion_client import (
        HyMotionModelId,
        TextToMotionConfig,
        generate_text_to_motion,
    )

    params = dict(manifest.params)
    prompt = str(params.get("prompt") or manifest.inputs.get("prompt") or "").strip()
    out_dir = resolve_stage_output_path(
        manifest,
        "motion_dir",
        Path("output") / "text_to_motion",
        param_keys=("output_dir",),
    )
    model_raw = str(params.get("model_id", "hy_motion_1_0_lite")).strip().lower()
    model_id: HyMotionModelId = (
        "hy_motion_1_0" if model_raw == "hy_motion_1_0" else "hy_motion_1_0_lite"
    )
    cfg = TextToMotionConfig(
        model_id=model_id,
        duration_sec=float(params.get("duration_sec", 4.0)),
        seed=int(params.get("seed", 42)),
        serving_url=str(params["serving_url"]) if params.get("serving_url") else None,
        stats_dir=str(params["stats_dir"]) if params.get("stats_dir") else None,
        output_dir=out_dir,
        commercial_only=bool(params.get("commercial_only", True)),
        allow_restricted_community=bool(params.get("allow_restricted_community", False)),
        territory=str(params["territory"]) if params.get("territory") is not None else None,
        mau_estimate=(
            int(params["mau_estimate"]) if params.get("mau_estimate") is not None else None
        ),
        strict_slip_gate=bool(params.get("strict_slip_gate", False)),
        allow_mock=bool(params.get("allow_mock", False)),
    )
    res = generate_text_to_motion(prompt, config=cfg)
    summary = res.to_summary_dict()
    summary["output_paths"] = {
        "motion_npz": str(res.motion_npz_path) if res.motion_npz_path else "",
        "metadata_json": str(res.metadata_json_path) if res.metadata_json_path else "",
    }
    return summary
