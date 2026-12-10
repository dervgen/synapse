"""Recon subcommand handlers: invert-video, closed-loop."""

from __future__ import annotations

from typing import TYPE_CHECKING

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
    pass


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
    from synapse.mocap.flow_ingest import ingest_performance_video
    from synapse.mocap.tactile_solver import solve_tactile_contact_sequence
    from synapse.recon.composable_human import export_composable_human_glb
    from synapse.recon.interaction_solver import solve_multi_actor_interaction
    from synapse.recon.io import load_video_frames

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
    from synapse.mocap.combat_tracking import (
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
