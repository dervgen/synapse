"""GPU-less E1-E7 Full CPU Baseline Verification Runner on ubuntu24.

Executes real quantitative CPU/headless verification against the exported
Golden FGPP datasets (``fulgur`` Track-B & ``caelum-core`` Track-A),
``Synapse-Bench`` (50 scenarios), ``@aether//geo`` multi-view reconstruction,
and the ``SYN-RFC-0070`` RL + RSI closed loop:

- **E1**: FGPP 7-channel conditioning ablation (E1-A..E1-D), log-depth
  normalisation, and ``MockVideoAdapter`` Clean vs Defect-Injected quantitative
  metrics (``psnr_db``, ``silhouette_iou``, ``flicker_score``,
  ``temporal_warp_error``, ``depth_rmse_m``, ``normal_angular_error_deg``).
- **E2**: ACEScg intrinsic style extraction + soft-shoulder highlight rolloff
  and 16px surgical boundary ring CIE LAB matching + Laplacian blending.
- **E3**: 97-frame causal sliding window (W=97, S=64, overlap=33), sigmoid
  latent fusion, physical anchor pinning (t=0, 48, 96), and DiscontinuityDetector
  shot-cut reset.
- **E4**: WebDataset FeatureStore shard packing + round-trip verification,
  spec-compliant ``.safetensors`` weight writing + ``MultiLoRAManager`` SHA-256
  integrity/tamper checking, Gram-Schmidt orthogonalisation, and Cryptomatte
  multi-entity spatial attention mask orthogonality (0% leakage).
- **E5**: Track-B whitebox coarseness floor (>= 1500 vertices + articulated
  limbs), 50-scenario ``Synapse-Bench`` catalogue check, and live
  ``BenchPipelineRunner`` execution across a T1-T5 representative subset
  (>= 10 scenarios including ``t5_spatia_corridor_200f_memory``).
- **E6**: Multi-view Video-to-3D ``ReconPipeline`` roundtrip (preferring native
  ``@aether//geo`` when installed, fail-closed via ``--require-aether-geo``),
  verifying Clean vs Corrupted Chamfer differential ratio >= 3.0x.
- **E7**: Real ``CompositeRewardModel`` + ``AnalyticalPhysicsEvaluator`` +
  ``RewardHackingDetector`` + ``RLRSIClosedLoopOrchestrator`` over all 50
  ``Synapse-Bench`` scenarios with negative ExitCode 60 / ExitCode 61 checks.
"""

from __future__ import annotations

import hashlib
import math
import os
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np

from synapse.adapters import (
    LoRAManifest,
    MockVideoAdapter,
    MultiLoRAManager,
)
from synapse.bench import (
    generate_humanoid_proxy,
    list_scenarios,
)
from synapse.bench.report import compute_pillar_scores
from synapse.bridge.aether_bridge import has_aether_geo
from synapse.errors import (
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
)
from synapse.fgpp import (
    FGPPSequence,
    validate_whitebox_coarseness_floor,
)
from synapse.metrics.roundtrip import chamfer_mm
from synapse.pipeline._verification.e1_to_e3 import (
    _FIXED_LIGHT_DIR,
    E5_REPRESENTATIVE_SCENARIOS,
    _linear_to_srgb_u8,
    _parse_and_validate_safetensors,
    _write_valid_safetensors,
)
from synapse.pipeline.bench_runner import BenchPipelineRunner
from synapse.recon.geometry import validate_recon_mesh_manifold
from synapse.recon.pipeline import ReconPipeline
from synapse.recon.types import CameraExtrinsics
from synapse.training import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
    iter_feature_shards,
)


def _verify_e4_feature_store_and_multi_lora(
    seq_track_a: FGPPSequence,
) -> dict[str, Any]:
    """Verify E4 FeatureStore packing, valid Safetensors LoRA loading & Cryptomatte masking."""
    f0 = seq_track_a.frames[0]
    assert f0.cryptomatte_id is not None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        vae_enc = LinearProjectionEncoder(latent_channels=16)
        txt_enc = LinearProjectionTextEncoder(embed_dim=64)
        builder = FeatureStoreBuilder(
            latent_encoder=vae_enc,
            text_encoder=txt_enc,
        )
        rgb_video = np.zeros((seq_track_a.num_frames, f0.height, f0.width, 3), dtype=np.uint8)
        for i, fr in enumerate(seq_track_a.frames):
            if fr.direct_radiance is not None:
                rad = np.clip(fr.direct_radiance.astype(np.float32), 0.0, 1.0)
                rgb_video[i] = (rad * 255.0).astype(np.uint8)

        builder.add_sample(
            sample_id="cornell_spheres_000",
            video_frames=rgb_video,
            caption="sks, studio spheres, key fill lighting, slow dolly, path_traced",
        )
        shards = builder.build_shards(tmp_path / "shards")
        assert len(shards) == 1

        loaded_samples = list(iter_feature_shards(shards))
        assert len(loaded_samples) == 1
        s0 = loaded_samples[0]
        assert "latent" in s0
        assert "prompt" in s0

        # Write genuine spec-compliant .safetensors LoRA weight files (rank=16, dim=32)
        rng = np.random.default_rng(1234)
        rank, dim = 16, 32
        hero_tensors = {
            "spatial_attn.to_q.lora_A.weight": rng.normal(0.0, 0.02, size=(rank, dim)).astype(
                np.float32
            ),
            "spatial_attn.to_q.lora_B.weight": rng.normal(0.0, 0.02, size=(dim, rank)).astype(
                np.float32
            ),
        }
        orb_tensors = {
            "cross_attn.to_k.lora_A.weight": rng.normal(0.0, 0.02, size=(rank, dim)).astype(
                np.float32
            ),
            "cross_attn.to_k.lora_B.weight": rng.normal(0.0, 0.02, size=(dim, rank)).astype(
                np.float32
            ),
        }

        lora_a = tmp_path / "hero.safetensors"
        lora_b = tmp_path / "orb.safetensors"
        lora_a_bytes = _write_valid_safetensors(lora_a, hero_tensors)
        lora_b_bytes = _write_valid_safetensors(lora_b, orb_tensors)

        # Parse & validate binary Safetensors wire headers + exact tensor payload roundtrip
        parsed_a = _parse_and_validate_safetensors(lora_a)
        parsed_b = _parse_and_validate_safetensors(lora_b)
        assert set(parsed_a.keys()) == set(hero_tensors.keys())
        assert set(parsed_b.keys()) == set(orb_tensors.keys())
        for k, expected_arr in hero_tensors.items():
            assert np.allclose(parsed_a[k], expected_arr, atol=1e-6)
        for k, expected_arr in orb_tensors.items():
            assert np.allclose(parsed_b[k], expected_arr, atol=1e-6)

        manifest_a = LoRAManifest(
            name="hero_identity",
            category="identity",
            rank=rank,
            alpha=float(rank),
            adapter_path=lora_a.name,
            adapter_sha256=hashlib.sha256(lora_a_bytes).hexdigest(),
            target_modules=["spatial_attn.to_q"],
        )
        manifest_b = LoRAManifest(
            name="scene_style",
            category="style",
            rank=rank,
            alpha=float(rank),
            adapter_path=lora_b.name,
            adapter_sha256=hashlib.sha256(lora_b_bytes).hexdigest(),
            target_modules=["cross_attn.to_k"],
        )
        tampered_manifest = LoRAManifest(
            name="tampered_hero",
            category="identity",
            rank=rank,
            alpha=float(rank),
            adapter_path=lora_a.name,
            adapter_sha256="0" * 64,
            target_modules=["spatial_attn.to_q"],
        )

        mgr = MultiLoRAManager([(manifest_a, 1.0), (manifest_b, 0.8)])

        # Verify MultiLoRAManager SHA-256 tamper rejection (ExitCode 10) & valid loading
        tamper_exit_code: ExitCode | None = None
        torch_loaded = False
        old_cwd = os.getcwd()
        os.chdir(tmp_path)
        try:
            try:
                mgr.load_lora(tampered_manifest)
            except ContractValidationError as exc:
                tamper_exit_code = exc.exit_code
            assert tamper_exit_code == ExitCode.CONTRACT_ERROR, (
                f"MultiLoRAManager failed to reject tampered SHA-256 (got {tamper_exit_code!r})"
            )
            tamper_rejected = True

            try:
                sd_a = mgr.load_lora(manifest_a)
                sd_b = mgr.load_lora(manifest_b)
                assert set(sd_a.keys()) == set(hero_tensors.keys())
                assert set(sd_b.keys()) == set(orb_tensors.keys())
                torch_loaded = True
            except ModuleNotFoundError:
                # Headless CPU venv without safetensors/torch: SHA-256 verification
                # inside MultiLoRAManager.load_lora succeeded before the optional
                # safetensors.torch import, and _parse_and_validate_safetensors above
                # validated the exact binary wire header & tensor payloads.
                torch_loaded = False
        finally:
            os.chdir(old_cwd)

        # Verify Modified Gram-Schmidt orthogonalization on conflicting LoRA deltas
        delta_a = (
            parsed_a["spatial_attn.to_q.lora_B.weight"]
            @ parsed_a["spatial_attn.to_q.lora_A.weight"]
        )
        delta_conflict = 0.9 * delta_a + 0.1 * (
            parsed_b["cross_attn.to_k.lora_B.weight"] @ parsed_b["cross_attn.to_k.lora_A.weight"]
        )
        delta_orth = mgr.orthogonalize_conflicting_loras(delta_a, delta_conflict, threshold=0.25)
        cos_after = float(
            abs(
                np.dot(delta_a.ravel(), delta_orth.ravel())
                / max(
                    float(np.linalg.norm(delta_a.ravel()) * np.linalg.norm(delta_orth.ravel())),
                    1e-12,
                )
            )
        )
        assert cos_after < 1e-5, f"Expected orthogonalized cosine < 1e-5, got {cos_after:.6e}"

        # Verify Cryptomatte spatial attention mask zero-leakage isolation
        unique_ids = [int(x) for x in np.unique(f0.cryptomatte_id) if int(x) != 0]
        id_hero, id_orb = unique_ids[0], unique_ids[1]
        crypto_stack = np.stack(
            [fr.cryptomatte_id for fr in seq_track_a.frames if fr.cryptomatte_id is not None],
            axis=0,
        )
        m_hero = mgr.build_spatial_lora_masks(
            crypto_stack, target_entity_ids={id_hero}, spatial_block=8
        )
        m_orb = mgr.build_spatial_lora_masks(
            crypto_stack, target_entity_ids={id_orb}, spatial_block=8
        )
        overlap_leakage = float(np.mean(m_hero & m_orb))
        assert overlap_leakage == 0.0

    return {
        "status": "PASS",
        "shard_samples_verified": len(loaded_samples),
        "latent_shape": list(s0["latent"].shape),
        "safetensors_valid_headers": True,
        "safetensors_sha256_tamper_rejected": tamper_rejected,
        "safetensors_torch_loaded": torch_loaded,
        "lora_a_tensors": sorted(parsed_a.keys()),
        "lora_b_tensors": sorted(parsed_b.keys()),
        "lora_a_bytes": len(lora_a_bytes),
        "lora_b_bytes": len(lora_b_bytes),
        "orthogonalized_cosine_sim": round(cos_after, 8),
        "multi_lora_mask_leakage": overlap_leakage,
    }


def _verify_e5_whitebox_and_synapse_bench(
    *,
    subset_resolution: tuple[int, int] = (64, 64),
    subset_num_frames: int = 5,
) -> dict[str, Any]:
    """Verify E5 whitebox floor, 50-scenario catalogue & live T1-T5 BenchPipelineRunner."""
    vertices, _faces, bone_indices = generate_humanoid_proxy()
    num_verts = int(vertices.shape[0])
    assert num_verts >= 1500
    assert len(bone_indices) >= 10
    floor_ok = validate_whitebox_coarseness_floor(
        vertex_count=num_verts,
        has_articulated_limbs=True,
        is_character=True,
    )
    assert floor_ok is True

    scenarios = list_scenarios()
    assert len(scenarios) == 50, (
        f"Expected exactly 50 Synapse-Bench scenarios, got {len(scenarios)}"
    )
    tier_lookup: dict[str, str] = {}
    tiers: dict[str, int] = {}
    for sc in scenarios:
        t_name = sc.tier.value if hasattr(sc.tier, "value") else str(sc.tier)
        tiers[t_name] = tiers.get(t_name, 0) + 1
        tier_lookup[sc.id] = t_name

    # Execute BenchPipelineRunner across representative T1-T5 subset (>= 10 scenarios)
    assert len(E5_REPRESENTATIVE_SCENARIOS) >= 10
    assert "t5_spatia_corridor_200f_memory" in E5_REPRESENTATIVE_SCENARIOS

    runner = BenchPipelineRunner(
        adapter=MockVideoAdapter(),
        gate_profile="track_b_video",
    )
    reports = runner.run_all(
        scenarios=list(E5_REPRESENTATIVE_SCENARIOS),
        seed=42,
        resolution=subset_resolution,
        num_frames=subset_num_frames,
    )
    assert len(reports) == len(E5_REPRESENTATIVE_SCENARIOS)

    coverage_ratios: list[float] = []
    tier_buckets: dict[str, dict[str, Any]] = {}
    spatia_verified = False

    for rep in reports:
        assert rep.error is None, f"Scenario '{rep.scenario_name}' failed: {rep.error}"
        assert len(rep.metrics) > 0, f"Scenario '{rep.scenario_name}' produced 0 metrics"

        if rep.required_keys:
            measured_req = sum(
                1
                for k in rep.required_keys
                if k in rep.metrics and math.isfinite(float(rep.metrics[k]))
            )
            cov = float(measured_req) / float(len(rep.required_keys))
        else:
            cov = 1.0 if rep.metrics else 0.0
        coverage_ratios.append(cov)

        if rep.scenario_name == "t5_spatia_corridor_200f_memory":
            assert "spatial_memory" in rep.condition_hooks, (
                "t5_spatia_corridor_200f_memory did not emit spatial_memory condition hook"
            )
            spatia_verified = True

        t_name = tier_lookup.get(rep.scenario_name, "UNKNOWN")
        bucket = tier_buckets.setdefault(
            t_name,
            {"executed": 0, "error_free": 0, "coverages": [], "psnrs": [], "ious": []},
        )
        bucket["executed"] += 1
        bucket["error_free"] += 1
        bucket["coverages"].append(cov)
        if "psnr_db" in rep.metrics and math.isfinite(float(rep.metrics["psnr_db"])):
            bucket["psnrs"].append(float(rep.metrics["psnr_db"]))
        if "silhouette_iou" in rep.metrics and math.isfinite(float(rep.metrics["silhouette_iou"])):
            bucket["ious"].append(float(rep.metrics["silhouette_iou"]))

    assert spatia_verified is True
    mean_coverage_ratio = float(np.mean(coverage_ratios))
    assert mean_coverage_ratio > 0.0

    pillar_scores = compute_pillar_scores(reports)
    tier_summary: dict[str, dict[str, Any]] = {}
    for t_name, b in sorted(tier_buckets.items()):
        tier_summary[t_name] = {
            "executed": int(b["executed"]),
            "error_free": int(b["error_free"]),
            "mean_coverage_ratio": round(float(np.mean(b["coverages"])), 4),
            "mean_psnr_db": round(float(np.mean(b["psnrs"])), 4) if b["psnrs"] else None,
            "mean_silhouette_iou": round(float(np.mean(b["ious"])), 4) if b["ious"] else None,
        }

    assert set(tier_summary.keys()) == {"T1", "T2", "T3", "T4", "T5"}

    return {
        "status": "PASS",
        "humanoid_proxy_vertices": num_verts,
        "whitebox_coarseness_floor_passed": floor_ok,
        "synapse_bench_total_scenarios": len(scenarios),
        "scenarios_by_tier": tiers,
        "scenarios_executed": len(reports),
        "executed_scenario_ids": [r.scenario_name for r in reports],
        "spatia_corridor_verified": spatia_verified,
        "mean_coverage_ratio": round(mean_coverage_ratio, 4),
        "pillar_scores": {k: round(float(v), 4) for k, v in sorted(pillar_scores.items())},
        "tier_summary": tier_summary,
    }


def _make_ring_cameras(
    n_views: int,
    *,
    radius: float = 2.0,
    height: float = 0.0,
) -> list[CameraExtrinsics]:
    """Create *n_views* OpenCV w2c orbital cameras looking inward toward the origin."""
    cameras: list[CameraExtrinsics] = []
    for i in range(n_views):
        angle = 2.0 * math.pi * float(i) / float(n_views)
        pos = np.array(
            [radius * math.cos(angle), height, radius * math.sin(angle)], dtype=np.float64
        )
        forward = -pos / np.linalg.norm(pos)
        world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        right = np.cross(forward, world_up)
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)

        rot = np.eye(3, dtype=np.float64)
        rot[0, :] = right
        rot[1, :] = up
        rot[2, :] = forward
        trans = -rot @ pos

        transform = np.eye(4, dtype=np.float64)
        transform[:3, :3] = rot
        transform[:3, 3] = trans

        cameras.append(
            CameraExtrinsics(
                frame=i,
                transform=transform,
                position=pos,
                rotation_matrix=rot,
                yaw_rad=angle,
            )
        )
    return cameras


def _render_sphere_multiview(
    cameras: list[CameraExtrinsics],
    *,
    height: int = 32,
    width: int = 32,
    sphere_radius: float = 0.5,
    sphere_center: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised analytical ray-sphere renderer for multi-view E6 roundtrip."""
    n_views = len(cameras)
    depths = np.zeros((n_views, height, width), dtype=np.float32)
    normals = np.zeros((n_views, height, width, 3), dtype=np.float32)
    masks = np.zeros((n_views, height, width), dtype=np.float32)
    frames_u8 = np.zeros((n_views, height, width, 3), dtype=np.uint8)

    fx = fy = float(width)
    cx, cy = float(width) / 2.0, float(height) / 2.0
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    d_cam = np.stack([(xx - cx) / fx, (yy - cy) / fy, np.ones_like(xx)], axis=-1)
    d_cam /= np.linalg.norm(d_cam, axis=-1, keepdims=True)

    center = np.asarray(sphere_center, dtype=np.float64)
    light_dir = _FIXED_LIGHT_DIR.astype(np.float64)

    for ci, cam in enumerate(cameras):
        rot = cam.transform[:3, :3].astype(np.float64)
        trans = cam.transform[:3, 3].astype(np.float64)
        rot_inv = rot.T
        origin = -rot_inv @ trans

        d_world = np.einsum("ij,hwj->hwi", rot_inv, d_cam)
        oc = origin - center
        b = 2.0 * np.einsum("hwi,i->hw", d_world, oc)
        c = float(np.dot(oc, oc) - sphere_radius * sphere_radius)
        disc = b * b - 4.0 * c
        hit = disc >= 0.0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t_hit = (-b - sqrt_disc) * 0.5
        valid = hit & (t_hit > 0.0)

        if np.any(valid):
            hit_world = origin[np.newaxis, np.newaxis, :] + t_hit[..., np.newaxis] * d_world
            hit_cam_z = np.einsum("j,hwj->hw", rot[2, :], hit_world) + trans[2]
            nrm = (hit_world - center[np.newaxis, np.newaxis, :]) / max(sphere_radius, 1e-6)
            ndotl = np.clip(np.einsum("hwc,c->hw", nrm, light_dir), 0.0, 1.0)
            rgb_lin = np.zeros((height, width, 3), dtype=np.float32)
            shade = (0.20 + 0.75 * ndotl).astype(np.float32)
            rgb_lin[valid, 0] = shade[valid] * 0.82
            rgb_lin[valid, 1] = shade[valid] * 0.65
            rgb_lin[valid, 2] = shade[valid] * 0.55

            depths[ci, valid] = hit_cam_z[valid].astype(np.float32)
            normals[ci, valid] = nrm[valid].astype(np.float32)
            masks[ci, valid] = 1.0
            frames_u8[ci] = _linear_to_srgb_u8(rgb_lin)

    return frames_u8, depths, normals, masks


def _sample_fibonacci_sphere(num_points: int, radius: float = 0.5) -> np.ndarray:
    """Uniformly sample *num_points* on a sphere of given radius at the origin."""
    idx = np.arange(num_points, dtype=np.float64) + 0.5
    phi = np.arccos(1.0 - 2.0 * idx / float(num_points))
    theta = math.pi * (1.0 + math.sqrt(5.0)) * idx
    pts = np.stack(
        [
            radius * np.sin(phi) * np.cos(theta),
            radius * np.cos(phi),
            radius * np.sin(phi) * np.sin(theta),
        ],
        axis=-1,
    )
    return pts.astype(np.float32)


def _verify_e6_inverse_digital_twin(
    *,
    require_aether_geo: bool = False,
) -> dict[str, Any]:
    """Verify E6 multi-view Video-to-3D ReconPipeline roundtrip & >= 3.0x Chamfer differential."""
    import sys

    geo_fn = has_aether_geo
    for mod_name in ("scripts.run_cpu_verification", "synapse.pipeline.verification"):
        mod = sys.modules.get(mod_name)
        candidate = getattr(mod, "has_aether_geo", None) if mod is not None else None
        if candidate is not None and candidate is not has_aether_geo:
            geo_fn = candidate
            break
    native_available = bool(geo_fn())
    if require_aether_geo and not native_available:
        raise BackendUnavailableError(
            "Native @aether//geo extension is required (--require-aether-geo) but unavailable.",
            agent_fix_hint="Build @aether//geo via `just build-native` or omit --require-aether-geo.",
        )

    geo_backend: Literal["native", "python"] = "native" if native_available else "python"
    n_views = 12
    cameras = _make_ring_cameras(n_views, radius=2.0, height=0.0)
    gt_points = _sample_fibonacci_sphere(1024, radius=0.5)

    frames_clean, depths_clean, normals_clean, masks_clean = _render_sphere_multiview(
        cameras,
        height=32,
        width=32,
        sphere_radius=0.5,
        sphere_center=(0.0, 0.0, 0.0),
    )
    frames_corrupt, depths_corrupt, normals_corrupt, masks_corrupt = _render_sphere_multiview(
        cameras,
        height=32,
        width=32,
        sphere_radius=0.68,
        sphere_center=(0.24, 0.12, -0.20),
    )

    pipe = ReconPipeline(
        target_quad_faces=400,
        geometry_backend=geo_backend,
        voxel_size=0.05,
        sdf_trunc=0.10,
        volume_bounds=(2.0, 2.0, 2.0),
    )

    clean_res = pipe.run(
        frames_clean,
        depths=depths_clean,
        masks=masks_clean,
        cameras=cameras,
        normals=normals_clean,
    )
    corrupt_res = pipe.run(
        frames_corrupt,
        depths=depths_corrupt,
        masks=masks_corrupt,
        cameras=cameras,
        normals=normals_corrupt,
    )

    assert clean_res.mesh.vertex_count > 50, (
        f"Clean reconstruction produced degenerate mesh ({clean_res.mesh.vertex_count} verts)"
    )
    assert corrupt_res.mesh.vertex_count > 50, (
        f"Corrupt reconstruction produced degenerate mesh ({corrupt_res.mesh.vertex_count} verts)"
    )

    clean_manifold = validate_recon_mesh_manifold(
        clean_res.mesh.vertices,
        clean_res.mesh.faces,
        backend=geo_backend,
    )
    assert clean_manifold is True

    clean_cd_mm = float(chamfer_mm(clean_res.mesh.vertices, gt_points))
    corrupt_cd_mm = float(chamfer_mm(corrupt_res.mesh.vertices, gt_points))
    assert math.isfinite(clean_cd_mm)
    assert clean_cd_mm > 0.0
    assert math.isfinite(corrupt_cd_mm)
    assert corrupt_cd_mm > clean_cd_mm

    diff_ratio = corrupt_cd_mm / max(clean_cd_mm, 1e-6)
    assert diff_ratio >= 3.0, (
        f"E6 Chamfer differential ratio {diff_ratio:.3f}x < 3.0x "
        f"(clean={clean_cd_mm:.3f} mm, corrupt={corrupt_cd_mm:.3f} mm)"
    )

    return {
        "status": "PASS",
        "aether_geo_native": native_available,
        "geometry_backend": geo_backend,
        "num_views": n_views,
        "clean_vertices": int(clean_res.mesh.vertex_count),
        "clean_faces": int(clean_res.mesh.face_count),
        "corrupt_vertices": int(corrupt_res.mesh.vertex_count),
        "corrupt_faces": int(corrupt_res.mesh.face_count),
        "clean_manifold_verified": clean_manifold,
        "clean_chamfer_mm": round(clean_cd_mm, 4),
        "corrupt_chamfer_mm": round(corrupt_cd_mm, 4),
        "chamfer_differential_ratio": round(diff_ratio, 4),
    }


def _build_unit_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Build a watertight 2-manifold unit cube mesh for Layer-0 reward verification."""
    vertices = np.array(
        [
            [-0.5, -0.5, -0.5],
            [0.5, -0.5, -0.5],
            [0.5, 0.5, -0.5],
            [-0.5, 0.5, -0.5],
            [-0.5, -0.5, 0.5],
            [0.5, -0.5, 0.5],
            [0.5, 0.5, 0.5],
            [-0.5, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return vertices, faces


def _build_non_manifold_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Build a mesh with an explicit non-manifold edge (3 faces sharing edge 0-1)."""
    verts, faces = _build_unit_cube_mesh()
    extra_v = np.array([[0.0, -1.2, 0.0]], dtype=np.float64)
    bad_verts = np.vstack([verts, extra_v])
    bad_faces = np.vstack([faces, np.array([[0, 1, 8]], dtype=np.int64)])
    return bad_verts, bad_faces


def _build_kinematic_skeleton(
    *,
    num_frames: int = 8,
    foot_slip_m_per_frame: float = 0.0,
    com_sway_m: float = 0.005,
    floor_penetration_m: float = 0.0,
) -> np.ndarray:
    """Build a Y-up 16-joint humanoid trajectory for AnalyticalPhysicsEvaluator."""
    skel = np.zeros((num_frames, 16, 3), dtype=np.float32)
    for t_i in range(num_frames):
        skel[t_i, :, 1] = 0.90
        skel[t_i, :, 0] = com_sway_m * math.sin(0.7 * float(t_i))
        skel[t_i, :, 2] = 0.003 * float(t_i)
        # Left & right feet anchored near ground plane y = 0.0 (or penetrating if > 0)
        foot_y = -floor_penetration_m
        skel[t_i, 12, :] = [-0.15 + foot_slip_m_per_frame * float(t_i), foot_y, 0.0]
        skel[t_i, 15, :] = [0.15 + foot_slip_m_per_frame * float(t_i), foot_y, 0.0]
    return skel
