"""Recon subcommand handlers: invert-video, closed-loop."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

from synapse.cli.common import (
    argparse,
)

if TYPE_CHECKING:
    pass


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
    recon_motion.add_argument(
        "--retarget-backend",
        choices=["fulgur", "python_oracle"],
        default="fulgur",
        help="Retargeting backend (default: 'fulgur' C++ ProfileIKRetargeter, Fail-Closed)",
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

    from synapse.cli._recon_blueprint import register_blueprint_subparser
    from synapse.cli._recon_gravity_dermal import register_gravity_dermal_subparser
    from synapse.cli._recon_muscle_detail import register_muscle_detail_subparser
    from synapse.cli._recon_oral_groom import register_oral_groom_subparser
    from synapse.cli._recon_skin_detail import register_skin_detail_subparser
    from synapse.cli._recon_wgp_geo import register_wgp_geo_subparser

    register_blueprint_subparser(recon_sub, parents)
    register_gravity_dermal_subparser(recon_sub, parents)
    register_muscle_detail_subparser(recon_sub, parents)
    register_oral_groom_subparser(recon_sub, parents)
    register_skin_detail_subparser(recon_sub, parents)
    register_wgp_geo_subparser(recon_sub, parents)
    return cast(argparse.ArgumentParser, recon_parser)
