"""wire_guard — cross-language FGPP contract validator.

Validates that the Python ``synapse.fgpp.schema`` constants are
consistent with the C++ header
``aether/fgpp/include/aether/fgpp/fgpp_types.h``.

Extended checks:
  - Per-channel PixelType validation (FGPP contract §34 B/px).
  - StyleProfile v2.1.0 Pydantic model field alignment.
  - JSON Schema alignment for JobBundle, LoRA, Inspection, RefineSession.

If the C++ header is not available (no ``aether`` checkout), the tool
falls back to internal consistency checks on the Python schema itself.

Usage::

    python tools/wire_guard.py --check
    python tools/wire_guard.py --aether-header ../aether/fgpp/include/aether/fgpp/fgpp_types.h --check
"""

from __future__ import annotations

import sys
from pathlib import Path

from synapse.fgpp.schema import (
    PixelType,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent

_PYTHON_SRC = _REPO_ROOT / "python"

if str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

_PIXEL_TYPE_BYTES = {PixelType.UINT32: 4, PixelType.HALF: 2, PixelType.FLOAT: 4}


def _check_horizon14_contracts() -> list[str]:
    """Validate Horizon 14 (M53-M60) module exports, contracts, and release parity."""
    import tomllib

    errs: list[str] = []
    try:
        import synapse
        from synapse.adapters import (
            ConditionMode,
            ConditionScheduler,
            SpatialMemory,
            VaceAdapter,
            VaceTaskMode,
            list_adapters,
        )
        from synapse.bench.scenario import list_scenarios
        from synapse.bridge.diffusion_renderer import (
            MockDiffusionRendererBackend,
        )
        from synapse.bridge.sam2_transport import (
            MockSAM2Backend,
            SAM2Transport,
        )
        from synapse.composite.mask import generate_surgical_mask_sequence
        from synapse.recon.gltf_splat import (
            KHR_GS_EXTENSION,
            KHR_GS_SPZ_EXTENSION,
            convert_3dgs_asset,
            export_gltf_gaussian_splat,
        )
        from synapse.recon.trellis2 import TopologyPolicy, Trellis2Transport
        from synapse.training import (
            NF4_CODEBOOK,
            auto_tune_lora_config,
            snap_to_frame_bucket,
        )
    except Exception as exc:
        errs.append(f"Horizon 14 import/contract failure: {exc}")
        return errs

    # Version parity (pyproject.toml == synapse.__version__ == 6.0.0)
    pyproject_ver = str(
        tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
    )
    if synapse.__version__ != pyproject_ver:
        errs.append(
            f"Version mismatch: synapse.__version__={synapse.__version__!r} vs pyproject.toml={pyproject_ver!r}"
        )
    _min_ver = (6, 0, 0)
    _parts = tuple(int(x) for x in synapse.__version__.split(".")[:3])
    if _parts < _min_ver:
        errs.append(f"Version {synapse.__version__!r} below Horizon 14 floor {_min_ver}")

    # M53 VACE & FLF2V
    if "vace" not in list_adapters():
        errs.append("VaceAdapter not registered under 'vace' in adapter registry")
    _ = (
        VaceAdapter,
        ConditionMode.VCU_UNIFIED,
        VaceTaskMode.REFERENCE_TO_VIDEO,
        ConditionScheduler,
    )

    # M54/M55/M56/M57
    _ = (
        MockDiffusionRendererBackend,
        MockSAM2Backend,
        SAM2Transport,
        generate_surgical_mask_sequence,
        SpatialMemory,
        Trellis2Transport,
    )
    if {p.value for p in TopologyPolicy} != {"strict", "open_surface_allowed", "permissive"}:
        errs.append("TopologyPolicy enum drifted from expected values")

    # M58 Mask-Aware LoRA + NF4 QLoRA + Frame Bucketing + Auto-Tune
    if len(NF4_CODEBOOK) != 16 or list(NF4_CODEBOOK) != sorted(NF4_CODEBOOK):
        errs.append("NF4_CODEBOOK must contain 16 sorted normal quantiles")
    bucket = snap_to_frame_bucket(480, 848, 50)
    if bucket.num_frames != 49 or bucket.height % 8 != 0 or bucket.width % 8 != 0:
        errs.append(f"Invalid frame bucket snap result: {bucket}")
    rec = auto_tune_lora_config("identity", vram_gb=24.0, dataset_size=50)
    if not rec.use_qlora or rec.quantization_bits != 4 or rec.rank not in (32, 64):
        errs.append(f"Unexpected low-VRAM auto-tune config: {rec}")

    # M59 glTF KHR_gaussian_splatting
    if KHR_GS_EXTENSION != "KHR_gaussian_splatting" or not KHR_GS_SPZ_EXTENSION:
        errs.append("Invalid KHR_gaussian_splatting extension constant")
    _ = (convert_3dgs_asset, export_gltf_gaussian_splat)

    # M60 Synapse-Bench >= 50 scenarios
    scenarios = list_scenarios()
    if len(scenarios) < 50:
        errs.append(f"Expected >= 50 Synapse-Bench scenarios, found {len(scenarios)}")

    return errs


def _check_horizon15_contracts() -> list[str]:
    """Validate Horizon 15 (M61-M64) cross-repo bridges, FGPP helpers, and v6.1.0 parity."""
    import dataclasses
    import tomllib

    errs: list[str] = []
    try:
        import synapse
        import synapse.bridge as br
        from synapse.fgpp.frame import extract_intrinsics_from_proj_row
        from synapse.recon.loop.mitsuba_optimizer import InverseOptimResult
    except Exception as exc:
        errs.append(f"Horizon 15 import failure: {exc}")
        return errs

    pyproject_ver = str(
        tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
    )
    if synapse.__version__ != pyproject_ver:
        errs.append(
            f"Version mismatch: synapse.__version__={synapse.__version__!r} vs pyproject.toml={pyproject_ver!r}"
        )
    parts = tuple(int(x) for x in synapse.__version__.split(".")[:3])
    if parts < (6, 1, 0):
        errs.append(f"Version {synapse.__version__!r} below Horizon 15 floor (6, 1, 0)")

    required_bridge_exports = (
        "has_aether_metrics",
        "has_aether_geo",
        "has_aether_color",
        "has_aether_animation",
        "has_aether_compress",
        "native_compute_flip",
        "native_compute_tiled_psnr",
        "native_generate_heatmap",
        "native_compare_hdr_frames",
        "native_tonemap_image",
        "native_linear_to_acescg",
        "native_acescg_to_linear",
        "native_evaluate_sh_basis",
        "native_evaluate_sh_irradiance",
        "native_rotate_sh",
        "native_cryptomatte_name_hash_u32",
        "native_simplify_mesh",
        "native_compact_mesh",
        "native_load_mesh",
        "has_caelum",
        "has_caelum_metrics",
        "has_firefly_detector",
        "has_caelum_ocio",
        "detect_fireflies",
        "decompose_noise_and_bias",
        "compute_outlier_clipped_relmse",
        "apply_ocio_transform",
        "has_fulgur",
        "FulgurHeadlessAovProvider",
        "render_gaussian_splats",
    )
    missing = [name for name in required_bridge_exports if not hasattr(br, name)]
    if missing:
        errs.append(f"Missing Horizon 15 bridge exports: {missing}")

    if not callable(extract_intrinsics_from_proj_row):
        errs.append("extract_intrinsics_from_proj_row must be callable")

    field_names = {f.name for f in dataclasses.fields(InverseOptimResult)}
    for required_field in ("used_slang_kernel", "execution_device"):
        if required_field not in field_names:
            errs.append(f"InverseOptimResult missing required field {required_field!r}")

    return errs


def _check_horizon16_contracts() -> list[str]:
    """Validate Horizon 16 (M65-M70, SYN-RFC-0070) RL/Physics exports, stages & v7.0.0 parity."""
    import tomllib

    errs: list[str] = []
    try:
        import synapse
        import synapse.physics as phys_mod
        import synapse.pipeline.stages
        import synapse.rl as rl_mod
        from synapse.bench.scenario import AssetSource
        from synapse.errors import ExitCode
        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.training.dataset_ingestion import list_supported_external_sources
    except Exception as exc:
        errs.append(f"Horizon 16 import failure: {exc}")
        return errs

    pyproject_ver = str(
        tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
            "version"
        ]
    )
    if synapse.__version__ != pyproject_ver:
        errs.append(
            f"Version mismatch: synapse.__version__={synapse.__version__!r} vs pyproject.toml={pyproject_ver!r}"
        )
    parts = tuple(int(x) for x in synapse.__version__.split(".")[:3])
    if parts < (7, 0, 0):
        errs.append(f"Version {synapse.__version__!r} below Horizon 16 floor (7, 0, 0)")

    if (
        int(ExitCode.REWARD_HACKING) != 60
        or int(ExitCode.EMPTY_ADVANTAGE_GROUP) != 61
        or int(ExitCode.PHYSICS_SOLVER_FAILURE) != 62
    ):
        errs.append("ExitCode 60/61/62 mismatch for RL safety errors")

    required_rl = (
        "CompositeRewardModel",
        "SelfPacedRewardScheduler",
        "RewardHackingDetector",
        "SDEExplorer",
        "FlowGRPOTrainer",
        "MultiSeedVariationMiner",
        "ActiveLearningSelector",
        "RLRSIClosedLoopOrchestrator",
    )
    missing_rl = [name for name in required_rl if not hasattr(rl_mod, name)]
    if missing_rl:
        errs.append(f"Missing Horizon 16 synapse.rl exports: {missing_rl}")

    required_phys = (
        "AnalyticalPhysicsEvaluator",
        "MuJoCoPhysicsEvaluator",
        "KinematicValidator",
        "Humanoid53SkeletonFitter",
        "RecoveredSkeleton",
        "PhysicsEvaluationResult",
    )
    missing_phys = [name for name in required_phys if not hasattr(phys_mod, name)]
    if missing_phys:
        errs.append(f"Missing Horizon 16 synapse.physics exports: {missing_phys}")

    if not hasattr(AssetSource, "TANKS_AND_TEMPLES") or len(list_supported_external_sources()) < 6:
        errs.append("External corpus catalog missing Tanks & Temples or < 6 sources")

    stages = set(get_registered_stages())
    required_stages = {
        "rl_reward_eval",
        "rl_local_dpo_construct",
        "rl_flow_grpo_train",
        "rl_pair_mine",
    }
    missing_stages = sorted(required_stages - stages)
    if missing_stages:
        errs.append(f"Missing Horizon 16 RFC-0039 stages: {missing_stages}")

    return errs


def _check_syn_rfc_0073_0076_contracts() -> list[str]:
    """Validate SYN-RFC-0073 (Couture), 0074 (HairGroom), 0075 (HY-Motion), 0076 (Eval)."""
    errors: list[str] = []
    try:
        from synapse.couture.synth import CoutureSynthConfig, run_couture_synth
        from synapse.metrics.profiles import (
            COUTURE_OPTICS_THRESHOLDS,
            DYNAMIC_4D_THRESHOLDS,
            FACE_GEN_4K_THRESHOLDS,
        )
        from synapse.mocap.hymotion_client import TextToMotionConfig, generate_text_to_motion
        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.recon.domains import list_domain_packs

        _ = (CoutureSynthConfig, run_couture_synth, TextToMotionConfig, generate_text_to_motion)
    except Exception as exc:
        return [f"SYN-RFC-0073..0076 import failure: {exc}"]

    stages = set(get_registered_stages())
    for stg in ("couture_synth", "text_to_motion", "morph_run", "video_to_asset"):
        if stg not in stages:
            errors.append(f"SYN-RFC-0073..0075: required worker stage {stg!r} is not registered")

    domain_ids = {p["domain_id"] for p in list_domain_packs()}
    for dom in ("hair_groom", "apparel", "footwear", "jewelry"):
        if dom not in domain_ids:
            errors.append(f"SYN-RFC-0073/0074: DomainPack {dom!r} missing from registry")

    if not FACE_GEN_4K_THRESHOLDS or not COUTURE_OPTICS_THRESHOLDS or not DYNAMIC_4D_THRESHOLDS:
        errors.append("SYN-RFC-0076: domain threshold tables must be non-empty")

    return errors


def _check_syn_rfc_0077_blueprint_contracts() -> list[str]:
    """Validate SYN-RFC-0077 (BlueprintAssembly-v1) 3-repo wire invariants."""
    from typing import get_args

    errors: list[str] = []
    try:
        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.recon.blueprint.schema import (
            AssemblyPartRef,
            BlueprintGrowthEngine,
            InterfaceSocketSpec,
            TopologyGuideBundleV1,
        )
    except Exception as exc:
        return [f"SYN-RFC-0077 import failure: {exc}"]

    bundle = TopologyGuideBundleV1(part_id="probe")
    if bundle.schema_version != "blueprint_guides.v1":
        errors.append(
            f"SYN-RFC-0077: TopologyGuideBundleV1.schema_version={bundle.schema_version!r} "
            f"!= 'blueprint_guides.v1'"
        )
    expected_engines = (
        "slice_sdf_512",
        "slice_triplanar_512",
        "quad_loft",
        "hair_groom_pack",
        "mirror_clone",
    )
    actual_engines = get_args(BlueprintGrowthEngine)
    if actual_engines != expected_engines:
        errors.append(
            f"SYN-RFC-0077: BlueprintGrowthEngine={actual_engines!r} != {expected_engines!r}"
        )
    sock = InterfaceSocketSpec(socket_name="socket_neck")
    if sock.ring_vertex_count != 24:
        errors.append(
            f"SYN-RFC-0077: InterfaceSocketSpec default ring_vertex_count={sock.ring_vertex_count} != 24"
        )
    part_ref = AssemblyPartRef(part_id="p", manifest_relpath="p/part_manifest.v1.json")
    if part_ref.domain_category != "generic_rigid":
        errors.append(
            f"SYN-RFC-0077: AssemblyPartRef default domain_category={part_ref.domain_category!r} "
            f"!= 'generic_rigid'"
        )
    stages = set(get_registered_stages())
    for stg in ("blueprint_grow_part", "blueprint_assemble"):
        if stg not in stages:
            errors.append(f"SYN-RFC-0077: required worker stage {stg!r} is not registered")

    return errors


def _check_syn_rfc_0078_wgp_contracts() -> list[str]:
    """Validate SYN-RFC-0078 (WGP-Geo v1.0) & WGP-Calib-v1 contract invariants."""
    errors: list[str] = []
    try:
        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.recon.wgp_geo import (
            GeoPart,
            PrimOp,
            WgpGeoBlueprint,
            compile_wgp_geo_blueprint,
        )
    except Exception as exc:
        return [f"SYN-RFC-0078 import failure: {exc}"]

    stages = set(get_registered_stages())
    for stg in ("wgp_geo_compile", "wgp_geo_decompose"):
        if stg not in stages:
            errors.append(f"SYN-RFC-0078: required worker stage {stg!r} is not registered")

    bp = WgpGeoBlueprint(
        blueprint_id="wg_wire_probe",
        category="calibration.prop",
        metric_bbox_m=(0.1, 0.1, 0.1),
        parts=[GeoPart(part_id="b0", operator=PrimOp(kind="box", size_m=(0.05, 0.05, 0.05)))],
    )
    summary = compile_wgp_geo_blueprint(bp, prefer_native_worker=False).to_summary_dict()
    for req_key in ("vertex_count", "face_count", "mesh_sha256", "total_vertices", "total_faces"):
        if req_key not in summary:
            errors.append(f"SYN-RFC-0078: CompiledWgpAsset.to_summary_dict() missing {req_key!r}")

    # WGP-Calib-v1 canonical 10-model fixture presence check
    calib_dir = _REPO_ROOT / "benchmarks" / "wgp_calib_v1"
    wgp_files = sorted(calib_dir.glob("WC*.wgp")) if calib_dir.is_dir() else []
    if len(wgp_files) < 10:
        errors.append(
            f"WGP-Calib-v1: expected >=10 canonical WC*.wgp files in {calib_dir}, found {len(wgp_files)}"
        )

    # Guard synapse v8.1.0 and dervgen_serving v1.1.0 version parity across SSOTs
    try:
        import tomllib

        import dervgen_serving
        import synapse
        from dervgen_serving.server import _DEFAULT_SERVING_VERSION

        root_ver = str(
            tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"][
                "version"
            ]
        )
        serving_ver = str(
            tomllib.loads((_REPO_ROOT / "python" / "pyproject.toml").read_text(encoding="utf-8"))[
                "project"
            ]["version"]
        )
        if synapse.__version__ != root_ver or tuple(
            int(x) for x in synapse.__version__.split(".")[:3]
        ) < (8, 1, 0):
            errors.append(
                f"Synapse version parity/floor violation: __version__={synapse.__version__!r}, pyproject={root_ver!r} (expected >= 8.1.0)"
            )
        if (
            dervgen_serving.__version__ != serving_ver
            or serving_ver != _DEFAULT_SERVING_VERSION
            or tuple(int(x) for x in serving_ver.split(".")[:3]) < (1, 1, 0)
        ):
            errors.append(
                f"dervgen-serving version parity/floor violation: __version__={dervgen_serving.__version__!r}, "
                f"_DEFAULT_SERVING_VERSION={_DEFAULT_SERVING_VERSION!r}, pyproject={serving_ver!r} (expected >= 1.1.0)"
            )
    except Exception as exc:
        errors.append(f"Failed to verify v8.1.0 / serving v1.1.0 version parity: {exc}")

    return errors


def _check_face_tex_contracts() -> list[str]:
    """Validate SYN-RFC-0072 FaceTexRecon-v1 profile, MaterialIR v2 slot & serving route parity."""
    errors: list[str] = []
    try:
        from synapse.models.profiles import FACE_TEX_MODEL_PROFILES
        from synapse.recon.face_tex.schemas import (
            MATERIAL_IR_SKIN_TEXTURE_SLOTS,
            RECIPE_REQUIRED_MODELS,
        )
    except Exception as exc:
        return [f"Failed to import FaceTexRecon-v1 modules: {exc}"]

    for recipe, mids in RECIPE_REQUIRED_MODELS.items():
        for mid in mids:
            if mid not in FACE_TEX_MODEL_PROFILES:
                errors.append(f"Recipe '{recipe}' references unknown model profile '{mid}'")

    expected_slots = {
        "base_color_map",
        "normal_map",
        "coat_normal_map",
        "metallic_roughness_map",
        "ao_map",
        "displacement_map",
        "thickness_map",
        "fuzz_mask_map",
        "wrinkle_map",
    }
    actual_slots = set(MATERIAL_IR_SKIN_TEXTURE_SLOTS.values())
    if actual_slots != expected_slots:
        errors.append(
            f"MATERIAL_IR_SKIN_TEXTURE_SLOTS mismatch: missing={expected_slots - actual_slots}, "
            f"extra={actual_slots - expected_slots}"
        )

    try:
        from dervgen_serving.studio_adapters import (
            FACE_TEX_ADAPTER_CLASSES,
            FACE_TEX_SERVING_SPECS,
        )

        expected_services = {
            "face_parsing",
            "face_flame_fit",
            "face_gnm_fit",
            "face_delight_iclight",
            "face_uv_inpaint",
            "face_pbr_decompose",
        }
        if set(FACE_TEX_SERVING_SPECS) != expected_services:
            errors.append(f"FACE_TEX_SERVING_SPECS mismatch: {set(FACE_TEX_SERVING_SPECS)}")
        if set(FACE_TEX_ADAPTER_CLASSES) != expected_services:
            errors.append(f"FACE_TEX_ADAPTER_CLASSES mismatch: {set(FACE_TEX_ADAPTER_CLASSES)}")
    except Exception as exc:
        errors.append(f"Failed to verify dervgen_serving face routes: {exc}")

    return errors


def _check_syn_rfc_0079_skin_wrinkle_contracts() -> list[str]:
    """Validate SYN-RFC-0079 (SkinWrinkleSystem-v1) stage, IR wire parity & SkinWrinkleBench-v1."""
    errors: list[str] = []
    try:
        import json

        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.recon.skin_detail import (
            MAX_BODY_SKIN_DISPLACEMENT_MM,
            MAX_HAND_SKIN_DISPLACEMENT_MM,
            SkinWrinkleBankSpec,
            default_hand_wrinkle_bindings,
        )
    except Exception as exc:
        return [f"SYN-RFC-0079 import failure: {exc}"]

    stages = set(get_registered_stages())
    if "skin_detail_bake" not in stages:
        errors.append("SYN-RFC-0079: required worker stage 'skin_detail_bake' is not registered")

    if MAX_HAND_SKIN_DISPLACEMENT_MM != 2.0 or MAX_BODY_SKIN_DISPLACEMENT_MM != 3.5:
        errors.append(
            f"SYN-RFC-0079: displacement ceilings drifted ({MAX_HAND_SKIN_DISPLACEMENT_MM}, "
            f"{MAX_BODY_SKIN_DISPLACEMENT_MM}); expected (2.0, 3.5)"
        )

    bank = SkinWrinkleBankSpec(
        compress_normal_map="c.png",
        stretch_normal_map="s.png",
        displacement_max_mm=1.6,
        region_mask_maps=["m0.png"],
        bindings=default_hand_wrinkle_bindings("l"),
    )
    wire = bank.to_aether_wire_dict()
    for req_key in (
        "schemaVersion",
        "compressNormalMap",
        "stretchNormalMap",
        "displacementMaxMm",
        "bindings",
    ):
        if req_key not in wire:
            errors.append(f"SYN-RFC-0079: SkinWrinkleBankSpec wire dict missing {req_key!r}")

    bench_manifest = _REPO_ROOT / "benchmarks" / "skin_wrinkle_bench" / "manifest.json"
    if not bench_manifest.is_file():
        errors.append(f"SYN-RFC-0079: missing SkinWrinkleBench-v1 manifest at {bench_manifest}")
    else:
        data = json.loads(bench_manifest.read_text(encoding="utf-8"))
        cases = data.get("cases", [])
        if len(cases) < 6:
            errors.append(
                f"SYN-RFC-0079: expected >= 6 SkinWrinkleBench-v1 cases, found {len(cases)}"
            )
        groups = {str(c.get("fitzpatrick_group", "")) for c in cases}
        for grp in ("I-II", "III-IV", "V-VI"):
            if grp not in groups:
                errors.append(
                    f"SYN-RFC-0079 NEG-SW05: missing Fitzpatrick group {grp!r} in manifest"
                )

    return errors


def _check_syn_rfc_0080_extremity_contracts() -> list[str]:
    """Validate SYN-RFC-0080 (ExtremitySkinRecon-v1) stage, IR wire parity & ExtremitySkinBench-v1."""
    errors: list[str] = []
    try:
        import json

        from synapse.mocap.rig_spec import CINEMA_FULL_BODY_SKELETON_SPEC
        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.pipeline.stages import handle_extremity_skin_bake  # noqa: F401
        from synapse.recon.skin_detail.extremity_contracts import (
            MAX_FOOT_ANKLE_DISPLACEMENT_MM,
            MAX_HAND_DISPLACEMENT_MM,
            MAX_NAIL_RIDGE_MM,
            ExtremityWrinkleBankSpec,
            default_foot_ankle_wrinkle_bindings,
            default_full_hand_wrinkle_bindings,
        )
    except Exception as exc:
        errors.append(f"SYN-RFC-0080 import failure: {exc}")
        return errors

    if "extremity_skin_bake" not in set(get_registered_stages()):
        errors.append("SYN-RFC-0080: stage 'extremity_skin_bake' is not registered.")

    if (
        MAX_HAND_DISPLACEMENT_MM != 2.0
        or MAX_FOOT_ANKLE_DISPLACEMENT_MM != 3.0
        or MAX_NAIL_RIDGE_MM != 0.25
    ):
        errors.append("SYN-RFC-0080 NEG-EX06: extremity displacement ceilings drifted.")

    valid_bones = {name for name, _, _ in CINEMA_FULL_BODY_SKELETON_SPEC}
    for b in default_full_hand_wrinkle_bindings("l") + default_foot_ankle_wrinkle_bindings("l"):
        if b.bone_name not in valid_bones:
            errors.append(f"SYN-RFC-0080: bone {b.bone_name!r} not in 103-bone skeleton spec.")

    bank = ExtremityWrinkleBankSpec(
        anatomical_domain="hand_full",
        side="l",
        compress_normal_map="c.png",
        stretch_normal_map="s.png",
        displacement_max_mm=1.8,
        region_mask_maps=[f"m{i}.png" for i in range(5)],
        bindings=default_full_hand_wrinkle_bindings("l"),
    )
    wire = bank.to_aether_wire_dict()
    for req_key in ("schemaVersion", "compressNormalMap", "stretchNormalMap", "bindings"):
        if req_key not in wire:
            errors.append(f"SYN-RFC-0080: ExtremityWrinkleBankSpec wire dict missing {req_key!r}")

    bench_manifest = _REPO_ROOT / "benchmarks" / "extremity_skin_bench" / "manifest.json"
    if not bench_manifest.is_file():
        errors.append(f"SYN-RFC-0080: missing ExtremitySkinBench-v1 manifest at {bench_manifest}")
    else:
        data = json.loads(bench_manifest.read_text(encoding="utf-8"))
        cases = data.get("cases", [])
        if len(cases) < 12:
            errors.append(
                f"SYN-RFC-0080: expected >= 12 ExtremitySkinBench-v1 cases, found {len(cases)}"
            )
        domains = {str(c.get("domain", "")) for c in cases}
        for dom in ("hand_full", "foot_ankle"):
            if dom not in domains:
                errors.append(f"SYN-RFC-0080: missing domain {dom!r} in ExtremitySkinBench-v1.")
        groups = {str(c.get("fitzpatrick_group", "")) for c in cases}
        for grp in ("I-II", "III-IV", "V-VI"):
            if grp not in groups:
                errors.append(f"SYN-RFC-0080 NEG-EX05: missing Fitzpatrick group {grp!r}.")

    return errors


def _check_syn_rfc_0081_muscle_contracts() -> list[str]:
    """Validate SYN-RFC-0081 (InverseMuscleRecon-v1) stage, IR wire parity & MuscleReconBench-v1."""
    errors: list[str] = []
    try:
        import json

        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.pipeline.stages import handle_muscle_detail_recon  # noqa: F401
        from synapse.recon.muscle_detail.contracts import (
            MAX_VEIN_HEIGHT_MM,
            MAX_VOLUME_DRIFT_PCT,
            MuscleTissueIRBundle,
            TissueZoneId,
        )
        from synapse.recon.muscle_detail.templates import (
            CANONICAL_MUSCLE_GROUP_TEMPLATES,
            build_canonical_muscle_fibers,
            build_canonical_tissue_zones,
        )
    except Exception as exc:
        errors.append(f"SYN-RFC-0081 import failure: {exc}")
        return errors

    if "muscle_detail_recon" not in set(get_registered_stages()):
        errors.append("SYN-RFC-0081: stage 'muscle_detail_recon' is not registered.")

    if MAX_VEIN_HEIGHT_MM != 1.2 or MAX_VOLUME_DRIFT_PCT != 3.0:
        errors.append("SYN-RFC-0081 NEG-MR01/04: vein/volume ceilings drifted.")

    if len(TissueZoneId) != 11:
        errors.append(f"SYN-RFC-0081: expected 11 TissueZoneId values, got {len(TissueZoneId)}")
    if len(CANONICAL_MUSCLE_GROUP_TEMPLATES) < 14:
        errors.append("SYN-RFC-0081: canonical muscle group templates incomplete.")

    bundle = MuscleTissueIRBundle(
        character_id="wg_check",
        tissue_zones=build_canonical_tissue_zones("average"),
        muscle_fibers=build_canonical_muscle_fibers("average"),
    )
    wire = bundle.to_aether_wire_dict()
    for req_key in ("characterId", "tissueZones", "muscleFibers"):
        if req_key not in wire:
            errors.append(f"SYN-RFC-0081: MuscleTissueIRBundle wire dict missing {req_key!r}")

    bench_manifest = _REPO_ROOT / "benchmarks" / "muscle_recon_bench" / "manifest.json"
    if not bench_manifest.is_file():
        errors.append(f"SYN-RFC-0081: missing MuscleReconBench-v1 manifest at {bench_manifest}")
    else:
        data = json.loads(bench_manifest.read_text(encoding="utf-8"))
        scenarios = data.get("scenarios", [])
        if len(scenarios) < 8:
            errors.append(
                f"SYN-RFC-0081: expected >= 8 MuscleReconBench-v1 scenarios, found {len(scenarios)}"
            )
        groups = {str(s.get("fitzpatrick_group", "")) for s in scenarios}
        for grp in ("I-II", "III-IV", "V-VI"):
            if grp not in groups:
                errors.append(f"SYN-RFC-0081 NEG-MR05: missing Fitzpatrick group {grp!r}.")

    return errors


def _check_syn_rfc_0082_oral_groom_contracts() -> list[str]:
    """Validate SYN-RFC-0082 (OralAuricularMicroGroomRecon-v1) stage, IR parity & Modesty guard."""
    errors: list[str] = []
    try:
        import json

        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.pipeline.stages import handle_oral_auricular_micro_groom  # noqa: F401
        from synapse.recon.domains.micro_groom_compliance import ModestyBaseLayerGuard
        from synapse.recon.domains.micro_groom_types import GroomAnatomicalType
        from synapse.recon.face_tex.facs12_wrinkles import FACS12_ZONE_NAMES
    except Exception as exc:
        errors.append(f"SYN-RFC-0082 import failure: {exc}")
        return errors

    if "oral_auricular_micro_groom" not in set(get_registered_stages()):
        errors.append("SYN-RFC-0082: stage 'oral_auricular_micro_groom' is not registered.")

    if len(FACS12_ZONE_NAMES) != 12:
        errors.append(f"SYN-RFC-0082: expected 12 FACS zones, found {len(FACS12_ZONE_NAMES)}")
    if len(GroomAnatomicalType) != 6:
        errors.append(
            f"SYN-RFC-0082: expected 6 GroomAnatomicalType values, found {len(GroomAnatomicalType)}"
        )

    guard = ModestyBaseLayerGuard()
    if guard.compliance_scope != "commercial_general":
        errors.append("SYN-RFC-0082 NEG-OG06: default compliance_scope must be commercial_general.")

    bench_manifest = _REPO_ROOT / "benchmarks" / "oral_micro_groom_bench" / "manifest.json"
    if not bench_manifest.is_file():
        errors.append(f"SYN-RFC-0082: missing OralMicroGroomBench-v1 manifest at {bench_manifest}")
    else:
        data = json.loads(bench_manifest.read_text(encoding="utf-8"))
        cases = data.get("cases", [])
        if len(cases) < 12:
            errors.append(
                f"SYN-RFC-0082: expected >= 12 OralMicroGroomBench-v1 cases, found {len(cases)}"
            )
        domains = {str(c.get("domain", "")) for c in cases}
        for dom in ("facs12_lips", "auricular", "oral", "micro_groom"):
            if dom not in domains:
                errors.append(f"SYN-RFC-0082: missing domain {dom!r} in OralMicroGroomBench-v1.")
        groups = {str(c.get("fitzpatrick_group", "")) for c in cases}
        for grp in ("I-II", "III-IV", "V-VI"):
            if grp not in groups:
                errors.append(f"SYN-RFC-0082 NEG-OG07: missing Fitzpatrick group {grp!r}.")

    return errors


def _check_syn_rfc_0083_physio_av_contracts() -> list[str]:
    """Validate SYN-RFC-0083 (PhysioAV-GravRecon-v1) stage, serving #43 & 12-case manifest."""
    errors: list[str] = []
    try:
        import json

        from dervgen_serving.schemas import SERVING_SERVICES
        from synapse.audio_physio import (
            MAX_BREATH_ZERO_CROSSING_ERR_MS,
            MIN_VOICING_SEPARABILITY_AUC,
            PARALINGUISTIC_TAGS,
            STANDARD_AUDIO_SAMPLE_RATE_HZ,
        )
        from synapse.bridge._foundary_models import CANONICAL_FOUNDARY_SERVICE_NAMES
        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.pipeline.stages import handle_physio_av_gravity_dermal  # noqa: F401
        from synapse.recon.gravity_dermal import (
            MAX_BARE_SKIN_FALSE_MAKEUP_PCT,
            MAX_GRAVITY_REPLAY_RMSE_MM,
            MAX_GRAVITY_VOLUME_DRIFT_PCT,
            MIN_MAKEUP_RECON_PSNR_DB,
        )
    except Exception as exc:
        errors.append(f"SYN-RFC-0083 import failure: {exc}")
        return errors

    if "physio_av_gravity_dermal" not in set(get_registered_stages()):
        errors.append("SYN-RFC-0083: stage 'physio_av_gravity_dermal' is not registered.")
    if "nonverbal_audio_synth" not in set(SERVING_SERVICES):
        errors.append("SYN-RFC-0083: 'nonverbal_audio_synth' missing from SERVING_SERVICES.")
    if "nonverbal_audio_synth" not in set(CANONICAL_FOUNDARY_SERVICE_NAMES):
        errors.append(
            "SYN-RFC-0083: 'nonverbal_audio_synth' missing from CANONICAL_FOUNDARY_SERVICE_NAMES."
        )
    if STANDARD_AUDIO_SAMPLE_RATE_HZ != 48000 or len(PARALINGUISTIC_TAGS) != 7:
        errors.append("SYN-RFC-0083: 48 kHz sample clock or 7 paralinguistic tags drifted.")
    if (
        MAX_BREATH_ZERO_CROSSING_ERR_MS != 12.0
        or MIN_VOICING_SEPARABILITY_AUC != 0.92
        or MAX_GRAVITY_REPLAY_RMSE_MM != 0.6
        or MAX_GRAVITY_VOLUME_DRIFT_PCT != 3.0
        or MIN_MAKEUP_RECON_PSNR_DB != 34.0
        or MAX_BARE_SKIN_FALSE_MAKEUP_PCT != 3.0
    ):
        errors.append("SYN-RFC-0083 NEG-AV83-01..05 threshold constants drifted.")

    bench_manifest = _REPO_ROOT / "benchmarks" / "physio_av_grav_bench" / "manifest.json"
    if not bench_manifest.is_file():
        errors.append(f"SYN-RFC-0083: missing PhysioAV-GravBench-v1 manifest at {bench_manifest}")
    else:
        data = json.loads(bench_manifest.read_text(encoding="utf-8"))
        cases = data.get("cases", [])
        if len(cases) < 12:
            errors.append(
                f"SYN-RFC-0083: expected >= 12 PhysioAV-GravBench-v1 cases, found {len(cases)}"
            )
        domains = {str(c.get("domain", "")) for c in cases}
        for dom in ("audio_physio", "gravity_inversion", "makeup_decouple"):
            if dom not in domains:
                errors.append(f"SYN-RFC-0083: missing domain {dom!r} in PhysioAV-GravBench-v1.")

    return errors
