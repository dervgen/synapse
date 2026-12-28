"""Global Commercial Firewall End-to-End Regression Suite (PLAN-M91 PR-M91-04).

Verifies zero commercial-compliance blind spots across the entire Synapse +
``dervgen_serving`` stack:

1. ``ServingEngine(commercial_only=True)`` 38-service matrix:
   - Every registered adapter declares ``isinstance(adapter.commercial_allowed, bool)``
     and a callable ``assert_commercial_policy``.
   - Every non-commercial adapter (legacy RFC-0094 + RFC-0099 + RFC-0116 + RFC-0124)
     returns HTTP 403 (``ERR_COMMERCIAL_LICENSE_VIOLATION``, ExitCode 10) on sync
     ``/v1/{service}``, async ``/v1/{service}/jobs``, NDJSON streaming, and live HTTP.
   - Commercial-safe adapters never return HTTP 403 under ``commercial_only=True``.
2. ``ServingEngine`` startup & dynamic-registration compliance invariants:
   - Injecting any rogue adapter omitting ``commercial_allowed``, declaring a non-bool
     ``commercial_allowed`` (``None``, ``1``, ``"yes"``), or omitting callable
     ``assert_commercial_policy`` fails immediately on construction AND dynamic
     registration (``register_adapter`` / ``adapters[k] = ...`` / ``update`` / ``setdefault``).
3. ``ProviderRouter(commercial_only=True)`` full merged catalog:
   - Covers ``STUDIO_MODEL_PROFILES``, ``COMMERCIAL_SAFE_ALTERNATIVE_PROFILES``,
     ``FACE_TEX_MODEL_PROFILES``, ``DOMAIN_AND_LEGACY_MODEL_PROFILES``, and every
     registered ``SERVING_SERVICES`` entry with zero blind spots.
   - Blocks all NC models across Studio, FaceTex, Couture, and Domain Recon with
     ``ContractValidationError`` (ExitCode 10) by default.
   - Deterministically routes to commercial-safe alternatives when
     ``allow_commercial_substitution=True`` (and still fails closed for NC models
     with no commercial alternative).
4. End-to-end training & dataset firewall:
   - ``FeatureStoreBuilder``, ``LocalDPOPairConstructor``, ``JevDefectFactory``,
     ``QuadCorpusIngestor``, ``MotionBenchManifest.select_clips(commercial_only=True)``,
     and ``FaceTexBenchManifestV2.select_assets(commercial_only=True)`` reject or
     quarantine all NC assets/models cleanly.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dervgen_serving.adapters import AdapterMetadata, BaseServingAdapter
from dervgen_serving.schemas import SERVING_SERVICES
from dervgen_serving.server import ServingEngine, create_http_server
from synapse.bench.face_tex_ablation import FaceTexBenchManifestV2
from synapse.bench.motion_bench import (
    MotionBenchClip,
    MotionBenchManifest,
    is_commercial_motion_license,
    is_mixamo_character_rig,
)
from synapse.errors import ContractValidationError, ExitCode
from synapse.models.profiles import (
    FACE_TEX_MODEL_PROFILES,
    STUDIO_MODEL_PROFILES,
    ModelProfileV1,
)
from synapse.orchestration.provider_router import (
    COMMERCIAL_SAFE_ALTERNATIVE_PROFILES,
    COMMERCIAL_SAFE_SUBSTITUTIONS,
    DOMAIN_AND_LEGACY_MODEL_PROFILES,
    ProviderRouter,
    build_default_local_profiles,
)
from synapse.training.feature_store import (
    FeatureStoreBuilder,
    LinearProjectionEncoder,
    LinearProjectionTextEncoder,
)
from synapse.training.jev_defect_factory import (
    JevCorpusCompileConfig,
    JevDefectSample,
    compile_jev_defect_corpus,
    is_commercial_recon_model,
)
from synapse.training.local_dpo import LocalCorruptConfig, LocalDPOPairConstructor
from synapse.training.quad_corpus_ingestor import (
    FMeshV2Data,
    QuadCorpusIngestConfig,
    RawQuadAssetInput,
    ingest_and_package_quad_corpus,
    write_fmesh_v2,
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
_MOTION_MANIFEST_PATH = _REPO_ROOT / "benchmarks" / "motion_bench" / "manifest_v1.json"
_FACE_TEX_V2_MANIFEST_PATH = _REPO_ROOT / "benchmarks" / "face_tex_bench" / "manifest_v2.json"
_DECONTAM_LOCK_PATH = _REPO_ROOT / "data" / "manifests" / "decontam_simhash.lock.json"
_TINY_PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16

EXPECTED_NC_SERVING_SERVICES: frozenset[str] = frozenset(
    {
        # Legacy RFC-0060 / RFC-0094 + RFC-0120 + RFC-0124 non-commercial services
        "wham",
        "multi_hmr",
        "buddi",
        "gvhmr",
        "motion_extract",
        "smirk",
        "hamer",
        "decloth",
        "arcface_r100",
        # RFC-0099 / RFC-0116 non-commercial studio services
        "hunyuan3d",
        "dust3r_sam2",
        "composable_human",
        "diffusion_renderer",
        "gvhmr_motion",
        # SYN-RFC-0075 Tencent HY-Motion 1.0 Community services
        "hy_motion_1_0",
        "hy_motion_1_0_lite",
    }
)

EXPECTED_NC_ROUTER_MODELS: frozenset[str] = frozenset(
    {
        # Studio RFC-0099 / RFC-0116
        "hunyuan3d",
        "dust3r_sam2",
        "composable_human",
        "diffusion_renderer",
        "gvhmr_motion",
        # FaceTex SYN-RFC-0072
        "vhap_flame_fit",
        "smirk_flame_fit",
        "ffhq_uv_inpaint",
        "hifi3d_pbr_skin",
        "arcface_r100",
        # Text-to-Motion SYN-RFC-0075 (HY-Motion 1.0 Community)
        "hy_motion_1_0",
        "hy_motion_1_0_lite",
        # Domain Recon / Couture / Legacy RFC-0094 / RFC-0120
        "hunyuan3d_part",
        "hairstep_strand_v1",
        "diffusion_renderer_cosmos_7b",
        "meshanything_v2",
        "wham",
        "multi_hmr",
        "buddi",
        "gvhmr",
        "motion_extract",
        "smirk",
        "hamer",
        "decloth",
        # PLAN-0236 Wave 2 MiniMax-Community Track-R non-commercial models
        "minimax_m3",
        "minimax_m3_1_flash",
        "minimax_h3",
        "minimax_h3_image",
    }
)


def _post_json(url: str, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return int(err.code), json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# 1. ServingEngine Full-Matrix Commercial Firewall (38 Registered Services)
# ---------------------------------------------------------------------------


def test_serving_engine_all_38_services_commercial_firewall_matrix(tmp_path: Path) -> None:
    """Every NC service returns HTTP 403 under commercial_only=True; every adapter declares bool."""
    engine = ServingEngine(cas_dir=tmp_path / "cas", allow_mock=True, commercial_only=True)
    try:
        assert len(engine.adapters) >= 36
        assert set(engine.adapters.keys()) == set(SERVING_SERVICES)

        observed_nc: set[str] = set()
        observed_commercial: set[str] = set()
        for svc_name, adapter in sorted(engine.adapters.items()):
            assert isinstance(adapter.commercial_allowed, bool), (
                f"Adapter '{svc_name}' commercial_allowed must be bool, got {adapter.commercial_allowed!r}"
            )
            assert callable(getattr(adapter, "assert_commercial_policy", None)), (
                f"Adapter '{svc_name}' must provide callable assert_commercial_policy"
            )
            if adapter.commercial_allowed:
                observed_commercial.add(svc_name)
            else:
                observed_nc.add(svc_name)

        assert EXPECTED_NC_SERVING_SERVICES.issubset(observed_nc)
        assert observed_nc == EXPECTED_NC_SERVING_SERVICES

        # Every non-commercial service MUST return HTTP 403 across sync, async, and NDJSON routes,
        # even when a client attempts to bypass the firewall via per-request params!
        bypass_params = {"commercial_only": False, "allow_non_commercial": True}
        for nc_svc in sorted(observed_nc):
            for req_params in ({}, bypass_params):
                code, resp = engine.infer(nc_svc, {"inputs": {}, "params": req_params})
                assert code == 403, (
                    f"Expected HTTP 403 for sync /v1/{nc_svc} (params={req_params}), got {code}: {resp}"
                )
                assert resp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
                assert resp["exit_code"] == int(ExitCode.CONTRACT_ERROR)
                assert resp["commercial_allowed"] is False
                assert resp["agent_fix_hint"]

                jcode, jresp = engine.submit_job(nc_svc, {"inputs": {}, "params": req_params})
                assert jcode == 403, (
                    f"Expected HTTP 403 for async /v1/{nc_svc}/jobs (params={req_params}), got {jcode}"
                )
                assert jresp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
                assert jresp["commercial_allowed"] is False

                scode, sevents = engine.stream_job_events(
                    nc_svc, {"inputs": {}, "params": req_params}
                )
                assert scode == 403, (
                    f"Expected HTTP 403 for NDJSON /v1/{nc_svc}/jobs (params={req_params}), got {scode}"
                )
                assert sevents[-1]["stage"] == "failed"
                assert sevents[-1]["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"

        # Commercial-safe services must NEVER fail with HTTP 403 under commercial_only=True.
        for comm_svc in sorted(observed_commercial):
            code, resp = engine.infer(comm_svc, {"inputs": {}, "params": {}})
            assert code != 403, (
                f"Commercial-safe service '{comm_svc}' was falsely blocked with 403: {resp}"
            )

        # /v1/models catalog must report consistent commercial_allowed booleans for all services.
        catalog = engine.list_models()
        assert catalog["count"] == len(SERVING_SERVICES)
        by_svc = {m["service_name"]: m for m in catalog["models"]}
        for svc_name, adapter in engine.adapters.items():
            assert by_svc[svc_name]["commercial_allowed"] is adapter.commercial_allowed
    finally:
        engine.close()


def test_serving_http_loopback_blocks_all_nc_services_with_403(tmp_path: Path) -> None:
    """Live HTTP POST /v1/{service} returns HTTP 403 for every NC adapter under commercial_only=True."""
    server = create_http_server(
        "127.0.0.1",
        0,
        cas_dir=tmp_path / "cas",
        allow_mock=True,
        commercial_only=True,
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        base_url = f"http://127.0.0.1:{server.server_address[1]}"
        bypass_params = {"commercial_only": False, "allow_non_commercial": True}
        for nc_svc in sorted(EXPECTED_NC_SERVING_SERVICES):
            for req_params in ({}, bypass_params):
                status, body = _post_json(
                    f"{base_url}/v1/{nc_svc}", {"inputs": {}, "params": req_params}
                )
                assert status == 403, (
                    f"HTTP POST /v1/{nc_svc} (params={req_params}) expected 403, got {status}: {body}"
                )
                assert body["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
                assert body["commercial_allowed"] is False
                assert body["agent_fix_hint"]

        # Commercial-safe service returns 200 on live HTTP in mock mode.
        ok_status, ok_body = _post_json(f"{base_url}/v1/sam2", {"inputs": {}, "params": {}})
        assert ok_status == 200, ok_body
        assert ok_body["status"] == "ok"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


# ---------------------------------------------------------------------------
# 2. ServingEngine Startup & Dynamic Registration Invariant Tests
# ---------------------------------------------------------------------------


def test_serving_engine_rejects_rogue_adapters_at_startup_and_registration(tmp_path: Path) -> None:
    """Un-audited adapters missing commercial_allowed: bool or policy hook fail immediately."""

    class _RogueMissingCommercialFlag:
        meta = AdapterMetadata("rogue_missing", "org/rogue", "test", 1)

        def assert_commercial_policy(self, params: dict[str, Any] | None = None) -> None:
            _ = params

        def infer(self, inputs: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
            _ = (inputs, params)
            return {}

    class _RogueNonBoolFlag:
        meta = AdapterMetadata("rogue_non_bool", "org/rogue", "test", 1)
        commercial_allowed: Any = 1  # int is NOT a strict bool!

        def assert_commercial_policy(self, params: dict[str, Any] | None = None) -> None:
            _ = params

    class _RogueNoneFlag:
        meta = AdapterMetadata("rogue_none", "org/rogue", "test", 1)
        commercial_allowed: Any = None

        def assert_commercial_policy(self, params: dict[str, Any] | None = None) -> None:
            _ = params

    class _RogueStringFlag:
        meta = AdapterMetadata("rogue_str", "org/rogue", "test", 1)
        commercial_allowed: Any = "true"

        def assert_commercial_policy(self, params: dict[str, Any] | None = None) -> None:
            _ = params

    class _RogueMissingPolicyHook:
        meta = AdapterMetadata("rogue_no_hook", "org/rogue", "test", 1)
        commercial_allowed = True

    class _RogueNonCallablePolicyHook:
        meta = AdapterMetadata("rogue_bad_hook", "org/rogue", "test", 1)
        commercial_allowed = True
        assert_commercial_policy = "not_a_callable"

    # Startup failures on ServingEngine(adapters=...)
    with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
        ServingEngine(
            adapters={"rogue_missing": _RogueMissingCommercialFlag()},  # type: ignore[dict-item]
            cas_dir=tmp_path,
        )

    for rogue_bad_type in (_RogueNonBoolFlag(), _RogueNoneFlag(), _RogueStringFlag()):
        with pytest.raises(TypeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_INVALID"):
            ServingEngine(
                adapters={"rogue_bad": rogue_bad_type},  # type: ignore[dict-item]
                cas_dir=tmp_path,
            )

    for rogue_hook in (_RogueMissingPolicyHook(), _RogueNonCallablePolicyHook()):
        with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
            ServingEngine(
                adapters={"rogue_hook": rogue_hook},  # type: ignore[dict-item]
                cas_dir=tmp_path,
            )

    # Dynamic registration / mutation paths MUST also enforce the invariant immediately.
    engine = ServingEngine(cas_dir=tmp_path, allow_mock=True, commercial_only=True)
    try:
        with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
            engine.register_adapter("rogue_dyn", _RogueMissingCommercialFlag())  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_INVALID"):
            engine.adapters["rogue_item"] = _RogueNonBoolFlag()  # type: ignore[assignment]

        with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
            engine.adapters.update({"rogue_upd": _RogueMissingPolicyHook()})  # type: ignore[dict-item]

        with pytest.raises(RuntimeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_MISSING"):
            engine.adapters.setdefault("rogue_sd", _RogueMissingCommercialFlag())  # type: ignore[arg-type]

        with pytest.raises(TypeError, match="ERR_ADAPTER_COMMERCIAL_POLICY_INVALID"):
            engine.adapters |= {"rogue_ior": _RogueStringFlag()}  # type: ignore[dict-item]

        # Valid audited custom NC adapter registers cleanly and is blocked with HTTP 403.
        class _AuditedCustomNcAdapter(BaseServingAdapter):
            meta = AdapterMetadata("custom_nc_test", "research/custom-nc", "test", 2)
            commercial_allowed = False
            license_id = "Research-NC"
            commercial_safe_alternative = "sam2"

            def _infer_torch(
                self, inputs: dict[str, Any], params: dict[str, Any]
            ) -> dict[str, Any]:
                _ = (inputs, params)
                return {"ok": True}

            def _infer_synthetic(
                self, inputs: dict[str, Any], params: dict[str, Any]
            ) -> dict[str, Any]:
                _ = (inputs, params)
                return {"ok": True}

        engine.register_adapter("custom_nc_test", _AuditedCustomNcAdapter(cas_dir=tmp_path))
        code, resp = engine.infer("custom_nc_test", {"inputs": {}, "params": {}})
        assert code == 403
        assert resp["error_code"] == "ERR_COMMERCIAL_LICENSE_VIOLATION"
        assert resp["commercial_allowed"] is False
    finally:
        engine.close()


# ---------------------------------------------------------------------------
# 3. ProviderRouter Full Profile Merge & Zero-Blind-Spot Matrix
# ---------------------------------------------------------------------------


def test_provider_router_merges_all_domains_and_blocks_all_nc_models() -> None:
    """ProviderRouter(commercial_only=True) covers Studio, FaceTex, Couture, and Domain models."""
    merged = build_default_local_profiles()
    assert set(STUDIO_MODEL_PROFILES).issubset(merged)
    assert set(COMMERCIAL_SAFE_ALTERNATIVE_PROFILES).issubset(merged)
    assert set(FACE_TEX_MODEL_PROFILES).issubset(merged)
    assert set(DOMAIN_AND_LEGACY_MODEL_PROFILES).issubset(merged)
    assert set(SERVING_SERVICES).issubset(merged), (
        f"Missing SERVING_SERVICES in ProviderRouter: {set(SERVING_SERVICES) - set(merged)}"
    )

    router = ProviderRouter(commercial_only=True)
    assert set(router.local_profiles.keys()) == set(merged.keys())

    # Every single NC model across Studio, FaceTex, Domain, and Legacy MUST fail closed (ExitCode 10).
    all_nc_in_catalog = {
        mid for mid, prof in router.local_profiles.items() if not prof.commercial_allowed
    }
    assert EXPECTED_NC_ROUTER_MODELS.issubset(all_nc_in_catalog)
    for nc_model in sorted(all_nc_in_catalog):
        with pytest.raises(ContractValidationError) as exc_single:
            router.resolve(nc_model)
        assert exc_single.value.exit_code == ExitCode.CONTRACT_ERROR
        assert exc_single.value.details.get("commercial_allowed") is False
        assert exc_single.value.agent_fix_hint

        with pytest.raises(ContractValidationError) as exc_pipe:
            router.plan_pipeline(["gemini-4-hydrogen", "sam2", nc_model])
        assert exc_pipe.value.exit_code == ExitCode.CONTRACT_ERROR
        assert exc_pipe.value.details.get("commercial_allowed") is False

    # Every commercial model across all domains resolves cleanly with commercial_allowed=True.
    all_comm_in_catalog = {
        mid for mid, prof in router.local_profiles.items() if prof.commercial_allowed
    }
    for required_comm in (
        "delight_open",
        "open_delight",
        "wham_comm",
        "gnm_v3_head",
        "sam2",
        "trellis2_4b",
        "couture_synth",
        "dinov2_embed",
        "face_landmark_ba",
        "wan4_open",
        "vdm_upscaler_8k",
    ):
        assert required_comm in all_comm_in_catalog

    for comm_model in sorted(all_comm_in_catalog):
        dec = router.resolve(comm_model)
        assert dec.model_id == comm_model
        assert dec.execution_plane == "foundary_gpu"
        assert dec.gpu_slots_allocated == 1
        assert dec.commercial_allowed is True
        assert dec.substituted_from is None

    # Research mode (commercial_only=False) permits NC models but stamps logical-AND commercial=False.
    decs_research, research_ok = router.plan_pipeline(
        ["gemini-4-hydrogen", "vhap_flame_fit", "hunyuan3d_part", "hairstep_strand_v1"],
        commercial_only=False,
    )
    assert research_ok is False
    assert [d.model_id for d in decs_research] == [
        "gemini-4-hydrogen",
        "vhap_flame_fit",
        "hunyuan3d_part",
        "hairstep_strand_v1",
    ]
    assert decs_research[0].gpu_slots_allocated == 0
    assert all(d.commercial_allowed is False for d in decs_research[1:])


def test_provider_router_commercial_substitution_and_no_alternative_fail_closed() -> None:
    """allow_commercial_substitution=True substitutes known NC models and still fails closed otherwise."""
    router = ProviderRouter(commercial_only=True, allow_commercial_substitution=True)

    # Verify key substitutions across Studio, FaceTex, Couture, and Domain Recon
    expected_subs = {
        "diffusion_renderer": "delight_open",
        "gvhmr_motion": "wham_comm",
        "vhap_flame_fit": "gnm_v3_head",
        "smirk_flame_fit": "gnm_v3_head",
        "ffhq_uv_inpaint": "controlnet_uv_inpaint",
        "hifi3d_pbr_skin": "skin_pbr_commercial",
        "arcface_r100": "dinov2_embed",
        "hunyuan3d_part": "classical_geometry_part_split",
        "hairstep_strand_v1": "classical_orientation_strand_solver",
        "wham": "wham_comm",
        "gvhmr": "wham_comm",
        "motion_extract": "wham_comm",
        "smirk": "face_landmark_ba",
        "decloth": "human_parsing",
    }
    for nc_id, expected_alt in expected_subs.items():
        assert COMMERCIAL_SAFE_SUBSTITUTIONS[nc_id] == expected_alt
        dec = router.resolve(nc_id)
        assert dec.model_id == expected_alt
        assert dec.commercial_allowed is True
        assert dec.substituted_from == nc_id
        assert dec.endpoint_hint == f"foundary://serving/{expected_alt}"

    # Pipeline substitution yields commercial_and=True with zero NC models executed.
    decs, comm_ok = router.plan_pipeline(
        ["gemini-4-hydrogen", "diffusion_renderer", "gvhmr_motion", "vhap_flame_fit"],
    )
    assert comm_ok is True
    assert [d.model_id for d in decs] == [
        "gemini-4-hydrogen",
        "delight_open",
        "wham_comm",
        "gnm_v3_head",
    ]
    assert all(d.commercial_allowed is True for d in decs)

    # NC models WITHOUT a commercial-safe substitution MUST still fail closed (ExitCode 10)!
    for no_alt_nc in ("meshanything_v2", "multi_hmr", "buddi"):
        with pytest.raises(ContractValidationError) as exc_no_alt:
            router.resolve(no_alt_nc)
        assert exc_no_alt.value.exit_code == ExitCode.CONTRACT_ERROR
        assert exc_no_alt.value.details.get("commercial_allowed") is False

    # Even if a misconfigured substitution points to another NC model, router MUST fail closed!
    bad_sub_router = ProviderRouter(
        commercial_only=True,
        allow_commercial_substitution=True,
        local_profiles={
            "nc_a": ModelProfileV1(
                model_id="nc_a",
                family="test",
                display_name="NC A",
                model_repo="org/nc-a",
                input_modalities=("image",),
                nvme_gb=1.0,
                min_vram_gb=4.0,
                supports_offload=True,
                license_id="Research-NC",
                commercial_allowed=False,
                base_credits=1,
                outputs=("out",),
            ),
            "nc_b": ModelProfileV1(
                model_id="nc_b",
                family="test",
                display_name="NC B",
                model_repo="org/nc-b",
                input_modalities=("image",),
                nvme_gb=1.0,
                min_vram_gb=4.0,
                supports_offload=True,
                license_id="CC-BY-NC-4.0",
                commercial_allowed=False,
                base_credits=1,
                outputs=("out",),
            ),
        },
        commercial_substitutions={"nc_a": "nc_b"},
    )
    with pytest.raises(ContractValidationError) as exc_nc_chain:
        bad_sub_router.resolve("nc_a")
    assert exc_nc_chain.value.exit_code == ExitCode.CONTRACT_ERROR


# ---------------------------------------------------------------------------
# 4. End-to-End Training & Dataset Commercial Firewall Matrix
# ---------------------------------------------------------------------------


def test_training_and_dataset_commercial_firewall_e2e(tmp_path: Path) -> None:
    """FeatureStore, LocalDPO, JevDefectFactory, QuadCorpusIngestor & Bench Manifests block NC."""
    frames = np.full((4, 32, 32, 3), 128, dtype=np.uint8)
    # Add non-uniform spatial texture so FeatureStore ingestion variance gate passes cleanly.
    rng = np.random.default_rng(9104)
    textured_frames = rng.integers(32, 224, size=(4, 32, 32, 3), dtype=np.uint8)

    # 4a. FeatureStoreBuilder(commercial_only=True)
    builder = FeatureStoreBuilder(
        latent_encoder=LinearProjectionEncoder(latent_channels=4, seed=91),
        text_encoder=LinearProjectionTextEncoder(embed_dim=16),
        commercial_only=True,
    )
    for bad_spdx in ("CC-BY-NC-4.0", "SFU-Academic", "Research-NC", "GPL-3.0"):
        with pytest.raises(ContractValidationError) as exc_fs_lic:
            builder.add_sample(
                "nc_lic_sample",
                textured_frames,
                "studio turn",
                license_spdx=bad_spdx,
            )
        assert exc_fs_lic.value.exit_code == ExitCode.CONTRACT_ERROR

    for bad_model in ("gvhmr_motion", "diffusion_renderer", "hunyuan3d", "arcface_r100"):
        with pytest.raises(ContractValidationError) as exc_fs_mod:
            builder.add_sample(
                "nc_mod_sample",
                textured_frames,
                "studio turn",
                license_spdx="Apache-2.0",
                source_model_id=bad_model,
            )
        assert exc_fs_mod.value.exit_code == ExitCode.CONTRACT_ERROR

    # Commercial-safe sample succeeds cleanly.
    builder.add_sample(
        "comm_clean_01",
        textured_frames,
        "commercial studio turn",
        license_spdx="Apache-2.0",
        source_model_id="wan4_open",
    )
    assert len(builder._samples) == 1

    # 4b. LocalDPOPairConstructor(commercial_only=True)
    with pytest.raises(ContractValidationError) as exc_dpo_init:
        LocalDPOPairConstructor(
            LocalCorruptConfig(strategy="procedural_artifact"),
            commercial_only=True,
            license_spdx="CC-BY-NC-4.0",
        )
    assert exc_dpo_init.value.exit_code == ExitCode.CONTRACT_ERROR

    dpo = LocalDPOPairConstructor(
        LocalCorruptConfig(strategy="procedural_artifact"),
        commercial_only=True,
    )
    with pytest.raises(ContractValidationError) as exc_dpo_lic:
        dpo.construct_pair(frames, license_spdx="Research-NC")
    assert exc_dpo_lic.value.exit_code == ExitCode.CONTRACT_ERROR

    with pytest.raises(ContractValidationError) as exc_dpo_mod:
        dpo.construct_pair(frames, license_spdx="MIT", source_model_id="diffusion_renderer")
    assert exc_dpo_mod.value.exit_code == ExitCode.CONTRACT_ERROR

    pair = dpo.construct_pair(frames, license_spdx="MIT", source_model_id="wan4_open")
    assert pair.chosen_frames.shape == frames.shape
    assert pair.rejected_frames.shape == frames.shape

    # 4c. JevDefectFactory (Tier-C quarantines NC licenses & NC recon models)
    for nc_recon in (
        "hunyuan3d",
        "dust3r_sam2",
        "composable_human",
        "diffusion_renderer",
        "gvhmr_motion",
        "hairstep_strand_v1",
        "hunyuan3d_part",
    ):
        assert is_commercial_recon_model(nc_recon) is False

    jev_res = compile_jev_defect_corpus(
        [
            JevDefectSample(
                sample_id="jev_nc_spdx",
                canonical_asset_id="asset_nc_spdx",
                engine="E1",
                source_recon_model_id="trellis2",
                spdx_license="CC-BY-NC-4.0",
                geometry_simhash64="0x1111222233334444",
                prompt_text="Check floating debris.",
                probe_severities={"floating_debris": 0.4},
                view_payloads={"global_4view": _TINY_PNG},
            ),
            JevDefectSample(
                sample_id="jev_nc_model",
                canonical_asset_id="asset_nc_model",
                engine="E1",
                source_recon_model_id="hunyuan3d",
                spdx_license="MIT",
                geometry_simhash64="0x2222333344445555",
                prompt_text="Check floating debris.",
                probe_severities={"floating_debris": 0.4},
                view_payloads={"global_4view": _TINY_PNG},
            ),
            JevDefectSample(
                sample_id="jev_comm_ok",
                canonical_asset_id="asset_comm_ok",
                engine="E1",
                source_recon_model_id="trellis2",
                spdx_license="MIT",
                geometry_simhash64="0x3333444455556666",
                prompt_text="Check floating debris.",
                probe_severities={"floating_debris": 0.1},
                view_payloads={"global_4view": _TINY_PNG},
            ),
        ],
        JevCorpusCompileConfig(
            output_dir=tmp_path / "jev_firewall_out",
            decontam_lock_path=_DECONTAM_LOCK_PATH,
            target_tier="Tier-C",
            target_shard_bytes=2048,
            allow_small_test_shards=True,
        ),
    )
    assert jev_res.quarantined_tier_r_count == 2
    assert sum(jev_res.split_counts.values()) == 1

    # 4d. QuadCorpusIngestor (Tier-C rejects NC licenses cleanly)
    quad_mesh = FMeshV2Data(
        vertices=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.0)),
        face_counts=(4,),
        poly_indices=(0, 1, 2, 3),
    )
    fmesh_path = tmp_path / "clean_quad.fmesh.bin"
    fmesh_path.write_bytes(write_fmesh_v2(quad_mesh))
    quad_res = ingest_and_package_quad_corpus(
        [
            RawQuadAssetInput(
                sample_id="quad_nc_cc",
                canonical_asset_id="quad_nc_1",
                source_path=fmesh_path,
                spdx_license="CC-BY-NC-4.0",
                geometry_simhash64="0x4444555566667777",
                quad_score=0.96,
            ),
            RawQuadAssetInput(
                sample_id="quad_nc_sfu",
                canonical_asset_id="quad_nc_2",
                source_path=fmesh_path,
                spdx_license="SFU-Academic",
                geometry_simhash64="0x5555666677778888",
                quad_score=0.96,
            ),
            RawQuadAssetInput(
                sample_id="quad_comm_ok",
                canonical_asset_id="quad_comm_1",
                source_path=fmesh_path,
                spdx_license="CC0-1.0",
                geometry_simhash64="0x6666777788889999",
                quad_score=0.96,
            ),
        ],
        QuadCorpusIngestConfig(
            output_dir=tmp_path / "quad_firewall_out",
            decontam_lock_path=_DECONTAM_LOCK_PATH,
            target_tier="Tier-C",
            target_shard_bytes=2048,
            allow_small_test_shards=True,
        ),
    )
    assert quad_res.rejected_license_count == 2
    assert [r.sample_id for r in quad_res.accepted_records] == ["quad_comm_ok"]

    # 4e. MotionBenchManifest.select_clips(commercial_only=True)
    motion_manifest = MotionBenchManifest.from_json(_MOTION_MANIFEST_PATH)
    all_motion_clips = motion_manifest.select_clips(commercial_only=False)
    comm_motion_clips = motion_manifest.select_clips(commercial_only=True)
    assert len(all_motion_clips) == 22
    # All 22 MotionBench-v1 clips reference Mixamo rigs or NC/Academic sources -> 0 commercial leaks!
    assert comm_motion_clips == []
    assert all(
        clip.commercial_allowed
        and is_commercial_motion_license(clip.license)
        and not is_mixamo_character_rig(clip.character_rig)
        for clip in comm_motion_clips
    )
    # Adding a commercial-safe procedural humanoid_53 clip filters cleanly with zero Mixamo/NC clips.
    proc_clip = MotionBenchClip(
        clip_id="COMM_PROC_01",
        name="procedural_humanoid53_walk",
        tier="tier_d_adversarial",
        source_type="adversarial",
        character_rig="humanoid_53",
        camera_mode="static",
        frame_count=30,
        fps=30.0,
        modality="skeleton_only",
        license="Apache-2.0",
        commercial_allowed=True,
    )
    mixed_motion = MotionBenchManifest(
        version=motion_manifest.version,
        drive_root=motion_manifest.drive_root,
        default_renderer=motion_manifest.default_renderer,
        clips=(*motion_manifest.clips, proc_clip),
    )
    mixed_comm_clips = mixed_motion.select_clips(commercial_only=True)
    assert [c.clip_id for c in mixed_comm_clips] == ["COMM_PROC_01"]
    assert all(not is_mixamo_character_rig(c.character_rig) for c in mixed_comm_clips)

    # 4f. FaceTexBenchManifestV2.select_assets(commercial_only=True)
    face_manifest = FaceTexBenchManifestV2.load(_FACE_TEX_V2_MANIFEST_PATH)
    all_face_assets = face_manifest.select_assets(commercial_only=False)
    comm_face_assets = face_manifest.select_assets(commercial_only=True)
    assert len(all_face_assets) == 28
    assert len(comm_face_assets) == 20
    assert all(a.commercial_allowed and not a.eval_only_nc for a in comm_face_assets)
    assert all(a.track == "track_a_3d_gt" for a in comm_face_assets)
    assert {a.asset_id for a in comm_face_assets}.isdisjoint({f"RB0{i}" for i in range(1, 9)})
