# Copyright 2026 Sautille-Stroke / DervGen. All rights reserved.
"""PLAN-0265 PR-265-03 regression tests: WGP-Geo verifier, synapse.reverse & NB3 ExitCode 42."""

from __future__ import annotations

import builtins
import json
import math
import sys
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft7Validator
from synapse.errors import AntiDistillationViolationError, ContractValidationError, ExitCode
from synapse.recon.wgp_geo import (
    NB3_ANTI_DISTILLATION_EXIT_CODE,
    GeoVerificationReport,
    WgpGeoBlueprint,
    compile_nb3_multiplane_cards,
    compile_wgp_geo_blueprint,
    get_wgp_geo_schema_path,
    load_wgp_geo_schema,
    verify_geo_blueprint,
)


def _valid_mug_blueprint_doc() -> dict[str, Any]:
    """Build a minimal valid WGP-Geo v1.0 blueprint dict for verifier testing."""
    return {
        "wgp_version": "2.0.0",
        "schema_version": "wgp_geo_blueprint.v1",
        "blueprint_id": "ceramic_mug_plan0265",
        "category": "drinkware",
        "metric_bbox_m": [0.12, 0.10, 0.09],
        "params": [
            {
                "name": "wall_mm",
                "default_value": 4.0,
                "min_value": 2.0,
                "max_value": 10.0,
                "unit": "mm",
            },
            {
                "name": "height_m",
                "default_value": 0.10,
                "min_value": 0.05,
                "max_value": 0.25,
                "unit": "m",
            },
        ],
        "constraints": [
            {
                "expression": "wall_mm >= 2.0 AND height_m > 0.05",
                "message": "Mug wall must be >= 2mm and height > 5cm.",
            }
        ],
        "parts": [
            {
                "part_id": "mug_body",
                "domain_category": "generic_rigid",
                "topology_policy": "strict",
                "operator": {
                    "op": "revolve",
                    "axis": "Y",
                    "angle_deg": 360.0,
                    "radial_segments": 24,
                    "min_wall_mm": 3.0,
                    "profile_rz": [
                        [0.0, 0.0],
                        [0.040, 0.0],
                        [0.042, 0.10],
                        [0.036, 0.10],
                        [0.035, 0.008],
                        [0.0, 0.008],
                    ],
                },
                "sockets": [
                    {
                        "socket_name": "socket_handle_mount",
                        "kind": "rigid_mount",
                        "axis": "X",
                        "ring_vertex_count": 12,
                        "radius_m": 0.01,
                    }
                ],
            },
            {
                "part_id": "mug_handle",
                "domain_category": "generic_rigid",
                "topology_policy": "strict",
                "attach_to": "mug_body",
                "attach_at": "socket_handle_mount",
                "operator": {
                    "op": "prim",
                    "kind": "torus",
                    "radius_m": 0.025,
                    "minor_radius_m": 0.006,
                    "radial_segments": 16,
                    "rings": 10,
                },
                "sockets": [
                    {
                        "socket_name": "socket_body_attach",
                        "kind": "rigid_mount",
                        "axis": "X",
                        "ring_vertex_count": 12,
                        "radius_m": 0.01,
                    }
                ],
            },
        ],
        "connections": [
            {
                "parent_part_id": "mug_body",
                "parent_socket": "socket_handle_mount",
                "child_part_id": "mug_handle",
                "child_socket": "socket_body_attach",
                "connector_mode": "rigid_socket_mount",
            }
        ],
        "provenance": {
            "source": "internal_procedural_cad",
            "training_allowed": True,
            "commercial_eval_allowed": True,
        },
    }


def _block_wgp_import(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure no test code path can import top-level ``wgp`` at runtime."""
    for mod_name in list(sys.modules):
        if mod_name == "wgp" or mod_name.startswith("wgp."):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.setitem(sys.modules, "wgp", None)  # type: ignore[arg-type]

    real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals_: dict[str, Any] | None = None,
        locals_: dict[str, Any] | None = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name == "wgp" or name.startswith("wgp."):
            raise ImportError(f"Blocked runtime import of {name!r} during zero-wgp test")
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)


# ---------------------------------------------------------------------------
# (a) wgp_geo_blueprint.schema.json loadable from synapse.recon.wgp_geo
# ---------------------------------------------------------------------------


def test_wgp_geo_blueprint_schema_is_valid_draft7_and_locally_packaged() -> None:
    """G265-03a: Local wgp_geo_blueprint.schema.json exists and passes Draft7Validator.check_schema."""
    schema_path = get_wgp_geo_schema_path()
    assert schema_path.is_file(), f"Missing schema at {schema_path}"
    assert schema_path.name == "wgp_geo_blueprint.schema.json"
    assert "recon" in schema_path.parts and "wgp_geo" in schema_path.parts

    schema_doc = load_wgp_geo_schema()
    Draft7Validator.check_schema(schema_doc)
    assert schema_doc["title"] == "WGPGeoBlueprint"
    assert "parts" in schema_doc["required"]
    assert "GeoOperator" in schema_doc["definitions"]


# ---------------------------------------------------------------------------
# (b) geo_verifier positive & negative verification without wgp installed
# ---------------------------------------------------------------------------


def test_geo_verifier_positive_and_compiler_roundtrip_without_wgp(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G265-03b: verify_geo_blueprint & WgpGeoCompiler work cleanly with zero wgp dependency."""
    _block_wgp_import(monkeypatch)

    doc = _valid_mug_blueprint_doc()
    report = verify_geo_blueprint(doc)
    assert isinstance(report, GeoVerificationReport)
    assert report.valid is True
    assert report.blueprint_id == "ceramic_mug_plan0265"
    assert report.resolved_params == {"wall_mm": 4.0, "height_m": 0.10}
    assert report.violations == []

    # Version alias 2.1 -> 2.0.0 normalization
    doc_v21 = dict(doc)
    doc_v21["wgp_version"] = "2.1"
    rep_v21 = verify_geo_blueprint(doc_v21)
    assert rep_v21.valid is True

    # End-to-end compile through synapse WgpGeoCompiler
    bp = WgpGeoBlueprint.model_validate(doc)
    compiled = compile_wgp_geo_blueprint(bp)
    assert len(compiled.parts) == 2
    assert compiled.blueprint_id == "ceramic_mug_plan0265"


def test_geo_verifier_negative_cases_enforce_neg_wg01_to_wg04_and_bp03(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """G265-03b negative matrix: NEG-WG01, NEG-WG02, NEG-WG03, NEG-WG04, NEG-BP03."""
    _block_wgp_import(monkeypatch)

    # 1. NEG-WG01: schema failure (missing required field)
    bad_schema = _valid_mug_blueprint_doc()
    del bad_schema["parts"]
    rep_schema = verify_geo_blueprint(bad_schema)
    assert rep_schema.valid is False
    assert any(v.rule_id == "NEG-WG01" for v in rep_schema.violations)

    # 2. NEG-WG01: parameter override violates min_value & constraint expression
    rep_param = verify_geo_blueprint(
        _valid_mug_blueprint_doc(),
        param_overrides={"wall_mm": 1.0},
    )
    assert rep_param.valid is False
    assert sum(1 for v in rep_param.violations if v.rule_id == "NEG-WG01") >= 2

    # 3. NEG-WG02: organic head_detail collapsing to symbolic prim box
    bad_organic = _valid_mug_blueprint_doc()
    bad_organic["parts"].append(
        {
            "part_id": "hero_head",
            "domain_category": "head_detail",
            "topology_policy": "strict",
            "operator": {"op": "prim", "kind": "sphere", "radius_m": 0.11},
        }
    )
    rep_organic = verify_geo_blueprint(bad_organic)
    assert rep_organic.valid is False
    assert any(v.rule_id == "NEG-WG02" and v.part_id == "hero_head" for v in rep_organic.violations)

    # 4. NEG-WG03: cyclic attachment graph + mismatched seam_loop_bridge ring_vertex_count
    bad_cycle = _valid_mug_blueprint_doc()
    bad_cycle["parts"][0]["attach_to"] = "mug_handle"
    bad_cycle["parts"][0]["sockets"][0]["ring_vertex_count"] = 16
    bad_cycle["parts"][1]["sockets"][0]["ring_vertex_count"] = 12
    bad_cycle["connections"][0]["connector_mode"] = "seam_loop_bridge"
    rep_cycle = verify_geo_blueprint(bad_cycle)
    assert rep_cycle.valid is False
    wg03_msgs = [v.message for v in rep_cycle.violations if v.rule_id == "NEG-WG03"]
    assert any("ring_vertex_count mismatch" in m for m in wg03_msgs)
    assert any("Cyclic dependency" in m for m in wg03_msgs)

    # 5. NEG-WG04: hair part with watertight strict topology + thin revolve wall
    bad_wall_and_hair = _valid_mug_blueprint_doc()
    bad_wall_and_hair["parts"][0]["operator"]["min_wall_mm"] = 12.0
    bad_wall_and_hair["parts"].append(
        {
            "part_id": "hero_hair",
            "domain_category": "hair_groom",
            "topology_policy": "strict",
            "operator": {
                "op": "field_leaf",
                "engine": "hair_groom_pack",
                "pack_relpath": "packs/hair.bin",
            },
        }
    )
    rep_wg04 = verify_geo_blueprint(bad_wall_and_hair)
    assert rep_wg04.valid is False
    wg04_msgs = [v.message for v in rep_wg04.violations if v.rule_id == "NEG-WG04"]
    assert any("radial wall thickness" in m for m in wg04_msgs)
    assert any("NEG-BP06" in m for m in wg04_msgs)

    # 6. NEG-BP03: nano_banana provenance with training_allowed=True rejected
    bad_prov = _valid_mug_blueprint_doc()
    bad_prov["provenance"] = {"source": "nano_banana_3", "training_allowed": True}
    rep_prov = verify_geo_blueprint(bad_prov)
    assert rep_prov.valid is False
    assert any(v.rule_id == "NEG-BP03" for v in rep_prov.violations)


# ---------------------------------------------------------------------------
# (c) synapse.reverse package imports & smoke test without wgp installed
# ---------------------------------------------------------------------------


def test_synapse_reverse_imports_and_offline_pipeline_smoke_without_wgp(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """G265-03c: synapse.reverse imports cleanly and runs corpus/outline/fountain smoke without wgp."""
    _block_wgp_import(monkeypatch)

    import synapse.reverse as rev
    from synapse.reverse import (
        FullBookExtractor,
        ModelConfig,
        OfflineScaffoldBackend,
        StateMachine,
        chunk_chapters_and_scenes,
        compile_fountain,
        compile_storyboard,
        detect_genre_profiles,
        distill_world_setting,
        evaluate_rebuild,
        project_structure_and_outlines_to_world_package,
        validate_book_structure,
        validate_chapter_outline_book,
        validate_fountain_roundtrip,
        validate_world_package,
    )

    assert hasattr(rev, "FullBookExtractor")
    assert hasattr(rev, "StateMachine")

    # 1. Corpus ingestion & genre profile detection
    novel_text = (
        "第一章 雾港钟楼\n\n"
        "夜色沉入雾港，林辰站在蒸汽钟楼的铁阶前，手中紧握那枚刻着齿轮纹路的怀表。\n"
        "“子时之前必须把星历密文交给沈砚。”他低声道，推开锈迹斑斑的铜门。\n\n"
        "第二章 铜门暗影\n\n"
        "钟楼大厅内弥漫着煤油与铁锈的气味，沈砚从石柱后走出，接过怀表并展开旧城星图。\n"
        "“议会已经封锁了东区码头，我们必须在潮退前穿过地下水道。”沈砚沉声说道。\n"
    )
    novel_path = tmp_path / "synthetic_fog_harbor.txt"
    novel_path.write_text(novel_text, encoding="utf-8")

    chapters = chunk_chapters_and_scenes(novel_text)
    assert len(chapters) == 2

    profiles = detect_genre_profiles(novel_text)
    assert isinstance(profiles, list)

    # 2. Offline FullBookExtractor -> BookStructure & ChapterOutlineBook -> WorldPackage
    out_dir = tmp_path / "extract_out"
    extractor = FullBookExtractor(
        OfflineScaffoldBackend(ModelConfig(provider="offline")),
        work_id="fog_harbor_smoke",
        book_title="雾港钟楼",
    )
    extract_report = extractor.extract_file(
        novel_path,
        out_dir=out_dir,
    )
    assert extract_report["total_extracted_chapters"] == 2
    assert extract_report["failed_chapters"] == {}

    bs = json.loads((out_dir / "book_structure.json").read_text(encoding="utf-8"))
    ob = json.loads((out_dir / "chapter_outlines.json").read_text(encoding="utf-8"))
    distill_world_setting(bs, ob)
    validate_book_structure(bs)
    validate_chapter_outline_book(ob, book_structure=bs)

    wp = project_structure_and_outlines_to_world_package(bs, ob)
    validate_world_package(wp)

    # 3. Deterministic projectors (Fountain + Storyboard with verify_native_axis=False)
    fountain_text = compile_fountain(wp)
    assert isinstance(fountain_text, str) and len(fountain_text.strip()) > 0
    rt = validate_fountain_roundtrip(fountain_text)
    assert isinstance(rt, dict)

    storyboard, refs, jump_violations = compile_storyboard(wp, verify_native_axis=False)
    assert "shots" in storyboard
    assert isinstance(refs, dict)
    assert isinstance(jump_violations, list)

    # 4. StateMachine & evaluate_rebuild smoke
    sm = StateMachine()
    assert sm is not None
    eval_res = evaluate_rebuild(
        context_slice={"chapter": 1, "active_rules": [], "entities": []},
        orig_chapter_text="夜色沉入雾港，林辰站在蒸汽钟楼的铁阶前，推开铜门并展开旧城星图。",
        rebuilt_chapter_text="林辰推开铜门，沈砚展开旧城星图准备穿过地下水道。",
        expected_beats=["推开铜门", "展开旧城星图"],
    )
    assert eval_res["cheat_flags"] == []
    assert eval_res["l_sem"]["event_recall"] >= 0.5


# ---------------------------------------------------------------------------
# (d) NB3 anti-distillation ExitCode 42 (NEG-265-06)
# ---------------------------------------------------------------------------


def test_neg_265_06_nb3_multiplane_anti_distillation_exit_code_42() -> None:
    """NEG-265-06: training_allowed=True on manifest or layer MUST yield ExitCode 42."""
    assert NB3_ANTI_DISTILLATION_EXIT_CODE == 42
    assert int(ExitCode.ANTI_DISTILLATION_VIOLATION) == 42

    # 1. Manifest-level training_allowed=True -> ExitCode 42
    with pytest.raises(AntiDistillationViolationError) as exc_manifest:
        compile_nb3_multiplane_cards(
            {
                "stack_id": "illegal_distill_manifest",
                "training_allowed": True,
                "commercial_allowed": True,
                "layers": [
                    {
                        "layer_id": "bg_sky",
                        "rgba_uri": "cas://sha256/sky.png",
                        "z_distance_m": 250.0,
                        "training_allowed": False,
                    }
                ],
            }
        )
    assert exc_manifest.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_manifest.value.exit_code) == 42
    assert exc_manifest.value.details["exit_code"] == 42

    # 2. Layer-level training_allowed=True -> ExitCode 42
    with pytest.raises(AntiDistillationViolationError) as exc_layer:
        compile_nb3_multiplane_cards(
            {
                "stack_id": "illegal_distill_layer",
                "training_allowed": False,
                "commercial_allowed": True,
                "layers": [
                    {
                        "layer_id": "bg_sky",
                        "rgba_uri": "cas://sha256/sky.png",
                        "z_distance_m": 250.0,
                        "training_allowed": False,
                    },
                    {
                        "layer_id": "fg_bridge",
                        "rgba_uri": "cas://sha256/bridge.png",
                        "z_distance_m": 8.0,
                        "training_allowed": True,
                    },
                ],
            }
        )
    assert exc_layer.value.exit_code == ExitCode.ANTI_DISTILLATION_VIOLATION
    assert int(exc_layer.value.exit_code) == 42
    assert exc_layer.value.details["layer_id"] == "fg_bridge"

    # 3. Positive compilation: pinhole frustum math & far-to-near depth ordering
    result = compile_nb3_multiplane_cards(
        {
            "stack_id": "vista_plan0265",
            "training_allowed": False,
            "commercial_allowed": True,
            "layers": [
                {
                    "layer_id": "mid_ruins",
                    "rgba_uri": "cas://sha256/ruins.png",
                    "z_distance_m": 40.0,
                    "training_allowed": False,
                },
                {
                    "layer_id": "fg_bridge",
                    "rgba_uri": "cas://sha256/bridge.png",
                    "z_distance_m": 6.0,
                    "training_allowed": False,
                },
                {
                    "layer_id": "bg_sky",
                    "rgba_uri": "cas://sha256/sky.png",
                    "z_distance_m": 250.0,
                    "training_allowed": False,
                },
            ],
        },
        fov_y_deg=40.0,
        aspect_ratio=16.0 / 9.0,
    )
    assert result["training_allowed"] is False
    assert result["commercial_allowed"] is True
    assert result["anti_distillation_exit_code"] == 42
    assert result["depth_order"] == "far_to_near"
    cards = result["cards"]
    assert [c["layer_id"] for c in cards] == ["bg_sky", "mid_ruins", "fg_bridge"]
    assert [c["z_distance_m"] for c in cards] == [250.0, 40.0, 6.0]

    tan_half = math.tan(math.radians(40.0) * 0.5)
    for card in cards:
        expected_h = 2.0 * card["z_distance_m"] * tan_half
        expected_w = (16.0 / 9.0) * expected_h
        assert card["world_height_m"] == pytest.approx(expected_h, rel=1e-6)
        assert card["world_width_m"] == pytest.approx(expected_w, rel=1e-6)
        assert card["training_allowed"] is False

    # 4. commercial_allowed=False fails closed with ContractValidationError
    with pytest.raises(ContractValidationError):
        compile_nb3_multiplane_cards(
            {
                "stack_id": "non_commercial",
                "training_allowed": False,
                "commercial_allowed": False,
                "layers": [{"layer_id": "bg", "z_distance_m": 100.0}],
            }
        )


def test_wgp_bridge_works_with_slim_wgp_without_legacy_geo_verifier(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R265R-06: verify_blueprint_and_world_via_wgp must NOT crash on slim wgp@0.10.x (no wgp.geo_verifier)."""
    import types

    from synapse.recon.wgp_geo import GeoPart, PrimOp, WgpGeoBlueprint
    from synapse.recon.wgp_geo import wgp_bridge as wb

    slim_wgp = types.SimpleNamespace(World=object)
    monkeypatch.setattr(wb, "_wgp_mod", slim_wgp)
    assert wb.has_native_wgp() is True

    bp = WgpGeoBlueprint(
        blueprint_id="slim_bridge_probe",
        category="calibration.prop",
        metric_bbox_m=(0.2, 0.2, 0.2),
        parts=[GeoPart(part_id="box0", operator=PrimOp(kind="box", size_m=(0.1, 0.1, 0.1)))],
    )
    res = wb.verify_blueprint_and_world_via_wgp(bp, strict_wgp=True)
    assert res["verifier"] == "wgp+synapse"
    assert res["unsat_core_ids"] == []


def test_serving_reverse_extract_route_matches_grand_studio_bff_contract(tmp_path: Path) -> None:
    """R265R-06: POST /v1/reverse/extract serves grand-studio :8091 BFF & fails closed on bad inputs."""
    import json
    import threading
    import urllib.error
    import urllib.request

    from dervgen_serving.server import create_http_server

    server = create_http_server(host="127.0.0.1", port=0, cas_dir=tmp_path, allow_mock=True)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{port}/v1/reverse/extract"

        def _post(payload: dict) -> tuple[int, dict]:
            req = urllib.request.Request(
                url,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        status, body = _post(
            {
                "work_id": "novel_plan0265",
                "corpus_uri": "vault://books/novel_01.txt",
                "tenant_id": "tenant_alpha",
                "extraction_route": "fullbook_outline",
                "chapter_range": [1, 20],
                "genre_profiles": ["xianxia"],
            }
        )
        # NEG-M104-04: omitting inline_corpus_text fails closed 501 (zero dead 202 Accepted)
        assert status == 501
        assert body["exit_code"] == 50
        assert body["error_code"] == "ERR_ASYNC_CORPUS_FETCH_NOT_IMPLEMENTED"

        # Fail-closed negative: path traversal in corpus_uri -> 400
        bad_status, _ = _post({"work_id": "w1", "corpus_uri": "vault://../etc/passwd"})
        assert bad_status == 400

        # Fail-closed negative: inverted chapter_range -> 400
        bad_range, _ = _post(
            {
                "work_id": "w1",
                "corpus_uri": "vault://books/ok.txt",
                "chapter_range": [10, 5],
            }
        )
        assert bad_range == 400

        # PLAN-0280 NEG-280-04: SSRF / forbidden URI schemes MUST be rejected with 400
        for forbidden_uri in (
            "file:///etc/passwd",
            "http://169.254.169.254/latest/meta-data/",
            "http://example.com/book.txt",
            "https://127.0.0.1/internal.txt",
            "https://10.0.0.1/secret.txt",
            "https://localhost/secret.txt",
            "gopher://evil.example/1",
            "https://user:pass@example.com/book.txt",
        ):
            bad_scheme_status, _ = _post({"work_id": "w1", "corpus_uri": forbidden_uri})
            assert bad_scheme_status == 400, f"Expected 400 for forbidden URI {forbidden_uri!r}"

        # PLAN-0280 NEG-280-05: invalid extraction_route rejected with 400
        bad_route_status, _ = _post(
            {
                "work_id": "w1",
                "corpus_uri": "vault://books/ok.txt",
                "extraction_route": "unknown_route_xyz",
            }
        )
        assert bad_route_status == 400

        # Inline corpus execution runs real synapse.reverse across ALL 4 routes + chapter_range slicing
        def _get(path: str) -> tuple[int, dict]:
            req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", method="GET")
            try:
                with urllib.request.urlopen(req, timeout=5) as resp:
                    return resp.status, json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as err:
                return err.code, json.loads(err.read().decode("utf-8"))

        missing_status, _ = _get("/v1/reverse/jobs/synrev_nonexistent")
        assert missing_status == 404

        inline_status, inline_body = _post(
            {
                "work_id": "novel_inline",
                "corpus_uri": "https://cdn.example.com/books/demo.txt",
                "extraction_route": "ingest_corpus",
                "chapter_range": [1, 1],
                "inline_corpus_text": "第一章 启程\n序列九魔药与塔罗会在这座雾都苏醒。\n\n第二章 试炼\n他踏入迷雾。",
            }
        )
        assert inline_status == 200
        assert inline_body["status"] == "completed"
        assert inline_body["summary"]["total_chapter_count"] >= 2
        assert inline_body["summary"]["selected_chapter_count"] == 1
        assert "western_occult" in inline_body["summary"]["detected_genre_profiles"]

        poll_status, poll_body = _get(inline_body["poll_url"])
        assert poll_status == 200
        assert poll_body["job_id"] == inline_body["job_id"]
        assert poll_body["status"] == "completed"

        for route, extra_key, extra_text in (
            (
                "ingest_script",
                "scene_count",
                "INT. LAB - NIGHT\n\nALICE\nHello world.\n",
            ),
            (
                "fullbook_outline",
                "extracted_chapter_count",
                "第一章 启程\n林凡在青云宗觉醒灵根，获得古剑。\n\n第二章 试炼\n他击败守卫。",
            ),
            (
                "world_distill",
                "world_zone_count",
                "第一章 启程\n林凡在青云宗觉醒灵根，踏入北域秘境。\n\n第二章 试炼\n他晋升筑基期。",
            ),
        ):
            r_status, r_body = _post(
                {
                    "work_id": f"work_{route}",
                    "corpus_uri": "vault://books/demo.txt",
                    "extraction_route": route,
                    "inline_corpus_text": extra_text,
                }
            )
            assert r_status == 200, f"{route} failed: {r_body}"
            assert r_body["status"] == "completed"
            assert extra_key in r_body["summary"], f"{route} missing {extra_key}: {r_body}"
    finally:
        server.shutdown()
        server.server_close()


def test_verify_with_wgp_if_available_executes_local_geo_verifier_without_silent_bypass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PLAN-0280 NEG-280-03: verify_with_wgp_if_available must invoke synapse.recon.wgp_geo.geo_verifier."""
    from synapse.recon.wgp_geo import GeoPart, PrimOp, WgpGeoBlueprint
    from synapse.recon.wgp_geo.schema import verify_with_wgp_if_available

    _block_wgp_import(monkeypatch)
    bp = WgpGeoBlueprint(
        blueprint_id="plan0280_geo_probe",
        category="calibration.prop",
        metric_bbox_m=(0.2, 0.2, 0.2),
        parts=[GeoPart(part_id="box0", operator=PrimOp(kind="box", size_m=(0.1, 0.1, 0.1)))],
    )
    res = verify_with_wgp_if_available(bp)
    assert res["verifier"] == "synapse"
    assert res["geo_verifier_ran"] is True

    # Negative mutation: if geo_verifier flags a violation, verify_with_wgp_if_available MUST fail closed.
    from synapse.recon.wgp_geo import geo_verifier as gv

    class _FakeViolation:
        rule_id = "NEG_280_03_TEST"
        message = "Injected geometric violation"

    class _FakeReport:
        valid = False
        violations = (_FakeViolation(),)
        warnings = ()

    monkeypatch.setattr(gv, "verify_geo_blueprint", lambda *a, **kw: _FakeReport())
    with pytest.raises(ContractValidationError, match="NEG_280_03_TEST"):
        verify_with_wgp_if_available(bp)


def test_neg_m104_01_png_palette_rejects_oversized_idat_bomb() -> None:
    """NEG-M104-01: crafted 1x1 PNG IHDR with oversized compressed IDAT must fail boundedly."""
    import struct
    import zlib

    from synapse.io.png import PNG_MAGIC
    from synapse.reverse.ingest_art import _extract_png_palette_and_luma

    def _chunk(ctype: bytes, data: bytes) -> bytes:
        raw = ctype + data
        return struct.pack(">I", len(data)) + raw + struct.pack(">I", zlib.crc32(raw) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    bomb_idat = zlib.compress(b"\x00" * (1024 * 1024))
    png_bytes = (
        PNG_MAGIC + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", bomb_idat) + _chunk(b"IEND", b"")
    )
    assert _extract_png_palette_and_luma(png_bytes) == ([], None)


def test_neg_m105_03_strict_native_and_no_global_gnm_hook(monkeypatch: pytest.MonkeyPatch) -> None:
    """NEG-M105-03: strict_native=True fails closed (Exit 30) on revolve/extrude/bevel/texture_extractor; no global _GNM_HEAD_EXPORTER."""
    import numpy as np
    from synapse.errors import BackendUnavailableError
    from synapse.mocap import human_motion_fusion
    from synapse.recon.loop import texture_extractor as tex
    from synapse.recon.wgp_geo import _operators_modifiers as mods
    from synapse.recon.wgp_geo import operators as ops
    from synapse.recon.wgp_geo.schema import ExtrudeOp, ModifierOp, PrimOp, RevolveOp

    # Global mutable callback hook must be removed
    assert not hasattr(human_motion_fusion, "_GNM_HEAD_EXPORTER")
    assert not hasattr(human_motion_fusion, "register_gnm_head_exporter")

    # Force native helpers unavailable
    monkeypatch.setattr(ops, "native_revolve_profile", lambda *_a, **_kw: None)
    monkeypatch.setattr(ops, "native_extrude_polygon_2d", lambda *_a, **_kw: None)
    monkeypatch.setattr(mods, "native_bevel_creases", lambda *_a, **_kw: None)
    monkeypatch.setattr(tex, "native_bake_high_to_low_pbr", lambda *_a, **_kw: None)
    monkeypatch.setattr(tex, "native_compute_mikktspace_tangents", lambda *_a, **_kw: None)

    rev_op = RevolveOp(
        op="revolve",
        profile_rz=((0.0, 0.0), (0.2, 0.0), (0.2, 0.4), (0.0, 0.4)),
    )
    with pytest.raises(BackendUnavailableError) as exc_rev:
        ops.eval_revolve_op(rev_op, {}, worker_client=None, strict_native=True)
    assert int(exc_rev.value.exit_code) == 30

    ext_op = ExtrudeOp(
        op="extrude",
        outer_loop_2d=((-0.2, -0.2), (0.2, -0.2), (0.2, 0.2), (-0.2, 0.2)),
        depth_m=0.3,
    )
    with pytest.raises(BackendUnavailableError) as exc_ext:
        ops.eval_extrude_op(ext_op, {}, worker_client=None, strict_native=True)
    assert int(exc_ext.value.exit_code) == 30

    bev_op = ModifierOp(
        op="modifier",
        kind="bevel",
        child=PrimOp(kind="box", size_m=(0.2, 0.2, 0.2)),
        bevel_width_mm=2.0,
    )
    with pytest.raises(BackendUnavailableError) as exc_bev:
        mods.eval_modifier_op(
            bev_op,
            {},
            None,
            {},
            eval_operator_fn=ops.evaluate_geo_operator,
            worker_client=None,
            strict_native=True,
        )
    assert int(exc_bev.value.exit_code) == 30

    dummy_n = np.zeros((1, 8, 8, 3), dtype=np.float32)
    dummy_n[..., 2] = 1.0
    dummy_uv = np.zeros((1, 8, 8, 2), dtype=np.float32)
    with pytest.raises(BackendUnavailableError) as exc_tex:
        tex.bake_uv_normal_map(dummy_n, dummy_uv, resolution=8, strict_native=True)
    assert int(exc_tex.value.exit_code) == 30
    with pytest.raises(BackendUnavailableError) as exc_mikk:
        tex._world_to_mikktspace_uv_tangent(dummy_n[0], strict_native=True)
    assert int(exc_mikk.value.exit_code) == 30
