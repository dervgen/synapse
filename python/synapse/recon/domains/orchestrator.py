"""Unified 6-stage domain-aware 3D reconstruction orchestrator with Tier-0 L0/L1/L2 loop.

Implements ``DESIGN-RECON-DOMAIN-UNIFIED-v1`` Layer 2:
- S0: Spec validation + SPDX commercial whitelist check (NEG-RB01) + DomainPack routing.
- S1: Common preprocess + DomainPack preprocess (orientation maps / macro crop / open-surface lock).
- S2: Model adapter / representation execution (fail-closed exit 30 on missing GPU backend).
- S3: Material / delighting plan attachment & OpenPBR part override propagation.
- S4: DomainPack geometry refinement, mirroring, cavity fitting, or scalp root snapping.
- S5: Common intrinsic quality audit + DomainPack hard-gate evaluation (NEG-RB05 / NEG-DM08).
- Tier-0 Self-Healing: Up to ``spec.execution.max_l1_repair_rounds`` deterministic L1 repair rounds,
  routing final outcome to ``L0_PASS`` / ``L1_REPAIRED_PASS`` / ``L2_MANUAL_REFINE`` (exit 40).
"""

from __future__ import annotations

import contextlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

from synapse.bridge.http_security import safe_urlopen, validate_safe_url
from synapse.errors import (
    AssetNotFoundError,
    BackendUnavailableError,
    ContractValidationError,
    ExitCode,
)
from synapse.metrics.recon_fidelity import compute_intrinsic_mesh_quality
from synapse.recon.domains.base import (
    ALLOWED_COMMERCIAL_SPDX,
    AssetReconSpec,
    BodyProxyGeometry,
    DomainReconContext,
    DomainRunResult,
    PartGeometry,
    RepairRoundRecord,
    StrandCurveBundle,
    TriageDecision,
    map_domain_topology_policy,
)
from synapse.recon.domains.registry import get_domain_pack
from synapse.recon.preprocess import run_preprocess_chain
from synapse.render_core.mesh import load_obj

GeneratorCallback = Callable[[DomainReconContext, AssetReconSpec], DomainReconContext]


def validate_asset_recon_spec(spec: AssetReconSpec) -> None:
    """Validate common SPDX/schema rules (NEG-RB01) plus target DomainPack rules."""
    if spec.execution.commercial_only and spec.spdx_license not in ALLOWED_COMMERCIAL_SPDX:
        raise ContractValidationError(
            f"Asset '{spec.asset_id}' has non-commercial SPDX license '{spec.spdx_license}' "
            "under commercial_only=True (NEG-RB01).",
            agent_fix_hint=f"Use a whitelisted SPDX license: {sorted(ALLOWED_COMMERCIAL_SPDX)}.",
        )
    pack = get_domain_pack(spec.domain)
    pack.validate_spec(spec)


def _load_mesh_arrays(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load vertices (float32) and triangle faces (int32) from ``.obj`` or ``.npz``."""
    if not path.is_file():
        raise AssetNotFoundError(
            f"Input mesh file not found: {path}",
            agent_fix_hint="Provide an existing .obj or .npz mesh file.",
        )
    suffix = path.suffix.lower()
    if suffix == ".obj":
        mesh = load_obj(path)
        verts, faces = mesh.get_topology_mesh()
        return (
            np.asarray(verts, dtype=np.float32),
            np.asarray(faces, dtype=np.int32),
        )
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as data:
            if "vertices" not in data.files or "faces" not in data.files:
                raise ContractValidationError(
                    f"Mesh archive '{path}' must define 'vertices' and 'faces' arrays.",
                    agent_fix_hint="Save mesh archives with np.savez(..., vertices=V, faces=F).",
                )
            return (
                np.asarray(data["vertices"], dtype=np.float32),
                np.asarray(data["faces"], dtype=np.int32),
            )
    raise ContractValidationError(
        f"Unsupported domain recon mesh extension {suffix!r} for '{path}' (expected .obj or .npz).",
        agent_fix_hint="Convert input mesh to Wavefront .obj or NumPy .npz.",
    )


def _load_views_rgba(views_dir: Path) -> list[np.ndarray]:
    """Load RGBA view arrays from a directory of ``.npy`` or image files."""
    views: list[np.ndarray] = []
    for p in sorted(views_dir.iterdir()):
        if not p.is_file():
            continue
        ext = p.suffix.lower()
        if ext == ".npy":
            arr = np.asarray(np.load(p, allow_pickle=False))
            if arr.ndim == 3 and arr.shape[2] == 3:
                alpha = np.full((*arr.shape[:2], 1), 255, dtype=np.uint8)
                rgb = (
                    (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                    if np.issubdtype(arr.dtype, np.floating)
                    else arr.astype(np.uint8)
                )
                views.append(np.concatenate([rgb, alpha], axis=-1))
            elif arr.ndim == 3 and arr.shape[2] == 4:
                rgba = (
                    (np.clip(arr, 0.0, 1.0) * 255.0).astype(np.uint8)
                    if np.issubdtype(arr.dtype, np.floating)
                    else arr.astype(np.uint8)
                )
                views.append(rgba)
        elif ext in (".png", ".jpg", ".jpeg", ".webp"):
            try:
                from PIL import Image

                with Image.open(p) as img:
                    views.append(np.asarray(img.convert("RGBA"), dtype=np.uint8))
            except ImportError:
                pass
    return views


def load_domain_recon_context_from_inputs(
    spec: AssetReconSpec,
    *,
    input_dir: Path | str | None = None,
    mesh_path: Path | str | None = None,
    views_dir: Path | str | None = None,
) -> DomainReconContext:
    """Build a :class:`DomainReconContext` from real on-disk mesh and/or view inputs."""
    resolved_mesh: Path | None = None
    resolved_views_dir: Path | None = None

    if mesh_path is not None and str(mesh_path).strip():
        mp = Path(str(mesh_path))
        if not mp.is_file():
            raise AssetNotFoundError(
                f"Domain recon input mesh not found: {mp}",
                agent_fix_hint="Provide an existing .obj or .npz file via --mesh or inputs['mesh'].",
            )
        resolved_mesh = mp

    if input_dir is not None and str(input_dir).strip():
        inp = Path(str(input_dir))
        if not inp.exists():
            raise AssetNotFoundError(
                f"Domain recon input path not found: {inp}",
                agent_fix_hint="Provide an existing mesh file or input directory via --input-dir.",
            )
        if inp.is_file():
            if resolved_mesh is None:
                resolved_mesh = inp
        elif inp.is_dir():
            if resolved_mesh is None:
                mesh_cands = sorted(inp.glob("*.obj")) + sorted(inp.glob("*.npz"))
                if mesh_cands:
                    resolved_mesh = mesh_cands[0]
            if views_dir is None:
                sub_views = inp / "views"
                resolved_views_dir = sub_views if sub_views.is_dir() else inp

    if views_dir is not None and str(views_dir).strip():
        vd = Path(str(views_dir))
        if not vd.is_dir():
            raise AssetNotFoundError(
                f"Domain recon views directory not found: {vd}",
                agent_fix_hint="Provide an existing directory via --views-dir or inputs['views_dir'].",
            )
        resolved_views_dir = vd

    if resolved_mesh is None and spec.inputs.gt_mesh_path:
        spec_mesh = Path(spec.inputs.gt_mesh_path)
        if spec_mesh.is_file():
            resolved_mesh = spec_mesh
    if resolved_views_dir is None and spec.inputs.views_dir:
        spec_vd = Path(spec.inputs.views_dir)
        if spec_vd.is_dir():
            resolved_views_dir = spec_vd

    mesh_verts: np.ndarray | None = None
    mesh_faces: np.ndarray | None = None
    if resolved_mesh is not None:
        mesh_verts, mesh_faces = _load_mesh_arrays(resolved_mesh)

    views_rgba: list[np.ndarray] = (
        _load_views_rgba(resolved_views_dir) if resolved_views_dir is not None else []
    )

    provenance: dict[str, Any] = {
        "execution_mode": "real_input",
        "procedural_smoke": False,
    }
    if resolved_mesh is not None:
        provenance["input_mesh"] = str(resolved_mesh)
    if resolved_views_dir is not None:
        provenance["input_views_dir"] = str(resolved_views_dir)

    return DomainReconContext(
        asset_id=spec.asset_id,
        views_rgba=views_rgba,
        camera_rig={},
        topology_policy=map_domain_topology_policy(spec.topology_policy),
        mesh_path=resolved_mesh,
        mesh_vertices=mesh_verts,
        mesh_faces=mesh_faces,
        domain=spec.domain,
        representation=spec.representation,
        spec=spec,
        provenance=provenance,
    )


def _resolve_domain_serving_endpoint(serving_url: str, primary_model: str) -> tuple[str, str]:
    """Resolve base serving URL and primary model name to ``(endpoint_url, service_name)``."""
    cleaned = serving_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    model_lower = primary_model.lower()
    if "hairstep" in model_lower:
        service_name = "hairstep_strand_v1"
    elif "strand" in model_lower or "hair_groom" in model_lower:
        service_name = "hair_strand_comm"
    elif "hunyuan" in model_lower:
        service_name = "hunyuan3d_2mv"
    elif "trellis2" in model_lower or "trellis.2" in model_lower:
        service_name = "trellis2"
    else:
        service_name = "trellis"
    if "/v1/" in parsed.path:
        tail = parsed.path.rstrip("/").split("/")[-1]
        return cleaned, tail or service_name
    return f"{cleaned}/v1/{service_name}", service_name


def build_serving_domain_generator(
    serving_url: str,
    *,
    timeout_sec: float = 120.0,
) -> GeneratorCallback:
    """Build an SSRF-safe HTTP ``generator_fn`` targeting ``dervgen_serving``."""
    cleaned = serving_url.strip()
    if not cleaned:
        raise ContractValidationError(
            "serving_url must be non-empty when building a domain serving generator.",
            agent_fix_hint="Pass --serving-url http://127.0.0.1:8080 or set DERVGEN_SERVING_URL.",
        )
    try:
        validate_safe_url(cleaned, allow_loopback=True)
    except ContractValidationError as exc:
        if "DNS resolution failed" in str(exc):
            raise BackendUnavailableError(
                f"Domain recon serving URL {cleaned!r} is unreachable: {exc}",
                agent_fix_hint="Check --serving-url / DERVGEN_SERVING_URL connectivity.",
            ) from exc
        raise

    def _generate(ctx: DomainReconContext, spec: AssetReconSpec) -> DomainReconContext:
        from synapse.bridge.foundary_client import encode_foundary_ndarray

        pack = get_domain_pack(spec.domain)
        plan = pack.resolve_recon_and_material_plan(spec)
        endpoint, service_name = _resolve_domain_serving_endpoint(cleaned, plan.primary_model)
        encoded_views = [
            encode_foundary_ndarray(np.asarray(v, dtype=np.uint8)) for v in ctx.views_rgba[:8]
        ]
        inputs_payload: dict[str, Any] = {
            "asset_id": spec.asset_id,
            "domain": spec.domain,
            "sub_category": spec.sub_category,
            "representation": spec.representation,
            "num_views": len(ctx.views_rgba),
            "views_rgba": encoded_views,
            "camera_rig": ctx.camera_rig,
            "mesh_path": str(ctx.mesh_path) if ctx.mesh_path is not None else "",
        }
        if ctx.orientation_maps:
            inputs_payload["orientation_maps"] = [
                encode_foundary_ndarray(np.asarray(om, dtype=np.float32))
                for om in ctx.orientation_maps[:8]
            ]
        req_payload = {
            "service": service_name,
            "inputs": inputs_payload,
            "params": {
                "seed": spec.execution.seed,
                "topology_policy": spec.topology_policy,
                "primary_model": plan.primary_model,
                "domain_params": dict(spec.domain_params),
            },
        }
        req = urllib.request.Request(
            endpoint,
            data=json.dumps(req_payload).encode("utf-8"),
            headers={"Content-Type": "application/json", "Accept": "application/json"},
            method="POST",
        )
        try:
            with safe_urlopen(req, timeout=timeout_sec, allow_loopback=True) as resp:
                status_code = int(getattr(resp, "status", 200))
                raw_body = resp.read().decode("utf-8")
        except ContractValidationError as exc:
            if "DNS resolution failed" in str(exc):
                raise BackendUnavailableError(
                    f"Domain recon serving endpoint {endpoint!r} is unreachable: {exc}",
                    agent_fix_hint="Check --serving-url / DERVGEN_SERVING_URL connectivity.",
                    details={"endpoint": endpoint},
                ) from exc
            raise
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(OSError):
                err_body = exc.read().decode("utf-8", errors="replace")[:300]
            raise BackendUnavailableError(
                f"Domain recon serving endpoint {endpoint!r} returned HTTP {exc.code}: {err_body}",
                agent_fix_hint="Ensure dervgen_serving adapter has weights loaded and runtime ready.",
                details={"endpoint": endpoint, "http_status": int(exc.code)},
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendUnavailableError(
                f"Domain recon serving endpoint {endpoint!r} unreachable: {exc}",
                agent_fix_hint="Verify dervgen_serving is running and reachable at --serving-url.",
                details={"endpoint": endpoint},
            ) from exc

        if status_code < 200 or status_code >= 300:
            raise BackendUnavailableError(
                f"Domain recon serving endpoint {endpoint!r} returned HTTP {status_code}.",
                agent_fix_hint="Inspect dervgen_serving logs.",
                details={"endpoint": endpoint, "http_status": status_code},
            )

        try:
            parsed_body = json.loads(raw_body)
        except json.JSONDecodeError as exc:
            raise BackendUnavailableError(
                f"Domain recon serving endpoint {endpoint!r} returned invalid JSON: {exc}",
                agent_fix_hint="Ensure serving endpoint returns valid JSON.",
                details={"endpoint": endpoint},
            ) from exc

        if (
            not isinstance(parsed_body, dict)
            or str(parsed_body.get("status", "ok")).lower() == "error"
        ):
            raise BackendUnavailableError(
                f"Domain recon serving endpoint {endpoint!r} returned error payload: {parsed_body}",
                agent_fix_hint="Inspect serving error_message and GPU readiness.",
                details={"endpoint": endpoint},
            )

        outputs: dict[str, Any] = (
            parsed_body["outputs"] if isinstance(parsed_body.get("outputs"), dict) else parsed_body
        )
        if outputs.get("is_mock") is True:
            raise BackendUnavailableError(
                f"Domain recon serving endpoint {endpoint!r} returned mock output (is_mock=True).",
                agent_fix_hint="Use real GPU inference weights or pass --procedural-smoke explicitly.",
                details={"endpoint": endpoint},
            )

        if "vertices" in outputs and "faces" in outputs:
            ctx.mesh_vertices = np.asarray(outputs["vertices"], dtype=np.float32)
            ctx.mesh_faces = np.asarray(outputs["faces"], dtype=np.int32)
        elif outputs.get("mesh_path"):
            mp = Path(str(outputs["mesh_path"]))
            v_arr, f_arr = _load_mesh_arrays(mp)
            ctx.mesh_path = mp
            ctx.mesh_vertices = v_arr
            ctx.mesh_faces = f_arr

        raw_parts = outputs.get("parts")
        if isinstance(raw_parts, list):
            for p_item in raw_parts:
                if isinstance(p_item, dict) and p_item.get("part_id"):
                    pid = str(p_item["part_id"])
                    ctx.parts_registry[pid] = PartGeometry(
                        part_id=pid,
                        vertices=np.asarray(p_item["vertices"], dtype=np.float64),
                        faces=np.asarray(p_item["faces"], dtype=np.int64),
                        is_rigid=bool(p_item.get("is_rigid", True)),
                        material_category=str(p_item.get("material_category", "generic")),
                        openpbr=dict(p_item.get("openpbr", {})),
                    )
        elif isinstance(raw_parts, dict):
            for pid, p_item in raw_parts.items():
                if isinstance(p_item, dict):
                    ctx.parts_registry[str(pid)] = PartGeometry(
                        part_id=str(pid),
                        vertices=np.asarray(p_item["vertices"], dtype=np.float64),
                        faces=np.asarray(p_item["faces"], dtype=np.int64),
                        is_rigid=bool(p_item.get("is_rigid", True)),
                        material_category=str(p_item.get("material_category", "generic")),
                        openpbr=dict(p_item.get("openpbr", {})),
                    )

        raw_strands = outputs.get("strand_curves")
        if raw_strands is None:
            raw_strands = outputs.get("strands")
        if raw_strands is not None:
            if isinstance(raw_strands, dict):
                strands_arr = np.asarray(raw_strands.get("strands", []), dtype=np.float64)
                root_uvs_raw = raw_strands.get("root_uvs", outputs.get("root_uvs"))
                radius_m = float(
                    raw_strands.get("strand_radius_m", outputs.get("strand_radius_m", 0.0004))
                )
                hair_pbr = dict(raw_strands.get("openpbr_hair", outputs.get("openpbr_hair", {})))
            else:
                strands_arr = np.asarray(raw_strands, dtype=np.float64)
                root_uvs_raw = outputs.get("root_uvs")
                radius_m = float(outputs.get("strand_radius_m", 0.0004))
                hair_pbr = dict(outputs.get("openpbr_hair", {}))
            if strands_arr.ndim == 3 and strands_arr.shape[0] > 0:
                root_uvs_arr = (
                    np.asarray(root_uvs_raw, dtype=np.float64)
                    if root_uvs_raw is not None
                    else np.zeros((strands_arr.shape[0], 2), dtype=np.float64)
                )
                ctx.strand_curves = StrandCurveBundle(
                    strands=strands_arr,
                    root_uvs=root_uvs_arr,
                    strand_radius_m=radius_m,
                    openpbr_hair=hair_pbr,
                )

        if outputs.get("albedo_rgb") is not None:
            ctx.albedo_rgb = np.asarray(outputs["albedo_rgb"], dtype=np.float32)
        if outputs.get("roughness_map") is not None:
            ctx.roughness_map = np.asarray(outputs["roughness_map"], dtype=np.float32)
        if isinstance(outputs.get("body_proxy"), dict):
            bp = outputs["body_proxy"]
            ctx.body_proxy = BodyProxyGeometry(
                proxy_id=str(bp.get("proxy_id", "serving_proxy")),
                proxy_kind=bp.get("proxy_kind", "body"),
                vertices=np.asarray(bp["vertices"], dtype=np.float64),
                faces=np.asarray(bp["faces"], dtype=np.int64),
            )

        has_geo = (
            (
                ctx.mesh_vertices is not None
                and ctx.mesh_faces is not None
                and len(ctx.mesh_vertices) > 0
                and len(ctx.mesh_faces) > 0
            )
            or bool(ctx.parts_registry)
            or (ctx.strand_curves is not None and ctx.strand_curves.num_strands > 0)
        )
        if not has_geo:
            raise BackendUnavailableError(
                f"Domain recon serving endpoint {endpoint!r} returned no usable 3D geometry.",
                agent_fix_hint="Ensure serving response populates vertices/faces, mesh_path, parts, or strands.",
                details={"endpoint": endpoint},
            )

        ctx.provenance["execution_mode"] = "live_serving"
        ctx.provenance["serving_endpoint"] = endpoint
        ctx.provenance["procedural_smoke"] = False
        return ctx

    return _generate


def run_domain_recon_pipeline(
    spec: AssetReconSpec,
    ctx: DomainReconContext,
    *,
    generator_fn: GeneratorCallback | None = None,
    common_pre_stages: tuple[str, ...] = (),
    gt_data: Mapping[str, Any] | None = None,
    allow_procedural_fallback: bool = False,
) -> DomainRunResult:
    """Execute the unified 6-stage domain-aware pipeline with Tier-0 L1 self-healing."""
    timings: dict[str, float] = {}

    # S0: Spec & DomainPack routing + SPDX contract lock (NEG-RB01)
    t0 = time.perf_counter()
    validate_asset_recon_spec(spec)
    pack = get_domain_pack(spec.domain)
    ctx.domain = spec.domain
    ctx.representation = spec.representation
    ctx.spec = spec
    ctx.topology_policy = map_domain_topology_policy(spec.topology_policy)
    timings["s0_validate"] = time.perf_counter() - t0

    # S1: Common preprocess + Domain preprocess
    t1 = time.perf_counter()
    if common_pre_stages and ctx.views_rgba:
        run_preprocess_chain(ctx, list(common_pre_stages))
    ctx = pack.run_domain_preprocess(ctx, spec)
    timings["s1_preprocess"] = time.perf_counter() - t1

    # S2 & S3: Resolve plan + generator callback (fail-closed exit 30 when fallback disallowed)
    t2 = time.perf_counter()
    plan = pack.resolve_recon_and_material_plan(spec)
    if spec.execution.commercial_only and "hairstep" in plan.primary_model.lower():
        raise ContractValidationError(
            f"Non-commercial hair strand model '{plan.primary_model}' is blocked when "
            "spec.execution.commercial_only=True (SYN-RFC-0076 / RV-469-07).",
            agent_fix_hint=(
                "Use commercial-safe 'hair_strand_comm' (orientation-field guided synthesis) "
                "or set spec.execution.commercial_only=False for research-only evaluation."
            ),
            details={"primary_model": plan.primary_model, "domain": spec.domain},
        )
    if generator_fn is not None:
        ctx = generator_fn(ctx, spec)
    elif not allow_procedural_fallback:
        has_real_mesh = (
            ctx.mesh_vertices is not None
            and ctx.mesh_faces is not None
            and len(ctx.mesh_vertices) > 0
            and len(ctx.mesh_faces) > 0
        )
        has_real_strands = ctx.strand_curves is not None and ctx.strand_curves.num_strands > 0
        has_real_parts = bool(ctx.parts_registry)
        is_procedural_only = bool(ctx.provenance.get("procedural_smoke", False))
        if is_procedural_only or not (has_real_mesh or has_real_strands or has_real_parts):
            raise BackendUnavailableError(
                f"Domain reconstruction S2 for '{spec.asset_id}' ({spec.domain}) has no "
                "generator_fn and lacks real 3D input geometry (allow_procedural_fallback=False).",
                agent_fix_hint=(
                    "Supply generator_fn (e.g. via --serving-url / DERVGEN_SERVING_URL), "
                    "provide real 3D input geometry via --input-dir / inputs['mesh'], "
                    "or pass --procedural-smoke explicitly for synthetic verification."
                ),
                details={
                    "asset_id": spec.asset_id,
                    "domain": spec.domain,
                    "primary_model": plan.primary_model,
                    "has_views": bool(ctx.views_rgba),
                },
            )
    ctx.provenance.update(
        {
            "schema": spec.schema_version,
            "asset_id": spec.asset_id,
            "domain": spec.domain,
            "sub_category": spec.sub_category,
            "representation": spec.representation,
            "spdx_license": spec.spdx_license,
            "primary_model": plan.primary_model,
            "part_refiner": plan.part_refiner,
            "delighter": plan.delighter,
            "seed": spec.execution.seed,
        }
    )
    timings["s2_s3_recon_material"] = time.perf_counter() - t2

    # S4: Domain postprocess & wearable slot fitting
    t4 = time.perf_counter()
    ctx = pack.run_domain_postprocess_and_fit(ctx, spec)
    timings["s4_postprocess_fit"] = time.perf_counter() - t4

    # S5: Evaluate common intrinsic mesh quality + Domain hard gates
    t5 = time.perf_counter()
    initial_report = pack.evaluate_domain_gates(ctx, spec, gt_data=gt_data)
    current_report = initial_report

    # Tier-0 Self-Healing L1 Loop (up to max_l1_repair_rounds)
    repair_records: list[RepairRoundRecord] = []
    max_rounds = int(spec.execution.max_l1_repair_rounds)
    for r_idx in range(1, max_rounds + 1):
        if current_report.passed:
            break
        actions = list(pack.plan_l1_auto_repair(ctx, spec, current_report))
        if not actions:
            break
        before_score = current_report.domain_score
        before_failed = current_report.failed_gate_ids
        ctx = pack.apply_l1_repair_actions(ctx, spec, actions)
        after_report = pack.evaluate_domain_gates(ctx, spec, gt_data=gt_data)
        improved = (len(after_report.failed_gate_ids) < len(before_failed)) or (
            after_report.domain_score > before_score + 1e-3
        )
        rec = RepairRoundRecord(
            round_index=r_idx,
            before_score=before_score,
            after_score=after_report.domain_score,
            before_failed_gates=before_failed,
            after_failed_gates=after_report.failed_gate_ids,
            actions_applied=tuple(a.action_id for a in actions),
            improved=improved,
        )
        repair_records.append(rec)
        ctx.repair_history.append(rec)
        current_report = after_report
        if not improved:
            break

    # Compute common intrinsic mesh metrics when mesh geometry is present
    common_quality: dict[str, float] = {}
    if ctx.mesh_vertices is not None and ctx.mesh_faces is not None and len(ctx.mesh_faces) > 0:
        common_quality = compute_intrinsic_mesh_quality(
            np.asarray(ctx.mesh_vertices, dtype=np.float64),
            np.asarray(ctx.mesh_faces, dtype=np.int64),
            topology_policy=ctx.topology_policy,
        )
    elif ctx.strand_curves is not None:
        common_quality = {
            "num_strands": float(ctx.strand_curves.num_strands),
            "points_per_strand": float(ctx.strand_curves.points_per_strand),
            "curve_export_contract_pass": 1.0 if ctx.strand_curves.num_strands > 0 else 0.0,
        }

    timings["s5_eval_and_l1_repair"] = time.perf_counter() - t5

    # NEG-RB05 & NEG-DM08: Domain veto gates can NEVER be overridden by visual/composite score
    passed = current_report.passed
    if passed and not repair_records:
        triage: TriageDecision = "L0_PASS"
        exit_code = int(ExitCode.OK)
    elif passed and repair_records:
        triage = "L1_REPAIRED_PASS"
        exit_code = int(ExitCode.OK)
    else:
        triage = "L2_MANUAL_REFINE"
        exit_code = int(ExitCode.CIRCUIT_BREAKER)

    return DomainRunResult(
        asset_id=spec.asset_id,
        domain=spec.domain,
        representation=spec.representation,
        triage=triage,
        exit_code=exit_code,
        passed=passed,
        common_quality=common_quality,
        domain_report=current_report,
        initial_domain_report=initial_report,
        plan=plan,
        repair_history=tuple(repair_records),
        stage_timings_sec=timings,
        provenance=dict(ctx.provenance),
    )
