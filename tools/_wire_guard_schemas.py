"""wire_guard — cross-language FGPP contract validator.

Validates that the Python ``synapse.fgpp.schema`` constants are
consistent with the C++ header
``aether/fgpp/include/aether/fgpp/fgpp_types.h``.

Extended checks:
  - Per-channel PixelType validation (FGPP contract §34 B/px).
  - StyleProfile v2.0.0 Pydantic model field alignment.
  - JSON Schema alignment for JobBundle, LoRA, Inspection, RefineSession.

If the C++ header is not available (no ``aether`` checkout), the tool
falls back to internal consistency checks on the Python schema itself.

Usage::

    python tools/wire_guard.py --check
    python tools/wire_guard.py --aether-header ../aether/fgpp/include/aether/fgpp/fgpp_types.h --check
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

from synapse.fgpp.schema import (
    PixelType,
)

_REPO_ROOT = Path(__file__).resolve().parent.parent

_PYTHON_SRC = _REPO_ROOT / "python"

if str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

_PIXEL_TYPE_BYTES = {PixelType.UINT32: 4, PixelType.HALF: 2, PixelType.FLOAT: 4}


# ---------------------------------------------------------------------------
# StyleProfile v2.0.0 alignment check (TASK 2)
# ---------------------------------------------------------------------------

# Expected v2.0.0 fields for StyleDescriptor (aligned with @aether//style).
_STYLE_PROFILE_V2_EXPECTED_FIELDS: dict[str, str] = {
    "schema_version": "str",
    "working_colorspace": "str",
    "color_temp_kelvin": "float",
    "tint": "float",
    "exposure_ev": "float",
    "contrast": "float",
    "saturation": "float",
    "key_light_dir_world": "list[float]",
    "key_light_rgb": "list[float]",
    "ambient_ratio": "float",
    "grain_sigma": "float",
    "vignette_strength": "float",
    "tone_curve_lut_1d": "list[float] | None",
}


def _check_style_profile(
    *,
    require_style: bool = False,
    style_header: Path | None = None,
) -> list[str]:
    """Validate StyleDescriptor fields match v2.0.0 contract."""
    errors: list[str] = []

    try:
        from synapse.style.descriptor import StyleDescriptor
    except ImportError as e:
        errors.append(f"Cannot import StyleDescriptor: {e}")
        return errors

    model_fields = set(StyleDescriptor.model_fields.keys())
    expected_fields = set(_STYLE_PROFILE_V2_EXPECTED_FIELDS.keys())

    missing = expected_fields - model_fields
    extra = model_fields - expected_fields

    if missing:
        errors.append(f"StyleProfile v2.0.0: missing fields in Python model: {sorted(missing)}")
    if extra:
        pass

    # Validate default colorspace
    try:
        inst = StyleDescriptor()
        if inst.working_colorspace != "ACEScg":
            errors.append(
                f"StyleProfile v2.0.0: default working_colorspace is "
                f"'{inst.working_colorspace}', expected 'ACEScg'"
            )
    except Exception as e:
        errors.append(f"StyleProfile v2.0.0: cannot instantiate default: {e}")

    # Cross-repo aether style header validation
    _aether_style_probes: list[Path] = []
    if style_header is not None:
        _aether_style_probes.append(style_header)
    else:
        if os.environ.get("AETHER_ROOT"):
            _aether_style_probes.append(
                Path(os.environ["AETHER_ROOT"])
                / "style"
                / "include"
                / "aether"
                / "style"
                / "style_types.h"
            )
        _aether_style_probes.extend(
            [
                _REPO_ROOT.parent
                / "aether"
                / "style"
                / "include"
                / "aether"
                / "style"
                / "style_types.h",
                _REPO_ROOT.parent.parent
                / "aether"
                / "style"
                / "include"
                / "aether"
                / "style"
                / "style_types.h",
                Path("../aether/style/include/aether/style/style_types.h"),
            ]
        )

    aether_style_path = None
    for probe in _aether_style_probes:
        if probe.is_file():
            aether_style_path = probe
            break

    if aether_style_path is not None:
        try:
            header_text = aether_style_path.read_text(encoding="utf-8")
            hdr_match = re.search(r"struct\s+StyleDescriptor\s*\{", header_text)
            if hdr_match is None:
                errors.append(
                    f"StyleProfile v2.0.0: struct StyleDescriptor not found in {aether_style_path}"
                )
                scan_text = ""
            else:
                depth = 1
                pos = hdr_match.end()
                n = len(header_text)
                while pos < n and depth > 0:
                    ch = header_text[pos]
                    if ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                    pos += 1
                if depth != 0:
                    errors.append(
                        f"StyleProfile v2.0.0: unterminated struct StyleDescriptor in {aether_style_path}"
                    )
                    scan_text = ""
                else:
                    scan_text = header_text[hdr_match.end() : pos - 1]

            if scan_text:
                # Strip C++ comments so comment prose cannot mask missing struct members
                stripped = re.sub(r"/\*.*?\*/", "", scan_text, flags=re.DOTALL)
                stripped = re.sub(r"//[^\n]*", "", stripped)
                # Extract member declarations: <type> <name>[{default}|=default];
                member_re = re.compile(
                    r"(?:^|[;\n])\s*(?!friend\b|static\b|using\b|typedef\b)"
                    r"[A-Za-z_][\w:<>,\s\*&]+?\b([A-Za-z_]\w*)\s*"
                    r"(?:\{([^}]*)\}|=\s*([^;]*))?\s*;",
                    re.MULTILINE,
                )
                cpp_members: dict[str, str | None] = {}
                for m in member_re.finditer(stripped):
                    m_name = m.group(1)
                    m_def = m.group(2) if m.group(2) is not None else m.group(3)
                    cpp_members[m_name] = m_def.strip() if m_def is not None else None

                py_inst = StyleDescriptor()
                for field_name in sorted(expected_fields):
                    camel = re.sub(r"_([a-z0-9])", lambda m: m.group(1).upper(), field_name)
                    matched_key = (
                        field_name
                        if field_name in cpp_members
                        else (camel if camel in cpp_members else None)
                    )
                    if matched_key is None:
                        errors.append(
                            f"StyleProfile v2.0.0: field '{field_name}' "
                            f"not found as member in aether StyleDescriptor struct ({aether_style_path})"
                        )
                        continue
                    cpp_default = cpp_members[matched_key]
                    py_default = getattr(py_inst, field_name, None)
                    if (
                        cpp_default
                        and isinstance(py_default, (int, float))
                        and not isinstance(py_default, bool)
                    ):
                        num_m = re.fullmatch(r"([+-]?\d+(?:\.\d+)?)f?", cpp_default)
                        if num_m:
                            cpp_val = float(num_m.group(1))
                            if abs(cpp_val - float(py_default)) > 1e-4:
                                errors.append(
                                    f"StyleProfile default drift for '{field_name}': "
                                    f"C++={cpp_val} vs Python={py_default}"
                                )

                # Validate exact kCurrentSchemaVersion parity against C++ header
                ver_m = re.search(r'kCurrentSchemaVersion\s*=\s*"([^"]+)"', header_text)
                if ver_m is not None:
                    cpp_ver = ver_m.group(1)
                    py_ver = str(getattr(py_inst, "schema_version", ""))
                    if cpp_ver != py_ver:
                        errors.append(
                            f"StyleProfile schema version mismatch: "
                            f"C++ kCurrentSchemaVersion={cpp_ver!r} vs Python={py_ver!r}"
                        )
        except OSError as exc:
            if require_style:
                errors.append(f"StyleProfile v2.0.0: failed reading {aether_style_path}: {exc}")
    else:
        if require_style:
            errors.append(
                "Fail-Closed: @aether//style C++ header (style_types.h) not found and --require-style is set."
            )
        else:
            print("  SKIPPED (upstream @aether//style not present)")

    return errors


# ---------------------------------------------------------------------------
# JSON Schema alignment checks (TASK 3)
# ---------------------------------------------------------------------------

_SCHEMA_DIR = _REPO_ROOT / "schemas"

_SCHEMA_FILES: dict[str, dict[str, str]] = {
    "job_bundle.v1.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "synapse.job_bundle.v1.0",
    },
    "lora.v1.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "synapse.lora.v1.0",
    },
    "inspection.v1.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "1.0.0",
    },
    "inspection.v2.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "2.0.0",
    },
    "refine_session.v1.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "synapse.refine_session.v1.0",
    },
    "bundle.v1.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "synapse.bundle.v1.0",
    },
    "fgpp.v1.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "fgpp.v1.0",
    },
    "style_profile.v2.0.0.schema.json": {
        "expected_version_field": "working_colorspace",
        "expected_version_value": "ACEScg",
    },
    "style_profile.v2.1.0.schema.json": {
        "expected_version_field": "schema_version",
        "expected_version_value": "2.1.0",
    },
    "asset_recon_spec.v1.schema.json": {
        "expected_version_field": "schema",
        "expected_version_value": "dervgen.asset_recon_spec.v1",
    },
}

# Map schema file to (Python module path, class name, expected required fields)
_SCHEMA_PYTHON_ALIGNMENT: dict[str, tuple[str, str, list[str]]] = {
    "job_bundle.v1.0.schema.json": (
        "synapse.pipeline.bundle_worker",
        "BundleManifest",
        ["schema_version", "job_id", "stage"],
    ),
    "lora.v1.0.schema.json": (
        "synapse.adapters.lora.manifest",
        "LoRAManifest",
        [
            "schema_version",
            "name",
            "category",
            "rank",
            "alpha",
            "adapter_path",
            "adapter_sha256",
            "target_modules",
        ],
    ),
    "inspection.v1.0.schema.json": (
        "synapse.inspect.schemas",
        "InspectionReportV1",
        ["asset_id", "asset_name", "inspection_timestamp", "overall_quality_score"],
    ),
    "inspection.v2.0.schema.json": (
        "synapse.inspect.schemas",
        "InspectionReport",
        ["asset_id", "asset_name", "inspection_timestamp", "overall_quality_score"],
    ),
    "refine_session.v1.0.schema.json": (
        "synapse.refine.pipeline",
        "RefineSessionPayload",
        ["schema_version", "session_id"],
    ),
    "bundle.v1.0.schema.json": (
        "synapse.bench.bundle_exporter",
        "InspectionBundleManifest",
        ["schema_version", "bundle_id", "sources"],
    ),
    "style_profile.v2.0.0.schema.json": (
        "synapse.style.descriptor",
        "StyleDescriptor",
        ["working_colorspace"],
    ),
    "style_profile.v2.1.0.schema.json": (
        "synapse.style.descriptor",
        "StyleDescriptor",
        ["working_colorspace"],
    ),
    "asset_recon_spec.v1.schema.json": (
        "synapse.recon.domains.base",
        "AssetReconSpec",
        ["schema", "asset_id", "domain", "representation"],
    ),
}

# FGPP metadata schema fields emitted by FGPPSequence.save_metadata()
_FGPP_METADATA_TOP_LEVEL_KEYS: frozenset[str] = frozenset(
    {
        "schema",
        "schema_version",
        "scene_id",
        "fps",
        "total_frames",
        "num_frames",
        "resolution",
        "z_near_meters",
        "z_far_meters",
        "anchor_interval_frames",
        "coordinate_system",
        "matrix_layout",
        "channels",
        "frames",
    }
)


def _check_json_schemas(
    *,
    strict_unregistered: bool = False,
    schema_dir: Path | None = None,
    schema_files: dict[str, dict[str, str]] | None = None,
) -> list[str]:
    """Validate JSON schema files exist, are valid JSON, and align with Python models."""
    active_dir = schema_dir if schema_dir is not None else _SCHEMA_DIR
    active_files = schema_files if schema_files is not None else _SCHEMA_FILES
    errors: list[str] = []

    if not active_dir.is_dir():
        errors.append(f"Schema directory not found: {active_dir}")
        return errors

    for filename, meta in active_files.items():
        schema_path = active_dir / filename
        if not schema_path.is_file():
            errors.append(f"Schema file missing: {schema_path}")
            continue

        # Parse JSON
        try:
            schema = json.loads(schema_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as e:
            errors.append(f"Schema file '{filename}' is not valid JSON: {e}")
            continue

        # Check it looks like a JSON Schema
        if "$schema" not in schema:
            errors.append(f"Schema '{filename}' missing '$schema' meta-field")

        if schema.get("type") != "object":
            errors.append(f"Schema '{filename}' top-level type is not 'object'")

        # Validate version constant
        props = schema.get("properties", {})
        schema_required = set(schema.get("required", []))
        if not props and "oneOf" in schema:
            for sub in schema["oneOf"]:
                if isinstance(sub, dict) and meta.get("expected_version_field") in sub.get(
                    "properties", {}
                ):
                    props = sub.get("properties", {})
                    schema_required = set(sub.get("required", []))
                    break
            if not props and schema["oneOf"] and isinstance(schema["oneOf"][0], dict):
                props = schema["oneOf"][0].get("properties", {})
                schema_required = set(schema["oneOf"][0].get("required", []))

        ver_field = meta["expected_version_field"]
        if ver_field in props:
            ver_prop = props[ver_field]
            const_val = ver_prop.get("const", ver_prop.get("default"))
            if const_val != meta["expected_version_value"]:
                errors.append(
                    f"Schema '{filename}': {ver_field}.const = "
                    f"'{const_val}', expected '{meta['expected_version_value']}'"
                )

        # Validate required fields align with Python model
        if filename in _SCHEMA_PYTHON_ALIGNMENT:
            _, _, expected_required = _SCHEMA_PYTHON_ALIGNMENT[filename]
            for field in expected_required:
                if field not in schema_required:
                    errors.append(
                        f"Schema '{filename}': required field '{field}' "
                        f"missing from JSON Schema 'required' array"
                    )

        # Validate schema properties cover Python model fields
        if filename in _SCHEMA_PYTHON_ALIGNMENT:
            mod_path, cls_name, _ = _SCHEMA_PYTHON_ALIGNMENT[filename]
            try:
                import importlib

                mod = importlib.import_module(mod_path)
                cls = getattr(mod, cls_name)

                # Get fields from Pydantic model (respecting serialization/validation aliases) or dataclass
                alias_to_attr: dict[str, str] = {}
                if hasattr(cls, "model_fields"):
                    # Pydantic v2
                    py_fields = set()
                    for fname, finfo in cls.model_fields.items():
                        wire_name = finfo.alias or fname
                        py_fields.add(wire_name)
                        alias_to_attr[wire_name] = fname
                elif hasattr(cls, "__dataclass_fields__"):
                    py_fields = set(cls.__dataclass_fields__.keys())
                else:
                    py_fields = set()

                schema_props = set(props.keys())
                missing_in_schema = py_fields - schema_props
                if missing_in_schema:
                    errors.append(
                        f"Schema '{filename}': Python {cls_name} fields "
                        f"missing from schema properties: {sorted(missing_in_schema)}"
                    )
                missing_in_py = schema_props - py_fields
                if missing_in_py:
                    errors.append(
                        f"Schema '{filename}': Schema properties missing from "
                        f"Python {cls_name} fields: {sorted(missing_in_py)}"
                    )

                # Bidirectional: compare with Pydantic model_json_schema()
                if hasattr(cls, "model_json_schema"):
                    try:
                        pydantic_schema = cls.model_json_schema()
                        pydantic_props = set(pydantic_schema.get("properties", {}).keys())
                        schema_diff = pydantic_props.symmetric_difference(schema_props)
                        if schema_diff:
                            errors.append(
                                f"Schema '{filename}': Pydantic model_json_schema() <-> "
                                f"JSON Schema properties drift: {sorted(schema_diff)}"
                            )
                    except Exception as e:
                        errors.append(f"Schema '{filename}': model_json_schema() failed: {e}")

                # Validate default instantiated schema_version
                inst = None
                try:
                    inst = cls()
                except Exception:
                    try:
                        if hasattr(cls, "model_construct"):
                            inst = cls.model_construct()
                    except Exception:
                        pass
                attr_name = alias_to_attr.get(ver_field, ver_field)
                if inst is not None and hasattr(inst, attr_name):
                    inst_ver = getattr(inst, attr_name)
                    if inst_ver != meta["expected_version_value"]:
                        errors.append(
                            f"Schema '{filename}': Python {cls_name}.{attr_name} default "
                            f"is '{inst_ver}', expected '{meta['expected_version_value']}'"
                        )
            except (ImportError, AttributeError) as e:
                errors.append(f"Schema '{filename}': cannot import {mod_path}.{cls_name}: {e}")

        # Validate job_bundle.v1.0.schema.json stage enum (oneOf[0]) and closure_type enum (oneOf[1])
        if filename == "job_bundle.v1.0.schema.json":
            try:
                from synapse.pipeline.bundle_worker import (
                    CLOSURE_TYPE_MAP,
                    get_registered_stages,
                )

                one_of_branches = schema.get("oneOf", [])
                if len(one_of_branches) < 2:
                    errors.append(
                        f"Schema '{filename}': expected >=2 oneOf branches (native + RFC 0039 upstream)"
                    )
                else:
                    stage_prop = one_of_branches[0].get("properties", {}).get("stage", {})
                    schema_stages = stage_prop.get("enum")
                    live_stages = sorted(get_registered_stages())
                    if not isinstance(schema_stages, list):
                        errors.append(
                            f"Schema '{filename}': oneOf[0].properties.stage missing 'enum' list"
                        )
                    elif sorted(schema_stages) != live_stages:
                        missing_s = sorted(set(live_stages) - set(schema_stages))
                        extra_s = sorted(set(schema_stages) - set(live_stages))
                        errors.append(
                            f"Schema '{filename}': oneOf[0].stage enum drift vs registered stages "
                            f"(missing={missing_s}, extra={extra_s})"
                        )

                    closure_prop = one_of_branches[1].get("properties", {}).get("closure_type", {})
                    schema_closures = closure_prop.get("enum")
                    live_closures = sorted(str(k) for k in CLOSURE_TYPE_MAP)
                    if not isinstance(schema_closures, list):
                        errors.append(
                            f"Schema '{filename}': oneOf[1].properties.closure_type missing 'enum' list"
                        )
                    elif sorted(schema_closures) != live_closures:
                        errors.append(
                            f"Schema '{filename}': oneOf[1].closure_type enum drift "
                            f"(schema={sorted(schema_closures)} vs live={live_closures})"
                        )
            except Exception as exc:
                errors.append(f"Schema '{filename}': stage/closure enum parity check failed: {exc}")

        # Validate fgpp.v1.0.schema.json against a REAL FGPPSequence.save_metadata() output
        if filename == "fgpp.v1.0.schema.json":
            fgpp_schema_props = set(props.keys())
            try:
                import tempfile

                import numpy as np
                from synapse.fgpp.frame import CameraParams, FGPPFrame, FGPPSequence

                cam = CameraParams(width=16, height=16, fx=16.0, fy=16.0, cx=8.0, cy=8.0)
                sample_seq = FGPPSequence(
                    scene_id="wire_guard_probe",
                    fps=24.0,
                    frames=[
                        FGPPFrame(
                            frame_index=0,
                            camera=cam,
                            depth=np.ones((16, 16), dtype=np.float32),
                        )
                    ],
                )
                with tempfile.TemporaryDirectory() as td:
                    meta_file = sample_seq.save_metadata(td)
                    sample_meta = json.loads(meta_file.read_text(encoding="utf-8"))
                emitted_keys = set(sample_meta.keys())
                fgpp_missing_in_schema = emitted_keys - fgpp_schema_props
                fgpp_missing_in_py = fgpp_schema_props - emitted_keys
                if fgpp_missing_in_schema:
                    errors.append(
                        f"Schema '{filename}': FGPPSequence.save_metadata() keys missing from schema: "
                        f"{sorted(fgpp_missing_in_schema)}"
                    )
                if fgpp_missing_in_py:
                    errors.append(
                        f"Schema '{filename}': schema properties missing from FGPPSequence.save_metadata(): "
                        f"{sorted(fgpp_missing_in_py)}"
                    )
                try:
                    import jsonschema  # type: ignore[import-untyped]

                    jsonschema.validate(instance=sample_meta, schema=schema)
                except ImportError:
                    pass
                except Exception as exc:
                    errors.append(
                        f"Schema '{filename}': FGPPSequence.save_metadata() sample failed jsonschema validation: {exc}"
                    )
            except Exception as exc:
                errors.append(
                    f"Schema '{filename}': real FGPPSequence.save_metadata() probe failed: {exc}"
                )

        # Deep constraint validation
        def _validate_sub_constraints(
            obj_schema: dict[str, Any], path_prefix: str, filename: str = filename
        ) -> None:
            for sub_schema in obj_schema.get("oneOf", []):
                if isinstance(sub_schema, dict):
                    _validate_sub_constraints(sub_schema, path_prefix, filename)

            for prop_name, prop_spec in obj_schema.get("properties", {}).items():
                curr_path = f"{path_prefix}.{prop_name}" if path_prefix else prop_name
                if not isinstance(prop_spec, dict):
                    continue
                min_val = prop_spec.get("minimum")
                max_val = prop_spec.get("maximum")
                if min_val is not None and max_val is not None and min_val > max_val:
                    errors.append(
                        f"Schema '{filename}' {curr_path}: minimum ({min_val}) > maximum ({max_val})"
                    )
                min_i = prop_spec.get("minItems")
                max_i = prop_spec.get("maxItems")
                if min_i is not None and max_i is not None and min_i > max_i:
                    errors.append(
                        f"Schema '{filename}' {curr_path}: minItems ({min_i}) > maxItems ({max_i})"
                    )
                pat = prop_spec.get("pattern")
                if pat is not None:
                    try:
                        re.compile(pat)
                    except re.error as err:
                        errors.append(
                            f"Schema '{filename}' {curr_path}: invalid regex pattern '{pat}': {err}"
                        )
                one_of = prop_spec.get("oneOf")
                if one_of is not None and (not isinstance(one_of, list) or len(one_of) < 2):
                    errors.append(
                        f"Schema '{filename}' {curr_path}: 'oneOf' must be a list with at least 2 branches"
                    )

            for def_name, def_spec in obj_schema.get("$defs", {}).items():
                if isinstance(def_spec, dict):
                    _validate_sub_constraints(def_spec, f"$defs.{def_name}")

        _validate_sub_constraints(schema, "")

    # Scan for any unregistered schema files
    if active_dir.is_dir():
        all_schema_files = {f.name for f in active_dir.iterdir() if f.suffix == ".json"}
        registered = set(active_files.keys())
        unregistered = all_schema_files - registered
        for uf in sorted(unregistered):
            if strict_unregistered:
                errors.append(
                    f"Unregistered schema '{uf}' in schemas/ is not covered by _SCHEMA_FILES"
                )
            # Validate basic JSON Schema structure for unregistered files
            uf_path = active_dir / uf
            try:
                uf_schema = json.loads(uf_path.read_text(encoding="utf-8"))
                if "$schema" not in uf_schema:
                    errors.append(f"Unregistered schema '{uf}' missing '$schema' meta-field")
                if uf_schema.get("type") != "object":
                    errors.append(f"Unregistered schema '{uf}' top-level type is not 'object'")
            except (json.JSONDecodeError, OSError) as e:
                errors.append(f"Unregistered schema '{uf}' is not valid JSON: {e}")

    return errors
