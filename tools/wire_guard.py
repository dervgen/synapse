#!/usr/bin/env python3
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

from typing import Any

__all__ = [
    "FGPP_CHANNEL_SPECS",
    "main",
]

import argparse
import json
import os
import re
import sys
from pathlib import Path

# Ensure the repo ``python/`` directory is importable when executed
# directly from the repo root.
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PYTHON_SRC = _REPO_ROOT / "python"
if str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

from synapse.fgpp.schema import (  # noqa: E402
    DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES,
    FGPP_BYTES_PER_PIXEL,
    FGPP_CHANNEL_SPECS,
    FGPP_NUM_CHANNELS,
    FGPP_SCHEMA_VERSION,
    MIN_CHARACTER_WHITEBOX_VERTICES,
    PixelType,
    computed_bytes_per_pixel,
    get_channel_names,
)

# ---------------------------------------------------------------------------
# Internal consistency checks (always run)
# ---------------------------------------------------------------------------

_PIXEL_TYPE_BYTES = {PixelType.UINT32: 4, PixelType.HALF: 2, PixelType.FLOAT: 4}


def _check_internal() -> list[str]:
    """Return a list of error descriptions (empty = all OK)."""
    errors: list[str] = []

    # 1. Channel count
    if len(FGPP_CHANNEL_SPECS) != FGPP_NUM_CHANNELS:
        errors.append(
            f"FGPP_NUM_CHANNELS ({FGPP_NUM_CHANNELS}) != "
            f"len(FGPP_CHANNEL_SPECS) ({len(FGPP_CHANNEL_SPECS)})"
        )

    # 2. ASCII sort
    names = get_channel_names()
    if names != sorted(names):
        errors.append("FGPP_CHANNEL_SPECS is NOT sorted in ASCII order")

    # 3. Bytes-per-pixel arithmetic
    computed = computed_bytes_per_pixel()
    if computed != FGPP_BYTES_PER_PIXEL:
        errors.append(
            f"computed bytes-per-pixel ({computed}) != "
            f"FGPP_BYTES_PER_PIXEL ({FGPP_BYTES_PER_PIXEL})"
        )

    # 4. PixelType values
    if PixelType.UINT32 != 0 or PixelType.HALF != 1 or PixelType.FLOAT != 2:  # type: ignore[comparison-overlap]
        errors.append("PixelType enum values do not match expected (0, 1, 2)")

    # 5. Schema version
    if FGPP_SCHEMA_VERSION != "fgpp.v1.0":
        errors.append(f"FGPP_SCHEMA_VERSION is '{FGPP_SCHEMA_VERSION}', expected 'fgpp.v1.0'")

    # 6. Whitebox & anchor constants
    if MIN_CHARACTER_WHITEBOX_VERTICES != 1500:
        errors.append(
            f"MIN_CHARACTER_WHITEBOX_VERTICES is {MIN_CHARACTER_WHITEBOX_VERTICES}, expected 1500"
        )
    if DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES != 48:
        errors.append(
            f"DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES is "
            f"{DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES}, expected 48"
        )

    return errors


# ---------------------------------------------------------------------------
# PixelType per-channel validation (TASK 1)
# ---------------------------------------------------------------------------

# Normative PixelType contract — mirrors aether::fgpp::PixelType expectations.
# Cryptomatte.ID: UINT32 (never interpolated/filtered)
# CameraLinearDepth.Z: FLOAT (32-bit)
# WorldNormal.{X,Y,Z}: HALF only (locks 34 B/px contract)
# BaseColor.{R,G,B}: HALF
# Roughness/Metallic (RoughnessMetallic.{R,G}): HALF
# DirectRadiance.{R,G,B}: HALF
# MotionVector.{X,Y}: HALF

_EXPECTED_PIXEL_TYPES: dict[str, set[PixelType]] = {
    "Cryptomatte.ID": {PixelType.UINT32},
    "CameraLinearDepth.Z": {PixelType.FLOAT},
    "WorldNormal.X": {PixelType.HALF},
    "WorldNormal.Y": {PixelType.HALF},
    "WorldNormal.Z": {PixelType.HALF},
    "BaseColor.R": {PixelType.HALF},
    "BaseColor.G": {PixelType.HALF},
    "BaseColor.B": {PixelType.HALF},
    "RoughnessMetallic.R": {PixelType.HALF},
    "RoughnessMetallic.G": {PixelType.HALF},
    "DirectRadiance.R": {PixelType.HALF},
    "DirectRadiance.G": {PixelType.HALF},
    "DirectRadiance.B": {PixelType.HALF},
    "MotionVector.X": {PixelType.HALF},
    "MotionVector.Y": {PixelType.HALF},
}


def _check_pixel_types() -> list[str]:
    """Validate per-channel PixelType against the normative contract."""
    errors: list[str] = []
    spec_map: dict[str, PixelType] = {name: ptype for name, ptype, _ in FGPP_CHANNEL_SPECS}

    for channel_name, allowed_types in _EXPECTED_PIXEL_TYPES.items():
        actual = spec_map.get(channel_name)
        if actual is None:
            errors.append(
                f"PixelType check: channel '{channel_name}' not found in FGPP_CHANNEL_SPECS"
            )
        elif actual not in allowed_types:
            allowed_str = " | ".join(t.name for t in sorted(allowed_types, key=lambda t: t.value))
            errors.append(
                f"PixelType mismatch for '{channel_name}': "
                f"expected {allowed_str}, got {actual.name}"
            )

    # Ensure every channel in FGPP_CHANNEL_SPECS is covered by the contract
    for name, _, _ in FGPP_CHANNEL_SPECS:
        if name not in _EXPECTED_PIXEL_TYPES:
            errors.append(
                f"PixelType check: channel '{name}' has no normative PixelType contract entry"
            )

    return errors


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


def _check_json_schemas(*, strict_unregistered: bool = False) -> list[str]:
    """Validate JSON schema files exist, are valid JSON, and align with Python models."""
    errors: list[str] = []

    if not _SCHEMA_DIR.is_dir():
        errors.append(f"Schema directory not found: {_SCHEMA_DIR}")
        return errors

    for filename, meta in _SCHEMA_FILES.items():
        schema_path = _SCHEMA_DIR / filename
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

                # Get fields from Pydantic model or dataclass
                if hasattr(cls, "model_fields"):
                    # Pydantic v2
                    py_fields = set(cls.model_fields.keys())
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
                if inst is not None and hasattr(inst, ver_field):
                    inst_ver = getattr(inst, ver_field)
                    if inst_ver != meta["expected_version_value"]:
                        errors.append(
                            f"Schema '{filename}': Python {cls_name}.{ver_field} default "
                            f"is '{inst_ver}', expected '{meta['expected_version_value']}'"
                        )
            except (ImportError, AttributeError) as e:
                errors.append(f"Schema '{filename}': cannot import {mod_path}.{cls_name}: {e}")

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
    if _SCHEMA_DIR.is_dir():
        all_schema_files = {f.name for f in _SCHEMA_DIR.iterdir() if f.suffix == ".json"}
        registered = set(_SCHEMA_FILES.keys())
        unregistered = all_schema_files - registered
        for uf in sorted(unregistered):
            if strict_unregistered:
                errors.append(
                    f"Unregistered schema '{uf}' in schemas/ is not covered by _SCHEMA_FILES"
                )
            # Validate basic JSON Schema structure for unregistered files
            uf_path = _SCHEMA_DIR / uf
            try:
                uf_schema = json.loads(uf_path.read_text(encoding="utf-8"))
                if "$schema" not in uf_schema:
                    errors.append(f"Unregistered schema '{uf}' missing '$schema' meta-field")
                if uf_schema.get("type") != "object":
                    errors.append(f"Unregistered schema '{uf}' top-level type is not 'object'")
            except (json.JSONDecodeError, OSError) as e:
                errors.append(f"Unregistered schema '{uf}' is not valid JSON: {e}")

    return errors


# ---------------------------------------------------------------------------
# C++ header parsing
# ---------------------------------------------------------------------------

_RE_CHANNEL_NAME = re.compile(r'"([A-Za-z]+\.[A-Z]+)"')
_RE_EXR_SPECS_BODY = re.compile(
    r"(?:get_alphabetical_exr_channel_specs|getAlphabeticalEXRChannelSpecs)\b.*?\{\s*\{\s*(.*?)\s*\}\s*\}\s*;\s*\}",
    re.DOTALL,
)
_RE_CHANNEL_SPEC_ENTRY = re.compile(
    r'\{\s*"([^"]+)"\s*,\s*[^,]+,\s*(\d+)u\s*,\s*PixelType::(\w+)\s*,\s*(true|false)\s*\}'
)
_RE_MIN_VERTS = re.compile(r"kMinCharacterWhiteboxVertices\s*=\s*(\d+)")
_RE_ANCHOR_INTERVAL = re.compile(r"kDefaultPhysicalAnchorIntervalFrames\s*=\s*(\d+)")
_RE_PIXEL_TYPE_BLOCK = re.compile(
    r"enum\s+class\s+PixelType\s*:[^{]+\{(.*?)\};",
    re.DOTALL,
)
_RE_ENUM_MEMBER = re.compile(r"(\w+)\s*=\s*(\d+)")


def _parse_header(path: Path) -> dict[str, Any]:
    """Extract contract values from the C++ header."""
    text = path.read_text(encoding="utf-8")

    channel_specs: list[dict[str, Any]] = []
    m_body = _RE_EXR_SPECS_BODY.search(text)
    if m_body:
        specs_body = m_body.group(1)
        for m_spec in _RE_CHANNEL_SPEC_ENTRY.finditer(specs_body):
            channel_specs.append(
                {
                    "name": m_spec.group(1),
                    "component_index": int(m_spec.group(2)),
                    "pixel_type": m_spec.group(3),
                    "allow_spatial_filtering": m_spec.group(4) == "true",
                }
            )

    channel_names: list[str] = [spec["name"] for spec in channel_specs]
    if not channel_names:
        # Fallback regex preserving declaration order (do NOT sort away order mismatches)
        if m_body:
            channel_names = list(dict.fromkeys(_RE_CHANNEL_NAME.findall(m_body.group(1))))
        else:
            channel_names = list(dict.fromkeys(_RE_CHANNEL_NAME.findall(text)))

    pixel_type_values: dict[str, int] = {}
    m_pt_block = _RE_PIXEL_TYPE_BLOCK.search(text)
    if m_pt_block:
        for em in _RE_ENUM_MEMBER.finditer(m_pt_block.group(1)):
            pixel_type_values[em.group(1)] = int(em.group(2))

    min_verts = None
    m = _RE_MIN_VERTS.search(text)
    if m:
        min_verts = int(m.group(1))

    anchor_interval = None
    m = _RE_ANCHOR_INTERVAL.search(text)
    if m:
        anchor_interval = int(m.group(1))

    return {
        "channel_names": channel_names,
        "channel_specs": channel_specs,
        "min_verts": min_verts,
        "anchor_interval": anchor_interval,
        "pixel_type_values": pixel_type_values,
    }


def _check_against_header(header_path: Path) -> list[str]:
    """Compare Python schema against parsed C++ header values."""
    errors: list[str] = []
    parsed = _parse_header(header_path)

    # 1. Channel names & order
    py_names = get_channel_names()
    cpp_names = parsed["channel_names"]
    if cpp_names != py_names:
        errors.append(
            f"Channel name/ordering mismatch:\n  Python: {py_names}\n  C++:    {cpp_names}"
        )

    # 2. Min vertices
    if parsed["min_verts"] is not None:
        if parsed["min_verts"] != MIN_CHARACTER_WHITEBOX_VERTICES:
            errors.append(
                f"kMinCharacterWhiteboxVertices: C++={parsed['min_verts']}, "
                f"Python={MIN_CHARACTER_WHITEBOX_VERTICES}"
            )
    else:
        errors.append("kMinCharacterWhiteboxVertices not found in C++ header")

    # 3. Anchor interval
    if parsed["anchor_interval"] is not None:
        if parsed["anchor_interval"] != DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES:
            errors.append(
                f"kDefaultPhysicalAnchorIntervalFrames: C++={parsed['anchor_interval']}, "
                f"Python={DEFAULT_PHYSICAL_ANCHOR_INTERVAL_FRAMES}"
            )
    else:
        errors.append("kDefaultPhysicalAnchorIntervalFrames not found in C++ header")

    # 4. PixelType enum values
    cpp_pt = parsed.get("pixel_type_values", {})
    if not cpp_pt:
        errors.append("PixelType enum values could not be parsed from C++ header")
    else:
        py_pt_specs = (
            (("kUint32", "Uint32"), PixelType.UINT32),
            (("kHalf", "Half"), PixelType.HALF),
            (("kFloat", "Float"), PixelType.FLOAT),
        )
        for candidates, expected_py_enum in py_pt_specs:
            matched = next((name for name in candidates if name in cpp_pt), None)
            if matched is None:
                errors.append(f"PixelType::{candidates[0]} missing in C++ header enum")
            elif cpp_pt[matched] != int(expected_py_enum):
                errors.append(
                    f"PixelType::{matched} value mismatch: C++={cpp_pt[matched]}, "
                    f"Python={int(expected_py_enum)}"
                )

    # 5. Detailed per-channel specs (PixelType & allow_spatial_filtering)
    cpp_specs = parsed.get("channel_specs", [])
    if len(cpp_specs) != len(FGPP_CHANNEL_SPECS):
        errors.append(
            f"Channel specs count mismatch: C++={len(cpp_specs)}, Python={len(FGPP_CHANNEL_SPECS)}"
        )
    else:
        pt_str_to_enum = {
            "kUint32": PixelType.UINT32,
            "kHalf": PixelType.HALF,
            "kFloat": PixelType.FLOAT,
            "Uint32": PixelType.UINT32,
            "Half": PixelType.HALF,
            "Float": PixelType.FLOAT,
        }
        for (py_ch_name, py_pt, _), cpp_spec in zip(FGPP_CHANNEL_SPECS, cpp_specs, strict=False):
            if cpp_spec["name"] != py_ch_name:
                errors.append(
                    f"Channel order mismatch: Python has '{py_ch_name}', C++ has '{cpp_spec['name']}'"
                )
            cpp_pt_enum = pt_str_to_enum.get(cpp_spec["pixel_type"])
            if cpp_pt_enum is None or cpp_pt_enum != py_pt:
                errors.append(
                    f"Channel '{py_ch_name}' PixelType mismatch: C++={cpp_spec['pixel_type']}, "
                    f"Python={py_pt.name}"
                )
            expected_filter = py_ch_name != "Cryptomatte.ID"
            if cpp_spec["allow_spatial_filtering"] != expected_filter:
                errors.append(
                    f"Channel '{py_ch_name}' allow_spatial_filtering mismatch: "
                    f"C++={cpp_spec['allow_spatial_filtering']}, expected={expected_filter}"
                )

    return errors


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


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

_DEFAULT_HEADER_PROBES = [
    Path("../aether/fgpp/include/aether/fgpp/fgpp_types.h"),
    _REPO_ROOT.parent / "aether" / "fgpp" / "include" / "aether" / "fgpp" / "fgpp_types.h",
]


def main(argv: list[str] | None = None) -> int:
    """Entry point.  Returns 0 on success, 1 on contract mismatch."""
    parser = argparse.ArgumentParser(
        description="FGPP cross-language wire format contract validator"
    )
    parser.add_argument(
        "--aether-header",
        type=Path,
        default=None,
        help="Path to aether fgpp_types.h (default: auto-probe)",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Exit 1 on mismatch (CI mode)",
    )
    parser.add_argument(
        "--require-aether",
        action="store_true",
        help="Fail-closed: exit 1 if aether fgpp_types.h is not found",
    )
    parser.add_argument(
        "--aether-style-header",
        type=Path,
        default=None,
        help="Path to aether style_types.h (default: auto-probe)",
    )
    parser.add_argument(
        "--require-style",
        action="store_true",
        help="Fail-closed: exit 1 if @aether//style style_types.h is missing or mismatched",
    )
    args = parser.parse_args(argv)

    all_errors: list[str] = []

    # --- Section 1: Internal consistency ---
    print("=== FGPP internal consistency check ===")
    internal_errors = _check_internal()
    all_errors.extend(internal_errors)

    if internal_errors:
        for e in internal_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: All internal checks passed")
        print(f"  Channels: {FGPP_NUM_CHANNELS}")
        print(f"  Bytes/pixel: {FGPP_BYTES_PER_PIXEL}")
        print(f"  Schema version: {FGPP_SCHEMA_VERSION}")

    # --- Section 2: PixelType per-channel validation ---
    print()
    print("=== PixelType per-channel validation ===")
    pt_errors = _check_pixel_types()
    all_errors.extend(pt_errors)
    if pt_errors:
        for e in pt_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: All 15 channels have correct PixelType")

    # --- Section 3: StyleProfile v2.0.0 alignment ---
    print()
    print("=== StyleProfile v2.0.0 alignment check ===")
    style_errors = _check_style_profile(
        require_style=bool(args.require_style),
        style_header=args.aether_style_header,
    )
    all_errors.extend(style_errors)
    if style_errors:
        for e in style_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: StyleDescriptor matches v2.0.0 contract")

    # --- Section 4: JSON Schema alignment ---
    print()
    print("=== JSON Schema alignment check ===")
    schema_errors = _check_json_schemas(strict_unregistered=bool(args.check))
    all_errors.extend(schema_errors)
    if schema_errors:
        for e in schema_errors:
            print(f"  FAIL: {e}")
    else:
        print(f"  OK: All {len(_SCHEMA_FILES)} schemas validated")

    # --- Section 5: Cross-language C++ header check ---
    header_path = args.aether_header
    probes: list[Path] = []
    if os.environ.get("AETHER_ROOT"):
        probes.append(
            Path(os.environ["AETHER_ROOT"])
            / "fgpp"
            / "include"
            / "aether"
            / "fgpp"
            / "fgpp_types.h"
        )
    probes.extend(_DEFAULT_HEADER_PROBES)
    if header_path is None:
        for probe in probes:
            try:
                if probe.is_file():
                    header_path = probe
                    break
            except OSError:
                continue

    print()
    header_is_file = False
    if header_path is not None:
        try:
            header_is_file = header_path.is_file()
        except OSError:
            header_is_file = False

    if header_is_file and header_path is not None:
        print(f"=== Cross-language check against {header_path} ===")
        parsed = _parse_header(header_path)
        print(
            f"  Parsed PixelType values ({len(parsed.get('pixel_type_values', {}))} items): {parsed.get('pixel_type_values')}"
        )
        print(f"  Parsed {len(parsed.get('channel_specs', []))} ordered EXR channel specs")
        cpp_errors = _check_against_header(header_path)
        all_errors.extend(cpp_errors)
        if cpp_errors:
            for e in cpp_errors:
                print(f"  FAIL: {e}")
        else:
            print("  OK: Python schema matches C++ header")
    else:
        msg = (
            "WARNING: C++ header not found. "
            "Skipping cross-language comparison.\n"
            "  Hint: pass --aether-header <path> or check out aether beside synapse."
        )
        if args.require_aether:
            all_errors.append(
                f"Fail-Closed: C++ header not found and --require-aether is set. "
                f"Searched: {[str(p) for p in _DEFAULT_HEADER_PROBES]}"
            )
            print(f"FAIL: {msg}")
        else:
            print(msg)

    # --- Section 6: Horizon 14 module, version & bench=50 gates ---
    print()
    print("=== Horizon 14 contract & release parity check ===")
    h14_errors = _check_horizon14_contracts()
    all_errors.extend(h14_errors)
    if h14_errors:
        for e in h14_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: Horizon 14 contracts, exports, version parity, and >=50 scenarios verified")

    # --- Section 7: Horizon 15 cross-repo bridges & v6.1.0 gates ---
    print()
    print("=== Horizon 15 contract & bridge parity check ===")
    h15_errors = _check_horizon15_contracts()
    all_errors.extend(h15_errors)
    if h15_errors:
        for e in h15_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: Horizon 15 bridges, FGPP helpers, and v6.1.0 parity verified")

    # --- Section 8: Horizon 16 SYN-RFC-0070 RL/Physics & v7.0.0 gates ---
    print()
    print("=== Horizon 16 contract & v7.0.0 parity check ===")
    h16_errors = _check_horizon16_contracts()
    all_errors.extend(h16_errors)
    if h16_errors:
        for e in h16_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: Horizon 16 RL/Physics modules, stages, corpora, and v7.0.0 parity verified")

    # --- Section 9: SYN-RFC-0072 FaceTexRecon-v1 contract parity ---
    print()
    print("=== FaceTexRecon-v1 (SYN-RFC-0072) contract parity check ===")
    ft_errors = _check_face_tex_contracts()
    all_errors.extend(ft_errors)
    if ft_errors:
        for e in ft_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: FaceTexRecon-v1 profiles, MaterialIR v2 slots, and serving routes verified")

    # --- Section 10: SYN-RFC-0073..0076 contract parity ---
    print()
    print("=== SYN-RFC-0073..0076 (Couture / HairGroom / HY-Motion / Eval) contract check ===")
    rfc73_76_errors = _check_syn_rfc_0073_0076_contracts()
    all_errors.extend(rfc73_76_errors)
    if rfc73_76_errors:
        for e in rfc73_76_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: SYN-RFC-0073..0076 exports, stages, domain packs, and thresholds verified")

    print()
    mode_tag = " [CI --check]" if args.check else ""
    if all_errors:
        print(f"RESULT: {len(all_errors)} error(s) found{mode_tag}")
        return 1
    else:
        print(f"RESULT: All checks passed{mode_tag}")
        return 0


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
        from synapse.pipeline.bundle_worker import get_registered_stages
        from synapse.recon.domains import list_domain_packs
        from synapse.recon.hymotion_client import TextToMotionConfig, generate_text_to_motion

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


if __name__ == "__main__":
    sys.exit(main())
