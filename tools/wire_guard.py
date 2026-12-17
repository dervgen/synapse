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

import argparse
import os
import re
import sys
from pathlib import Path
from typing import Any

from synapse.fgpp.schema import (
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

_REPO_ROOT = Path(__file__).resolve().parent.parent

_PYTHON_SRC = _REPO_ROOT / "python"

if str(_PYTHON_SRC) not in sys.path:
    sys.path.insert(0, str(_PYTHON_SRC))

_PIXEL_TYPE_BYTES = {PixelType.UINT32: 4, PixelType.HALF: 2, PixelType.FLOAT: 4}

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

from _wire_guard_horizons import (  # noqa: E402
    _check_face_tex_contracts,
    _check_horizon14_contracts,
    _check_horizon15_contracts,
    _check_horizon16_contracts,
    _check_syn_rfc_0073_0076_contracts,
    _check_syn_rfc_0077_blueprint_contracts,
    _check_syn_rfc_0078_wgp_contracts,
    _check_syn_rfc_0079_skin_wrinkle_contracts,
    _check_syn_rfc_0080_extremity_contracts,
    _check_syn_rfc_0081_muscle_contracts,
    _check_syn_rfc_0082_oral_groom_contracts,
    _check_syn_rfc_0083_physio_av_contracts,
)
from _wire_guard_schemas import (  # noqa: E402
    _SCHEMA_DIR,
    _SCHEMA_FILES,
    _STYLE_PROFILE_V2_EXPECTED_FIELDS,
    _check_style_profile,
)

__all__ = ["_STYLE_PROFILE_V2_EXPECTED_FIELDS"]
from _wire_guard_schemas import (  # noqa: E402
    _check_json_schemas as _check_json_schemas_impl,
)


def _check_json_schemas(*, strict_unregistered: bool = False) -> list[str]:
    """Validate JSON schemas using module-level ``_SCHEMA_DIR`` / ``_SCHEMA_FILES`` (patchable)."""
    return list(
        _check_json_schemas_impl(
            strict_unregistered=strict_unregistered,
            schema_dir=_SCHEMA_DIR,
            schema_files=_SCHEMA_FILES,
        )
    )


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

    # --- Section 3: StyleProfile v2.1.0 alignment ---
    print()
    print("=== StyleProfile v2.1.0 alignment check ===")
    style_errors = _check_style_profile(
        require_style=bool(args.require_style),
        style_header=args.aether_style_header,
    )
    all_errors.extend(style_errors)
    if style_errors:
        for e in style_errors:
            print(f"  FAIL: {e}")
    else:
        print("  OK: StyleDescriptor matches v2.1.0 contract")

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
    probes.append(
        _REPO_ROOT.parent.parent
        / "aether"
        / "fgpp"
        / "include"
        / "aether"
        / "fgpp"
        / "fgpp_types.h"
    )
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

    # --- Section 11: SYN-RFC-0077 BlueprintAssembly-v1 contract parity ---
    print()
    print("=== SYN-RFC-0077 (BlueprintAssembly-v1) 3-repo wire contract check ===")
    rfc77_errors = _check_syn_rfc_0077_blueprint_contracts()
    all_errors.extend(rfc77_errors)
    if rfc77_errors:
        for e in rfc77_errors:
            print(f"  FAIL: {e}")
    else:
        print(
            "  OK: SYN-RFC-0077 blueprint_guides.v1, 5 growth engines, defaults, and stages verified"
        )

    # --- Section 12: SYN-RFC-0078 WGP-Geo contract parity ---
    print()
    print("=== SYN-RFC-0078 (WGP-Geo v1.0) contract parity check ===")
    rfc78_errors = _check_syn_rfc_0078_wgp_contracts()
    all_errors.extend(rfc78_errors)
    if rfc78_errors:
        for e in rfc78_errors:
            print(f"  FAIL: {e}")
    else:
        print(
            "  OK: SYN-RFC-0078 stages and grand-studio workshop-asset JSON summary keys verified"
        )

    # --- Section 13: SYN-RFC-0079 SkinWrinkleSystem-v1 contract parity ---
    print()
    print("=== SYN-RFC-0079 (SkinWrinkleSystem-v1) contract parity check ===")
    rfc79_errors = _check_syn_rfc_0079_skin_wrinkle_contracts()
    all_errors.extend(rfc79_errors)
    if rfc79_errors:
        for e in rfc79_errors:
            print(f"  FAIL: {e}")
    else:
        print(
            "  OK: SYN-RFC-0079 stage, aether wire parity, NEG-SW07 ceilings & SkinWrinkleBench-v1 verified"
        )

    # --- Section 14: SYN-RFC-0080 ExtremitySkinRecon-v1 contract parity ---
    print()
    print("=== SYN-RFC-0080 (ExtremitySkinRecon-v1) contract parity check ===")
    rfc80_errors = _check_syn_rfc_0080_extremity_contracts()
    all_errors.extend(rfc80_errors)
    if rfc80_errors:
        for e in rfc80_errors:
            print(f"  FAIL: {e}")
    else:
        print(
            "  OK: SYN-RFC-0080 stage, 103-bone bindings, NEG-EX06 ceilings & ExtremitySkinBench-v1 verified"
        )

    # --- Section 15: SYN-RFC-0081 InverseMuscleRecon-v1 contract parity ---
    print()
    print("=== SYN-RFC-0081 (InverseMuscleRecon-v1) contract parity check ===")
    rfc81_errors = _check_syn_rfc_0081_muscle_contracts()
    all_errors.extend(rfc81_errors)
    if rfc81_errors:
        for e in rfc81_errors:
            print(f"  FAIL: {e}")
    else:
        print(
            "  OK: SYN-RFC-0081 stage, 11-zone TissueZoneIR, NEG-MR01/04 ceilings & MuscleReconBench-v1 verified"
        )

    # --- Section 16: SYN-RFC-0082 OralAuricularMicroGroomRecon-v1 contract parity ---
    print()
    print("=== SYN-RFC-0082 (OralAuricularMicroGroomRecon-v1) contract parity check ===")
    rfc82_errors = _check_syn_rfc_0082_oral_groom_contracts()
    all_errors.extend(rfc82_errors)
    if rfc82_errors:
        for e in rfc82_errors:
            print(f"  FAIL: {e}")
    else:
        print(
            "  OK: SYN-RFC-0082 stage, 12-zone FACS, 6 GroomTypes, ModestyGuard & OralMicroGroomBench-v1 verified"
        )

    # --- Section 17: SYN-RFC-0083 PhysioAV-GravRecon-v1 contract parity ---
    print()
    print("=== SYN-RFC-0083 (PhysioAV-GravRecon-v1) contract parity check ===")
    rfc83_errors = _check_syn_rfc_0083_physio_av_contracts()
    all_errors.extend(rfc83_errors)
    if rfc83_errors:
        for e in rfc83_errors:
            print(f"  FAIL: {e}")
    else:
        print(
            "  OK: SYN-RFC-0083 stage #40, serving #43 nonverbal_audio_synth, NEG-AV83 thresholds & PhysioAV-GravBench-v1 verified"
        )

    print()
    mode_tag = " [CI --check]" if args.check else ""
    if all_errors:
        print(f"RESULT: {len(all_errors)} error(s) found{mode_tag}")
        return 1
    else:
        print(f"RESULT: All checks passed{mode_tag}")
        return 0


if __name__ == "__main__":
    sys.exit(main())
