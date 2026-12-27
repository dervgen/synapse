"""RFC 0166 W2 (PR-344-06 / F344-6) test suite: AssetSpatialMeta & Relightable GaussianSplatIR.

Verifies:
- First-class ``AssetSpatialMeta`` wire compatibility with ``aether`` (canonical + Unreal /
  Blender / Houdini / Maya presets + 19-unit registry + fail-closed validation).
- ``kBakedSH`` and ``kRelightablePBR`` export and lossless JSON roundtrip.
- Exact ``O(3)`` polar reflection (``det(B) == -1``) covariance PSD preservation
  (``Sigma' = B Sigma B^T / S^2``, ``det(Sigma') > 0``) and real SH inversion parity
  ``(-1)^l`` across ALL bands ``l=0, 1, 2, 3`` to ``< 1e-5``.
- ``NEG-344-08`` fail-closed guards (missing/invalid ``AssetSpatialMeta``, silent
  ``kBakedSH`` -> ``kRelightablePBR`` promotion without PBR channels, NaN/Inf, wrong shapes,
  non-PSD covariance, invalid ``sh_degree``, empty ``working_colorspace``).
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pytest
from synapse.recon import (
    AssetSpatialMeta,
    GaussianRelightMode,
    GaussianSplatCloud,
    RelightableGaussianSplatIR,
    SpatialConvention,
    basis_matrix_from_axes,
    compute_sh_o3_transform_matrix,
    covariance_from_scales_rotations,
    evaluate_real_sh_basis_l3,
    export_gaussian_splat_ir_from_cloud,
    load_gaussian_splat_ir_json,
    normalize_gaussian_splat_ir_to_canonical,
    polar_decompose_o3,
    transform_gaussian_splat_ir,
    unpack_cov3d_symmetric,
    validate_relightable_gaussian_splat_ir,
)


def _make_sample_cloud(num_gaussians: int = 8, seed: int = 42) -> GaussianSplatCloud:
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-2.0, 2.0, size=(num_gaussians, 3)).astype(np.float32)
    sh_dc = rng.uniform(-0.5, 0.5, size=(num_gaussians, 3)).astype(np.float32)
    sh_rest = rng.uniform(-0.3, 0.3, size=(num_gaussians, 15, 3)).astype(np.float32)
    scales = rng.uniform(0.05, 0.4, size=(num_gaussians, 3)).astype(np.float32)
    raw_rots = rng.normal(size=(num_gaussians, 4)).astype(np.float32)
    raw_rots /= np.linalg.norm(raw_rots, axis=-1, keepdims=True)
    opacities = rng.uniform(0.1, 0.95, size=(num_gaussians,)).astype(np.float32)
    return GaussianSplatCloud(
        xyz=xyz,
        sh_dc=sh_dc,
        sh_rest=sh_rest,
        scales=scales,
        rotations=raw_rots,
        opacities=opacities,
    )


def _make_sample_pbr_channels(num_gaussians: int = 8, seed: int = 99) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    albedo = rng.uniform(0.05, 0.95, size=(num_gaussians, 3)).astype(np.float64)
    normal = rng.normal(size=(num_gaussians, 3)).astype(np.float64)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True)
    roughness = rng.uniform(0.05, 0.95, size=(num_gaussians,)).astype(np.float64)
    metallic = rng.uniform(0.0, 1.0, size=(num_gaussians,)).astype(np.float64)
    return {
        "albedo": albedo,
        "normal": normal,
        "roughness": roughness,
        "metallic": metallic,
    }


def _eval_sh_radiance(sh_coeffs: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Evaluate f(d) = sum_{l=0}^3 sum_m c_{lm} Y_{lm}(d) for shape (N, 16, 3) & (M, 3) -> (N, M, 3)."""
    y = evaluate_real_sh_basis_l3(directions)  # (M, 16)
    return np.einsum("nkc,mk->nmc", sh_coeffs, y)


# ---------------------------------------------------------------------------
# 1. Pure Python / Zero aether-py Wheel Requirement Hygiene Check
# ---------------------------------------------------------------------------


def test_module_has_zero_aether_dependency_and_zero_silent_import_fallbacks() -> None:
    module_path = (
        Path(__file__).resolve().parent.parent
        / "python"
        / "synapse"
        / "recon"
        / "gaussian_splat_ir.py"
    )
    tree = ast.parse(module_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert not alias.name.startswith("aether"), (
                    f"Hard aether import forbidden: {alias.name}"
                )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert not mod.startswith("aether"), f"Hard aether import forbidden: {mod}"
        elif isinstance(node, ast.ExceptHandler):
            exc_type = node.type
            if isinstance(exc_type, ast.Name):
                assert exc_type.id != "ImportError", "Silent except ImportError fallback forbidden."
            elif isinstance(exc_type, ast.Tuple):
                names = [e.id for e in exc_type.elts if isinstance(e, ast.Name)]
                assert "ImportError" not in names, "Silent except ImportError fallback forbidden."


# ---------------------------------------------------------------------------
# 2. AssetSpatialMeta Canonical + DCC Presets & Wire Roundtrip
# ---------------------------------------------------------------------------


def test_asset_spatial_meta_canonical_and_dcc_presets() -> None:
    canon = AssetSpatialMeta.canonical()
    assert canon.validate() is True
    assert canon.is_canonical() is True
    wire = canon.to_wire_dict()
    assert wire["unit_system"] == "m"
    assert wire["meters_per_unit"] == 1.0
    assert wire["scale_exponent_10"] == 0
    assert wire["front_face"] == "CCW"
    assert wire["uv_origin"] == "TopLeft"
    assert wire["normal_map_y"] == "OpenGLPlusY"
    assert wire["pivot_mode"] == "origin"
    assert wire["pivot_offset_m"] == [0.0, 0.0, 0.0]
    assert wire["pivot_rotation_xyzw"] == [0.0, 0.0, 0.0, 1.0]
    assert wire["conformance_state"] == "canonical"
    assert wire["convention"]["handedness"] == "RightHanded"
    assert wire["convention"]["up"] == "+Y"
    assert wire["convention"]["forward"] == "-Z"
    assert wire["convention"]["wire_quat_order"] == "xyzw"
    assert np.allclose(canon.basis_matrix_to_canonical(), np.eye(3))
    assert AssetSpatialMeta.from_wire_dict(wire) == canon

    # Unreal: LH +Z up +X forward cm -> det(B) = -1, B = [[0,1,0],[0,0,1],[-1,0,0]]
    ue = AssetSpatialMeta.from_preset("unreal")
    assert ue.validate() is True
    assert ue.is_canonical() is False
    b_ue = ue.basis_matrix_to_canonical()
    assert np.allclose(b_ue, np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]]))
    assert np.isclose(np.linalg.det(b_ue), -1.0)
    assert ue.meters_per_unit == pytest.approx(0.01)
    assert ue.normal_map_y == "DirectXMinusY"
    assert AssetSpatialMeta.from_wire_dict(ue.to_wire_dict()) == ue

    # Blender: RH +Z up +Y forward m -> det(B) = +1, B = [[1,0,0],[0,0,1],[0,-1,0]]
    bl = AssetSpatialMeta.from_preset("blender")
    assert bl.validate() is True
    b_bl = bl.basis_matrix_to_canonical()
    assert np.allclose(b_bl, np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]]))
    assert np.isclose(np.linalg.det(b_bl), 1.0)
    assert bl.uv_origin == "BottomLeft"
    assert AssetSpatialMeta.from_wire_dict(bl.to_wire_dict()) == bl

    # Houdini & Maya presets
    hou = AssetSpatialMeta.from_preset("houdini")
    maya = AssetSpatialMeta.from_preset("maya")
    assert hou.validate() is True
    assert maya.validate() is True
    assert hou.unit_system == "m" and hou.uv_origin == "BottomLeft"
    assert maya.unit_system == "cm" and maya.meters_per_unit == pytest.approx(0.01)
    assert AssetSpatialMeta.from_wire_dict(hou.to_wire_dict()) == hou
    assert AssetSpatialMeta.from_wire_dict(maya.to_wire_dict()) == maya


# ---------------------------------------------------------------------------
# 3. Export & Lossless Wire JSON Roundtrip (kBakedSH & kRelightablePBR)
# ---------------------------------------------------------------------------


def test_export_and_roundtrip_relightable_pbr_and_baked_sh(tmp_path: Path) -> None:
    cloud = _make_sample_cloud(num_gaussians=12, seed=7)
    pbr = _make_sample_pbr_channels(num_gaussians=12, seed=11)

    pbr_path = tmp_path / "hero_pbr.gaussian_splat_ir.v1.json"
    ir_pbr = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kRelightablePBR,
        pbr_channels=pbr,
        style_profile_id="cinema_acescg_v1",
        output_path=pbr_path,
    )
    assert pbr_path.is_file()
    raw_doc = json.loads(pbr_path.read_text(encoding="utf-8"))
    assert raw_doc["relight_mode"] == "kRelightablePBR"
    assert raw_doc["working_colorspace"] == "ACEScg"
    assert raw_doc["style_profile_id"] == "cinema_acescg_v1"
    assert raw_doc["sh_degree"] == 3
    assert raw_doc["spatial_meta"]["conformance_state"] == "canonical"

    # Load back from Path and JSON text losslessly
    loaded_from_path = load_gaussian_splat_ir_json(pbr_path)
    loaded_from_text = load_gaussian_splat_ir_json(pbr_path.read_text(encoding="utf-8"))
    for loaded in (loaded_from_path, loaded_from_text):
        assert loaded.spatial_meta == ir_pbr.spatial_meta
        assert loaded.relight_mode == GaussianRelightMode.kRelightablePBR
        assert loaded.working_colorspace == "ACEScg"
        assert loaded.style_profile_id == "cinema_acescg_v1"
        assert loaded.sh_degree == 3
        assert np.allclose(loaded.positions, ir_pbr.positions, atol=1e-12)
        assert np.allclose(loaded.cov3d, ir_pbr.cov3d, atol=1e-12)
        assert np.allclose(loaded.opacities, ir_pbr.opacities, atol=1e-12)
        assert np.allclose(loaded.sh_coeffs, ir_pbr.sh_coeffs, atol=1e-12)
        assert np.array_equal(loaded.cryptomatte_ids, ir_pbr.cryptomatte_ids)
        assert loaded.albedo is not None and np.allclose(loaded.albedo, pbr["albedo"], atol=1e-12)
        assert loaded.normal is not None and np.allclose(loaded.normal, pbr["normal"], atol=1e-12)
        assert loaded.roughness is not None and np.allclose(
            loaded.roughness, pbr["roughness"], atol=1e-12
        )
        assert loaded.metallic is not None and np.allclose(
            loaded.metallic, pbr["metallic"], atol=1e-12
        )

    # Baked SH mode without PBR channels succeeds and roundtrips losslessly
    sh_path = tmp_path / "env_sh.gaussian_splat_ir.v1.json"
    ir_sh = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.from_preset("blender"),
        relight_mode=GaussianRelightMode.kBakedSH,
        pbr_channels=None,
        style_profile_id="neutral_sh_v1",
        output_path=sh_path,
    )
    loaded_sh = load_gaussian_splat_ir_json(sh_path)
    assert loaded_sh.relight_mode == GaussianRelightMode.kBakedSH
    assert loaded_sh.spatial_meta == AssetSpatialMeta.from_preset("blender")
    assert loaded_sh.albedo is None
    assert loaded_sh.normal is None
    assert loaded_sh.roughness is None
    assert loaded_sh.metallic is None
    assert np.allclose(loaded_sh.cov3d, ir_sh.cov3d, atol=1e-12)
    assert np.allclose(loaded_sh.sh_coeffs, ir_sh.sh_coeffs, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. Exact O(3) Polar Reflection (det(B) == -1) & SH Inversion Parity (-1)^l
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("label", "matrix_b", "translation_m", "scale_s"),
    [
        (
            "unreal_lh_to_canonical_rh",
            basis_matrix_from_axes("+Z", "+X", "LeftHanded"),
            np.array([1.25, -0.5, 3.75]),
            1.0,
        ),
        (
            "pure_spatial_inversion",
            -np.eye(3, dtype=np.float64),
            np.array([0.0, 0.0, 0.0]),
            2.5,
        ),
        (
            "unity_lh_z_mirror_with_render_scale",
            np.diag([1.0, 1.0, -1.0]),
            np.array([-10.0, 5.0, 2.0]),
            100.0,
        ),
        (
            "arbitrary_o3_improper_rotation",
            np.linalg.qr(np.array([[1.3, -0.7, 0.4], [0.2, 1.1, -0.9], [-0.8, 0.3, 1.5]]))[0]
            @ np.diag([1.0, 1.0, -1.0]),
            np.array([0.3, -1.7, 4.2]),
            0.01,
        ),
        (
            "blender_rh_proper_rotation",
            basis_matrix_from_axes("+Z", "+Y", "RightHanded"),
            np.array([2.0, 3.0, -1.0]),
            10.0,
        ),
    ],
)
def test_o3_transform_covariance_psd_and_sh_parity_all_bands(
    label: str,
    matrix_b: np.ndarray,
    translation_m: np.ndarray,
    scale_s: float,
) -> None:
    _ = label
    cloud = _make_sample_cloud(num_gaussians=16, seed=123)
    pbr = _make_sample_pbr_channels(num_gaussians=16, seed=456)
    ir = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kRelightablePBR,
        pbr_channels=pbr,
    )

    det_b = float(np.linalg.det(matrix_b))
    det_sign, r_proper, _ = polar_decompose_o3(matrix_b)
    assert np.isclose(det_sign, -1.0 if det_b < 0.0 else 1.0)
    assert np.isclose(np.linalg.det(r_proper), 1.0, atol=1e-12)
    assert np.allclose(r_proper @ r_proper.T, np.eye(3), atol=1e-12)
    assert np.allclose(det_sign * r_proper, matrix_b, atol=1e-12)

    transformed = transform_gaussian_splat_ir(
        ir, matrix_b, translation_m, render_space_scale_s=scale_s
    )
    assert validate_relightable_gaussian_splat_ir(transformed) is True

    # 1) Positions: p' = (B p + t) / S
    expected_pos = ((ir.positions @ matrix_b.T) + translation_m[None, :]) / scale_s
    assert np.allclose(transformed.positions, expected_pos, atol=1e-12)

    # 2) Covariance Sigma' = (1/S^2) B Sigma B^T stays strictly symmetric & PSD (det > 0)
    cov_orig = unpack_cov3d_symmetric(ir.cov3d)
    cov_new = unpack_cov3d_symmetric(transformed.cov3d)
    expected_cov = np.einsum("ij,njk,lk->nil", matrix_b, cov_orig, matrix_b) / (scale_s * scale_s)
    assert np.allclose(cov_new, expected_cov, atol=1e-12)
    assert np.allclose(cov_new, np.swapaxes(cov_new, -1, -2), atol=1e-12)
    eigvals = np.linalg.eigvalsh(cov_new)
    dets_new = np.linalg.det(cov_new)
    dets_orig = np.linalg.det(cov_orig)
    assert float(np.min(eigvals)) > 0.0
    assert float(np.min(dets_new)) > 0.0
    assert np.allclose(dets_new, dets_orig / (scale_s**6), rtol=1e-9, atol=1e-15)

    # 3) Real SH invariance f'(B d) == f(d) to < 1e-5 across 200 random unit directions (all bands l=0..3)
    rng = np.random.default_rng(2026)
    dirs = rng.normal(size=(200, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    dirs_transformed = dirs @ matrix_b.T

    f_orig = _eval_sh_radiance(ir.sh_coeffs, dirs)
    f_new = _eval_sh_radiance(transformed.sh_coeffs, dirs_transformed)
    max_err = float(np.max(np.abs(f_new - f_orig)))
    assert max_err < 1e-5, f"SH O(3) invariance error {max_err:.3e} >= 1e-5"

    # Also verify band-by-band invariance for l=0, 1, 2, 3 independently
    for ell in range(4):
        sl = slice(ell * ell, (ell + 1) ** 2)
        c_orig_band = np.zeros_like(ir.sh_coeffs)
        c_new_band = np.zeros_like(transformed.sh_coeffs)
        c_orig_band[:, sl, :] = ir.sh_coeffs[:, sl, :]
        c_new_band[:, sl, :] = transformed.sh_coeffs[:, sl, :]
        band_err = float(
            np.max(
                np.abs(
                    _eval_sh_radiance(c_new_band, dirs_transformed)
                    - _eval_sh_radiance(c_orig_band, dirs)
                )
            )
        )
        assert band_err < 1e-5, f"Band l={ell} SH invariance error {band_err:.3e} >= 1e-5"

    # 4) PBR normals transform covariantly by (B^{-1})^T (renormalized)
    assert transformed.normal is not None and ir.normal is not None
    b_inv_t = np.linalg.inv(matrix_b).T
    expected_n = ir.normal @ b_inv_t.T
    expected_n /= np.linalg.norm(expected_n, axis=-1, keepdims=True)
    assert np.allclose(transformed.normal, expected_n, atol=1e-12)
    assert np.allclose(np.linalg.norm(transformed.normal, axis=-1), 1.0, atol=1e-12)


def test_sh_pure_inversion_explicit_parity_signs() -> None:
    """Under B = -I (det = -1, R_proper = I), even bands (l=0,2) keep sign and odd bands (l=1,3) flip."""
    t_inv = compute_sh_o3_transform_matrix(np.eye(3, dtype=np.float64), det_sign=-1.0)
    expected_diag = np.array(
        [1.0] + [-1.0] * 3 + [1.0] * 5 + [-1.0] * 7,
        dtype=np.float64,
    )
    assert np.allclose(t_inv, np.diag(expected_diag), atol=1e-12)


def test_covariant_normal_transform_preserves_tangent_orthogonality_under_anisotropic_reflection() -> (
    None
):
    cloud = _make_sample_cloud(num_gaussians=6, seed=77)
    pbr = _make_sample_pbr_channels(num_gaussians=6, seed=88)
    ir = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kRelightablePBR,
        pbr_channels=pbr,
    )
    # Anisotropic reflection matrix B with det(B) < 0
    b_aniso = np.array([[2.0, 0.3, 0.0], [0.0, 0.5, 0.1], [0.0, 0.0, -1.5]], dtype=np.float64)
    transformed = transform_gaussian_splat_ir(ir, b_aniso, np.zeros(3))
    assert ir.normal is not None and transformed.normal is not None

    # Build a tangent vector orthogonal to each original normal, transform tangent by B
    ref = np.array([1.0, 0.0, 0.0])
    for i in range(ir.num_gaussians):
        n0 = ir.normal[i]
        axis = ref if abs(float(np.dot(n0, ref))) < 0.9 else np.array([0.0, 1.0, 0.0])
        tangent0 = np.cross(n0, axis)
        tangent1 = b_aniso @ tangent0
        n1 = transformed.normal[i]
        assert abs(float(np.dot(n1, tangent1))) < 1e-12


def test_normalize_unreal_asset_to_canonical_space() -> None:
    cloud = _make_sample_cloud(num_gaussians=6, seed=31)
    pbr = _make_sample_pbr_channels(num_gaussians=6, seed=32)
    ue_meta = AssetSpatialMeta.from_preset("unreal").model_copy(
        update={"pivot_mode": "custom", "pivot_offset_m": (0.5, -0.25, 1.0)}
    )
    ir_ue = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=ue_meta,
        relight_mode=GaussianRelightMode.kRelightablePBR,
        pbr_channels=pbr,
    )
    ir_canon = normalize_gaussian_splat_ir_to_canonical(ir_ue)
    assert ir_canon.spatial_meta.is_canonical() is True
    assert validate_relightable_gaussian_splat_ir(ir_canon) is True
    # Covariance determinant scales by meters_per_unit^6 = (0.01)^6
    dets_ue = np.linalg.det(unpack_cov3d_symmetric(ir_ue.cov3d))
    dets_canon = np.linalg.det(unpack_cov3d_symmetric(ir_canon.cov3d))
    assert np.allclose(dets_canon, dets_ue * (0.01**6), rtol=1e-9, atol=1e-24)


def test_from_scales_rotations_factory_matches_cloud_export() -> None:
    cloud = _make_sample_cloud(num_gaussians=5, seed=55)
    rots_xyzw = np.concatenate([cloud.rotations[:, 1:4], cloud.rotations[:, 0:1]], axis=-1)
    sh16 = np.zeros((5, 16, 3), dtype=np.float64)
    sh16[:, 0, :] = cloud.sh_dc
    assert cloud.sh_rest is not None
    sh16[:, 1:, :] = cloud.sh_rest

    ir_a = RelightableGaussianSplatIR.from_scales_rotations(
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kBakedSH,
        positions=cloud.xyz,
        scales=cloud.scales,
        rotations_xyzw=rots_xyzw,
        opacities=cloud.opacities,
        sh_coeffs=sh16,
    )
    ir_b = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kBakedSH,
    )
    assert np.allclose(ir_a.cov3d, ir_b.cov3d, atol=1e-12)
    assert np.allclose(ir_a.sh_coeffs, ir_b.sh_coeffs, atol=1e-12)


# ---------------------------------------------------------------------------
# 5. NEG-344-08 Fail-Closed Validation Tests
# ---------------------------------------------------------------------------


def test_neg_344_08_missing_or_invalid_spatial_meta_fails_closed() -> None:
    cloud = _make_sample_cloud(num_gaussians=4, seed=1)

    # 1) Exporter rejects spatial_meta=None
    with pytest.raises(ValueError):
        export_gaussian_splat_ir_from_cloud(
            cloud,
            spatial_meta=None,  # type: ignore[arg-type]
            relight_mode=GaussianRelightMode.kBakedSH,
        )

    # 2) Direct JSON load missing spatial_meta fails closed
    valid_ir = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kBakedSH,
    )
    doc = valid_ir.to_wire_dict()
    del doc["spatial_meta"]
    with pytest.raises(ValueError):
        load_gaussian_splat_ir_json(json.dumps(doc))

    # 3) Mutated missing spatial_meta caught by validate_relightable_gaussian_splat_ir
    broken = valid_ir.model_copy(update={"spatial_meta": None})
    with pytest.raises(ValueError):
        validate_relightable_gaussian_splat_ir(broken)

    # 4) Invalid AssetSpatialMeta fields fail closed
    with pytest.raises(ValueError):
        AssetSpatialMeta(unit_system="metric")
    with pytest.raises(ValueError):
        AssetSpatialMeta(meters_per_unit=-1.0)
    with pytest.raises(ValueError):
        AssetSpatialMeta(scale_exponent_10=31)
    with pytest.raises(ValueError):
        AssetSpatialMeta(pivot_rotation_xyzw=(1.0, 1.0, 1.0, 1.0))
    with pytest.raises(ValueError):
        SpatialConvention(handedness="RightHanded", up="+Y", forward="-Y")


def test_neg_344_08_forbid_silent_sh_as_pbr_relight() -> None:
    cloud = _make_sample_cloud(num_gaussians=6, seed=2)
    pbr = _make_sample_pbr_channels(num_gaussians=6, seed=3)

    # Mislabeled SH-only cloud as kRelightablePBR without PBR channels -> MUST FAIL
    with pytest.raises(ValueError):
        export_gaussian_splat_ir_from_cloud(
            cloud,
            spatial_meta=AssetSpatialMeta.canonical(),
            relight_mode=GaussianRelightMode.kRelightablePBR,
            pbr_channels=None,
        )

    # Missing ANY single PBR channel -> MUST FAIL
    for missing_key in ("albedo", "normal", "roughness", "metallic"):
        partial = {k: v for k, v in pbr.items() if k != missing_key}
        with pytest.raises(ValueError):
            export_gaussian_splat_ir_from_cloud(
                cloud,
                spatial_meta=AssetSpatialMeta.canonical(),
                relight_mode=GaussianRelightMode.kRelightablePBR,
                pbr_channels=partial,
            )

    # NaN in PBR channel -> MUST FAIL
    pbr_nan = {k: v.copy() for k, v in pbr.items()}
    pbr_nan["roughness"][0] = float("nan")
    with pytest.raises(ValueError):
        export_gaussian_splat_ir_from_cloud(
            cloud,
            spatial_meta=AssetSpatialMeta.canonical(),
            relight_mode=GaussianRelightMode.kRelightablePBR,
            pbr_channels=pbr_nan,
        )

    # Wrong PBR channel shape -> MUST FAIL
    pbr_bad_shape = {k: v.copy() for k, v in pbr.items()}
    pbr_bad_shape["albedo"] = np.ones((6, 4), dtype=np.float64)
    with pytest.raises(ValueError):
        export_gaussian_splat_ir_from_cloud(
            cloud,
            spatial_meta=AssetSpatialMeta.canonical(),
            relight_mode=GaussianRelightMode.kRelightablePBR,
            pbr_channels=pbr_bad_shape,
        )

    # Mutating a valid kBakedSH IR to kRelightablePBR fails in validator
    sh_ir = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kBakedSH,
    )
    mislabeled = sh_ir.model_copy(update={"relight_mode": GaussianRelightMode.kRelightablePBR})
    with pytest.raises(ValueError):
        validate_relightable_gaussian_splat_ir(mislabeled)


def test_neg_344_08_non_psd_covariance_and_invalid_sh_degree_fail_closed() -> None:
    cloud = _make_sample_cloud(num_gaussians=4, seed=4)
    valid_ir = export_gaussian_splat_ir_from_cloud(
        cloud,
        spatial_meta=AssetSpatialMeta.canonical(),
        relight_mode=GaussianRelightMode.kBakedSH,
    )

    # Single negative eigenvalue (det < 0)
    bad_cov1 = valid_ir.cov3d.copy()
    bad_cov1[0] = np.array([-0.1, 0.0, 0.0, 0.2, 0.0, 0.2])
    with pytest.raises(ValueError):
        validate_relightable_gaussian_splat_ir(valid_ir.model_copy(update={"cov3d": bad_cov1}))

    # Two negative eigenvalues (det > 0, still non-PSD!)
    bad_cov2 = valid_ir.cov3d.copy()
    bad_cov2[1] = np.array([-0.2, 0.0, 0.0, -0.2, 0.0, 0.2])
    with pytest.raises(ValueError):
        validate_relightable_gaussian_splat_ir(valid_ir.model_copy(update={"cov3d": bad_cov2}))

    # NaN in cov3d
    bad_cov3 = valid_ir.cov3d.copy()
    bad_cov3[2, 0] = float("nan")
    with pytest.raises(ValueError):
        validate_relightable_gaussian_splat_ir(valid_ir.model_copy(update={"cov3d": bad_cov3}))

    # Invalid sh_degree (-1, 4) and empty working_colorspace
    for bad_deg in (-1, 4):
        with pytest.raises(ValueError):
            validate_relightable_gaussian_splat_ir(
                valid_ir.model_copy(update={"sh_degree": bad_deg})
            )
    with pytest.raises(ValueError):
        validate_relightable_gaussian_splat_ir(
            valid_ir.model_copy(update={"working_colorspace": "   "})
        )

    # Covariance helper rejects negative scales
    with pytest.raises(ValueError):
        covariance_from_scales_rotations(
            np.array([[-0.1, 0.1, 0.1]]),
            np.array([[0.0, 0.0, 0.0, 1.0]]),
        )
