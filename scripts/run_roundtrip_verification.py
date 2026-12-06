#!/usr/bin/env python3
"""Round-trip reconstruction verification: Clean vs Corrupted differential test.

Generates synthetic "Clean" and "Corrupted" multi-view data, runs
``ReconPipeline`` on both, computes Chamfer Distance / PSNR / SSIM,
and outputs ``report.html`` + ``metrics.json``.

Usage::

    python scripts/run_roundtrip_verification.py [--output-dir eval_output/roundtrip]
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------


def _ring_cameras(
    n_views: int,
    radius: float = 2.0,
    height: float = 0.0,
) -> list[dict[str, Any]]:
    """Generate *n_views* camera extrinsics on a horizontal ring."""
    from synapse.recon.types import CameraExtrinsics

    cameras: list[CameraExtrinsics] = []
    for i in range(n_views):
        theta = 2.0 * math.pi * i / n_views
        cos_t, sin_t = math.cos(theta), math.sin(theta)

        pos = np.array([radius * sin_t, height, radius * cos_t], dtype=np.float64)
        r_mat = np.array(
            [
                [cos_t, 0.0, -sin_t],
                [0.0, 1.0, 0.0],
                [sin_t, 0.0, cos_t],
            ],
            dtype=np.float64,
        )

        mat4 = np.eye(4, dtype=np.float64)
        mat4[:3, :3] = r_mat
        mat4[:3, 3] = pos

        cameras.append(
            CameraExtrinsics(
                frame=i,
                transform=mat4,
                position=pos,
                rotation_matrix=r_mat,
                yaw_rad=theta,
            )
        )
    return cameras  # type: ignore[return-value]


def _sphere_mesh(
    subdivisions: int = 3,
    radius: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate a UV-sphere mesh (vertices, faces)."""
    n_lat = 4 * subdivisions
    n_lon = 4 * subdivisions
    verts: list[list[float]] = []
    faces: list[list[int]] = []

    # Top pole
    verts.append([0.0, radius, 0.0])
    for i in range(1, n_lat):
        phi = math.pi * i / n_lat
        for j in range(n_lon):
            theta = 2.0 * math.pi * j / n_lon
            x = radius * math.sin(phi) * math.cos(theta)
            y = radius * math.cos(phi)
            z = radius * math.sin(phi) * math.sin(theta)
            verts.append([x, y, z])
    # Bottom pole
    verts.append([0.0, -radius, 0.0])

    # Top cap
    for j in range(n_lon):
        j_next = (j + 1) % n_lon
        faces.append([0, 1 + j, 1 + j_next])

    # Middle bands
    for i in range(n_lat - 2):
        row0 = 1 + i * n_lon
        row1 = 1 + (i + 1) * n_lon
        for j in range(n_lon):
            j_next = (j + 1) % n_lon
            faces.append([row0 + j, row1 + j, row1 + j_next])
            faces.append([row0 + j, row1 + j_next, row0 + j_next])

    # Bottom cap
    bottom_idx = len(verts) - 1
    last_row = 1 + (n_lat - 2) * n_lon
    for j in range(n_lon):
        j_next = (j + 1) % n_lon
        faces.append([bottom_idx, last_row + j_next, last_row + j])

    return np.array(verts, dtype=np.float32), np.array(faces, dtype=np.int32)


def _generate_rasterized_frames(
    n_views: int,
    verts: np.ndarray,
    faces: np.ndarray,
    h: int = 64,
    w: int = 64,
) -> np.ndarray:
    """Generate multi-view RGB frames via SoftwareRasterizer.

    Uses real rasterization of the given mesh from ring camera positions
    instead of trivial synthetic gradients.
    """
    from synapse.render_core.camera import CameraTrajectoryType, generate_cameras
    from synapse.render_core.rasterizer import SoftwareRasterizer

    cams = generate_cameras(
        CameraTrajectoryType.ORBIT,
        num_frames=n_views,
        radius=2.0,
        elevation_deg=15.0,
        width=w,
        height=h,
    )

    # Compute per-vertex normals for shading
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    fn = np.cross((v1 - v0).astype(np.float64), (v2 - v0).astype(np.float64))
    vn = np.zeros((len(verts), 3), dtype=np.float64)
    for j in range(3):
        np.add.at(vn, faces[:, j], fn)
    norm_len = np.linalg.norm(vn, axis=1, keepdims=True)
    norm_len = np.where(norm_len < 1e-12, 1.0, norm_len)
    normals = (vn / norm_len).astype(np.float32)

    rasterizer = SoftwareRasterizer(width=w, height=h)
    frames = np.zeros((n_views, h, w, 3), dtype=np.float32)
    for i, cam in enumerate(cams):
        result = rasterizer.render(
            vertices=verts.astype(np.float64),
            faces=faces.astype(np.int32),
            normals=normals.astype(np.float64),
            camera=cam,
            entity_name="gt_mesh",
        )
        frames[i] = np.clip(np.asarray(result.direct_radiance, dtype=np.float32), 0.0, 1.0)
    return frames


# ---------------------------------------------------------------------------
# Defect injection
# ---------------------------------------------------------------------------


def inject_defect_a(
    frames: np.ndarray,
    cameras: list[Any],
) -> tuple[np.ndarray, list[Any]]:
    """Defect A: ≤2 co-linear views (degenerate baseline)."""
    # Keep only first 2 views with near-zero angular difference
    from synapse.recon.types import CameraExtrinsics

    cam0 = cameras[0]
    pos0 = cam0.position
    tiny_offset = pos0 + np.array([0.01, 0.0, 0.0], dtype=np.float64)
    mat4 = cam0.transform.copy()
    mat4[:3, 3] = tiny_offset
    cam1 = CameraExtrinsics(
        frame=1,
        transform=mat4,
        position=tiny_offset,
        rotation_matrix=cam0.rotation_matrix.copy(),
        yaw_rad=cam0.yaw_rad + 0.001,
    )
    return frames[:2], [cam0, cam1]


def inject_defect_b(
    frames: np.ndarray,
    cameras: list[Any],
    noise_std: float = 0.08,
    seed: int = 99,
) -> tuple[np.ndarray, list[Any]]:
    """Defect B: flipped normals + depth noise σ=0.08m."""
    rng = np.random.RandomState(seed)
    noisy_frames = frames.copy()
    # Flip colour channels (simulating inverted normals effect)
    noisy_frames = 1.0 - noisy_frames
    # Add random noise
    noise = rng.randn(*noisy_frames.shape).astype(np.float32) * noise_std
    noisy_frames = np.clip(noisy_frames + noise, 0.0, 1.0)
    return noisy_frames, cameras


def inject_defect_c(
    frames: np.ndarray,
    cameras: list[Any],
) -> tuple[np.ndarray, list[Any]]:
    """Defect C: upper hemisphere truncation (only bottom 50% of views)."""
    n = len(cameras)
    keep = max(2, n // 2)
    # Keep only bottom-hemisphere cameras (first half)
    return frames[:keep], cameras[:keep]


# ---------------------------------------------------------------------------
# Core comparison
# ---------------------------------------------------------------------------


@dataclass
class RoundtripMetrics:
    """Collected metrics from a single round-trip run."""

    chamfer_distance: float = 0.0
    psnr: float = 0.0
    ssim_val: float = 0.0
    vertex_count: int = 0
    face_count: int = 0
    label: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "chamfer_distance": round(self.chamfer_distance, 6),
            "psnr_db": round(self.psnr, 2),
            "ssim": round(self.ssim_val, 4),
            "vertex_count": self.vertex_count,
            "face_count": self.face_count,
        }


def run_single_pipeline(
    frames: np.ndarray,
    gt_verts: np.ndarray,
    label: str = "clean",
    cameras: list[Any] | None = None,
) -> RoundtripMetrics:
    """Run ReconPipeline and compute metrics against ground truth.

    Args:
        frames: Input video frames ``(N, H, W, 3)`` in ``[0, 1]``.
        gt_verts: Ground-truth mesh vertices for Chamfer Distance comparison.
        label: Human-readable label for this run.
        cameras: Optional camera extrinsics to pass transparently to
            ``ReconPipeline.run()``.  When provided (e.g. with perturbed /
            damaged extrinsics from defect injection), they are forwarded
            without silent correction.
    """
    from synapse.metrics.image_quality import psnr_db, ssim
    from synapse.metrics.roundtrip import chamfer_mm
    from synapse.recon.pipeline import ReconPipeline
    from synapse.render_core.camera import CameraTrajectoryType, generate_cameras
    from synapse.render_core.rasterizer import SoftwareRasterizer

    pipeline = ReconPipeline(target_quad_faces=500)
    # Pass camera extrinsics transparently — do NOT silently correct damaged cameras
    run_kwargs: dict[str, Any] = {"video_frames": frames}
    if cameras is not None:
        run_kwargs["cameras"] = cameras
    result = pipeline.run(**run_kwargs)

    recon_verts = result.mesh.vertices.astype(np.float64)
    gt = gt_verts.astype(np.float64)

    cd = chamfer_mm(recon_verts, gt) / 1000.0  # mm → m for threshold

    # Render reconstructed geometry using SoftwareRasterizer for comparison
    h, w = frames.shape[1], frames.shape[2]
    mean_frame = np.mean(frames, axis=0)

    faces = result.mesh.faces
    if faces.ndim == 2 and faces.shape[1] == 4:
        tri_faces = np.concatenate([faces[:, [0, 1, 2]], faces[:, [0, 2, 3]]], axis=0).astype(
            np.int32
        )
    else:
        tri_faces = faces.astype(np.int32)

    normals = result.mesh.normals
    if normals is None or len(normals) != len(recon_verts):
        v0 = recon_verts[tri_faces[:, 0]]
        v1 = recon_verts[tri_faces[:, 1]]
        v2 = recon_verts[tri_faces[:, 2]]
        fn = np.cross(v1 - v0, v2 - v0)
        vn = np.zeros_like(recon_verts)
        for j in range(3):
            np.add.at(vn, tri_faces[:, j], fn)
        norm_len = np.linalg.norm(vn, axis=1, keepdims=True)
        norm_len = np.where(norm_len < 1e-12, 1.0, norm_len)
        normals = vn / norm_len
    else:
        normals = normals.astype(np.float64)

    cams = generate_cameras(
        CameraTrajectoryType.ORBIT,
        num_frames=1,
        radius=2.0,
        elevation_deg=15.0,
        width=w,
        height=h,
    )
    rasterizer = SoftwareRasterizer(width=w, height=h)
    frame_res = rasterizer.render(
        vertices=recon_verts,
        faces=tri_faces,
        normals=normals,
        camera=cams[0],
        entity_name="recon_mesh",
    )
    rendered = np.clip(np.asarray(frame_res.direct_radiance, dtype=np.float32), 0.0, 1.0)

    p = psnr_db(rendered, mean_frame)
    s = ssim(rendered, mean_frame)

    return RoundtripMetrics(
        chamfer_distance=cd,
        psnr=p,
        ssim_val=s,
        vertex_count=result.mesh.vertex_count,
        face_count=result.mesh.face_count,
        label=label,
    )


@dataclass
class RoundtripConfig:
    """Configuration for the round-trip verification."""

    n_views: int = 12
    image_height: int = 64
    image_width: int = 64
    output_dir: str = "eval_output/roundtrip"


def run_roundtrip_comparison(config: RoundtripConfig | None = None) -> dict[str, Any]:
    """Execute the full Clean vs Corrupted round-trip comparison.

    Returns:
        Dictionary with ``clean_metrics``, ``corrupted_metrics`` (per defect),
        and ``differential_ratios``.
    """
    if config is None:
        config = RoundtripConfig()

    n = config.n_views
    h, w = config.image_height, config.image_width

    # Generate ground-truth geometry
    gt_verts, gt_faces = _sphere_mesh(subdivisions=3, radius=0.5)

    # Generate clean multi-view frames via SoftwareRasterizer
    clean_frames = _generate_rasterized_frames(n, gt_verts, gt_faces, h, w)

    # Run clean pipeline
    cameras = _ring_cameras(n)
    clean_metrics = run_single_pipeline(
        clean_frames,
        gt_verts,
        label="clean",
        cameras=cameras,
    )

    # Run corrupted pipelines — pass damaged cameras through transparently
    corrupted_results: dict[str, RoundtripMetrics] = {}

    for defect_name, inject_fn in [
        ("defect_a", inject_defect_a),
        ("defect_b", inject_defect_b),
        ("defect_c", inject_defect_c),
    ]:
        corr_frames, corr_cameras = inject_fn(clean_frames, cameras)
        metrics = run_single_pipeline(
            corr_frames,
            gt_verts,
            label=defect_name,
            cameras=corr_cameras,
        )
        corrupted_results[defect_name] = metrics

    # Compute differential ratios
    cd_clean = max(clean_metrics.chamfer_distance, 1e-6)
    ratios = {
        name: round(m.chamfer_distance / cd_clean, 2) for name, m in corrupted_results.items()
    }

    report = {
        "clean_metrics": clean_metrics.to_dict(),
        "corrupted_metrics": {n: m.to_dict() for n, m in corrupted_results.items()},
        "differential_ratios": ratios,
        "quality_gate_passed": all(r >= 3.0 for r in ratios.values()),
    }

    # Write outputs
    out_dir = Path(config.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / "metrics.json", "w") as f:
        json.dump(report, f, indent=2)

    _write_html_report(report, out_dir / "report.html")

    return report


def _write_html_report(report: dict[str, Any], path: Path) -> None:
    """Generate a simple HTML report from metrics."""
    clean = report["clean_metrics"]
    ratios = report["differential_ratios"]

    rows = ""
    for name, metrics in report["corrupted_metrics"].items():
        ratio = ratios.get(name, 0.0)
        status = "PASS" if ratio >= 3.0 else "WARN"
        colour = "#c8e6c9" if status == "PASS" else "#ffcdd2"
        rows += (
            f"<tr style='background:{colour}'>"
            f"<td>{name}</td>"
            f"<td>{metrics['chamfer_distance']:.6f}</td>"
            f"<td>{metrics['psnr_db']:.2f}</td>"
            f"<td>{metrics['ssim']:.4f}</td>"
            f"<td>{ratio:.2f}x</td>"
            f"<td>{status}</td>"
            f"</tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html><head><title>Round-Trip Verification Report</title>
<style>
body {{ font-family: sans-serif; margin: 2em; }}
table {{ border-collapse: collapse; width: 100%; }}
th, td {{ border: 1px solid #ccc; padding: 8px; text-align: center; }}
th {{ background: #e0e0e0; }}
h1 {{ color: #333; }}
</style></head><body>
<h1>Round-Trip Reconstruction Verification</h1>
<h2>Clean Baseline</h2>
<table>
<tr><th>CD</th><th>PSNR (dB)</th><th>SSIM</th><th>Vertices</th><th>Faces</th></tr>
<tr><td>{clean["chamfer_distance"]:.6f}</td>
    <td>{clean["psnr_db"]:.2f}</td>
    <td>{clean["ssim"]:.4f}</td>
    <td>{clean["vertex_count"]}</td>
    <td>{clean["face_count"]}</td></tr>
</table>
<h2>Corrupted vs Clean (Differential Sensitivity)</h2>
<table>
<tr><th>Defect</th><th>CD</th><th>PSNR</th><th>SSIM</th><th>CD Ratio</th><th>Gate</th></tr>
{rows}
</table>
</body></html>"""

    path.write_text(html, encoding="utf-8")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="Round-trip reconstruction verification")
    parser.add_argument(
        "--output-dir",
        default="eval_output/roundtrip",
        help="Directory for report.html and metrics.json",
    )
    args = parser.parse_args()

    config = RoundtripConfig(output_dir=args.output_dir)
    report = run_roundtrip_comparison(config)

    print(json.dumps(report, indent=2))

    # Exit with code 40 (QUALITY_GATE_FAILED / CIRCUIT_BREAKER) when quality
    # gate thresholds are not met, per AGENTS.md §3 exit code contract.
    from synapse.errors import ExitCode

    if not report.get("quality_gate_passed", True):
        sys.exit(ExitCode.CIRCUIT_BREAKER)
    sys.exit(ExitCode.OK)


if __name__ == "__main__":
    main()
