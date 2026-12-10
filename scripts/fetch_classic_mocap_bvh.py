#!/usr/bin/env python3
"""Fetch, validate, and convert curated real optical mocap BVH clips for MotionBench-v1.

Supports direct HTTP downloads (Bandai Namco Research Motion Dataset-1, SFU Mocap)
and zero-full-download HTTP-Range ZIP member streaming (Ubisoft LAFAN1 via GitHub LFS),
converting every raw ``.bvh`` into canonical Y-up metric SMPL-22 ``MocapKinematics``
(``.npz``) with standing-scale sanity checks, SHA256 indexing, and optional Google Drive
staging via ``rclone``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "python") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "python"))

from synapse.bridge.http_security import bounded_zlib_decompress, safe_urlopen
from synapse.mocap.bvh_loader import load_bvh_as_kinematics

DEFAULT_CATALOG_PATH = REPO_ROOT / "benchmarks" / "motion_bench" / "classic_bvh_catalog.json"
USER_AGENT = "synapse-motion-bench/1.0"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def _http_get_bytes(
    url: str,
    *,
    byte_range: tuple[int, int] | None = None,
    timeout: float = 25.0,
    retries: int = 3,
) -> bytes:
    last_exc: Exception | None = None
    for attempt in range(max(1, retries)):
        headers = {"User-Agent": USER_AGENT}
        if byte_range is not None:
            headers["Range"] = f"bytes={byte_range[0]}-{byte_range[1]}"
        req = urllib.request.Request(url, headers=headers)  # noqa: S310
        try:
            with safe_urlopen(req, timeout=timeout) as resp:
                return bytes(resp.read())
        except Exception as exc:
            last_exc = exc
            if attempt + 1 < retries:
                continue
    assert last_exc is not None
    raise last_exc


def _http_content_length(url: str, *, timeout: float = 20.0) -> int:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Range": "bytes=0-0"})  # noqa: S310
    with safe_urlopen(req, timeout=timeout) as resp:
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            return int(cr.rsplit("/", 1)[-1].strip())
        cl = resp.headers.get("Content-Length")
        if cl is not None:
            return int(cl)
    raise RuntimeError(f"Unable to determine Content-Length for remote archive: {url}")


class RemoteZipIndex:
    """Caches a remote ZIP's Central Directory via HTTP Range for fast single-member extraction."""

    def __init__(self, archive_url: str) -> None:
        self.archive_url = archive_url
        self._entries: dict[str, tuple[int, int, int, int]] | None = None

    def _load_index(self) -> dict[str, tuple[int, int, int, int]]:
        if self._entries is not None:
            return self._entries
        total = _http_content_length(self.archive_url)
        tail_start = max(0, total - 65536)
        tail = _http_get_bytes(self.archive_url, byte_range=(tail_start, total - 1))
        eocd = tail.rfind(b"PK\x05\x06")
        if eocd < 0:
            raise RuntimeError(f"ZIP EOCD signature not found in {self.archive_url}")
        cd_size, cd_off = struct.unpack_from("<II", tail, eocd + 12)
        cd = _http_get_bytes(self.archive_url, byte_range=(cd_off, cd_off + cd_size - 1))

        entries: dict[str, tuple[int, int, int, int]] = {}
        pos = 0
        while pos + 46 <= len(cd):
            if cd[pos : pos + 4] != b"PK\x01\x02":
                break
            comp_method = int(struct.unpack_from("<H", cd, pos + 10)[0])
            comp_sz, uncomp_sz = struct.unpack_from("<II", cd, pos + 20)
            fn_len, ex_len, cm_len = struct.unpack_from("<HHH", cd, pos + 28)
            lfh_off = int(struct.unpack_from("<I", cd, pos + 42)[0])
            name = cd[pos + 46 : pos + 46 + fn_len].decode("utf-8", errors="replace")
            entries[name] = (comp_method, int(comp_sz), int(uncomp_sz), lfh_off)
            pos += 46 + fn_len + ex_len + cm_len
        self._entries = entries
        return entries

    def extract_member_bytes(self, member_name: str) -> bytes:
        entries = self._load_index()
        if member_name not in entries:
            raise KeyError(f"Member '{member_name}' not found in remote ZIP {self.archive_url}")
        comp_method, comp_sz, _uncomp_sz, lfh_off = entries[member_name]
        # Fetch local file header + compressed payload in one HTTP Range call
        end_byte = lfh_off + 30 + len(member_name.encode("utf-8")) + 512 + comp_sz
        blob = _http_get_bytes(self.archive_url, byte_range=(lfh_off, end_byte))
        if blob[:4] != b"PK\x03\x04":
            raise RuntimeError(f"Invalid ZIP local file header for '{member_name}'")
        lf_fn, lf_ex = struct.unpack_from("<HH", blob, 26)
        data_start = 30 + int(lf_fn) + int(lf_ex)
        comp_bytes = blob[data_start : data_start + comp_sz]
        if comp_method == 0:
            return comp_bytes
        if comp_method == 8:
            return bounded_zlib_decompress(comp_bytes, wbits=-15, max_bytes=64 * 1024 * 1024)
        raise RuntimeError(f"Unsupported ZIP compression method {comp_method} for '{member_name}'")


def fetch_and_convert_catalog(
    catalog_path: Path,
    output_dir: Path,
    *,
    sources: set[str] | None = None,
    clip_ids: set[str] | None = None,
    target_fps: float = 30.0,
    force: bool = False,
) -> dict[str, Any]:
    """Download selected curated BVH clips, convert to SMPL-22 ``.npz``, and return summary."""
    catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
    raw_dir = output_dir / "raw"
    gt_dir = output_dir / "gt"
    raw_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)

    zip_indices: dict[str, RemoteZipIndex] = {}
    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for clip in catalog.get("clips", []):
        cid = str(clip["clip_id"])
        src = str(clip["source"])
        if sources and src not in sources:
            continue
        if clip_ids and cid not in clip_ids:
            continue

        bvh_dst = raw_dir / f"{cid}.bvh"
        npz_dst = gt_dir / f"{cid}_smpl22.npz"
        try:
            if force or not bvh_dst.is_file() or bvh_dst.stat().st_size == 0:
                if "zip_member" in clip:
                    arch_url = str(clip["archive_url"])
                    if arch_url not in zip_indices:
                        zip_indices[arch_url] = RemoteZipIndex(arch_url)
                    payload = zip_indices[arch_url].extract_member_bytes(str(clip["zip_member"]))
                else:
                    payload = _http_get_bytes(str(clip["url"]))
                bvh_dst.write_bytes(payload)

            kin = load_bvh_as_kinematics(
                bvh_dst,
                target_fps=target_fps,
                start_frame=int(clip.get("start_frame", 0)),
                max_frames=int(clip.get("max_frames", 120)),
                map_to_smpl22=True,
            )
            pos = np.asarray(kin.joint_positions, dtype=np.float64)
            if pos.shape[1] != 22 or not bool(np.all(np.isfinite(pos))):
                raise ValueError(f"Non-finite or invalid SMPL-22 positions shape={pos.shape}")

            head_foot_h = float(np.median(pos[:, 15, 1] - np.minimum(pos[:, 10, 1], pos[:, 11, 1])))
            pelvis_y = float(np.median(pos[:, 0, 1]))
            wrist_vel = float(
                np.max(np.linalg.norm(np.diff(pos[:, [20, 21], :], axis=0), axis=-1) * kin.fps)
                if pos.shape[0] > 1
                else 0.0
            )
            ankle_vel = float(
                np.max(np.linalg.norm(np.diff(pos[:, [7, 8], :], axis=0), axis=-1) * kin.fps)
                if pos.shape[0] > 1
                else 0.0
            )
            if not (0.55 <= head_foot_h <= 2.30):
                raise ValueError(f"Unexpected standing head-foot span {head_foot_h:.3f}m")

            kin.to_npz(npz_dst)
            records.append(
                {
                    "clip_id": cid,
                    "source": src,
                    "category": str(clip["category"]),
                    "retarget_profile": str(clip["retarget_profile"]),
                    "motion_bench_slot": clip.get("motion_bench_slot"),
                    "license": str(clip["license"]),
                    "raw_bvh_relpath": f"raw/{cid}.bvh",
                    "raw_bvh_bytes": int(bvh_dst.stat().st_size),
                    "raw_bvh_sha256": _sha256_file(bvh_dst),
                    "smpl22_npz_relpath": f"gt/{cid}_smpl22.npz",
                    "smpl22_npz_sha256": _sha256_file(npz_dst),
                    "frame_count": int(kin.frame_count),
                    "fps": round(float(kin.fps), 3),
                    "head_foot_height_m": round(head_foot_h, 3),
                    "pelvis_median_y_m": round(pelvis_y, 3),
                    "peak_wrist_speed_mps": round(wrist_vel, 2),
                    "peak_ankle_speed_mps": round(ankle_vel, 2),
                }
            )
        except Exception as exc:
            failures.append({"clip_id": cid, "source": src, "error": str(exc)})

    index_payload = {
        "schema_version": "1.0",
        "catalog_path": str(catalog_path),
        "converted_count": len(records),
        "failed_count": len(failures),
        "clips": records,
        "failures": failures,
    }
    index_path = output_dir / "classic_bvh_index.json"
    index_path.write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    return index_payload


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch curated real optical mocap BVH clips (Bandai Namco, SFU, LAFAN1)."
    )
    parser.add_argument(
        "--catalog",
        type=Path,
        default=DEFAULT_CATALOG_PATH,
        help="Path to classic_bvh_catalog.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for raw/*.bvh, gt/*_smpl22.npz, and classic_bvh_index.json",
    )
    parser.add_argument(
        "--source",
        default="all",
        help="Comma-separated sources: all, bandai, sfu, lafan1",
    )
    parser.add_argument(
        "--ids",
        default="",
        help="Optional comma-separated clip_ids to fetch (default: all in selected sources)",
    )
    parser.add_argument("--fps", type=float, default=30.0, help="Target resampled FPS (default 30)")
    parser.add_argument("--force", action="store_true", help="Re-download even if raw BVH exists")
    parser.add_argument(
        "--upload-gdrive",
        default="",
        help="Optional rclone remote destination (e.g. gdrive:dervgen/data/benchmarks/motion_bench_v1/classic_bvh)",
    )
    parser.add_argument("--rclone-config", default="", help="Optional path to rclone.conf")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit pure JSON stdout")
    args = parser.parse_args()

    src_set = (
        None
        if args.source.strip().lower() == "all"
        else {s.strip().lower() for s in args.source.split(",") if s.strip()}
    )
    id_set = {i.strip() for i in args.ids.split(",") if i.strip()} or None

    summary = fetch_and_convert_catalog(
        args.catalog,
        args.output_dir,
        sources=src_set,
        clip_ids=id_set,
        target_fps=args.fps,
        force=args.force,
    )

    if args.upload_gdrive and summary["converted_count"] > 0:
        rcmd = ["rclone"]
        if args.rclone_config:
            rcmd.extend(["--config", args.rclone_config])
        rcmd.extend(["copy", "--stats", "0", str(args.output_dir), args.upload_gdrive])
        proc = subprocess.run(rcmd, capture_output=True, text=True, check=False)
        summary["gdrive_upload"] = {
            "remote": args.upload_gdrive,
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip()[-400:],
        }

    if args.as_json:
        sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    else:
        print(
            f"Fetched & converted {summary['converted_count']} clips "
            f"({summary['failed_count']} failed) -> {args.output_dir}"
        )
        for rec in summary["clips"]:
            print(
                f"  [OK] {rec['clip_id']:22s} ({rec['source']:6s}) "
                f"T={rec['frame_count']:3d} H={rec['head_foot_height_m']:.2f}m "
                f"wrist={rec['peak_wrist_speed_mps']:5.2f}m/s ankle={rec['peak_ankle_speed_mps']:5.2f}m/s"
            )
        for fail in summary["failures"]:
            print(f"  [FAIL] {fail['clip_id']}: {fail['error']}", file=sys.stderr)

    return 0 if summary["failed_count"] == 0 else 20


if __name__ == "__main__":
    raise SystemExit(main())
