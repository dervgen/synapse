"""HTTP route handler helpers for ``/v1/reverse/*`` extraction endpoints."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import time
import urllib.parse
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from dervgen_serving._http_handler import _ServingRequestHandler


def validate_reverse_corpus_uri(raw_uri: str) -> str:
    """Enforce canonical ``vault://`` or public ``https://`` corpus_uri (PLAN-0280 NEG-280-04)."""
    uri = raw_uri.strip()
    if not uri:
        raise ValueError("corpus_uri must be a non-empty canonical vault:// or https:// URI.")
    if any(ord(ch) < 32 or ch.isspace() for ch in uri):
        raise ValueError("corpus_uri must not contain whitespace or control characters.")
    if ".." in uri or "\\" in uri:
        raise ValueError("corpus_uri must not contain path traversal segments ('..' or '\\\\').")
    parsed = urllib.parse.urlsplit(uri)
    scheme = parsed.scheme.lower()
    if scheme not in ("vault", "https"):
        raise ValueError(
            f"Unsupported corpus_uri scheme '{scheme or '<none>'}': only 'vault://' and 'https://' are allowed."
        )
    if parsed.username or parsed.password:
        raise ValueError("corpus_uri must not embed userinfo credentials.")
    if scheme == "vault":
        if not (parsed.netloc or parsed.path.lstrip("/")):
            raise ValueError("vault:// corpus_uri must specify an object path.")
        return uri
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        raise ValueError("https:// corpus_uri must include a valid hostname.")
    if host in ("localhost", "ip6-localhost", "ip6-loopback") or host.endswith(
        (".localhost", ".local", ".internal")
    ):
        raise ValueError(f"Blocked loopback/internal https host in corpus_uri: '{host}'.")
    try:
        addr = ipaddress.ip_address(host)
    except ValueError:
        addr = None
    if addr is not None and (
        addr.is_loopback
        or addr.is_private
        or addr.is_link_local
        or addr.is_multicast
        or addr.is_reserved
        or addr.is_unspecified
    ):
        raise ValueError(f"Blocked non-public IP address in corpus_uri: '{host}'.")
    return uri


def handle_reverse_extract_route(handler: _ServingRequestHandler) -> None:
    """Handle ``POST /v1/reverse/extract`` forwarded by grand-studio :8091 Go BFF (PLAN-0265 / PLAN-0280)."""
    allowed_routes = frozenset(
        {"fullbook_outline", "world_distill", "ingest_corpus", "ingest_script"}
    )
    try:
        body = handler._read_json_body()
    except Exception as exc:
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {"status": "error", "error_message": str(exc)},
        )
        return

    work_id = str(body.get("work_id", "")).strip()
    if not work_id:
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_message": "work_id and canonical vault:// or https:// corpus_uri are required.",
            },
        )
        return
    try:
        corpus_uri = validate_reverse_corpus_uri(str(body.get("corpus_uri", "")))
    except ValueError as exc:
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {"status": "error", "error_message": str(exc)},
        )
        return

    chapter_range = body.get("chapter_range")
    if chapter_range is not None and (
        not isinstance(chapter_range, list)
        or len(chapter_range) != 2
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in chapter_range)
        or chapter_range[0] < 1
        or chapter_range[1] < chapter_range[0]
    ):
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_message": "chapter_range must be a 2-element [start, end] integer list with 1 <= start <= end.",
            },
        )
        return

    genre_profiles = body.get("genre_profiles")
    if genre_profiles is not None and (
        not isinstance(genre_profiles, list)
        or not all(isinstance(g, str) and g.strip() for g in genre_profiles)
    ):
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_message": "genre_profiles must be a list of non-empty strings.",
            },
        )
        return

    raw_route = body.get("extraction_route", "fullbook_outline")
    extraction_route = str(raw_route).strip() if raw_route is not None else "fullbook_outline"
    if not extraction_route:
        extraction_route = "fullbook_outline"
    if extraction_route not in allowed_routes:
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_message": (
                    f"Unsupported extraction_route '{extraction_route}'. "
                    f"Allowed: {sorted(allowed_routes)}."
                ),
            },
        )
        return
    tenant_id = str(body.get("tenant_id", "")).strip()

    from synapse.reverse import __name__ as reverse_pkg_name
    from synapse.reverse import chunk_chapters_and_scenes, detect_genre_profiles

    digest = hashlib.sha256(
        json.dumps(
            {
                "work_id": work_id,
                "corpus_uri": corpus_uri,
                "tenant_id": tenant_id,
                "extraction_route": extraction_route,
                "chapter_range": chapter_range,
                "genre_profiles": genre_profiles,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:16]
    job_id = f"synrev_{digest}"

    receipt: dict[str, Any] = {
        "status": "accepted",
        "job_id": job_id,
        "work_id": work_id,
        "corpus_uri": corpus_uri,
        "tenant_id": tenant_id,
        "extraction_route": extraction_route,
        "chapter_range": chapter_range,
        "genre_profiles": genre_profiles or [],
        "backend": reverse_pkg_name,
        "poll_url": f"/v1/reverse/jobs/{job_id}",
        "created_at_unix": round(time.time(), 3),
    }

    inline_text = body.get("inline_corpus_text")
    if inline_text is not None:
        if not isinstance(inline_text, str) or not inline_text.strip():
            handler._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_message": "inline_corpus_text must be a non-empty string when provided.",
                },
            )
            return
        chapters = chunk_chapters_and_scenes(inline_text)
        detected = detect_genre_profiles(inline_text)
        receipt["status"] = "completed"
        receipt["summary"] = {
            "chapter_count": len(chapters),
            "detected_genre_profiles": list(detected),
        }

    with handler.server.engine._lock:
        handler.server.engine._reverse_extract_jobs[job_id] = receipt
        handler.server.engine._reverse_extract_jobs.move_to_end(job_id)
        while len(handler.server.engine._reverse_extract_jobs) > 1024:
            handler.server.engine._reverse_extract_jobs.popitem(last=False)

    http_status = (
        int(HTTPStatus.OK) if receipt["status"] == "completed" else int(HTTPStatus.ACCEPTED)
    )
    handler._send_json(http_status, receipt)


def handle_reverse_job_get(handler: _ServingRequestHandler, job_id: str) -> None:
    """Handle ``GET /v1/reverse/jobs/{job_id}`` receipt lookup."""
    with handler.server.engine._lock:
        receipt = handler.server.engine._reverse_extract_jobs.get(job_id)
    if receipt is None:
        handler._send_json(
            int(HTTPStatus.NOT_FOUND),
            {
                "status": "error",
                "error_message": f"Unknown reverse extraction job_id: {job_id}",
            },
        )
        return
    handler._send_json(int(HTTPStatus.OK), dict(receipt))
