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


def _execute_inline_reverse_route(
    *,
    extraction_route: str,
    inline_text: str,
    work_id: str,
    chapter_range: list[int] | None,
    genre_profiles: list[str] | None,
) -> dict[str, Any]:
    """Run deterministic synchronous extraction on inline text across all 4 routes."""
    from synapse.reverse import (
        FullBookExtractor,
        ModelConfig,
        OfflineScaffoldBackend,
        chunk_chapters_and_scenes,
        detect_genre_profiles,
        parse_fountain_to_scenes,
    )
    from synapse.reverse.world_distiller import distill_world_setting

    all_chapters = chunk_chapters_and_scenes(inline_text)
    total_chapters = len(all_chapters)
    if chapter_range is not None:
        start_idx, end_idx = chapter_range[0], chapter_range[1]
        selected_chapters = all_chapters[start_idx - 1 : end_idx]
    else:
        selected_chapters = list(all_chapters)

    selected_text = "\n\n".join(
        "\n".join(str(ck.get("text", "")) for ck in (ch.get("raw_scene_chunks") or []))
        or str(ch.get("title", ""))
        for ch in selected_chapters
    )
    if not selected_text.strip():
        selected_text = inline_text

    detected = list(detect_genre_profiles(selected_text, explicit_profiles=genre_profiles))
    summary: dict[str, Any] = {
        "extraction_route": extraction_route,
        "total_chapter_count": total_chapters,
        "selected_chapter_count": len(selected_chapters),
        "chapter_count": len(selected_chapters),
        "detected_genre_profiles": detected,
    }

    if extraction_route == "ingest_corpus":
        return summary

    if extraction_route == "ingest_script":
        scenes = parse_fountain_to_scenes(selected_text)
        summary["scene_count"] = len(scenes)
        return summary

    corpus_payload = {
        "source_stats": {
            "sha256": hashlib.sha256(inline_text.encode("utf-8")).hexdigest(),
            "total_chapters": max(1, total_chapters),
        },
        "chapters": all_chapters
        or [
            {
                "volume": 1,
                "volume_title": "第1卷",
                "title": "第1章",
                "raw_scene_chunks": [{"text": inline_text}],
            }
        ],
    }
    extractor = FullBookExtractor(
        backend=OfflineScaffoldBackend(ModelConfig(provider="offline", model="offline_scaffold")),
        work_id=work_id,
        book_title=work_id,
        genre_profiles=detected or None,
    )
    ch_range_tuple = (chapter_range[0], chapter_range[1]) if chapter_range is not None else None
    result = extractor.extract_from_corpus(corpus_payload, chapter_range=ch_range_tuple)
    book_structure = result.get("book_structure") or {}
    outline_book = result.get("chapter_outline_book") or {}
    summary["extracted_chapter_count"] = len(outline_book.get("chapters") or [])
    summary["concept_count"] = len(book_structure.get("concept_glossary") or [])
    if extraction_route == "world_distill":
        distilled = distill_world_setting(book_structure, outline_book)
        summary["world_zone_count"] = len(distilled.get("zones") or {})
        summary["growth_track_count"] = len(distilled.get("growth_tracks") or [])
        summary["rule_count"] = len(distilled.get("versioned_rules") or [])
    return summary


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

    inline_text = body.get("inline_corpus_text")
    if inline_text is None:
        handler._send_json(
            int(HTTPStatus.NOT_IMPLEMENTED),
            {
                "status": "error",
                "error_code": "ERR_ASYNC_CORPUS_FETCH_NOT_IMPLEMENTED",
                "exit_code": 50,
                "error_message": (
                    "Async remote corpus fetching is not implemented in stateless dervgen_serving; "
                    "no background queue exists."
                ),
                "agent_fix_hint": (
                    "Provide inline_corpus_text for synchronous extraction or dispatch async "
                    "vault:// corpus jobs via Go foundary/render-farm."
                ),
            },
        )
        return
    if not isinstance(inline_text, str) or not inline_text.strip():
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_message": "inline_corpus_text must be a non-empty string when provided.",
            },
        )
        return

    tenant_id = str(body.get("tenant_id", "")).strip()
    from synapse.reverse import __name__ as reverse_pkg_name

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

    summary = _execute_inline_reverse_route(
        extraction_route=extraction_route,
        inline_text=inline_text,
        work_id=work_id,
        chapter_range=chapter_range,
        genre_profiles=genre_profiles,
    )
    receipt: dict[str, Any] = {
        "status": "completed",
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
        "summary": summary,
    }

    with handler.server.engine._lock:
        handler.server.engine._reverse_extract_jobs[job_id] = receipt
        handler.server.engine._reverse_extract_jobs.move_to_end(job_id)
        while len(handler.server.engine._reverse_extract_jobs) > 1024:
            handler.server.engine._reverse_extract_jobs.popitem(last=False)

    handler._send_json(int(HTTPStatus.OK), receipt)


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
