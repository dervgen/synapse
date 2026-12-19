"""HTTP route handler helpers for RFC 0128 CLIP/DINOv2 embedding routes."""

from __future__ import annotations

import logging
import urllib.error
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from dervgen_serving.clip_embedding import (
    EmbeddingWeightsUnavailableError,
    UnsafeMediaRequestError,
    build_vault_callback_payload,
    collect_image_payloads,
    parse_multipart_images,
    post_catalog_embedding_callback,
    resolve_callback_secret,
    validate_outbound_url,
)
from dervgen_serving.vram_manager import InsufficientVramError, VramBusyRetryError

if TYPE_CHECKING:
    from dervgen_serving._http_handler import _ServingRequestHandler

logger = logging.getLogger("dervgen_serving.server")


def handle_embedding_route(handler: _ServingRequestHandler, path: str) -> None:
    """Handle RFC 0128 CLIP/DINOv2 embedding routes (multipart + JSON, SSRF & HMAC safe)."""
    content_type = handler.headers.get("Content-Type", "").strip()
    multipart_images: list[bytes] | None = None
    try:
        if not path.endswith("/encode-text") and content_type.lower().startswith(
            "multipart/form-data"
        ):
            raw_body = handler._read_raw_body()
            multipart_images, form_fields = parse_multipart_images(content_type, raw_body)
            body: dict[str, Any] = dict(form_fields)
        else:
            body = handler._read_json_body()
    except Exception as exc:
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_code": "ERR_INVALID_REQUEST",
                "error_message": str(exc),
            },
        )
        return

    cb_url = str(body.get("callback_url", "")).strip()
    embed_svc = handler.server.engine.embedding_service
    try:
        if cb_url:
            validate_outbound_url(cb_url, purpose="callback")
        if path.endswith("/encode-text"):
            result = handler.server.engine.execute_embedding(
                "clip_embed",
                lambda: embed_svc.encode_text(str(body.get("text", ""))),
            )
        elif path.endswith("/encode-image"):
            raw_imgs = (
                multipart_images if multipart_images is not None else collect_image_payloads(body)
            )
            result = handler.server.engine.execute_embedding(
                "clip_embed",
                lambda: embed_svc.encode_images_clip(raw_imgs),
            )
        else:
            raw_imgs = (
                multipart_images if multipart_images is not None else collect_image_payloads(body)
            )
            result = handler.server.engine.execute_embedding(
                "dinov2_embed",
                lambda: embed_svc.encode_multiview_dinov2(raw_imgs),
            )
    except InsufficientVramError as exc:
        handler._send_json(
            int(HTTPStatus.SERVICE_UNAVAILABLE),
            {
                "status": "error",
                "error_code": "ERR_INSUFFICIENT_VRAM",
                "exit_code": 30,
                "error_message": str(exc),
            },
        )
        return
    except VramBusyRetryError as exc:
        handler._send_json(
            int(HTTPStatus.SERVICE_UNAVAILABLE),
            {
                "status": "error",
                "error_code": "ERR_VRAM_BUSY",
                "exit_code": 30,
                "error_message": str(exc),
            },
        )
        return
    except EmbeddingWeightsUnavailableError as exc:
        handler._send_json(
            int(HTTPStatus.SERVICE_UNAVAILABLE),
            {
                "status": "error",
                "error_code": exc.error_code,
                "exit_code": exc.exit_code,
                "error_message": str(exc),
                "agent_fix_hint": exc.agent_fix_hint,
            },
        )
        return
    except UnsafeMediaRequestError as exc:
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_code": exc.error_code,
                "error_message": str(exc),
            },
        )
        return
    except (ValueError, OSError) as exc:
        handler._send_json(
            int(HTTPStatus.BAD_REQUEST),
            {
                "status": "error",
                "error_code": "ERR_INVALID_REQUEST",
                "error_message": str(exc),
            },
        )
        return

    if cb_url:
        if not handler.server.engine.allow_sync_callbacks:
            handler._send_json(
                int(HTTPStatus.BAD_REQUEST),
                {
                    "status": "error",
                    "error_code": "ERR_SYNC_CALLBACK_DISABLED",
                    "error_message": (
                        "Inline synchronous callback_url delivery is disabled on this server; "
                        "consume the HTTP response asynchronously in the caller Go service."
                    ),
                },
            )
            return
        logger.warning(
            "Deprecated inline synchronous callback_url requested (%s); prefer caller-side async writeback.",
            cb_url,
        )
        cb_payload = build_vault_callback_payload(
            asset_id=str(body.get("asset_id", "")),
            version_id=str(body.get("version_id", "")),
            result=result,
        )
        result["callback_deprecated"] = True
        try:
            cb_status = post_catalog_embedding_callback(
                cb_url,
                cb_payload,
                hmac_secret=resolve_callback_secret(),
            )
            result["callback_dispatched"] = True
            result["callback_status"] = cb_status
        except urllib.error.HTTPError as cb_exc:
            logger.warning("Embedding callback HTTP error for %s: %s", cb_url, cb_exc)
            result["callback_dispatched"] = False
            result["callback_status"] = int(cb_exc.code)
            result["callback_error"] = str(cb_exc)
        except Exception as cb_exc:
            logger.warning("Embedding callback delivery failed for %s: %s", cb_url, cb_exc)
            result["callback_dispatched"] = False
            result["callback_status"] = None
            result["callback_error"] = str(cb_exc)
    handler._send_json(int(HTTPStatus.OK), result)
