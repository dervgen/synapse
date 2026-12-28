"""W3C trace context propagation and GPU memory forecaster.

Provides lightweight telemetry primitives for CLI and worker runtimes:

- ``TraceContext``: W3C ``traceparent`` / ``tracestate`` parsing and
  generation, suitable for propagating distributed trace identity
  through ``render-farm`` job bundles.
- ``MemoryForecaster``: estimates peak GPU memory for DiT-based video
  generation models and selects the appropriate fallback level to avoid
  OOM.
"""

from __future__ import annotations

import json
import math
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any

# W3C Trace Context Regex (traceparent: 00-32hex-16hex-2hex)
W3C_TRACEPARENT_RE = re.compile(r"^00-([0-9a-f]{32})-([0-9a-f]{16})-([0-9a-f]{2})$")


@dataclass
class TraceContext:
    """W3C Trace Context carrier (traceparent + tracestate).

    Attributes:
        trace_id: 32 hex-char trace identifier.
        span_id: 16 hex-char span identifier.
        trace_flags: 2 hex-char flags (``"01"`` = sampled).
        tracestate: Opaque vendor key-value pairs.
    """

    trace_id: str
    span_id: str
    trace_flags: str = "01"
    tracestate: str = ""

    def __post_init__(self) -> None:
        # Force lowercase normalisation for W3C compliance
        self.trace_id = self.trace_id.lower()
        self.span_id = self.span_id.lower()
        self.trace_flags = self.trace_flags.lower()
        if not re.match(r"^[0-9a-f]{32}$", self.trace_id) or self.trace_id == "0" * 32:
            self.trace_id = secrets.token_hex(16)
        if not re.match(r"^[0-9a-f]{16}$", self.span_id) or self.span_id == "0" * 16:
            self.span_id = secrets.token_hex(8)
        if not re.match(r"^[0-9a-f]{2}$", self.trace_flags):
            self.trace_flags = "01"

    @classmethod
    def current(cls) -> TraceContext:
        """Obtain the current trace context from environment or generate fresh IDs."""
        return cls.from_env_or_dict()

    @classmethod
    def from_env_or_dict(
        cls,
        env: dict[str, str] | None = None,
    ) -> TraceContext:
        """Parse W3C ``traceparent`` from *env* or generate fresh IDs.

        The ``traceparent`` header has the format::

            00-<trace_id 32hex>-<span_id 16hex>-<flags 2hex>

        If *env* is ``None``, ``os.environ`` is inspected.
        """
        if env is None:
            env = dict(os.environ)

        traceparent = env.get("traceparent", env.get("TRACEPARENT", "")).strip()
        tracestate = env.get("tracestate", env.get("TRACESTATE", "")).strip()

        if traceparent:
            m = W3C_TRACEPARENT_RE.match(traceparent.lower())
            if m:
                t_id, s_id, flags = m.groups()
                if t_id != "0" * 32 and s_id != "0" * 16:
                    return cls(
                        trace_id=t_id,
                        span_id=s_id,
                        trace_flags=flags,
                        tracestate=tracestate,
                    )

        # Generate random IDs when not provided or invalid
        return cls(
            trace_id=secrets.token_hex(16),
            span_id=secrets.token_hex(8),
            trace_flags="01",
            tracestate=tracestate,
        )

    def to_traceparent(self) -> str:
        """Format as W3C ``traceparent`` header value."""
        return f"00-{self.trace_id}-{self.span_id}-{self.trace_flags}"

    def to_headers(self) -> dict[str, str]:
        """Return HTTP-style header dict for downstream propagation."""
        headers: dict[str, str] = {"traceparent": self.to_traceparent()}
        if self.tracestate:
            headers["tracestate"] = self.tracestate
        return headers


# ---------------------------------------------------------------------------
# Memory Forecaster
# ---------------------------------------------------------------------------


class FallbackLevel(IntEnum):
    """GPU memory fallback tiers for DiT video generation."""

    LEVEL_0_FULL = 0
    LEVEL_1_SPATIAL_TILE_2X2 = 1
    LEVEL_2_CAUSAL_SHORT_WINDOW_49F = 2
    REJECT_OOM = 3


@dataclass
class MemoryForecast:
    """Result of a peak-memory estimation.

    Attributes:
        peak_gb: Estimated peak GPU memory in GiB.
        fallback_level: Recommended fallback tier.
        breakdown: Per-component memory breakdown in GiB.
    """

    peak_gb: float
    fallback_level: FallbackLevel
    breakdown: dict[str, float] = field(default_factory=dict)


# Known model weight sizes (GiB, FP16 on disk → FP16 in VRAM)
_MODEL_WEIGHT_GB: dict[str, float] = {
    "wan2.1_14b": 28.0,
    "wan2.1_1.3b": 5.0,
    "wan2.2_14b": 28.5,
    "vace_14b": 30.0,
    "vace_1.3b": 5.8,
    "flux_dev": 24.0,
    "flux_kontext_dev": 24.0,
    "trellis2_4b": 10.5,
    "hunyuan3d_2": 8.0,
    "triposg_1.5b": 4.2,
    "qwen2.5_vl_7b": 15.5,
    "gnm_v3": 1.2,
    "hymotion_1b": 2.6,
}

# Approximate channels multiplier for latent activations
_CHANNELS_FACTOR: dict[str, int] = {
    "wan2.1_14b": 16,
    "wan2.1_1.3b": 16,
    "wan2.2_14b": 16,
    "vace_14b": 24,
    "vace_1.3b": 24,
    "flux_dev": 16,
    "flux_kontext_dev": 16,
    "trellis2_4b": 8,
    "hunyuan3d_2": 8,
    "triposg_1.5b": 8,
    "qwen2.5_vl_7b": 4,
    "gnm_v3": 4,
    "hymotion_1b": 4,
}

# VRAM overhead factor (memory allocator fragmentation, cuDNN workspace)
_OVERHEAD_FACTOR: float = 1.15

# Fallback thresholds (in GiB of peak VRAM)
_THRESHOLD_L0: float = 24.0
_THRESHOLD_L1: float = 48.0
_THRESHOLD_L2: float = 80.0


class MemoryForecaster:
    """Estimate peak GPU memory for DiT-based video generation."""

    @staticmethod
    def estimate_dit_peak_gb(
        num_frames: int,
        height: int,
        width: int,
        model_variant: str = "wan2.1_14b",
        dtype_bytes: int = 2,
        num_layers: int | None = None,
        available_vram_gb: float | None = None,
    ) -> MemoryForecast:
        """Estimate peak GPU memory for a single inference pass.

        The formula accounts for three primary consumers:

        1. **Model weights** — looked up from a table of known variants.
        2. **Latent activations** — proportional to the spatiotemporal
           volume ``num_frames × H × W``.
        3. **Attention KV cache** — quadratic in the number of
           spatiotemporal tokens across all layers.

        A 15 % overhead factor is applied for allocator fragmentation
        and cuDNN workspace.

        Args:
            num_frames: Number of output video frames.
            height: Output frame height in pixels.
            width: Output frame width in pixels.
            model_variant: Model name key (e.g. ``"wan2.1_14b"``).
            dtype_bytes: Bytes per element (2 for FP16, 4 for FP32).
            num_layers: Number of DiT layers (default 40 for 14B, 30 for 1.3B).
            available_vram_gb: If specified, dynamically select fallback level
                based on available GPU memory.

        Returns:
            A ``MemoryForecast`` with peak estimate and fallback level.
        """
        weight_gb = _MODEL_WEIGHT_GB.get(model_variant, 28.0)
        channels = _CHANNELS_FACTOR.get(model_variant, 16)

        # Activation memory in *latent* space (not pixel space).
        # Wan 2.1 VAE: temporal compression 4x, spatial compression 8x.
        # Latent activations are proportional to the latent volume.
        latent_t = max((num_frames - 1) // 4 + 1, 1)
        latent_h = max(height // 8, 1)
        latent_w = max(width // 8, 1)
        act_bytes = latent_t * latent_h * latent_w * channels * dtype_bytes
        act_gb = act_bytes / (1024**3)

        # Spatiotemporal attention tokens.
        # Wan 2.1 VAE: 4× temporal compression (causal, so +1),
        # 16× spatial compression (two stages of 4× + 4×).
        temporal_tokens = max((num_frames - 1) // 4 + 1, 1)
        spatial_h = max(height // 16, 1)
        spatial_w = max(width // 16, 1)
        total_tokens = temporal_tokens * spatial_h * spatial_w

        # KV cache across all layers: 2 (K+V) × tokens × head_dim × num_heads × num_layers × dtype
        head_dim = 128
        num_heads = 40 if "14b" in model_variant else 16
        if num_layers is None:
            num_layers = 40 if "14b" in model_variant else 30
        kv_bytes = 2 * total_tokens * head_dim * num_heads * num_layers * dtype_bytes
        kv_gb = kv_bytes / (1024**3)

        raw_peak = weight_gb + act_gb + kv_gb
        peak_gb = raw_peak * _OVERHEAD_FACTOR

        # Determine fallback level
        if available_vram_gb is not None:
            if weight_gb > available_vram_gb:
                # Model weights alone exceed VRAM — recommend CPU offload
                # instead of useless spatial tiling
                level = FallbackLevel.REJECT_OOM
            elif peak_gb <= available_vram_gb:
                level = FallbackLevel.LEVEL_0_FULL
            elif peak_gb <= available_vram_gb * 1.5:
                level = FallbackLevel.LEVEL_1_SPATIAL_TILE_2X2
            elif peak_gb <= available_vram_gb * 2.5:
                level = FallbackLevel.LEVEL_2_CAUSAL_SHORT_WINDOW_49F
            else:
                level = FallbackLevel.REJECT_OOM
        else:
            if peak_gb <= _THRESHOLD_L0:
                level = FallbackLevel.LEVEL_0_FULL
            elif peak_gb <= _THRESHOLD_L1:
                level = FallbackLevel.LEVEL_1_SPATIAL_TILE_2X2
            elif peak_gb <= _THRESHOLD_L2:
                level = FallbackLevel.LEVEL_2_CAUSAL_SHORT_WINDOW_49F
            else:
                level = FallbackLevel.REJECT_OOM

        return MemoryForecast(
            peak_gb=round(peak_gb, 2),
            fallback_level=level,
            breakdown={
                "weights_gb": round(weight_gb, 2),
                "activations_gb": round(act_gb, 2),
                "kv_cache_gb": round(kv_gb, 2),
                "num_layers": num_layers,
                "overhead_factor": _OVERHEAD_FACTOR,
            },
        )


# ---------------------------------------------------------------------------
# Zero-Dependency RFC 0170 OTLP JSONL Probe & Stage
# ---------------------------------------------------------------------------

_SAFE_OTLP_RUN_RE = re.compile(r"[^A-Za-z0-9._-]+")


def _otlp_attr(key: str, value: str | int | float | bool) -> dict[str, Any]:
    if isinstance(value, bool):
        return {"key": key, "value": {"boolValue": value}}
    if isinstance(value, int):
        return {"key": key, "value": {"intValue": str(value)}}
    if isinstance(value, float):
        return {"key": key, "value": {"doubleValue": value}}
    return {"key": key, "value": {"stringValue": str(value)}}


class OtlpJsonlStage:
    """Zero-dependency RFC 0170 OTLP span stage context manager."""

    def __init__(
        self,
        probe: OtlpJsonlProbe,
        name: str,
        parent_span_id: str,
        params: dict[str, str],
    ) -> None:
        self._probe = probe
        self._name = name
        self._parent_span_id = parent_span_id
        self._params = dict(params)
        self._span_id = secrets.token_hex(8)
        self._start_ns = 0
        self._status_code = 1
        self._status_msg = ""
        self._outcome = "pass"
        self._closed = False

    def log_metric(self, key: str, value: float) -> None:
        self._probe.log_scalar(f"stage/{self._name}/{key}", value)

    def set_pass(self) -> None:
        self._status_code = 1
        self._status_msg = ""
        self._outcome = "pass"

    def set_fail(self, reason: str | None = None) -> None:
        self._status_code = 2
        self._status_msg = reason or "failed"
        self._outcome = "fail"

    def set_skip(self, reason: str | None = None) -> None:
        self._status_code = 1
        self._status_msg = reason or ""
        self._outcome = "skip"

    def __enter__(self) -> OtlpJsonlStage:
        self._start_ns = time.time_ns()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool | None:
        if self._closed:
            return None
        self._closed = True
        if exc_type is not None and self._outcome != "fail":
            self.set_fail(str(exc_val) if exc_val is not None else exc_type.__name__)
        end_ns = max(time.time_ns(), self._start_ns + 1)
        attrs = [
            _otlp_attr("run_id", self._probe.run_id),
            _otlp_attr("stage.outcome", self._outcome),
        ]
        if self._status_msg:
            attrs.append(_otlp_attr("stage.reason", self._status_msg))
        for k, v in sorted(self._params.items()):
            attrs.append(_otlp_attr(f"stage.param.{k}", str(v)))
        status_obj: dict[str, Any] = {"code": self._status_code}
        if self._status_code == 2 and self._status_msg:
            status_obj["message"] = self._status_msg
        self._probe._record_span(
            name=self._name,
            span_id=self._span_id,
            parent_span_id=self._parent_span_id,
            start_ns=self._start_ns,
            end_ns=end_ns,
            attributes=attrs,
            status=status_obj,
        )
        return None


class OtlpJsonlProbe:
    """Zero-dependency Python stdlib ``.otlp.jsonl`` telemetry probe (RFC 0170)."""

    def __init__(self, target_path: str | Path) -> None:
        self._target = Path(target_path)
        self._lock = threading.RLock()
        self._active = False
        self._step = 0
        self._collectors: list[Any] = []
        self._run_name = "synapse"
        self._engine = "synapse"
        self._run_id = secrets.token_hex(16)
        self._trace_id = secrets.token_hex(16)
        self._root_span_id = secrets.token_hex(8)
        self._run_start_ns = 0
        self._config: dict[str, str] = {}
        self._metrics: list[dict[str, Any]] = []
        self._spans: list[dict[str, Any]] = []
        self._logs: list[dict[str, Any]] = []
        self._rejected_non_finite = 0
        self._output_file: Path | None = None
        self._run_open = False

    @property
    def active(self) -> bool:
        return self._active

    @property
    def step(self) -> int:
        return self._step

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def output_path(self) -> Path | None:
        return self._output_file

    @property
    def rejected_non_finite_points(self) -> int:
        return self._rejected_non_finite

    def activate(self) -> None:
        self._active = True

    def deactivate(self) -> None:
        self._active = False

    def set_step(self, step: int) -> None:
        self._step = int(step)

    def increment_step(self, delta: int = 1) -> int:
        with self._lock:
            self._step += int(delta)
            return self._step

    def add_collector(self, collector: Any) -> None:
        self._collectors.append(collector)

    def remove_collector(self, collector: Any) -> bool:
        if collector in self._collectors:
            self._collectors.remove(collector)
            return True
        return False

    def remove_all_collectors(self) -> None:
        self._collectors.clear()

    def begin_run(
        self,
        run_name: str,
        engine: str = "unknown",
        *,
        auto_activate: bool = True,
        **config: str,
    ) -> None:
        with self._lock:
            self._run_name = run_name
            self._engine = engine
            self._config = {k: str(v) for k, v in config.items()}
            self._run_id = self._config.get("run_id", "").strip() or secrets.token_hex(16)
            raw_tid = self._config.get("trace_id", "").strip()
            self._trace_id = TraceContext(
                trace_id=raw_tid or secrets.token_hex(16),
                span_id=secrets.token_hex(8),
            ).trace_id
            self._root_span_id = secrets.token_hex(8)
            self._run_start_ns = time.time_ns()
            if self._target.name.endswith((".otlp.jsonl", ".jsonl")):
                self._target.parent.mkdir(parents=True, exist_ok=True)
                self._output_file = self._target
            else:
                self._target.mkdir(parents=True, exist_ok=True)
                safe_name = _SAFE_OTLP_RUN_RE.sub("_", run_name).strip("._-") or "synapse"
                self._output_file = self._target / f"{safe_name}.otlp.jsonl"
            if auto_activate:
                self._active = True
            self._run_open = True

    def end_run(self, status: str = "finished") -> None:
        with self._lock:
            if self._run_open:
                end_ns = max(time.time_ns(), self._run_start_ns + 1)
                ok = status.lower() in {"finished", "ok", "pass", "passed", "completed"}
                status_obj: dict[str, Any] = {"code": 1} if ok else {"code": 2, "message": status}
                self._record_span(
                    name=f"run/{self._run_name}",
                    span_id=self._root_span_id,
                    parent_span_id="",
                    start_ns=self._run_start_ns,
                    end_ns=end_ns,
                    attributes=[
                        _otlp_attr("run_id", self._run_id),
                        _otlp_attr("run.status", status),
                    ],
                    status=status_obj,
                )
                self._run_open = False
            self.flush()
            self._active = False

    def _resolve_step(self, step: int | None) -> int:
        return self._step if step is None else int(step)

    def _record_span(
        self,
        *,
        name: str,
        span_id: str,
        parent_span_id: str,
        start_ns: int,
        end_ns: int,
        attributes: list[dict[str, Any]],
        status: dict[str, Any],
    ) -> None:
        span: dict[str, Any] = {
            "traceId": self._trace_id,
            "spanId": span_id,
            "name": name,
            "kind": 1,
            "startTimeUnixNano": str(start_ns),
            "endTimeUnixNano": str(end_ns),
            "attributes": attributes,
            "status": status,
        }
        if parent_span_id:
            span["parentSpanId"] = parent_span_id
        with self._lock:
            self._spans.append(span)

    def _append_log(
        self,
        tag: str,
        body: str,
        *,
        step: int | None = None,
        extra_attrs: list[dict[str, Any]] | None = None,
    ) -> None:
        if not self._active:
            return
        with self._lock:
            attrs = [
                _otlp_attr("run_id", self._run_id),
                _otlp_attr("tag", tag),
                _otlp_attr("step", self._resolve_step(step)),
            ]
            if extra_attrs:
                seen = {a["key"] for a in attrs}
                for attr in extra_attrs:
                    if attr["key"] not in seen:
                        attrs.append(attr)
                        seen.add(attr["key"])
            self._logs.append(
                {
                    "timeUnixNano": str(time.time_ns()),
                    "severityNumber": 9,
                    "severityText": "INFO",
                    "body": {"stringValue": body},
                    "attributes": attrs,
                }
            )

    def log_scalar(self, tag: str, value: float, step: int | None = None) -> None:
        if not self._active:
            return
        with self._lock:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                self._rejected_non_finite += 1
                return
            fval = float(value)
            if not math.isfinite(fval):
                self._rejected_non_finite += 1
                return
            resolved_step = self._resolve_step(step)
            self._metrics.append(
                {
                    "name": tag,
                    "gauge": {
                        "dataPoints": [
                            {
                                "timeUnixNano": str(time.time_ns()),
                                "asDouble": fval,
                                "attributes": [
                                    _otlp_attr("run_id", self._run_id),
                                    _otlp_attr("step", resolved_step),
                                    _otlp_attr("tag", tag),
                                ],
                            }
                        ]
                    },
                }
            )

    def log_image(self, tag: str, image: Any, step: int | None = None) -> None:
        shape = getattr(image, "shape", None)
        desc = f"image(shape={tuple(shape)})" if shape is not None else "image"
        self._append_log(
            tag,
            desc,
            step=step,
            extra_attrs=[_otlp_attr("artifact.tag", tag), _otlp_attr("event.kind", "image")],
        )

    def log_histogram(self, tag: str, edges: Any, counts: Any, step: int | None = None) -> None:
        if not self._active:
            return
        with self._lock:
            try:
                bounds = [float(x) for x in edges]
                bcounts_f = [float(c) for c in counts]
            except (TypeError, ValueError):
                self._rejected_non_finite += 1
                return
            if not all(math.isfinite(x) for x in bounds) or not all(
                math.isfinite(c) and c >= 0.0 for c in bcounts_f
            ):
                self._rejected_non_finite += 1
                return
            bcounts = [int(c) for c in bcounts_f]
            resolved_step = self._resolve_step(step)
            self._metrics.append(
                {
                    "name": tag,
                    "histogram": {
                        "aggregationTemporality": 2,
                        "dataPoints": [
                            {
                                "timeUnixNano": str(time.time_ns()),
                                "count": str(sum(bcounts)),
                                "bucketCounts": [str(c) for c in bcounts],
                                "explicitBounds": bounds,
                                "attributes": [
                                    _otlp_attr("run_id", self._run_id),
                                    _otlp_attr("step", resolved_step),
                                    _otlp_attr("tag", tag),
                                ],
                            }
                        ],
                    },
                }
            )

    def log_text(self, tag: str, text: str, step: int | None = None) -> None:
        self._append_log(tag, str(text), step=step, extra_attrs=[_otlp_attr("event.kind", "text")])

    def log_comparison(
        self,
        tag: str,
        image_a: Any,
        image_b: Any,
        label_a: str = "A",
        label_b: str = "B",
        diff_image: Any | None = None,
        metrics: dict[str, float] | None = None,
        thresholds: dict[str, float] | None = None,
        passed: bool | None = None,
        step: int | None = None,
    ) -> None:
        _ = (image_a, image_b, diff_image, thresholds)
        if not self._active:
            return
        if metrics:
            for k, v in sorted(metrics.items()):
                self.log_scalar(f"{tag}/{k}", v, step=step)
        extras: list[dict[str, Any]] = [
            _otlp_attr("event.kind", "comparison"),
            _otlp_attr("comparison.label_a", label_a),
            _otlp_attr("comparison.label_b", label_b),
        ]
        if passed is not None:
            extras.append(_otlp_attr("comparison.passed", bool(passed)))
        self._append_log(tag, f"{label_a} vs {label_b}", step=step, extra_attrs=extras)

    def log_table(
        self,
        tag: str,
        columns: list[dict[str, str]],
        rows: list[list[Any]],
        step: int | None = None,
    ) -> None:
        self._append_log(
            tag,
            json.dumps({"columns": columns, "rows": rows}, default=str),
            step=step,
            extra_attrs=[_otlp_attr("event.kind", "table"), _otlp_attr("table.rows", len(rows))],
        )

    def log_artifact(
        self,
        tag: str,
        metadata: dict[str, Any],
        blob: bytes,
        step: int | None = None,
    ) -> None:
        uri = str(
            metadata.get("artifact.uri")
            or metadata.get("resource_uri")
            or metadata.get("uri")
            or metadata.get("path")
            or f"memory://synapse/{tag}"
        )
        extras: list[dict[str, Any]] = [
            _otlp_attr("artifact.tag", tag),
            _otlp_attr("artifact.uri", uri),
            _otlp_attr("resource_uri", uri),
            _otlp_attr("dervgen.resource_uri", uri),
            _otlp_attr("artifact.size_bytes", len(blob)),
        ]
        for k, v in sorted(metadata.items()):
            if k not in {"tag", "artifact.tag", "artifact.uri", "resource_uri"}:
                extras.append(_otlp_attr(f"artifact.meta.{k}", str(v)))
        self._append_log(tag, uri, step=step, extra_attrs=extras)

    def log_series_group(
        self, tag: str, series: list[dict[str, Any]], step: int | None = None
    ) -> None:
        self._append_log(
            tag,
            json.dumps(series, default=str),
            step=step,
            extra_attrs=[_otlp_attr("event.kind", "series_group")],
        )

    def log_config(self, tag: str, kv: dict[str, str], step: int | None = None) -> None:
        self._append_log(
            tag,
            json.dumps(kv, sort_keys=True),
            step=step,
            extra_attrs=[_otlp_attr("event.kind", "config")],
        )

    def begin_stage(self, name: str, **params: str) -> OtlpJsonlStage:
        return OtlpJsonlStage(self, name, self._root_span_id, params)

    def flush(self) -> None:
        with self._lock:
            if self._output_file is None:
                return
            res_attrs = [
                _otlp_attr("service.name", self._engine),
                _otlp_attr("run_id", self._run_id),
                _otlp_attr("dervgen.run_id", self._run_id),
                _otlp_attr("dervgen.run_name", self._run_name),
                _otlp_attr("dervgen.telemetry.protocol", "rfc-0170-otlp-jsonl"),
                _otlp_attr("dervgen.rejected_non_finite_points", self._rejected_non_finite),
            ]
            for k, v in sorted(self._config.items()):
                if k != "run_id":
                    res_attrs.append(_otlp_attr(f"dervgen.config.{k}", v))
            resource = {"attributes": res_attrs}
            scope = {"name": "synapse.observability", "version": "1.0.0"}
            envelopes: list[dict[str, Any]] = []
            if self._metrics:
                envelopes.append(
                    {
                        "resourceMetrics": [
                            {
                                "resource": resource,
                                "scopeMetrics": [{"scope": scope, "metrics": list(self._metrics)}],
                            }
                        ]
                    }
                )
            if self._spans:
                envelopes.append(
                    {
                        "resourceSpans": [
                            {
                                "resource": resource,
                                "scopeSpans": [{"scope": scope, "spans": list(self._spans)}],
                            }
                        ]
                    }
                )
            if self._logs:
                envelopes.append(
                    {
                        "resourceLogs": [
                            {
                                "resource": resource,
                                "scopeLogs": [{"scope": scope, "logRecords": list(self._logs)}],
                            }
                        ]
                    }
                )
            self._output_file.parent.mkdir(parents=True, exist_ok=True)
            with self._output_file.open("w", encoding="utf-8") as fh:
                for env in envelopes:
                    fh.write(json.dumps(env, separators=(",", ":"), allow_nan=False))
                    fh.write("\n")
