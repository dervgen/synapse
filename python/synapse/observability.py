"""Structured observability layer with zero-dependency RFC 0170 OTLP JSONL support.

Provides thread-safe, lazy, fail-safe telemetry via either:
- Zero-dependency RFC 0170 ``.otlp.jsonl`` (``OtlpJsonlProbe``) when ``log_dir``
  ends with ``.otlp.jsonl``/``.jsonl``, ``telemetry_format="otlp"``, or
  ``SYNAPSE_TELEMETRY_FORMAT=otlp`` is set (no ``aether-traceboard`` required).
- Legacy ``aether-traceboard`` ``.tbevt`` Probe SDK when installed and legacy
  directory mode is used.
"""

from __future__ import annotations

import contextlib
import inspect
import logging
import math
import os
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from synapse.telemetry import OtlpJsonlProbe, OtlpJsonlStage

__all__ = [
    "OtlpJsonlProbe",
    "OtlpJsonlStage",
    "ProbeProtocol",
    "StageProtocol",
    "bound_image_u8",
    "get_probe",
    "init_traceboard",
    "safe_log_artifact",
    "safe_log_comparison",
    "safe_log_histogram",
    "safe_log_image",
    "safe_log_scalar",
    "safe_log_table",
    "safe_log_text",
    "shutdown_traceboard",
    "traceboard_stage",
]

if TYPE_CHECKING:
    from collections.abc import Iterator

logger = logging.getLogger(__name__)


@runtime_checkable
class StageProtocol(Protocol):
    """Typed contract for a Traceboard execution stage context."""

    def log_metric(self, key: str, value: float) -> None: ...

    def set_pass(self) -> None: ...

    def set_fail(self, reason: str | None = None) -> None: ...

    def set_skip(self, reason: str | None = None) -> None: ...

    def __enter__(self) -> StageProtocol: ...

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool | None: ...


@runtime_checkable
class ProbeProtocol(Protocol):
    """Typed contract for an ``aether_traceboard.Probe`` instance."""

    @property
    def active(self) -> bool: ...

    @property
    def step(self) -> int: ...

    def activate(self) -> None: ...

    def deactivate(self) -> None: ...

    def set_step(self, step: int) -> None: ...

    def increment_step(self, delta: int = 1) -> int: ...

    def add_collector(self, collector: Any) -> None: ...

    def remove_collector(self, collector: Any) -> bool: ...

    def remove_all_collectors(self) -> None: ...

    def begin_run(
        self,
        run_name: str,
        engine: str = "unknown",
        *,
        auto_activate: bool = True,
        **config: str,
    ) -> None: ...

    def end_run(self, status: str = "finished") -> None: ...

    def log_scalar(self, tag: str, value: float, step: int | None = None) -> None: ...

    def log_image(self, tag: str, image: Any, step: int | None = None) -> None: ...

    def log_histogram(self, tag: str, edges: Any, counts: Any, step: int | None = None) -> None: ...

    def log_text(self, tag: str, text: str, step: int | None = None) -> None: ...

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
    ) -> None: ...

    def log_table(
        self,
        tag: str,
        columns: list[dict[str, str]],
        rows: list[list[Any]],
        step: int | None = None,
    ) -> None: ...

    def log_artifact(
        self,
        tag: str,
        metadata: dict[str, Any],
        blob: bytes,
        step: int | None = None,
    ) -> None: ...

    def log_series_group(
        self, tag: str, series: list[dict[str, Any]], step: int | None = None
    ) -> None: ...

    def log_config(self, tag: str, kv: dict[str, str], step: int | None = None) -> None: ...

    def begin_stage(self, name: str, **params: str) -> StageProtocol: ...

    def flush(self) -> None: ...


# Module-level state guarded by _state_lock
_state_lock = threading.RLock()
_probe: ProbeProtocol | None = None
_initialized: bool = False
_OTLP_FORMATS = frozenset({"otlp", "otlp_jsonl", "jsonl"})
_LEGACY_FORMATS = frozenset({"", "auto", "tbevt", "traceboard"})


def _try_import_probe() -> type[Any] | None:
    """Lazily import Probe class, returning None if unavailable."""
    try:
        from aether.traceboard import Probe

        probe_cls: type[Any] = Probe
        return probe_cls
    except ImportError:
        return None


def _accepts_kwarg(fn: Any, name: str) -> bool:
    """Return True if *fn* explicitly declares keyword parameter *name*."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    return param is not None and param.kind in (
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
        inspect.Parameter.KEYWORD_ONLY,
    )


def get_probe() -> ProbeProtocol | None:
    """Get the global Traceboard probe instance.

    Returns ``None`` if ``aether-traceboard`` is not installed or
    ``init_traceboard()`` has not been called.
    """
    with _state_lock:
        return _probe


def init_traceboard(
    log_dir: str | Path,
    run_name: str,
    *,
    engine: str = "synapse",
    auto_activate: bool = True,
    trace_id: str | None = None,
    telemetry_format: str | None = None,
    **config: str,
) -> ProbeProtocol | None:
    """Initialize observability with zero-dep RFC 0170 OTLP JSONL or legacy ``FileCollector``.

    Selects the zero-dependency ``OtlpJsonlProbe`` when *log_dir* ends with
    ``.otlp.jsonl`` / ``.jsonl``, *telemetry_format* is ``"otlp"``, or
    ``SYNAPSE_TELEMETRY_FORMAT=otlp`` is set in the environment.
    """
    global _probe, _initialized
    with _state_lock:
        if _initialized:
            logger.warning("Traceboard already initialized; ignoring re-init")
            return _probe

        raw_fmt = (
            (
                telemetry_format
                if telemetry_format is not None
                else os.environ.get("SYNAPSE_TELEMETRY_FORMAT", "")
            )
            .strip()
            .lower()
        )
        target_path = Path(log_dir)
        if raw_fmt not in _OTLP_FORMATS and raw_fmt not in _LEGACY_FORMATS:
            logger.warning("Unsupported telemetry_format=%r; disabling observability", raw_fmt)
            _probe = None
            _initialized = True
            return None

        use_otlp = raw_fmt in _OTLP_FORMATS or target_path.name.endswith((".otlp.jsonl", ".jsonl"))
        if use_otlp:
            try:
                otlp_probe = OtlpJsonlProbe(target_path)
                otlp_kwargs: dict[str, str] = dict(config)
                if trace_id is not None:
                    otlp_kwargs.setdefault("trace_id", trace_id)
                otlp_probe.begin_run(
                    run_name,
                    engine=engine,
                    auto_activate=auto_activate,
                    **otlp_kwargs,
                )
                _probe = otlp_probe
                _initialized = True
                logger.info(
                    "OTLP JSONL observability initialized: run=%r output=%s",
                    run_name,
                    otlp_probe.output_path,
                )
                return _probe
            except Exception:
                logger.warning("Failed to initialize OTLP JSONL observability", exc_info=True)
                _probe = None
                _initialized = True
                return None

        probe_cls = _try_import_probe()
        if probe_cls is None:
            logger.info(
                "aether-traceboard not installed; legacy .tbevt observability disabled. "
                "Pass a .otlp.jsonl path or set SYNAPSE_TELEMETRY_FORMAT=otlp for "
                "zero-dependency RFC 0170 OTLP JSONL telemetry."
            )
            _probe = None
            _initialized = True
            return None

        local_probe: Any = None
        collector: Any = None
        try:
            from aether.traceboard import FileCollector

            local_probe = probe_cls()
            collector = FileCollector(Path(log_dir))
            local_probe.add_collector(collector)
            if auto_activate:
                local_probe.activate()

            begin_kwargs: dict[str, Any] = {"engine": engine, **config}
            if trace_id is not None:
                begin_kwargs.setdefault("trace_id", trace_id)
            if _accepts_kwarg(local_probe.begin_run, "auto_activate"):
                begin_kwargs["auto_activate"] = auto_activate
            local_probe.begin_run(run_name, **begin_kwargs)

            _probe = local_probe
            _initialized = True
            logger.info("Traceboard initialized: run=%r log_dir=%s", run_name, log_dir)
            return _probe
        except Exception:
            logger.warning("Failed to initialize Traceboard", exc_info=True)
            if collector is not None:
                with contextlib.suppress(Exception):
                    collector.on_run_close()
            _probe = None
            _initialized = True
            return None


def shutdown_traceboard(*, status: str = "finished") -> None:
    """End the current run with *status* and reset module state."""
    global _probe, _initialized
    with _state_lock:
        probe = _probe
        _probe = None
        _initialized = False

    if probe is not None:
        try:
            if _accepts_kwarg(probe.end_run, "status"):
                probe.end_run(status=status)
            else:
                probe.end_run()
        except Exception:
            logger.warning("Error during Traceboard shutdown", exc_info=True)


@contextlib.contextmanager
def traceboard_stage(name: str, **params: str) -> Iterator[StageProtocol | None]:
    """Fail-safe context manager for a Traceboard stage.

    Yields ``None`` if Traceboard is inactive or initialization fails.
    """
    p = get_probe()
    if p is None or not p.active:
        yield None
        return

    try:
        stage_cm = p.begin_stage(name, **params)
        entered = stage_cm.__enter__()
    except Exception:
        logger.warning("Failed to begin Traceboard stage %r", name, exc_info=True)
        yield None
        return

    exc_info: tuple[Any, Any, Any] = (None, None, None)
    try:
        yield entered
    except BaseException as exc:
        exc_info = (type(exc), exc, exc.__traceback__)
        raise
    finally:
        try:
            stage_cm.__exit__(*exc_info)
        except Exception:
            logger.warning("Failed to exit Traceboard stage %r", name, exc_info=True)


def safe_log_scalar(tag: str, value: float, *, step: int | None = None) -> None:
    """Fail-safe scalar logger that ignores inactive probes and non-finite floats."""
    probe = get_probe()
    if probe is None or not probe.active:
        return
    try:
        fval = float(value)
        if not math.isfinite(fval):
            return
        probe.log_scalar(tag, fval, step=step)
    except Exception:
        logger.debug("Traceboard safe_log_scalar(%r) failed", tag, exc_info=True)


def safe_log_text(tag: str, text: str, *, step: int | None = None) -> None:
    """Fail-safe text logger."""
    probe = get_probe()
    if probe is None or not probe.active:
        return
    try:
        probe.log_text(tag, str(text), step=step)
    except Exception:
        logger.debug("Traceboard safe_log_text(%r) failed", tag, exc_info=True)


def safe_log_table(
    tag: str,
    columns: list[dict[str, str]],
    rows: list[list[Any]],
    *,
    step: int | None = None,
) -> None:
    """Fail-safe table logger coercing cells to strings."""
    probe = get_probe()
    if probe is None or not probe.active:
        return
    try:
        str_rows = [[str(cell) for cell in row] for row in rows]
        probe.log_table(tag, columns, str_rows, step=step)
    except Exception:
        logger.debug("Traceboard safe_log_table(%r) failed", tag, exc_info=True)


def safe_log_artifact(
    tag: str,
    metadata: dict[str, Any],
    blob: bytes,
    *,
    step: int | None = None,
) -> None:
    """Fail-safe artifact logger."""
    probe = get_probe()
    if probe is None or not probe.active:
        return
    try:
        meta = dict(metadata)
        meta.setdefault("size_bytes", len(blob))
        probe.log_artifact(tag, meta, blob, step=step)
    except Exception:
        logger.debug("Traceboard safe_log_artifact(%r) failed", tag, exc_info=True)


def bound_image_u8(
    image: Any,
    *,
    max_dim: int = 512,
    is_linear: bool = False,
) -> Any:
    """Convert an array to bounded-resolution ``uint8`` RGB/grayscale for telemetry."""
    import numpy as np

    arr = np.asarray(image)
    if arr.ndim == 2:
        h, w = arr.shape
    elif arr.ndim == 3:
        h, w = arr.shape[:2]
    else:
        raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")

    if max_dim > 0 and max(h, w) > max_dim:
        stride = (max(h, w) + max_dim - 1) // max_dim
        arr = arr[::stride, ::stride]

    if arr.dtype == np.uint8:
        return np.ascontiguousarray(arr)

    arr_f = np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=0.0)
    clamped = np.clip(arr_f, 0.0, 1.0)
    if is_linear:
        # Exact IEC 61966-2-1 OETF (inlined in Tier-0 to avoid Tier-0 -> Tier-1 style cycle)
        clamped = np.where(
            clamped <= 0.0031308,
            clamped * 12.92,
            1.055 * np.power(np.maximum(clamped, 0.0031308), 1.0 / 2.4) - 0.055,
        )
        clamped = np.clip(clamped, 0.0, 1.0)
    return np.ascontiguousarray(np.round(clamped * 255.0).astype(np.uint8))


def safe_log_image(
    tag: str,
    image: Any,
    *,
    max_dim: int | None = 512,
    is_linear: bool = False,
    step: int | None = None,
) -> None:
    """Fail-safe bounded-resolution uint8 image logger."""
    probe = get_probe()
    if probe is None or not probe.active:
        return
    try:
        payload_img = (
            bound_image_u8(image, max_dim=max_dim, is_linear=is_linear)
            if max_dim is not None
            else image
        )
        probe.log_image(tag, payload_img, step=step)
    except Exception:
        logger.debug("Traceboard safe_log_image(%r) failed", tag, exc_info=True)


def safe_log_histogram(
    tag: str,
    edges: Any,
    counts: Any,
    *,
    step: int | None = None,
) -> None:
    """Fail-safe histogram logger converting inputs to float64 arrays."""
    probe = get_probe()
    if probe is None or not probe.active:
        return
    try:
        import numpy as np

        edges_arr = np.asarray(edges, dtype=np.float64)
        counts_arr = np.asarray(counts, dtype=np.float64)
        probe.log_histogram(tag, edges_arr, counts_arr, step=step)
    except Exception:
        logger.debug("Traceboard safe_log_histogram(%r) failed", tag, exc_info=True)


def safe_log_comparison(
    tag: str,
    image_a: Any,
    image_b: Any,
    *,
    label_a: str = "A",
    label_b: str = "B",
    diff_image: Any | None = None,
    metrics: dict[str, float] | None = None,
    thresholds: dict[str, float] | None = None,
    passed: bool | None = None,
    step: int | None = None,
) -> None:
    """Fail-safe comparison image/metrics logger."""
    probe = get_probe()
    if probe is None or not probe.active:
        return
    try:
        probe.log_comparison(
            tag,
            image_a,
            image_b,
            label_a=label_a,
            label_b=label_b,
            diff_image=diff_image,
            metrics=metrics,
            thresholds=thresholds,
            passed=passed,
            step=step,
        )
    except Exception:
        logger.debug("Traceboard safe_log_comparison(%r) failed", tag, exc_info=True)
