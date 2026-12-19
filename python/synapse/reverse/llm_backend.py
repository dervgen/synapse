"""Pure-stdlib pluggable multi-model LLM backend for RFC 0104 extraction and reconstruction."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from synapse.bridge.http_security import read_bounded_response, safe_urlopen

from .outline_contracts import extract_concept_candidates


class BackendError(RuntimeError):
    """Base error raised by RFC 0104 LLM backends."""


class BackendConfigError(BackendError):
    """Raised when backend configuration or secret indirection is invalid."""


class BackendRateLimitError(BackendError):
    """Raised on retryable rate-limit or transient transport/server failures."""


class BackendResponseError(BackendError):
    """Raised when a backend returns malformed, empty, or non-JSON content."""


_SECRET_PREFIXES = ("sk-", "sk_", "AIza", "ghp_", "gho_", "xoxb-", "Bearer ")
_RETRYABLE_HTTP_CODES = frozenset({408, 429, 500, 502, 503, 504})
_DEFAULT_ENDPOINTS: dict[str, str] = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "deepseek": "https://api.deepseek.com/v1/chat/completions",
    "foundry": "http://127.0.0.1:8000/v1/chat/completions",
    "vllm": "http://127.0.0.1:8000/v1/chat/completions",
    "openai_compatible": "https://api.openai.com/v1/chat/completions",
    "gemini": "https://generativelanguage.googleapis.com",
}


def _looks_like_raw_secret(value: str) -> bool:
    stripped = value.strip()
    if not stripped or len(stripped) > 64:
        return True
    if any(ch.isspace() or ch in "=:/\\" for ch in stripped):
        return True
    if any(stripped.startswith(prefix) for prefix in _SECRET_PREFIXES):
        return True
    return not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stripped)


def _redact_secrets(text: str, secrets_to_mask: tuple[str, ...] = ()) -> str:
    redacted = str(text)
    redacted = re.sub(r"(?i)(Bearer\s+)[A-Za-z0-9._\-+/=]+", r"\1***", redacted)
    redacted = re.sub(r"(sk-[A-Za-z0-9]{6,}|AIza[A-Za-z0-9_\-]{6,})", "***", redacted)
    for sec in secrets_to_mask:
        if sec and len(sec) >= 4:
            redacted = redacted.replace(sec, "***")
    return redacted


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a pluggable LLM backend. Secrets use env var names only."""

    provider: str
    model: str = "default"
    api_key_env: str | None = None
    base_url: str | None = None
    timeout_s: float = 90.0
    max_retries: int = 3
    backoff_base_s: float = 1.0
    temperature: float = 0.2
    max_tokens: int = 4096
    cli_bin: str | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.provider or not str(self.provider).strip():
            raise BackendConfigError("ModelConfig.provider must be non-empty.")
        if self.api_key_env is not None and _looks_like_raw_secret(str(self.api_key_env)):
            raise BackendConfigError(
                "ModelConfig.api_key_env must be an environment variable name (e.g. OPENAI_API_KEY), "
                "never a raw API key literal."
            )
        if self.timeout_s <= 0:
            raise BackendConfigError("ModelConfig.timeout_s must be positive.")
        if self.max_retries < 0:
            raise BackendConfigError("ModelConfig.max_retries must be >= 0.")

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize public config fields with zero secret values."""
        return {
            "provider": self.provider,
            "model": self.model,
            "api_key_env": self.api_key_env,
            "base_url": self.base_url,
            "timeout_s": self.timeout_s,
            "max_retries": self.max_retries,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Extract the first valid JSON object from LLM text (handling code fences and preambles)."""
    if not raw_text or not raw_text.strip():
        raise BackendResponseError("Empty response when expecting JSON object.")
    text = raw_text.strip()
    if text.lstrip().lower().startswith(("<!doctype", "<html")):
        raise BackendResponseError("Received HTML response instead of JSON.")

    # Direct parse first.
    try:
        direct = json.loads(text)
        if isinstance(direct, dict):
            return direct
    except json.JSONDecodeError:
        pass

    # Strip fenced markdown blocks if present.
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fence_match:
        inner = fence_match.group(1).strip()
        try:
            parsed = json.loads(inner)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            text = inner

    # Balanced top-level brace scanner (string-literal aware).
    start_idx = text.find("{")
    while start_idx != -1:
        depth = 0
        in_str = False
        escaped = False
        for i in range(start_idx, len(text)):
            ch = text[i]
            if in_str:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidate = text[start_idx : i + 1]
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, dict):
                            return parsed
                    except json.JSONDecodeError:
                        # Handle simple trailing commas cleanly.
                        cleaned = re.sub(r",\s*([}\]])", r"\1", candidate)
                        try:
                            parsed = json.loads(cleaned)
                            if isinstance(parsed, dict):
                                return parsed
                        except json.JSONDecodeError:
                            break
                    break
        start_idx = text.find("{", start_idx + 1)

    raise BackendResponseError(f"Could not extract valid JSON object from response: {text[:240]!r}")


class ExtractorBackend(ABC):
    """Abstract base interface for all pluggable full-book LLM backends."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.config = config
        self._sleep_fn = sleep_fn
        self.stats: dict[str, int] = {
            "calls": 0,
            "retries": 0,
            "failures": 0,
            "prompt_chars": 0,
            "completion_chars": 0,
        }

    @property
    def provider_family(self) -> str:
        prov = self.config.provider.lower().strip()
        if prov in ("openai", "deepseek", "foundry", "vllm", "openai_compatible"):
            if "deepseek" in prov or "deepseek" in self.config.model.lower():
                return "deepseek"
            return "openai"
        if "gemini" in prov or "gemini" in self.config.model.lower():
            return "gemini"
        if "claude" in prov or "anthropic" in prov:
            return "claude"
        if "codex" in prov:
            return "codex"
        return prov

    @property
    def model_name(self) -> str:
        return self.config.model

    def _resolve_secret(self, *, required: bool) -> str | None:
        env_name = self.config.api_key_env
        if not env_name:
            if required:
                raise BackendConfigError(
                    f"Provider {self.config.provider!r} requires api_key_env to be configured."
                )
            return None
        val = os.environ.get(env_name, "").strip()
        if not val and required:
            raise BackendConfigError(
                f"Environment variable {env_name!r} is missing or empty for provider {self.config.provider!r}."
            )
        return val or None

    @abstractmethod
    def _call_text(self, *, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        """Execute a single unretried call returning raw model text."""

    def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        json_mode: bool = False,
    ) -> str:
        """Invoke backend with exponential backoff retry on transient errors."""
        last_exc: Exception | None = None
        max_attempts = max(1, 1 + int(self.config.max_retries))
        for attempt in range(max_attempts):
            self.stats["calls"] += 1
            self.stats["prompt_chars"] += len(system_prompt) + len(user_prompt)
            try:
                out = self._call_text(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    json_mode=json_mode,
                )
                self.stats["completion_chars"] += len(out)
                return out
            except (BackendRateLimitError, TimeoutError, urllib.error.URLError) as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    self.stats["failures"] += 1
                    break
                self.stats["retries"] += 1
                delay = float(self.config.backoff_base_s) * (2**attempt)
                self._sleep_fn(delay)
            except BackendConfigError:
                self.stats["failures"] += 1
                raise
            except BackendError as exc:
                self.stats["failures"] += 1
                last_exc = exc
                raise

        raise BackendRateLimitError(
            f"Backend {self.config.provider}/{self.config.model} exhausted retries: "
            f"{_redact_secrets(str(last_exc))}"
        ) from last_exc

    def generate_json(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> dict[str, Any]:
        """Invoke backend expecting a JSON object, performing one automatic repair retry on bad JSON."""
        raw = self.generate_text(
            system_prompt=system_prompt, user_prompt=user_prompt, json_mode=True
        )
        try:
            return extract_json_object(raw)
        except BackendResponseError as first_err:
            repair_prompt = (
                "Your previous response was not a valid JSON object. "
                "Output ONLY a valid JSON object matching the instructions with zero surrounding prose.\n\n"
                f"Previous output snippet:\n{raw[:1200]}"
            )
            repaired = self.generate_text(
                system_prompt=system_prompt,
                user_prompt=repair_prompt,
                json_mode=True,
            )
            try:
                return extract_json_object(repaired)
            except BackendResponseError as second_err:
                raise BackendResponseError(
                    f"JSON repair retry failed after invalid response: {first_err}; retry={second_err}"
                ) from second_err


class OpenAICompatibleBackend(ExtractorBackend):
    """Pure-stdlib HTTP backend for OpenAI, DeepSeek, and Foundry/vLLM Chat Completions."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        urlopen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config, sleep_fn=sleep_fn)
        self._urlopen_fn = urlopen_fn

    def _endpoint_url(self) -> str:
        prov = self.config.provider.lower().strip()
        base = (
            self.config.base_url or _DEFAULT_ENDPOINTS.get(prov) or _DEFAULT_ENDPOINTS["openai"]
        ).strip()
        if base.endswith("/chat/completions"):
            return base
        if base.endswith("/v1") or base.endswith("/v1/"):
            return base.rstrip("/") + "/chat/completions"
        return base.rstrip("/") + "/v1/chat/completions"

    def _post_chat(
        self,
        payload: dict[str, Any],
        api_key: str | None,
        *,
        allow_loopback: bool = False,
    ) -> str:
        url = self._endpoint_url()
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        for k, v in (self.config.extra_options.get("headers") or {}).items():
            headers[str(k)] = str(v)

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        secrets = (api_key,) if api_key else ()
        timeout_s = float(self.config.timeout_s)
        try:
            opener_ctx = (
                self._urlopen_fn(req, timeout=timeout_s)
                if self._urlopen_fn is not None
                else safe_urlopen(req, timeout=timeout_s, allow_loopback=allow_loopback)
            )
            with opener_ctx as resp:
                raw_bytes = (
                    read_bounded_response(resp, max_bytes=32 * 1024 * 1024)
                    if self._urlopen_fn is None
                    else resp.read()
                )
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = exc.read().decode("utf-8", errors="replace")
            clean_msg = _redact_secrets(f"HTTP {exc.code}: {err_body[:400]}", secrets)
            if exc.code in _RETRYABLE_HTTP_CODES:
                raise BackendRateLimitError(clean_msg) from exc
            raise BackendResponseError(clean_msg) from exc
        except urllib.error.URLError as exc:
            raise BackendRateLimitError(_redact_secrets(str(exc), secrets)) from exc

        try:
            data = json.loads(raw_bytes.decode("utf-8"))
        except Exception as exc:
            raise BackendResponseError(f"Non-JSON HTTP envelope from {url}: {exc}") from exc

        choices = data.get("choices") or []
        if not choices:
            raise BackendResponseError(f"No choices returned by OpenAI-compatible endpoint: {data}")
        msg = choices[0].get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(
                str(part.get("text", "")) for part in content if isinstance(part, dict)
            )
        return str(content or "")

    def _call_text(self, *, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        prov = self.config.provider.lower().strip()
        is_local = prov in ("foundry", "vllm") or (
            self.config.base_url
            and ("127.0.0.1" in self.config.base_url or "localhost" in self.config.base_url)
        )
        api_key = self._resolve_secret(
            required=not is_local
            and bool(self.config.api_key_env or prov in ("openai", "deepseek"))
        )
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        payload: dict[str, Any] = {
            "model": self.config.model,
            "messages": messages,
            "temperature": float(self.config.temperature),
            "max_tokens": int(self.config.max_tokens),
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            return self._post_chat(payload, api_key, allow_loopback=bool(is_local))
        except BackendResponseError as exc:
            # Some local vLLM/Foundry builds reject response_format with HTTP 400.
            if json_mode and "HTTP 400" in str(exc) and "response_format" in payload:
                payload_no_fmt = dict(payload)
                payload_no_fmt.pop("response_format", None)
                return self._post_chat(payload_no_fmt, api_key, allow_loopback=bool(is_local))
            raise


class GeminiHttpBackend(ExtractorBackend):
    """Pure-stdlib HTTP backend for Google Gemini generateContent REST API."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        urlopen_fn: Callable[..., Any] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config, sleep_fn=sleep_fn)
        self._urlopen_fn = urlopen_fn

    def _endpoint_url(self) -> str:
        base = (self.config.base_url or _DEFAULT_ENDPOINTS["gemini"]).rstrip("/")
        model = self.config.model
        if ":generateContent" in base:
            return base
        return f"{base}/v1beta/models/{model}:generateContent"

    def _call_text(self, *, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        api_key = self._resolve_secret(required=True) or ""
        url = self._endpoint_url()
        gen_cfg: dict[str, Any] = {
            "temperature": float(self.config.temperature),
            "maxOutputTokens": int(self.config.max_tokens),
        }
        if json_mode:
            gen_cfg["responseMimeType"] = "application/json"

        payload: dict[str, Any] = {
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": gen_cfg,
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}

        req = urllib.request.Request(
            url,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
            method="POST",
        )
        timeout_s = float(self.config.timeout_s)
        try:
            opener_ctx = (
                self._urlopen_fn(req, timeout=timeout_s)
                if self._urlopen_fn is not None
                else safe_urlopen(req, timeout=timeout_s, allow_loopback=False)
            )
            with opener_ctx as resp:
                raw_bytes = (
                    read_bounded_response(resp, max_bytes=32 * 1024 * 1024)
                    if self._urlopen_fn is None
                    else resp.read()
                )
        except urllib.error.HTTPError as exc:
            err_body = ""
            with contextlib.suppress(Exception):
                err_body = exc.read().decode("utf-8", errors="replace")
            clean = _redact_secrets(f"HTTP {exc.code}: {err_body[:400]}", (api_key,))
            if exc.code in _RETRYABLE_HTTP_CODES:
                raise BackendRateLimitError(clean) from exc
            raise BackendResponseError(clean) from exc
        except urllib.error.URLError as exc:
            raise BackendRateLimitError(_redact_secrets(str(exc), (api_key,))) from exc

        data = json.loads(raw_bytes.decode("utf-8"))
        cands = data.get("candidates") or []
        if not cands:
            raise BackendResponseError(f"Gemini response has no candidates: {data}")
        parts = (cands[0].get("content") or {}).get("parts") or []
        text_out = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
        if not text_out:
            raise BackendResponseError(f"Gemini candidate missing text parts: {data}")
        return text_out


def _summarize_cli_error(raw: str, max_len: int = 480) -> str:
    """Keep both head banner context and trailing ERROR line when truncating CLI stderr."""
    text = str(raw or "").strip()
    if len(text) <= max_len:
        return text
    head_len = min(140, max_len // 3)
    tail_len = max_len - head_len - 5
    return f"{text[:head_len]}\n...\n{text[-tail_len:]}"


class AgentCliBackend(ExtractorBackend):
    """Pure-stdlib headless subprocess backend invoking local `claude` or `codex` CLI."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        run_fn: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
        which_fn: Callable[[str], str | None] = shutil.which,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config, sleep_fn=sleep_fn)
        self._run_fn = run_fn
        self._which_fn = which_fn

    def _resolve_cli(self) -> tuple[str, str]:
        prov = self.config.provider.lower().strip()
        kind = "codex" if "codex" in prov else "claude"
        bin_name = self.config.cli_bin or kind
        resolved = self._which_fn(bin_name)
        if not resolved:
            raise BackendConfigError(
                f"CLI binary {bin_name!r} not found in PATH for provider {self.config.provider!r}."
            )
        return kind, resolved

    def _call_text(self, *, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        kind, cli_path = self._resolve_cli()
        timeout_s = float(self.config.timeout_s)

        if kind == "claude":
            cmd = [
                cli_path,
                "-p",
                "--bare",
                "--no-session-persistence",
                "--tools",
                "",
                "--output-format",
                "json",
            ]
            if self.config.model and self.config.model not in ("default", "claude"):
                cmd.extend(["--model", self.config.model])
            if system_prompt:
                cmd.extend(["--system-prompt", system_prompt])
            try:
                proc = self._run_fn(
                    cmd,
                    input=user_prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise BackendRateLimitError(f"claude CLI timed out after {timeout_s}s") from exc

            if proc.returncode != 0:
                stderr = _summarize_cli_error(proc.stderr or proc.stdout or "")
                low = stderr.lower()
                if "usage limit" in low or "quota" in low:
                    raise BackendResponseError(
                        f"claude CLI quota/usage limit (rc={proc.returncode}): {stderr}"
                    )
                if "rate" in low or "429" in stderr or "timeout" in low:
                    raise BackendRateLimitError(
                        f"claude CLI transient error (rc={proc.returncode}): {stderr}"
                    )
                raise BackendResponseError(f"claude CLI failed (rc={proc.returncode}): {stderr}")

            stdout = (proc.stdout or "").strip()
            try:
                envelope = json.loads(stdout)
                if isinstance(envelope, dict) and "result" in envelope:
                    return str(envelope["result"])
            except json.JSONDecodeError:
                pass
            return stdout

        # codex exec headless mode with --output-last-message
        combined_prompt = (
            f"{system_prompt}\n\n{user_prompt}".strip() if system_prompt else user_prompt
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            last_msg_path = Path(tmpdir) / "codex_last_message.txt"
            cmd = [
                cli_path,
                "exec",
                "--skip-git-repo-check",
                "--ephemeral",
                "-C",
                tmpdir,
                "-o",
                str(last_msg_path),
            ]
            if self.config.extra_options.get("reasoning_effort"):
                cmd.extend(
                    [
                        "-c",
                        f'model_reasoning_effort="{self.config.extra_options["reasoning_effort"]}"',
                    ]
                )
            if self.config.model and self.config.model not in ("default", "codex"):
                cmd.extend(["-m", self.config.model])
            cmd.append("-")
            try:
                proc = self._run_fn(
                    cmd,
                    input=combined_prompt,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    timeout=timeout_s,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise BackendRateLimitError(f"codex CLI timed out after {timeout_s}s") from exc

            if proc.returncode != 0:
                stderr = _summarize_cli_error(proc.stderr or proc.stdout or "")
                low = stderr.lower()
                if "usage limit" in low or "quota" in low:
                    raise BackendResponseError(
                        f"codex CLI quota/usage limit (rc={proc.returncode}): {stderr}"
                    )
                if "rate" in low or "429" in stderr or "timeout" in low:
                    raise BackendRateLimitError(
                        f"codex CLI transient error (rc={proc.returncode}): {stderr}"
                    )
                raise BackendResponseError(f"codex CLI failed (rc={proc.returncode}): {stderr}")

            if last_msg_path.is_file():
                file_text = last_msg_path.read_text(encoding="utf-8").strip()
                if file_text:
                    return file_text
            return (proc.stdout or "").strip()


class OfflineScaffoldBackend(ExtractorBackend):
    """Deterministic zero-network scaffold backend for offline tests, demos, and custom handlers."""

    def __init__(
        self,
        config: ModelConfig,
        *,
        handler_fn: Callable[[str, str, bool], str] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        super().__init__(config, sleep_fn=sleep_fn)
        self._handler_fn = handler_fn

    def _call_text(self, *, system_prompt: str, user_prompt: str, json_mode: bool) -> str:
        if self._handler_fn is not None:
            return str(self._handler_fn(system_prompt, user_prompt, json_mode))

        if not json_mode:
            if "DRAFT_PROSE:" in user_prompt and "MISSING_ANCHOR:" in user_prompt:
                draft = user_prompt.split("DRAFT_PROSE:", 1)[1].strip()
                missing = re.findall(r"MISSING_ANCHOR:\s*([^=\n]+)=([^\n]*)", user_prompt)
                patch = "；".join(
                    f"{k.strip()}（{v.strip()}）" if v.strip() else k.strip() for k, v in missing
                )
                return f"{draft}\n\n补充纪要：本节核实并明确记录了{patch}。"

            # Prose reconstruction scaffold honoring outline markers and tier budget cleanly.
            def _grab(label: str, default: str = "") -> str:
                m = re.search(rf"^{label}:\s*(.*)$", user_prompt, flags=re.MULTILINE)
                return m.group(1).strip() if m else default

            title = _grab("CHAPTER_TITLE", "第X章")
            goal = _grab("CHAPTER_GOAL")
            conflict = _grab("CORE_CONFLICT")
            turning = _grab("TURNING_POINT")
            hook = _grab("CHAPTER_HOOK")
            plot_sum = _grab("PLOT_SUMMARY")
            anchors = re.findall(r"^ANCHOR:\s*([^=\n]+)=([^\n]*)", user_prompt, flags=re.MULTILINE)
            events = re.findall(r"^EVENT:\s*(.+)$", user_prompt, flags=re.MULTILINE)
            concepts = re.findall(
                r"^CONCEPT:\s*([^:\n]+):\s*(.*)$", user_prompt, flags=re.MULTILINE
            )

            target_len = 1250
            if "TIER: full" in user_prompt:
                target_len = 2450
            elif "TIER: compact" in user_prompt:
                target_len = 560

            paragraphs: list[str] = [f"# {title}"]
            if plot_sum or goal or conflict:
                lead = "。".join(
                    p
                    for p in (
                        plot_sum,
                        f"当前目标在于{goal}" if goal else "",
                        f"核心阻力为{conflict}" if conflict else "",
                    )
                    if p
                )
                paragraphs.append(lead + "。")
            if events:
                ev_text = "。".join(ev.strip() for ev in events)
                paragraphs.append(f"情节推进中，{ev_text}。")
            if anchors:
                anc_text = "；".join(
                    f"{k.strip()}（{v.strip()}）" if v.strip() else k.strip() for k, v in anchors
                )
                paragraphs.append(f"关键线索与事态锚点明确指向：{anc_text}。")
            if concepts:
                c_text = "；".join(
                    f"{t.strip()}——{d.strip()}" if d.strip() else t.strip() for t, d in concepts
                )
                paragraphs.append(f"围绕局势浮现的专有概念包括：{c_text}。")
            if turning or hook:
                end_line = "。".join(
                    p
                    for p in (
                        f"局势转折在于{turning}" if turning else "",
                        f"章末留下悬念：{hook}" if hook else "",
                    )
                    if p
                )
                paragraphs.append(end_line + "。")

            # Expand atmospheric / psychological prose smoothly until tier minimum character band is met.
            elaboration_pool = (
                "四周灯影与风声随时间推移愈发沉凝，人物在压抑气氛中反复权衡既有证词、器物痕迹与彼此言行间的微妙落差，逐一排查巷道阴影与暗门角落里的细微异常，丝毫不敢放过任何违和之处。",
                "对话表面维持着谨慎克制与试探，但每一句问询与停顿背后都暗藏立场博弈；双方既要借机确认关键情报与来历，又必须严守尚未揭开的隐秘底牌与真正动机。",
                "环境里的寒意、潮气与微弱声响交织出紧绷节奏，视线从衣襟徽记延伸至案头卷宗与残存印痕，沉沉雾霭仿佛随时会吞没街角石阶，将前期铺垫的因果链条逐步收紧。",
                "在暂时告一段落的余波之中，主角把当晚核对的专有名词、人物反应、时间差与隐秘线索依次写入随身手记，反复推演各种可能走向，深知更大的暗流正顺着既有脉络缓缓成形。",
                "夜色深处传来的动静仍未平息，远方传来的低沉回响令空气愈发凝重；每一条尚未闭合的伏笔都在提醒局中之人，看似平常的线索交汇往往正是下一轮风波开启的前奏。",
            )
            idx = 0
            while len("".join("".join(paragraphs).split())) < target_len and idx < 60:
                base_tone = elaboration_pool[idx % len(elaboration_pool)]
                if concepts and idx % 2 == 0:
                    c_term = concepts[idx % len(concepts)][0].strip()
                    paragraphs.append(f"关于「{c_term}」的脉络在此时更显沉重：{base_tone}")
                else:
                    paragraphs.append(base_tone)
                idx += 1

            return "\n\n".join(paragraphs)

        # Structured JSON extraction scaffold for offline pipeline verification.
        ch_match = re.search(r"CHAPTER_INDEX:\s*(\d+)", user_prompt)
        ch_num = int(ch_match.group(1)) if ch_match else 1
        title_match = re.search(r"CHAPTER_TITLE:\s*(.+)", user_prompt)
        ch_title = title_match.group(1).strip() if title_match else f"Chapter {ch_num}"
        wm_profiles: list[str] | None = None
        wm_entities: list[dict[str, Any]] = []
        if "WORKING_MEMORY_JSON:\n" in user_prompt and "\n\nREQUIRED_JSON_KEYS:" in user_prompt:
            try:
                wm_raw = user_prompt.split("WORKING_MEMORY_JSON:\n", 1)[1].split(
                    "\n\nREQUIRED_JSON_KEYS:", 1
                )[0]
                wm_obj = json.loads(wm_raw)
                wm_profiles = (wm_obj.get("layer_a_macro_spine") or {}).get(
                    "genre_profiles"
                ) or None
                wm_entities = list(
                    (wm_obj.get("layer_b_sliding_context") or {}).get("active_entities") or []
                )
            except Exception:
                wm_profiles = None
                wm_entities = []

        src_marker = user_prompt.split("SOURCE_TEXT:", 1)[-1]
        cands = extract_concept_candidates(src_marker, genre_profiles=wm_profiles)
        digest = hashlib.sha256(src_marker[:200].encode("utf-8")).hexdigest()[:8]
        first_sentence = next(
            (ln.strip() for ln in src_marker.splitlines() if ln.strip()), ch_title
        )[:100]

        # Lightweight deterministic actor/zone extraction for transliterated (·) cast and sci-fi places.
        known_hits: list[tuple[int, str]] = []
        known_names: set[str] = set()
        for ent in wm_entities:
            cname = str(ent.get("canonical_name") or "").strip()
            if not cname or cname == "主角":
                continue
            known_names.add(cname)
            aliases = [cname] + [
                str(a).strip() for a in (ent.get("personas") or []) if str(a).strip()
            ]
            cnt = sum(src_marker.count(al) for al in dict.fromkeys(aliases) if len(al) >= 2)
            if cnt > 0:
                known_hits.append((cnt, cname))

        new_entities_out: list[dict[str, Any]] = []
        translit_counts: dict[str, int] = {}
        _title_or_verb_tail = re.compile(
            r"(?:上尉|中尉|少尉|中士|上士|大校|上校|少校|准将|将军|元帅|博士|教授|市长|议员|大帝|皇帝|总长|大使|发言者|先生|女士|小姐|阁下|陛下|"
            r"告诉我|告诉|回答|点头|摇摇头|点点头|笑道|问道|说道|喊道|叹道|喃喃|[的是了说问答笑哭叹喊叫作着过一])+$"
        )
        _role_or_clause_head = re.compile(
            r"^(?:全名|名叫|名叫做|外号|绰号|号称|自称|好友|朋友|青年|少年|中年|老年|学生|代表|律师|数学家|心理史学家|历史学家|"
            r"博士|教授|市长|议员|大帝|皇帝|总长|大使|将军|上尉|中士|亲爱的|若非|假如|假使|不是|正是|就是|便是|则有|还是|却是|"
            r"只有|也是|里的|中的|来的|人的|人是|来找|找过|受到|由于|"
            r"[的是了在和与及或也就都把被让从向对给为叫找想做跟问看说请连同那这其我你他她它而自受因])+"
        )
        _name_cjk = r"(?:(?![与和跟同及对向给被把让由的是在说问答笑哭叹喊叫了着过去来看见找拿我你他她它这那又也还将曾正刚已向并亦且于乃为得])[\u4e00-\u9fff])"
        _translit_re = re.compile(rf"((?:[A-Za-z]{{1,2}}·)?{_name_cjk}{{1,5}}·{_name_cjk}{{1,6}})")
        for m in _translit_re.finditer(src_marker):
            raw_n = m.group(1)
            raw_n = _title_or_verb_tail.sub("", raw_n)
            raw_n = _role_or_clause_head.sub("", raw_n)
            raw_n = _title_or_verb_tail.sub("", raw_n)
            if "·" not in raw_n or any(ch in raw_n for ch in "第章节篇卷"):
                continue
            if raw_n.endswith(("号", "星", "区", "市", "界", "报", "集")):
                continue
            parts = [p for p in raw_n.split("·") if p]
            if (
                len(parts) < 2
                or not (1 <= len(parts[0]) <= 4 and 1 <= len(parts[-1]) <= 5)
                or len(raw_n) > 10
            ):
                continue
            # Collapse variant onto an already-known canonical transliterated name when suffix matches cleanly.
            matched_known = next(
                (
                    kn
                    for kn in known_names
                    if "·" in kn and (kn.endswith(raw_n) or raw_n.endswith(kn))
                ),
                None,
            )
            canonical_candidate = matched_known or raw_n
            translit_counts[canonical_candidate] = translit_counts.get(canonical_candidate, 0) + 1

        for cname, cnt in sorted(translit_counts.items(), key=lambda kv: (-kv[1], kv[0])):
            if cnt < 2 and src_marker.count(cname.split("·")[-1]) < 3:
                continue
            if cname not in known_names and len(new_entities_out) < 4:
                eid_hex = hashlib.sha256(cname.encode("utf-8")).hexdigest()[:8]
                eid = f"char_{eid_hex}"
                surname = cname.split("·")[-1]
                personas = [
                    {"persona_id": f"{eid}_full", "display_name": cname, "known_by_default": True}
                ]
                if len(surname) >= 2:
                    personas.append(
                        {
                            "persona_id": f"{eid}_short",
                            "display_name": surname,
                            "known_by_default": True,
                        }
                    )
                new_entities_out.append(
                    {
                        "entity_id": eid,
                        "canonical_name": cname,
                        "kind": "character",
                        "personas": personas,
                    }
                )
                known_names.add(cname)
                known_hits.append((max(cnt, src_marker.count(surname)), cname))

        # Fallback: extract recurring sentence-initial Chinese dialog speakers for domestic genres.
        if len(known_hits) < 3 and len(new_entities_out) < 4:
            cn_speaker_counts: dict[str, int] = {}
            _cn_non_names = frozenset(
                {
                    "不知",
                    "如果",
                    "没有",
                    "不要",
                    "可以",
                    "应该",
                    "所以",
                    "但是",
                    "不过",
                    "然而",
                    "虽然",
                    "只是",
                    "还是",
                    "或者",
                    "因为",
                    "于是",
                    "接着",
                    "随后",
                    "然后",
                    "此时",
                    "此刻",
                    "这时",
                    "那时",
                    "这里",
                    "那里",
                    "大家",
                    "众人",
                    "人们",
                    "旁人",
                    "别人",
                    "自己",
                    "彼此",
                    "互相",
                    "他们",
                    "她们",
                    "它们",
                    "我们",
                    "你们",
                    "这个",
                    "那个",
                    "这些",
                    "那些",
                    "这样",
                    "那样",
                    "这么",
                    "那么",
                    "怎么",
                    "什么",
                    "老人",
                    "老者",
                    "老头",
                    "老妇",
                    "青年",
                    "少年",
                    "少女",
                    "女子",
                    "男子",
                    "小孩",
                    "孩子",
                    "姑娘",
                    "小姐",
                    "公子",
                    "少爷",
                    "老爷",
                    "夫人",
                    "太太",
                    "先生",
                    "女士",
                    "皇帝",
                    "陛下",
                    "太后",
                    "皇后",
                    "皇子",
                    "王爷",
                    "世子",
                    "将军",
                    "大人",
                    "太监",
                    "侍卫",
                    "丫鬟",
                    "下人",
                    "伙计",
                    "掌柜",
                    "老板",
                    "医生",
                    "警察",
                    "老师",
                    "教授",
                    "学生",
                    "记者",
                    "律师",
                    "队长",
                    "长官",
                    "士兵",
                    "战士",
                    "声音",
                    "脸上",
                    "心中",
                    "心里",
                    "眼神",
                    "目光",
                    "眉头",
                    "嘴角",
                    "双手",
                    "身体",
                    "回头",
                    "转身",
                    "起身",
                    "站起",
                    "坐下",
                    "抬头",
                    "低头",
                    "微微",
                    "轻轻",
                    "缓缓",
                    "冷冷",
                    "淡淡",
                    "沉默",
                    "半晌",
                    "片刻",
                    "一声",
                    "那人",
                    "这人",
                    "某人",
                    "来人",
                    "行人",
                    "妇人",
                    "老僧",
                    "白衣人",
                    "黑衣人",
                    "青衣人",
                    "中年人",
                    "年轻人",
                    "老年人",
                    "老爷子",
                    "谢谢",
                    "不用",
                    "不错",
                    "没错",
                    "好吧",
                }
            )
            _cn_bad_chars = frozenset(
                "的了是在和与及或都把被让从向对给为叫找说问答笑叹哭喊摇点皱低高冷苦轻重突忽慢快直还也就才已正将曾要能会敢想看听知觉第不没无有头"
            )
            _cn_speaker_re = re.compile(
                r"(?:^|[。！？\n”」])\s*([\u4e00-\u9fff]{2,3})(?:说道|问道|笑道|叹道|答道|沉声道|轻声道|摇摇头|点点头|冷笑道|淡淡道)"
            )
            concept_terms = {str(c.get("term", "")) for c in cands}
            for sm in _cn_speaker_re.finditer(src_marker):
                cand_name = sm.group(1)
                if (
                    cand_name in _cn_non_names
                    or cand_name in concept_terms
                    or cand_name.endswith(("人", "声", "僧", "师兄", "师弟", "师姐", "师妹"))
                    or any(ch in _cn_bad_chars for ch in cand_name)
                ):
                    continue
                cn_speaker_counts[cand_name] = cn_speaker_counts.get(cand_name, 0) + 1
            for cname, cnt in sorted(cn_speaker_counts.items(), key=lambda kv: (-kv[1], kv[0])):
                if cnt < 2 and src_marker.count(cname) < 2:
                    continue
                if cname not in known_names and len(new_entities_out) < 4:
                    eid_hex = hashlib.sha256(cname.encode("utf-8")).hexdigest()[:8]
                    eid = f"char_{eid_hex}"
                    new_entities_out.append(
                        {
                            "entity_id": eid,
                            "canonical_name": cname,
                            "kind": "character",
                            "personas": [
                                {
                                    "persona_id": f"{eid}_full",
                                    "display_name": cname,
                                    "known_by_default": True,
                                }
                            ],
                        }
                    )
                    known_names.add(cname)
                    known_hits.append((max(cnt, src_marker.count(cname)), cname))

        known_hits.sort(key=lambda it: (-it[0], it[1]))
        ordered_actors = [nm for _c, nm in dict.fromkeys((cnt, nm) for cnt, nm in known_hits) if nm]
        # Deduplicate while preserving frequency order
        actor_list: list[str] = []
        for nm in ordered_actors:
            if nm not in actor_list:
                actor_list.append(nm)
        pov_actor = actor_list[0] if actor_list else "protagonist"
        present_entities = actor_list[:6] if actor_list else ["protagonist"]

        geo_terms = [
            c["term"]
            for c in cands
            if c.get("category") == "geography" and len(c.get("term", "")) <= 12
        ]
        active_zones = list(dict.fromkeys(geo_terms[:4])) or ["zone_main"]

        payload = {
            "chapter_goal": f"推进{ch_title[:30]}核心行动",
            "core_conflict": "线索调查与未知阻力交锋",
            "turning_point": f"第{ch_num}章获得关键线索({digest})",
            "chapter_hook": "幕后因果仍未彻底揭晓",
            "plot_summary": f"本节聚焦{ch_title[:24]}：{first_sentence[:60]}",
            "pov_actor": pov_actor,
            "active_zones": active_zones,
            "present_entities": present_entities,
            "key_events": [
                {
                    "event_id": f"ev_{ch_num}_1",
                    "location_zone": active_zones[0],
                    "participants": present_entities[:4],
                    "summary": f"{first_sentence[:60]}",
                }
            ],
            "state_deltas": [],
            "character_developments": [],
            "foreshadow_ops": [],
            "concept_updates": [
                {
                    "canonical_term": c["term"],
                    "category": c["category"],
                    "update_type": "seed",
                    "fact": f"Ch.{ch_num}提及{c['surface_form']}",
                }
                for c in cands[:8]
            ],
            "factual_anchors": [
                {"term": c["term"], "value_or_note": f"Ch.{ch_num}出现"} for c in cands[:6]
            ],
            "new_entities": new_entities_out,
        }
        return json.dumps(payload, ensure_ascii=False)


def create_backend(
    config: ModelConfig | str,
    **kwargs: Any,
) -> ExtractorBackend:
    """Factory instantiating OpenAI/DeepSeek/Foundry, Gemini, Claude/Codex CLI, or Offline backend."""
    cfg = ModelConfig(provider=config, **kwargs) if isinstance(config, str) else config

    prov = cfg.provider.lower().strip()
    if prov in ("offline", "mock"):
        return OfflineScaffoldBackend(cfg)
    if prov in ("claude", "claude_cli", "codex", "codex_cli"):
        return AgentCliBackend(cfg)
    if prov in ("gemini", "google", "gemini_http"):
        return GeminiHttpBackend(cfg)
    if prov in ("openai", "deepseek", "foundry", "vllm", "openai_compatible"):
        return OpenAICompatibleBackend(cfg)
    raise BackendConfigError(f"Unsupported backend provider: {cfg.provider!r}")
