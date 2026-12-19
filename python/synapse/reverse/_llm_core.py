"""Core error types, configuration, secret redaction, and base ABC for RFC 0104 LLM backends."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any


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
