"""Pure-stdlib pluggable multi-model LLM backend for RFC 0104 extraction and reconstruction."""

from __future__ import annotations

import contextlib
import json
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from synapse.bridge.http_security import read_bounded_response, safe_urlopen

from ._llm_core import (
    _DEFAULT_ENDPOINTS as _DEFAULT_ENDPOINTS,
)
from ._llm_core import (
    _RETRYABLE_HTTP_CODES as _RETRYABLE_HTTP_CODES,
)
from ._llm_core import (
    BackendConfigError as BackendConfigError,
)
from ._llm_core import (
    BackendError as BackendError,
)
from ._llm_core import (
    BackendRateLimitError as BackendRateLimitError,
)
from ._llm_core import (
    BackendResponseError as BackendResponseError,
)
from ._llm_core import (
    ExtractorBackend as ExtractorBackend,
)
from ._llm_core import (
    ModelConfig as ModelConfig,
)
from ._llm_core import (
    _redact_secrets as _redact_secrets,
)
from ._llm_core import (
    extract_json_object as extract_json_object,
)
from ._offline_scaffold_backend import OfflineScaffoldBackend as OfflineScaffoldBackend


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
