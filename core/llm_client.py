"""Model-agnostic LLM client backed by the OpenAI SDK pointed at OpenRouter."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field, ValidationError

from core.config import Settings, load_settings
from core.schemas import LeadTriageResult

_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*\})\s*```", re.DOTALL | re.IGNORECASE)


class LLMCallResult(BaseModel):
    """Validated triage result paired with raw call telemetry."""

    triage_result: LeadTriageResult
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    latency_ms: int = Field(default=0, ge=0)
    model: str = Field(..., min_length=1)


class LLMClientError(RuntimeError):
    """Base error raised when an LLM API call or response parse fails."""

    def __init__(
        self,
        message: str,
        *,
        retryable: bool = False,
        status_code: int | None = None,
        latency_ms: int = 0,
        model: str = "",
    ) -> None:
        super().__init__(message)
        self.retryable = retryable
        self.status_code = status_code
        self.latency_ms = latency_ms
        self.model = model


class LLMTimeoutError(LLMClientError):
    """Raised when the upstream LLM request times out."""

    def __init__(self, message: str, *, latency_ms: int = 0, model: str = "") -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=408,
            latency_ms=latency_ms,
            model=model,
        )


class LLMRateLimitError(LLMClientError):
    """Raised on HTTP 429 rate-limit responses from the upstream provider."""

    def __init__(self, message: str, *, latency_ms: int = 0, model: str = "") -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=429,
            latency_ms=latency_ms,
            model=model,
        )


class LLMInvalidResponseError(LLMClientError):
    """Raised when the model returns empty, non-JSON, or schema-invalid output."""

    def __init__(self, message: str, *, latency_ms: int = 0, model: str = "") -> None:
        super().__init__(
            message,
            retryable=True,
            status_code=None,
            latency_ms=latency_ms,
            model=model,
        )


class LLMClient(Protocol):
    """Minimal model-agnostic interface consumed by `core.pipeline`."""

    model: str

    def triage_lead(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCallResult:
        """Send system + user prompts and return a validated LeadTriageResult with telemetry."""
        ...


def build_triage_json_schema() -> dict[str, Any]:
    """Return a strict-mode-compatible JSON schema for LeadTriageResult."""
    schema = LeadTriageResult.model_json_schema()
    schema["additionalProperties"] = False
    properties = schema.get("properties", {})
    if properties:
        schema["required"] = list(properties.keys())
    return schema


def extract_json_object(raw_text: str) -> str:
    """Extract a raw JSON object string from plain or markdown-fenced model output."""
    text = raw_text.strip()
    if not text:
        raise ValueError("empty response content")

    fence_match = _CODE_FENCE_RE.search(text)
    if fence_match:
        return fence_match.group(1).strip()

    if text.startswith("{") and text.endswith("}"):
        return text

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1].strip()

    return text


def parse_triage_result(raw_text: str) -> LeadTriageResult:
    """Parse and validate a LeadTriageResult JSON string with fallback fence stripping."""
    candidate = extract_json_object(raw_text)
    try:
        return LeadTriageResult.model_validate_json(candidate)
    except ValidationError:
        # Try explicit json.loads -> model_validate in case of minor JSON quirks
        parsed = json.loads(candidate)
        return LeadTriageResult.model_validate(parsed)


class OpenAICompatibleLLMClient:
    """OpenAI-SDK-backed client targeting any OpenAI-compatible endpoint (OpenRouter, AI Studio, Groq, Ollama)."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        sdk_client: Any = None,
    ) -> None:
        self.settings = settings or load_settings(model_override=model)
        self.model = (model or self.settings.llm_model).strip()
        self.temperature = temperature
        self._sdk_client = sdk_client

    def _get_sdk_client(self) -> Any:
        if self._sdk_client is not None:
            return self._sdk_client

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError(
                "The 'openai' package is required for live LLM API calls. "
                "Install dependencies with `pip install -e .`."
            ) from exc

        api_key = self.settings.require_api_key()
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": self.settings.llm_base_url,
            "timeout": self.settings.timeout_seconds,
        }
        if "openrouter.ai" in self.settings.llm_base_url.lower():
            kwargs["default_headers"] = {
                "HTTP-Referer": self.settings.http_referer,
                "X-Title": self.settings.app_title,
            }

        self._sdk_client = OpenAI(**kwargs)
        return self._sdk_client

    def _request_completion(
        self,
        sdk_client: Any,
        *,
        messages: list[dict[str, str]],
        use_json_schema: bool,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
        }
        if use_json_schema:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "lead_triage_result",
                    "strict": True,
                    "schema": build_triage_json_schema(),
                },
            }
        else:
            kwargs["response_format"] = {"type": "json_object"}

        return sdk_client.chat.completions.create(**kwargs)

    @staticmethod
    def _is_response_format_unsupported(exc: Exception) -> bool:
        status_code = getattr(exc, "status_code", None)
        if status_code not in (400, 422):
            return False
        msg = str(exc).lower()
        return any(
            token in msg
            for token in ("response_format", "json_schema", "structured output", "not supported")
        )

    @staticmethod
    def _classify_api_error(exc: Exception, *, latency_ms: int, model: str) -> LLMClientError:
        class_name = type(exc).__name__
        status_code = getattr(exc, "status_code", None)

        if isinstance(exc, TimeoutError) or "Timeout" in class_name:
            return LLMTimeoutError(
                f"LLM request timed out for model '{model}': {exc}",
                latency_ms=latency_ms,
                model=model,
            )

        if status_code == 429 or "RateLimit" in class_name:
            return LLMRateLimitError(
                f"LLM rate limit (429) for model '{model}': {exc}",
                latency_ms=latency_ms,
                model=model,
            )

        retryable = status_code in {408, 429, 500, 502, 503, 504} or "Connection" in class_name
        return LLMClientError(
            f"LLM API error for model '{model}': {exc}",
            retryable=retryable,
            status_code=status_code,
            latency_ms=latency_ms,
            model=model,
        )

    def triage_lead(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> LLMCallResult:
        """Invoke OpenRouter and return a validated LeadTriageResult plus token/latency telemetry."""
        sdk_client = self._get_sdk_client()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ]

        start = time.perf_counter()
        try:
            try:
                response = self._request_completion(
                    sdk_client,
                    messages=messages,
                    use_json_schema=True,
                )
            except Exception as exc:
                if self._is_response_format_unsupported(exc):
                    response = self._request_completion(
                        sdk_client,
                        messages=messages,
                        use_json_schema=False,
                    )
                else:
                    raise
        except LLMClientError:
            raise
        except Exception as exc:
            elapsed_ms = int((time.perf_counter() - start) * 1000)
            raise self._classify_api_error(exc, latency_ms=elapsed_ms, model=self.model) from exc

        elapsed_ms = int((time.perf_counter() - start) * 1000)

        choices = getattr(response, "choices", None) or []
        raw_content = ""
        if choices:
            message_obj = getattr(choices[0], "message", None)
            content = getattr(message_obj, "content", "")
            if isinstance(content, list):
                raw_content = "".join(
                    part.get("text", "") if isinstance(part, dict) else getattr(part, "text", "")
                    for part in content
                )
            elif content is not None:
                raw_content = str(content)

        if not raw_content.strip():
            raise LLMInvalidResponseError(
                f"Model '{self.model}' returned empty response content.",
                latency_ms=elapsed_ms,
                model=self.model,
            )

        try:
            triage_result = parse_triage_result(raw_content)
        except (ValueError, ValidationError, json.JSONDecodeError) as exc:
            raise LLMInvalidResponseError(
                f"Model '{self.model}' returned invalid LeadTriageResult JSON: {exc}",
                latency_ms=elapsed_ms,
                model=self.model,
            ) from exc

        usage = getattr(response, "usage", None)
        input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        resolved_model = str(getattr(response, "model", None) or self.model)

        return LLMCallResult(
            triage_result=triage_result,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=elapsed_ms,
            model=resolved_model,
        )


# Backward-compatible alias retained from Phase 2
OpenRouterLLMClient = OpenAICompatibleLLMClient
