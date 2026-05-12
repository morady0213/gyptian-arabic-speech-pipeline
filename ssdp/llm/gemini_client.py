"""
Gemini REST client with native structured output (responseSchema).

Why direct REST and not google-genai SDK:
- Lighter dep tree (just httpx, already used).
- Gemini's REST API has full feature parity for what we need.
- Same surface as OllamaClient -> agents don't care which impl.

Gemini's native responseSchema enforces output structure server-side. This is
strictly stronger than Ollama's `format: json` (no schema enforcement).
"""
from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ssdp.config import LLMConfig

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class GeminiError(RuntimeError):
    pass


class GeminiRateLimitError(GeminiError):
    """Raised on 429 — carries the suggested retry delay so callers can sleep."""

    def __init__(self, message: str, retry_after_s: float):
        super().__init__(message)
        self.retry_after_s = retry_after_s


_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def _parse_retry_delay(body: str, default: float = 30.0) -> float:
    m = _RETRY_DELAY_RE.search(body)
    if m:
        return float(m.group(1))
    return default


# Pydantic -> Gemini schema flavor (a subset of JSON Schema).
# Gemini rejects some JSON Schema keywords (e.g. $defs, anyOf in some shapes,
# additionalProperties, title). We sanitize before sending.
_DROP_KEYS = {"$defs", "$ref", "title", "additionalProperties", "default"}


def _sanitize_schema(schema: dict[str, Any], defs: dict[str, Any] | None = None) -> dict[str, Any]:
    """Inline $ref, strip Gemini-unfriendly keys, convert format-aware fields."""
    if defs is None:
        defs = schema.get("$defs", {})

    if "$ref" in schema:
        ref = schema["$ref"]
        # local ref like "#/$defs/Foo"
        name = ref.split("/")[-1]
        if name in defs:
            inlined = _sanitize_schema(defs[name], defs)
            return inlined
        return {"type": "string"}

    out: dict[str, Any] = {}
    for k, v in schema.items():
        if k in _DROP_KEYS:
            continue
        if k == "properties" and isinstance(v, dict):
            out[k] = {pk: _sanitize_schema(pv, defs) for pk, pv in v.items()}
        elif k == "items" and isinstance(v, dict):
            out[k] = _sanitize_schema(v, defs)
        elif k == "anyOf" and isinstance(v, list):
            # Pydantic emits anyOf for optionals -> pick the non-null variant
            non_null = [x for x in v if x.get("type") != "null"]
            if non_null:
                merged = _sanitize_schema(non_null[0], defs)
                out.update(merged)
            else:
                out["type"] = "string"
        else:
            out[k] = v
    return out


class GeminiClient:
    """Direct Gemini REST client. Matches the LLMClient Protocol."""

    # Throttling: free tier on gemini-2.5-flash-lite is ~15 RPM. Keep a 4.5s
    # minimum interval between calls to stay safely under that. Configurable
    # via env: SSDP_GEMINI_MIN_INTERVAL_S.
    DEFAULT_MIN_INTERVAL_S = 4.5

    def __init__(self, cfg: LLMConfig, *, api_key: str | None = None):
        self.cfg = cfg
        self.api_key = api_key or os.environ.get("GOOGLE_API_KEY") or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise RuntimeError(
                "Gemini API key not found. Set GOOGLE_API_KEY env var. "
                "Get one free at https://aistudio.google.com/apikey"
            )
        # Strip the "cloud" suffix if user pasted an Ollama-style model name
        self.model = cfg.model.replace(":cloud", "").replace(":latest", "")
        self._client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com",
            timeout=httpx.Timeout(cfg.request_timeout_s, connect=10.0),
        )
        self._min_interval_s = float(
            os.environ.get("SSDP_GEMINI_MIN_INTERVAL_S", self.DEFAULT_MIN_INTERVAL_S)
        )
        self._last_request_at: float = 0.0

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_request_at
        if elapsed < self._min_interval_s:
            time.sleep(self._min_interval_s - elapsed)
        self._last_request_at = time.monotonic()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "GeminiClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, GeminiError)),
        stop=stop_after_attempt(5),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        reraise=True,
    )
    def _generate(
        self,
        *,
        system: str,
        user: str,
        temperature: float | None,
        response_schema: dict[str, Any] | None = None,
    ) -> str:
        self._throttle()
        payload: dict[str, Any] = {
            "systemInstruction": {"role": "system", "parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": self.cfg.temperature if temperature is None else temperature,
            },
        }
        if response_schema is not None:
            payload["generationConfig"]["responseMimeType"] = "application/json"
            payload["generationConfig"]["responseSchema"] = response_schema

        resp = self._client.post(
            f"/v1beta/models/{self.model}:generateContent",
            params={"key": self.api_key},
            json=payload,
        )
        if resp.status_code == 429:
            delay = _parse_retry_delay(resp.text, default=30.0)
            log.warning("Gemini 429; honoring retryDelay=%.1fs before retry", delay)
            time.sleep(min(delay + 1.0, 62.0))
            raise GeminiError(f"Rate limited (slept {delay:.1f}s): {resp.text[:200]}")
        if resp.status_code >= 400:
            raise GeminiError(f"Gemini {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        candidates = data.get("candidates") or []
        if not candidates:
            raise GeminiError(f"No candidates: {data}")
        parts = candidates[0].get("content", {}).get("parts") or []
        text_parts = [p.get("text", "") for p in parts if "text" in p]
        text = "".join(text_parts)
        if not text:
            raise GeminiError(f"Empty content: finish_reason={candidates[0].get('finishReason')}")
        return text

    # ---------------------------------------------------------------- public

    def chat(self, system: str, user: str, *, temperature: float | None = None) -> str:
        return self._generate(system=system, user=user, temperature=temperature)

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float | None = None,
    ) -> T:
        pyd_schema = schema.model_json_schema()
        gemini_schema = _sanitize_schema(pyd_schema)
        raw = self._generate(
            system=system, user=user, temperature=temperature, response_schema=gemini_schema
        )
        try:
            return schema.model_validate_json(raw)
        except ValidationError as e:
            log.warning(
                "Schema validation failed for %s; retrying. err=%s | raw=%r",
                schema.__name__, e, raw[:500],
            )
            stricter = system + (
                "\n\nReminder: every required field MUST be populated. "
                "Empty arrays are fine; missing required fields are not."
            )
            raw2 = self._generate(
                system=stricter, user=user, temperature=temperature, response_schema=gemini_schema
            )
            try:
                return schema.model_validate_json(raw2)
            except ValidationError as e2:
                log.error(
                    "Schema validation failed on retry for %s. err=%s | raw=%r",
                    schema.__name__, e2, raw2[:500],
                )
                raise
