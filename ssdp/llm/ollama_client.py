"""
Thin Ollama client for structured-output LLM calls.

Design: agents pass a Pydantic schema, the client enforces JSON output and parses.
Failures retry once with a stricter "JSON ONLY" preamble.
"""
from __future__ import annotations

import json
import logging
from typing import Any, TypeVar

import httpx
from pydantic import BaseModel, ValidationError
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from ssdp.config import LLMConfig

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class OllamaClient:
    """Minimal Ollama wrapper with JSON-mode structured output.

    We avoid the `ollama` Python package on purpose — it adds a heavy dep for
    one HTTP call. Direct httpx keeps the surface small and testable.
    """

    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self._client = httpx.Client(
            base_url=cfg.base_url,
            timeout=httpx.Timeout(cfg.request_timeout_s, connect=10.0),
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OllamaClient":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    @retry(
        retry=retry_if_exception_type((httpx.HTTPError, LLMError)),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=2, max=15),
        reraise=True,
    )
    def _post_chat(self, messages: list[dict[str, str]], *, json_mode: bool, temperature: float | None) -> str:
        payload: dict[str, Any] = {
            "model": self.cfg.model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": self.cfg.temperature if temperature is None else temperature,
                "num_ctx": self.cfg.num_ctx,
            },
        }
        if json_mode:
            payload["format"] = "json"
        resp = self._client.post("/api/chat", json=payload)
        if resp.status_code >= 400:
            raise LLMError(f"Ollama error {resp.status_code}: {resp.text[:500]}")
        data = resp.json()
        msg = data.get("message", {}).get("content")
        if not msg:
            raise LLMError(f"Empty Ollama response: {data}")
        return msg

    def chat(self, system: str, user: str, *, temperature: float | None = None) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        return self._post_chat(messages, json_mode=False, temperature=temperature)

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float | None = None,
    ) -> T:
        """Call the model in JSON mode and parse into a Pydantic model.

        Egyptian Arabic note: Qwen3 sometimes wraps JSON in code fences even in
        json-mode. We handle that defensively.
        """
        schema_hint = json.dumps(schema.model_json_schema(), ensure_ascii=False, indent=2)
        sys_with_schema = (
            f"{system.strip()}\n\n"
            f"Respond with a single JSON object matching this schema. "
            f"Do not include any commentary or markdown fences.\n\n"
            f"Schema:\n{schema_hint}"
        )
        raw = self._post_chat(
            [{"role": "system", "content": sys_with_schema}, {"role": "user", "content": user}],
            json_mode=True,
            temperature=temperature,
        )
        text = _strip_fences(raw)
        try:
            return schema.model_validate_json(text)
        except ValidationError as e:
            log.warning(
                "Schema validation failed for %s; retrying. err=%s | raw=%r",
                schema.__name__, e, text[:500],
            )
            stricter = sys_with_schema + (
                "\n\nReminder: output JSON ONLY, no prose, no fences. "
                "All required fields MUST be present. Empty arrays are fine; "
                "missing required fields are NOT."
            )
            raw2 = self._post_chat(
                [{"role": "system", "content": stricter}, {"role": "user", "content": user}],
                json_mode=True,
                temperature=temperature,
            )
            text2 = _strip_fences(raw2)
            try:
                return schema.model_validate_json(text2)
            except ValidationError as e2:
                log.error(
                    "Schema validation failed on retry for %s. err=%s | raw=%r",
                    schema.__name__, e2, text2[:500],
                )
                raise


def _strip_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = s.split("\n", 1)[1] if "\n" in s else s[3:]
        if s.endswith("```"):
            s = s[: -3]
    return s.strip()
