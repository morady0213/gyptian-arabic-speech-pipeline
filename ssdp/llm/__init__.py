"""LLM client factory — picks provider based on config."""
from __future__ import annotations

from ssdp.config import LLMConfig
from ssdp.llm.base import LLMClient


def get_client(cfg: LLMConfig) -> LLMClient:
    if cfg.provider == "ollama":
        from ssdp.llm.ollama_client import OllamaClient
        return OllamaClient(cfg)
    if cfg.provider == "gemini":
        from ssdp.llm.gemini_client import GeminiClient
        return GeminiClient(cfg)
    raise ValueError(f"Unknown LLM provider: {cfg.provider}")
