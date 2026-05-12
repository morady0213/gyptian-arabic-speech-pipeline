"""TTS provider factory."""
from __future__ import annotations

from ssdp.config import TTSConfig
from ssdp.tts.base import SynthesisRequest, SynthesisResult, TTSProvider


def get_provider(cfg: TTSConfig) -> TTSProvider:
    if cfg.provider == "azure":
        from ssdp.tts.azure import AzureTTS
        return AzureTTS(region=cfg.region)
    raise ValueError(f"Unknown TTS provider: {cfg.provider}")


__all__ = ["TTSProvider", "SynthesisRequest", "SynthesisResult", "get_provider"]
