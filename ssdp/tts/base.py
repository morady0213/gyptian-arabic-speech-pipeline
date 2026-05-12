"""TTS provider Protocol — pipeline doesn't care which provider."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class SynthesisRequest:
    text: str
    voice_id: str
    rate: float = 1.0           # 1.0 = normal speed
    pitch_st: float = 0.0       # semitones offset
    sample_rate: int = 16000
    output_path: Path | None = None


@dataclass
class SynthesisResult:
    output_path: Path
    voice_id: str
    duration_s: float | None = None
    bytes_written: int = 0


class TTSProvider(Protocol):
    name: str

    def synthesize(self, req: SynthesisRequest) -> SynthesisResult: ...
