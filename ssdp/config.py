from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class LLMConfig(BaseModel):
    provider: str = "ollama"
    model: str = "qwen3:14b"
    base_url: str = "http://localhost:11434"
    temperature: float = 0.7
    num_ctx: int = 8192
    request_timeout_s: int = 180


class CategorySpec(BaseModel):
    name: str
    target: int
    description: str


class PromptsConfig(BaseModel):
    target_count: int = 600
    final_target: int = 400
    batch_size: int = 25
    max_chars_per_prompt: int = 220
    min_chars_per_prompt: int = 12
    categories: list[CategorySpec]


class DialectCriticConfig(BaseModel):
    reject_threshold: float = 0.35
    must_have_egyptian_markers: bool = True
    forbidden_msa_patterns: list[str] = Field(default_factory=list)


class VoiceSpec(BaseModel):
    id: str
    gender: str
    weight: float = 1.0


class ProsodyConfig(BaseModel):
    rate_jitter: tuple[float, float] = (0.92, 1.08)
    pitch_jitter_st: tuple[float, float] = (-1.0, 1.0)


class TTSConfig(BaseModel):
    provider: str = "azure"
    voices: list[VoiceSpec]
    sample_rate: int = 16000
    output_format: str = "wav"
    prosody: ProsodyConfig = Field(default_factory=ProsodyConfig)
    region: str = "westeurope"


class AudioChecksConfig(BaseModel):
    min_duration_s: float = 0.5
    max_duration_s: float = 25.0
    min_rms: float = 0.005
    max_silence_ratio: float = 0.65


class QualityConfig(BaseModel):
    whisper_model: str = "large-v3"
    whisper_lang: str = "ar"
    audio_checks: AudioChecksConfig = Field(default_factory=AudioChecksConfig)


class RetryConfig(BaseModel):
    max_attempts: int = 3
    backoff_initial_s: float = 2.0
    backoff_max_s: float = 30.0


class JobsConfig(BaseModel):
    queue_db: str = "data/jobs.sqlite"
    max_concurrency: int = 4
    retry: RetryConfig = Field(default_factory=RetryConfig)


class ReviewConfig(BaseModel):
    port: int = 8501
    show_agent_verdict: bool = True


class ExportConfig(BaseModel):
    formats: list[str] = Field(default_factory=lambda: ["hf_datasets", "ljspeech", "jsonl"])
    audio_subdir: str = "wavs"
    manifest_filename: str = "metadata.csv"


class RunConfig(BaseModel):
    name: str = "ssdp_v1"
    data_dir: str = "data"
    seed: int = 42


class Config(BaseModel):
    run: RunConfig
    llm: LLMConfig
    prompts: PromptsConfig
    dialect_critic: DialectCriticConfig
    tts: TTSConfig
    quality: QualityConfig
    jobs: JobsConfig
    review: ReviewConfig
    export: ExportConfig

    @property
    def data_dir(self) -> Path:
        return Path(self.run.data_dir)


def load_config(path: str | Path | None = None) -> Config:
    if path is None:
        path = os.environ.get("SSDP_CONFIG", "configs/default.yaml")
    p = Path(path)
    if not p.is_absolute():
        # resolve relative to project root (cwd or parent containing configs/)
        cwd = Path.cwd()
        if (cwd / p).exists():
            p = cwd / p
        else:
            for parent in cwd.parents:
                if (parent / p).exists():
                    p = parent / p
                    break
    raw: dict[str, Any] = yaml.safe_load(p.read_text(encoding="utf-8"))
    return Config(**raw)
