"""
Whisper transcription — used by the QA judge as a quality signal.

Implementation choice: faster-whisper (CTranslate2) rather than openai-whisper.
- 4x faster on the same GPU, half the VRAM.
- Same accuracy as OpenAI's reference.
- Loads large-v3 in ~8GB VRAM, fits comfortably on the RTX 3080 16GB.

We treat the model as a long-lived singleton (per-process). The first call
triggers download + load (~2 min). Subsequent calls are ~0.5-1s per clip.

CRITICAL CONTEXT for the QA judge (documented in agents/prompts/qa_judge.md):
  Whisper is MSA-biased. It will often "MSA-ify" Egyptian colloquial.
  High WER vs prompt is NOT automatically a sign of TTS failure — it can be
  a sign that we successfully preserved Egyptian dialect. The judge agent
  decides; we just produce the raw transcription.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

log = logging.getLogger(__name__)

_MODEL = None
_MODEL_LOCK = Lock()


@dataclass
class TranscriptionResult:
    text: str
    language: str
    language_confidence: float | None = None
    avg_logprob: float | None = None


def _get_model(model_name: str):
    """Lazy-load faster-whisper model. Picks device automatically."""
    global _MODEL
    with _MODEL_LOCK:
        if _MODEL is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as e:
                raise RuntimeError(
                    "faster-whisper not installed. Run: "
                    "uv pip install -e .[quality]"
                ) from e
            # Prefer CUDA if available; faster-whisper auto-falls-back to CPU.
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:
                device = "cpu"
            compute_type = "float16" if device == "cuda" else "int8"
            log.info("Loading Whisper %s on %s (compute_type=%s)…", model_name, device, compute_type)
            _MODEL = WhisperModel(model_name, device=device, compute_type=compute_type)
            log.info("Whisper model loaded.")
        return _MODEL


def transcribe(
    path: Path,
    *,
    language: str = "ar",
    model: str = "large-v3",
    beam_size: int = 5,
) -> TranscriptionResult:
    m = _get_model(model)
    segments, info = m.transcribe(
        str(path),
        language=language,
        beam_size=beam_size,
        vad_filter=False,        # we already have silence checks; trust input
        condition_on_previous_text=False,
    )
    # Materialize segments (faster-whisper is lazy)
    segs = list(segments)
    text = "".join(s.text for s in segs).strip()
    avg_logprob = (
        sum(s.avg_logprob for s in segs) / len(segs) if segs else None
    )
    return TranscriptionResult(
        text=text,
        language=info.language or language,
        language_confidence=info.language_probability,
        avg_logprob=avg_logprob,
    )
