"""
Audio analysis — duration, RMS energy, silence ratio, clipping.

Used by the QA judge to spot degenerate TTS output (clipped, silent, too short).
We keep this dependency-light: just soundfile + numpy, no librosa needed for
these basic stats.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class AudioMetrics:
    duration_s: float
    rms: float
    silence_ratio: float
    peaks_clipped: int
    sample_rate: int
    n_channels: int

    def to_dict(self) -> dict:
        return asdict(self)


SILENCE_THRESHOLD = 0.005   # absolute amplitude threshold
SILENCE_FRAME_MS = 20       # window for silence detection


def analyze(path: Path) -> AudioMetrics:
    data, sr = sf.read(str(path), always_2d=True)  # (samples, channels)
    if data.size == 0:
        return AudioMetrics(0.0, 0.0, 1.0, 0, sr, data.shape[1])

    mono = data.mean(axis=1)
    duration_s = float(len(mono) / sr)
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))

    # Clipping: count samples at or beyond the int16 PCM ceiling.
    # soundfile returns floats in [-1, 1] for PCM-16 by default.
    clipped = int(np.sum(np.abs(mono) >= 0.999))

    # Silence ratio: fraction of frames whose RMS is below threshold.
    frame_len = max(1, int(sr * SILENCE_FRAME_MS / 1000))
    n_frames = max(1, len(mono) // frame_len)
    trimmed = mono[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))
    silent_frames = int(np.sum(frame_rms < SILENCE_THRESHOLD))
    silence_ratio = float(silent_frames / n_frames)

    return AudioMetrics(
        duration_s=duration_s,
        rms=rms,
        silence_ratio=silence_ratio,
        peaks_clipped=clipped,
        sample_rate=sr,
        n_channels=data.shape[1],
    )
