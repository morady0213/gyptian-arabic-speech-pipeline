from __future__ import annotations

from pydantic import BaseModel, Field

from ssdp.agents.base import Agent


class AudioMetricsIn(BaseModel):
    duration_s: float
    rms: float
    silence_ratio: float
    peaks_clipped: int


class QaJudgeInput(BaseModel):
    prompt_text: str
    asr_text: str
    wer: float
    cer: float
    audio: AudioMetricsIn
    voice_id: str
    duration_min: float = 0.5
    duration_max: float = 25.0


class QaJudgeOutput(BaseModel):
    verdict: str  # accept | reject | borderline
    confidence: float = Field(ge=0.0, le=1.0)
    primary_reason: str  # tag
    note: str = ""


class QaJudge(Agent[QaJudgeInput, QaJudgeOutput]):
    prompt_name = "qa_judge"
    input_schema = QaJudgeInput
    output_schema = QaJudgeOutput
    temperature = 0.1

    def render_user(self, inp: QaJudgeInput) -> str:
        return (
            f"prompt_text: {inp.prompt_text}\n"
            f"asr_text: {inp.asr_text}\n"
            f"wer: {inp.wer:.3f}\n"
            f"cer: {inp.cer:.3f}\n"
            f"audio: duration_s={inp.audio.duration_s:.2f}, "
            f"rms={inp.audio.rms:.4f}, "
            f"silence_ratio={inp.audio.silence_ratio:.2f}, "
            f"peaks_clipped={inp.audio.peaks_clipped}\n"
            f"voice_id: {inp.voice_id}\n"
            f"duration bounds: [{inp.duration_min}, {inp.duration_max}]\n\n"
            "Return JSON with verdict, confidence (0..1), primary_reason, note."
        )
