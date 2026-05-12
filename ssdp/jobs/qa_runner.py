"""
QA pass over synthesized audio.

For each entry in data/audio/manifest.jsonl that hasn't been judged yet:
  1. Compute audio metrics (duration, RMS, silence ratio, clipping).
  2. Transcribe with Whisper-large-v3.
  3. Compute WER / CER vs the original prompt.
  4. Ask the dialect-aware QA Judge agent for a verdict (taking into account
     that Whisper is MSA-biased — high WER can mean we preserved Egyptian).
  5. Append the result to data/quality/manifest.jsonl.

Output manifest is content-addressable by audio job id, so re-runs are idempotent.
"""
from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path

import jiwer
from pydantic import BaseModel
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from ssdp.agents.qa_judge import (
    AudioMetricsIn,
    QaJudge,
    QaJudgeInput,
    QaJudgeOutput,
)
from ssdp.config import Config
from ssdp.jobs.tts_runner import _read_audio_manifest
from ssdp.llm import get_client
from ssdp.tools.audio import analyze as analyze_audio
from ssdp.tools.transcribe import transcribe as whisper_transcribe

log = logging.getLogger(__name__)


class QaRecord(BaseModel):
    """One entry in data/quality/manifest.jsonl."""

    audio_job_id: str
    prompt_id: str
    prompt_text: str
    asr_text: str
    asr_language: str
    asr_language_confidence: float | None = None
    asr_avg_logprob: float | None = None
    wer: float
    cer: float
    duration_s: float
    rms: float
    silence_ratio: float
    peaks_clipped: int
    sample_rate: int
    n_channels: int
    # Judge verdict
    verdict: str
    confidence: float
    primary_reason: str
    note: str = ""
    judged_at: str = ""


def _read_quality_manifest(path: Path) -> list[QaRecord]:
    if not path.exists():
        return []
    out: list[QaRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(QaRecord.model_validate_json(line))
    return out


def _append_quality_manifest(path: Path, rec: QaRecord) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(rec.model_dump_json() + "\n")


# WER/CER over Arabic text. jiwer's defaults are fine; we strip punctuation to
# avoid penalizing different period/comma usage between TTS and Whisper.
_WER_TRANSFORM = jiwer.Compose(
    [
        jiwer.RemovePunctuation(),
        jiwer.Strip(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.ReduceToListOfListOfWords(),
    ]
)
_CER_TRANSFORM = jiwer.Compose(
    [
        jiwer.RemovePunctuation(),
        jiwer.Strip(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.ReduceToListOfListOfChars(),
    ]
)


def _deterministic_verdict(
    wer: float,
    cer: float,
    duration_s: float,
    rms: float,
    silence_ratio: float,
    peaks_clipped: int,
    min_duration_s: float,
    max_duration_s: float,
) -> tuple[str, str, float, bool]:
    """Return (verdict, primary_reason, confidence, llm_could_help).

    Every clip gets a deterministic verdict written to the manifest. The LLM
    judge is ADVISORY — invoked only on borderline cases when available, and
    its output overrides the deterministic verdict if it succeeds. If the LLM
    call fails (rate-limited, network), the deterministic verdict stands.

    This keeps the pipeline deterministic and resilient: every audio clip
    receives a verdict regardless of LLM availability. Egyptian-aware
    judgement becomes a quality-enhancement step, not a single point of
    failure.

    Thresholds are calibrated for MSA-biased ASR on Egyptian audio: baseline
    WER from MSA drift is typically 0.20-0.40 even on correct transcripts.
    """
    # Degenerate audio — reject (LLM cannot rescue these)
    if duration_s < min_duration_s:
        return ("reject", "duration_out_of_range", 0.95, False)
    if duration_s > max_duration_s:
        return ("reject", "duration_out_of_range", 0.95, False)
    if rms < 0.001:
        return ("reject", "audio_silent", 0.95, False)
    if silence_ratio > 0.65:
        return ("reject", "audio_silent", 0.90, False)
    if peaks_clipped > duration_s * 100:
        return ("reject", "audio_clipped", 0.85, False)

    # Clean enough that even an MSA-biased Whisper got most of it → accept.
    # WER < 0.30 is generous; the assumption is that on real Egyptian audio
    # WER ~0.20-0.30 is just dialect drift, not a TTS failure.
    if wer < 0.30:
        return ("accept", "clean_match", 0.85, False)

    # Very high WER + clean audio → likely semantic mismatch or TTS garbled
    # No amount of dialect-aware reasoning fixes this.
    if wer > 0.80:
        return ("reject", "asr_garbled", 0.75, False)

    # Middle zone: WER between 0.30 and 0.80 with clean audio.
    # *This* is where dialect-aware LLM reasoning earns its keep: the ASR drift
    # might be MSA-equivalent of Egyptian (good) or genuine TTS failure (bad).
    # Default verdict: borderline (humans should review). LLM, if available,
    # can upgrade this to accept/reject with high confidence.
    return ("borderline", "needs_dialect_review", 0.50, True)


def _wer_cer(ref: str, hyp: str) -> tuple[float, float]:
    if not ref.strip() or not hyp.strip():
        return 1.0, 1.0
    try:
        wer_v = jiwer.wer(ref, hyp, reference_transform=_WER_TRANSFORM, hypothesis_transform=_WER_TRANSFORM)
        cer_v = jiwer.cer(ref, hyp, reference_transform=_CER_TRANSFORM, hypothesis_transform=_CER_TRANSFORM)
    except Exception as e:
        log.warning("WER/CER computation failed: %s", e)
        return 1.0, 1.0
    return float(wer_v), float(cer_v)


def run_qa(cfg: Config, *, limit: int | None = None) -> dict:
    console = Console()
    audio_path = cfg.data_dir / "audio" / "manifest.jsonl"
    quality_path = cfg.data_dir / "quality" / "manifest.jsonl"

    audio_jobs = _read_audio_manifest(audio_path)
    audio_jobs = [j for j in audio_jobs if j.status == "synthesized"]
    if not audio_jobs:
        console.print("[red]No synthesized audio in manifest.[/red]")
        return {"planned": 0, "judged": 0, "failed": 0}

    done_ids = {r.audio_job_id for r in _read_quality_manifest(quality_path)}
    pending = [j for j in audio_jobs if j.id not in done_ids]
    if limit is not None:
        pending = pending[:limit]
    if not pending:
        console.print("[green]All audio jobs already judged.[/green]")
        return {"planned": 0, "judged": 0, "failed": 0}

    console.print(f"[bold]QA run[/bold] | pending: {len(pending)}")

    llm = get_client(cfg.llm)
    judge = QaJudge(llm)

    # Circuit-breaker for advisory LLM calls: after N consecutive failures we
    # stop attempting enrichment for the rest of the run. Pipeline still
    # completes — clips get their deterministic verdicts.
    llm_consecutive_failures = 0
    llm_disabled_after_failures = 2
    llm_enrichment_active = True

    judged = 0
    failed = 0
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("QA", total=len(pending))
        for job in pending:
            audio_file = cfg.data_dir / job.audio_path
            if not audio_file.exists():
                log.warning("Audio missing: %s", audio_file)
                progress.advance(task)
                failed += 1
                continue
            try:
                metrics = analyze_audio(audio_file)
                tr = whisper_transcribe(
                    audio_file,
                    language=cfg.quality.whisper_lang,
                    model=cfg.quality.whisper_model,
                )
                wer, cer = _wer_cer(job.prompt_text, tr.text)
                # 1) Deterministic verdict is always written; LLM is advisory.
                det_v, det_reason, det_conf, llm_could_help = _deterministic_verdict(
                    wer=wer,
                    cer=cer,
                    duration_s=metrics.duration_s,
                    rms=metrics.rms,
                    silence_ratio=metrics.silence_ratio,
                    peaks_clipped=metrics.peaks_clipped,
                    min_duration_s=cfg.quality.audio_checks.min_duration_s,
                    max_duration_s=cfg.quality.audio_checks.max_duration_s,
                )
                verdict = QaJudgeOutput(
                    verdict=det_v, confidence=det_conf, primary_reason=det_reason,
                    note="deterministic verdict",
                )
                # 2) Optional LLM enrichment for borderline cases. Failures
                # swallowed; circuit-breaker disables further attempts after
                # N consecutive failures (e.g., when free-tier quota is dead).
                if llm_could_help and llm_enrichment_active:
                    judge_in = QaJudgeInput(
                        prompt_text=job.prompt_text,
                        asr_text=tr.text,
                        wer=wer,
                        cer=cer,
                        audio=AudioMetricsIn(
                            duration_s=metrics.duration_s,
                            rms=metrics.rms,
                            silence_ratio=metrics.silence_ratio,
                            peaks_clipped=metrics.peaks_clipped,
                        ),
                        voice_id=job.voice_id,
                        duration_min=cfg.quality.audio_checks.min_duration_s,
                        duration_max=cfg.quality.audio_checks.max_duration_s,
                    )
                    try:
                        verdict = judge.run(judge_in)
                        llm_consecutive_failures = 0
                    except Exception as enrich_err:
                        llm_consecutive_failures += 1
                        log.info(
                            "LLM enrichment failed for %s (keeping deterministic verdict): %s",
                            job.id, str(enrich_err)[:120],
                        )
                        if llm_consecutive_failures >= llm_disabled_after_failures:
                            llm_enrichment_active = False
                            console.print(
                                "[yellow]LLM enrichment disabled for rest of run "
                                f"({llm_consecutive_failures} consecutive failures). "
                                "Deterministic verdicts will be used.[/yellow]"
                            )
                rec = QaRecord(
                    audio_job_id=job.id,
                    prompt_id=job.prompt_id,
                    prompt_text=job.prompt_text,
                    asr_text=tr.text,
                    asr_language=tr.language,
                    asr_language_confidence=tr.language_confidence,
                    asr_avg_logprob=tr.avg_logprob,
                    wer=wer,
                    cer=cer,
                    duration_s=metrics.duration_s,
                    rms=metrics.rms,
                    silence_ratio=metrics.silence_ratio,
                    peaks_clipped=metrics.peaks_clipped,
                    sample_rate=metrics.sample_rate,
                    n_channels=metrics.n_channels,
                    verdict=verdict.verdict,
                    confidence=verdict.confidence,
                    primary_reason=verdict.primary_reason,
                    note=verdict.note,
                    judged_at=datetime.now(timezone.utc).isoformat(),
                )
                _append_quality_manifest(quality_path, rec)
                judged += 1
            except Exception as e:
                log.warning("QA failed for %s: %s", job.id, e)
                failed += 1
            progress.advance(task)

    llm.close()
    return {"planned": len(pending), "judged": judged, "failed": failed}
