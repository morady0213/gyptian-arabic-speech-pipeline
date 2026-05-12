"""
TTS job runner.

Design:
- Reads accepted prompts from data/prompts/manifest.jsonl.
- Computes a content-hash job id from (prompt_id, voice_id, rate, pitch).
- Skips jobs already present in data/audio/manifest.jsonl (idempotent / resumable).
- Submits remaining jobs through the TTS provider, with retries and throttling
  handled in the provider.
- Writes one audio file per job under data/audio/<category>/<job_id>.wav and
  appends a row to data/audio/manifest.jsonl.

We deliberately keep this simple (no threadpool / async) because:
- Azure TTS has its own rate limits and our provider already throttles.
- Sequential makes the pipeline trivially debuggable.
- For a 200-clip corpus, sequential at ~1s/clip is ~3-4 min wall time. Plenty.
"""
from __future__ import annotations

import hashlib
import json
import logging
import random
from datetime import datetime, timezone
from pathlib import Path

from pydantic import BaseModel, Field
from rich.console import Console
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
    TimeRemainingColumn,
)

from ssdp.config import Config
from ssdp.tools.corpus import PromptRecord, read_manifest
from ssdp.tts import SynthesisRequest, get_provider

log = logging.getLogger(__name__)


class AudioJob(BaseModel):
    """One entry in data/audio/manifest.jsonl."""

    id: str                         # job id = hash(prompt_id, voice, rate, pitch)
    prompt_id: str
    prompt_text: str
    category: str
    voice_id: str
    rate: float
    pitch_st: float
    audio_path: str                 # relative to data_dir
    bytes_written: int
    sample_rate: int
    status: str = "synthesized"     # synthesized | failed
    error: str = ""
    created_at: str = ""


def _job_id(prompt_id: str, voice_id: str, rate: float, pitch_st: float) -> str:
    key = f"{prompt_id}::{voice_id}::r{rate:.3f}::p{pitch_st:.2f}"
    return "a_" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _read_audio_manifest(path: Path) -> list[AudioJob]:
    if not path.exists():
        return []
    out: list[AudioJob] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            out.append(AudioJob.model_validate_json(line))
    return out


def _append_audio_manifest(path: Path, job: AudioJob) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(job.model_dump_json() + "\n")


def _pick_voice(
    rng: random.Random,
    voices: list[tuple[str, float]],  # [(voice_id, weight), ...]
) -> str:
    ids, weights = zip(*voices)
    return rng.choices(ids, weights=weights, k=1)[0]


def run_tts(
    cfg: Config,
    *,
    limit: int | None = None,
    only_accepted: bool = True,
) -> dict:
    """Synthesize audio for all accepted prompts not yet in the audio manifest.

    Returns summary dict: {planned, skipped, synthesized, failed, total_bytes}.
    """
    console = Console()
    prompts_path = cfg.data_dir / "prompts" / "manifest.jsonl"
    audio_manifest_path = cfg.data_dir / "audio" / "manifest.jsonl"

    prompts = read_manifest(prompts_path)
    accepted: list[PromptRecord] = [
        r for r in prompts if (not only_accepted) or r.verdict == "accept"
    ]
    if not accepted:
        console.print("[red]No accepted prompts in manifest.[/red]")
        return {"planned": 0, "skipped": 0, "synthesized": 0, "failed": 0, "total_bytes": 0}

    # Existing audio jobs (for resumability)
    done_ids = {j.id for j in _read_audio_manifest(audio_manifest_path)}

    rng = random.Random(cfg.run.seed)
    voices = [(v.id, v.weight) for v in cfg.tts.voices]
    rate_lo, rate_hi = cfg.tts.prosody.rate_jitter
    pitch_lo, pitch_hi = cfg.tts.prosody.pitch_jitter_st

    # Build job list — one TTS job per prompt, voice/prosody sampled deterministically per prompt
    pending: list[tuple[PromptRecord, str, float, float, str]] = []
    for r in accepted:
        # Deterministic per-prompt RNG so re-runs pick same voice/jitter
        per_rng = random.Random(int(r.id[2:], 16) ^ cfg.run.seed)
        voice_id = _pick_voice(per_rng, voices)
        rate = round(per_rng.uniform(rate_lo, rate_hi), 3)
        pitch = round(per_rng.uniform(pitch_lo, pitch_hi), 2)
        jid = _job_id(r.id, voice_id, rate, pitch)
        if jid in done_ids:
            continue
        pending.append((r, voice_id, rate, pitch, jid))

    if limit is not None:
        pending = pending[:limit]

    total = len(accepted)
    skipped = len(done_ids)
    planned = len(pending)
    console.print(
        f"[bold]TTS run[/bold] | accepted prompts: {total} | already done: {skipped} | "
        f"pending: {planned}"
    )

    if not pending:
        return {"planned": 0, "skipped": skipped, "synthesized": 0, "failed": 0, "total_bytes": 0}

    provider = get_provider(cfg.tts)
    synthesized = 0
    failed = 0
    total_bytes = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeElapsedColumn(),
        TimeRemainingColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("Synthesizing", total=planned)
        for record, voice_id, rate, pitch, jid in pending:
            audio_rel = Path("audio") / record.category / f"{jid}.wav"
            out_path = cfg.data_dir / audio_rel
            req = SynthesisRequest(
                text=record.text,
                voice_id=voice_id,
                rate=rate,
                pitch_st=pitch,
                sample_rate=cfg.tts.sample_rate,
                output_path=out_path,
            )
            now = datetime.now(timezone.utc).isoformat()
            try:
                result = provider.synthesize(req)
                job = AudioJob(
                    id=jid,
                    prompt_id=record.id,
                    prompt_text=record.text,
                    category=record.category,
                    voice_id=voice_id,
                    rate=rate,
                    pitch_st=pitch,
                    audio_path=str(audio_rel).replace("\\", "/"),
                    bytes_written=result.bytes_written,
                    sample_rate=cfg.tts.sample_rate,
                    status="synthesized",
                    created_at=now,
                )
                synthesized += 1
                total_bytes += result.bytes_written
            except Exception as e:
                log.warning("TTS failed for %s: %s", record.id, e)
                job = AudioJob(
                    id=jid,
                    prompt_id=record.id,
                    prompt_text=record.text,
                    category=record.category,
                    voice_id=voice_id,
                    rate=rate,
                    pitch_st=pitch,
                    audio_path="",
                    bytes_written=0,
                    sample_rate=cfg.tts.sample_rate,
                    status="failed",
                    error=str(e)[:300],
                    created_at=now,
                )
                failed += 1
            _append_audio_manifest(audio_manifest_path, job)
            progress.advance(task)

    provider.close()
    return {
        "planned": planned,
        "skipped": skipped,
        "synthesized": synthesized,
        "failed": failed,
        "total_bytes": total_bytes,
    }
