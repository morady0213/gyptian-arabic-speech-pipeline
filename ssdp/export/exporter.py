"""
Final dataset export.

Acceptance rule:
  Final = audio_job is synthesized AND (judge=accept OR human=accept) AND
          (human verdict is not 'reject').

We produce three outputs side-by-side in data/exports/<run_name>/:

1. **JSONL manifest** (`dataset.jsonl`): one record per clip with everything
   downstream needs (text, audio path, voice, ASR, WER, verdicts, audio metrics).
   This is our canonical artifact — every other format is derived from it.

2. **LJSpeech-style** (`metadata.csv`, `wavs/`): the lingua franca of STT/TTS
   fine-tuning toolchains (Whisper, Coqui, Tortoise, etc.). One CSV row per clip:
   `id|text|normalized_text`. WAVs copied to `wavs/`.

3. **HuggingFace `datasets`** (`dataset_info.json` + parquet shard): drop-in
   loadable with `datasets.load_from_disk(...)`. Most convenient for HF
   Transformers / Whisper fine-tuning pipelines.

Why three? Different consumers prefer different formats. JSONL is the source of
truth; the other two are conveniences that we generate from it.
"""
from __future__ import annotations

import csv
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from rich.console import Console

from ssdp.config import Config
from ssdp.jobs.qa_runner import QaRecord, _read_quality_manifest
from ssdp.jobs.tts_runner import _read_audio_manifest

log = logging.getLogger(__name__)


@dataclass
class FinalRow:
    id: str
    prompt_id: str
    text: str
    category: str
    voice_id: str
    audio_path_rel: str          # relative to export root (so it's portable)
    audio_path_abs: Path         # absolute source for copy
    sample_rate: int
    duration_s: float
    rate: float
    pitch_st: float
    asr_text: str
    asr_language: str
    wer: float
    cer: float
    rms: float
    silence_ratio: float
    judge_verdict: str
    judge_confidence: float
    judge_reason: str
    judge_note: str
    human_verdict: str           # "" if not reviewed
    human_note: str


def _load_human_labels(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    out: dict[str, dict] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            out[row["audio_job_id"]] = row
    return out


def _accept_final(judge: str, human: str) -> bool:
    if human == "reject":
        return False
    return judge == "accept" or human == "accept"


def collect_final(cfg: Config) -> list[FinalRow]:
    audio_jobs = {j.id: j for j in _read_audio_manifest(cfg.data_dir / "audio" / "manifest.jsonl")}
    quality = _read_quality_manifest(cfg.data_dir / "quality" / "manifest.jsonl")
    human = _load_human_labels(cfg.data_dir / "reviewed" / "human_labels.jsonl")

    rows: list[FinalRow] = []
    for q in quality:
        aj = audio_jobs.get(q.audio_job_id)
        if aj is None or aj.status != "synthesized":
            continue
        h = human.get(q.audio_job_id, {})
        hv = h.get("verdict", "")
        if not _accept_final(q.verdict, hv):
            continue
        abs_path = cfg.data_dir / aj.audio_path
        rows.append(
            FinalRow(
                id=q.audio_job_id,
                prompt_id=q.prompt_id,
                text=q.prompt_text,
                category=aj.category,
                voice_id=aj.voice_id,
                audio_path_rel=f"wavs/{q.audio_job_id}.wav",
                audio_path_abs=abs_path,
                sample_rate=q.sample_rate,
                duration_s=q.duration_s,
                rate=aj.rate,
                pitch_st=aj.pitch_st,
                asr_text=q.asr_text,
                asr_language=q.asr_language,
                wer=q.wer,
                cer=q.cer,
                rms=q.rms,
                silence_ratio=q.silence_ratio,
                judge_verdict=q.verdict,
                judge_confidence=q.confidence,
                judge_reason=q.primary_reason,
                judge_note=q.note,
                human_verdict=hv,
                human_note=h.get("note", ""),
            )
        )
    return rows


def _row_to_dict(r: FinalRow) -> dict:
    d = r.__dict__.copy()
    d.pop("audio_path_abs", None)
    return d


def _write_jsonl(rows: Iterable[FinalRow], out_dir: Path) -> Path:
    path = out_dir / "dataset.jsonl"
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(_row_to_dict(r), ensure_ascii=False) + "\n")
    return path


def _write_ljspeech(rows: list[FinalRow], out_dir: Path) -> Path:
    wavs_dir = out_dir / "wavs"
    wavs_dir.mkdir(parents=True, exist_ok=True)
    for r in rows:
        dest = wavs_dir / f"{r.id}.wav"
        if not dest.exists():
            shutil.copy2(r.audio_path_abs, dest)
    meta = out_dir / "metadata.csv"
    with meta.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="|", lineterminator="\n")
        for r in rows:
            w.writerow([r.id, r.text, r.text])
    return meta


def _write_hf(rows: list[FinalRow], out_dir: Path) -> Path | None:
    """Write HuggingFace datasets format if `datasets` is installed.

    Newer `datasets` versions reject string paths in an Audio-typed column at
    cast time. We build the dataset from per-row dicts that already carry the
    correct `{audio: <path>}` shape and let from_dict do the casting.
    """
    try:
        from datasets import Audio, Dataset, Features, Value
    except ImportError:
        log.warning("`datasets` not installed — skipping HF export.")
        return None
    try:
        # Construct columns. HF Audio() accepts string paths via from_dict when
        # the feature is declared up front.
        cols: dict[str, list] = {k: [] for k in _row_to_dict(rows[0])}
        cols["audio"] = []
        for r in rows:
            d = _row_to_dict(r)
            for k, v in d.items():
                cols[k].append(v)
            cols["audio"].append(str((out_dir / r.audio_path_rel).resolve()))

        # Declare features explicitly so cast happens at load time, not save.
        features = Features({
            **{k: Value("string") if isinstance(v[0], str) else (
                Value("float64") if isinstance(v[0], float) else
                Value("int64") if isinstance(v[0], int) else Value("string")
            ) for k, v in cols.items() if k != "audio"},
            "audio": Audio(sampling_rate=16000),
        })
        ds = Dataset.from_dict(cols, features=features)
        hf_path = out_dir / "hf_dataset"
        ds.save_to_disk(str(hf_path))
        return hf_path
    except Exception as e:
        log.warning("HF export failed (JSONL + LJSpeech are still canonical): %s", str(e)[:200])
        return None


def export(cfg: Config) -> dict:
    console = Console()
    rows = collect_final(cfg)
    if not rows:
        console.print("[red]No accepted samples to export.[/red]")
        return {"exported": 0}

    out_dir = cfg.data_dir / "exports" / cfg.run.name
    out_dir.mkdir(parents=True, exist_ok=True)

    jsonl_path = _write_jsonl(rows, out_dir)
    ljs_path = _write_ljspeech(rows, out_dir)
    hf_path = _write_hf(rows, out_dir)

    console.print(f"[bold green]Exported {len(rows)} clips to {out_dir}[/bold green]")
    console.print(f"  JSONL manifest: {jsonl_path}")
    console.print(f"  LJSpeech metadata: {ljs_path}")
    if hf_path:
        console.print(f"  HF datasets: {hf_path}")

    summary = {
        "exported": len(rows),
        "out_dir": str(out_dir),
        "jsonl": str(jsonl_path),
        "ljspeech_metadata": str(ljs_path),
        "hf_dataset": str(hf_path) if hf_path else None,
        "by_category": {},
        "by_voice": {},
    }
    for r in rows:
        summary["by_category"][r.category] = summary["by_category"].get(r.category, 0) + 1
        summary["by_voice"][r.voice_id] = summary["by_voice"].get(r.voice_id, 0) + 1
    return summary
