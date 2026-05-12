"""SSDP CLI — `ssdp <stage> ...`."""
from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.logging import RichHandler
from rich.table import Table

from ssdp.config import load_config


def _setup_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(message)s",
        datefmt="[%X]",
        handlers=[RichHandler(rich_tracebacks=True, show_path=False)],
    )


@click.group()
@click.option("--config", "-c", "config_path", default=None, help="Path to config YAML")
@click.option("--verbose", "-v", is_flag=True, help="Verbose logging")
@click.pass_context
def main(ctx: click.Context, config_path: str | None, verbose: bool) -> None:
    """Synthetic Speech Data Pipeline for Egyptian Arabic STT."""
    _setup_logging(verbose)
    ctx.ensure_object(dict)
    ctx.obj["cfg"] = load_config(config_path)


# ---------------------------------------------------------------- prompts

@main.group()
def prompts() -> None:
    """Prompt curation stage."""


@prompts.command("generate")
@click.option("--target", type=int, default=None, help="Override total target count (smoke tests)")
@click.option("--allow-replan", is_flag=True, help="Allow one bounded re-plan after audit")
@click.pass_context
def prompts_generate(ctx: click.Context, target: int | None, allow_replan: bool) -> None:
    """Run the agentic prompt curation pipeline."""
    from ssdp.agents.orchestrator import PromptOrchestrator

    cfg = ctx.obj["cfg"]
    orch = PromptOrchestrator(cfg, allow_replan=allow_replan)
    try:
        summary = orch.run(target_total=target)
    finally:
        orch.close()

    console = Console()
    console.rule("[bold]Pipeline summary")
    console.print(f"Batches run: {summary['batches_run']}")
    console.print(f"Accepted total: [bold green]{summary['accepted_total']}[/bold green]")

    table = Table(title="Accepted by category")
    table.add_column("Category", style="cyan")
    table.add_column("Count", justify="right", style="green")
    for cat, n in sorted(summary["counts_by_category"].items()):
        table.add_row(cat, str(n))
    console.print(table)

    if summary["audit_gaps"]:
        console.print("[yellow]Audit gaps:[/yellow]")
        for g in summary["audit_gaps"]:
            console.print(f"  - [{g['severity']}] {g['category']} / {g['kind']}: {g['note']}")


@prompts.command("stats")
@click.pass_context
def prompts_stats(ctx: click.Context) -> None:
    """Print stats on the current prompt manifest."""
    from ssdp.tools.corpus import (
        count_by_category,
        length_distribution,
        read_manifest,
        top_trigrams,
    )

    cfg = ctx.obj["cfg"]
    path = cfg.data_dir / "prompts" / "manifest.jsonl"
    records = read_manifest(path)
    if not records:
        click.echo("No manifest yet.")
        return

    accepted = sum(1 for r in records if r.verdict == "accept")
    rejected = sum(1 for r in records if r.verdict == "reject")
    borderline = sum(1 for r in records if r.verdict == "borderline")
    click.echo(f"Total records: {len(records)} | accept={accepted} reject={rejected} borderline={borderline}")
    click.echo("Counts by category (accepted):")
    for k, v in sorted(count_by_category(records).items()):
        click.echo(f"  {k}: {v}")
    click.echo("Length distribution:")
    for cat, dist in sorted(length_distribution(records).items()):
        click.echo(f"  {cat}: {dist}")
    click.echo("Top trigrams:")
    for t, c in top_trigrams(records, top_k=10):
        click.echo(f"  ({c}) {t}")


@prompts.command("show")
@click.option("--category", "-cat", default=None)
@click.option("--verdict", "-v", default="accept")
@click.option("--limit", "-n", default=10)
@click.pass_context
def prompts_show(ctx: click.Context, category: str | None, verdict: str, limit: int) -> None:
    """Show sample prompts from the manifest."""
    from ssdp.tools.corpus import read_manifest

    cfg = ctx.obj["cfg"]
    records = read_manifest(cfg.data_dir / "prompts" / "manifest.jsonl")
    filtered = [
        r for r in records
        if (category is None or r.category == category) and r.verdict == verdict
    ]
    for r in filtered[:limit]:
        click.echo(f"[{r.category}] {r.text}")


# ---------------------------------------------------------------- tts

@main.group()
def tts() -> None:
    """TTS synthesis stage."""


@tts.command("run")
@click.option("--limit", type=int, default=None, help="Cap number of new clips (smoke tests)")
@click.pass_context
def tts_run(ctx: click.Context, limit: int | None) -> None:
    """Synthesize audio for accepted prompts (idempotent / resumable)."""
    from ssdp.jobs.tts_runner import run_tts

    cfg = ctx.obj["cfg"]
    summary = run_tts(cfg, limit=limit)

    console = Console()
    console.rule("[bold]TTS summary")
    console.print(f"Planned: {summary['planned']}")
    console.print(f"Skipped (cached): {summary['skipped']}")
    console.print(f"Synthesized: [bold green]{summary['synthesized']}[/bold green]")
    console.print(f"Failed: [bold red]{summary['failed']}[/bold red]")
    console.print(f"Total bytes: {summary['total_bytes']:,}")


@tts.command("stats")
@click.pass_context
def tts_stats(ctx: click.Context) -> None:
    """Print stats on the current audio manifest."""
    from ssdp.jobs.tts_runner import _read_audio_manifest

    cfg = ctx.obj["cfg"]
    path = cfg.data_dir / "audio" / "manifest.jsonl"
    jobs = _read_audio_manifest(path)
    if not jobs:
        click.echo("No audio manifest yet.")
        return
    total = len(jobs)
    synth = sum(1 for j in jobs if j.status == "synthesized")
    failed = sum(1 for j in jobs if j.status == "failed")
    click.echo(f"Total jobs: {total} | synthesized={synth} failed={failed}")
    by_voice: dict[str, int] = {}
    by_category: dict[str, int] = {}
    total_bytes = 0
    for j in jobs:
        if j.status != "synthesized":
            continue
        by_voice[j.voice_id] = by_voice.get(j.voice_id, 0) + 1
        by_category[j.category] = by_category.get(j.category, 0) + 1
        total_bytes += j.bytes_written
    click.echo(f"Total audio bytes: {total_bytes:,}")
    click.echo("By voice:")
    for k, v in sorted(by_voice.items()):
        click.echo(f"  {k}: {v}")
    click.echo("By category:")
    for k, v in sorted(by_category.items()):
        click.echo(f"  {k}: {v}")


# ---------------------------------------------------------------- qa

@main.group()
def qa() -> None:
    """Quality-assessment stage (Whisper + audio metrics + dialect-aware judge)."""


@qa.command("run")
@click.option("--limit", type=int, default=None, help="Cap number of new judgements")
@click.pass_context
def qa_run(ctx: click.Context, limit: int | None) -> None:
    """Judge synthesized audio with Whisper + dialect-aware QA agent."""
    from ssdp.jobs.qa_runner import run_qa

    cfg = ctx.obj["cfg"]
    summary = run_qa(cfg, limit=limit)

    console = Console()
    console.rule("[bold]QA summary")
    console.print(f"Judged: [bold green]{summary['judged']}[/bold green]")
    console.print(f"Failed: [bold red]{summary['failed']}[/bold red]")


@qa.command("stats")
@click.pass_context
def qa_stats(ctx: click.Context) -> None:
    """Print stats on the QA manifest."""
    from ssdp.jobs.qa_runner import _read_quality_manifest

    cfg = ctx.obj["cfg"]
    records = _read_quality_manifest(cfg.data_dir / "quality" / "manifest.jsonl")
    if not records:
        click.echo("No QA manifest yet.")
        return
    total = len(records)
    by_verdict: dict[str, int] = {}
    by_reason: dict[str, int] = {}
    sum_wer = 0.0
    for r in records:
        by_verdict[r.verdict] = by_verdict.get(r.verdict, 0) + 1
        by_reason[r.primary_reason] = by_reason.get(r.primary_reason, 0) + 1
        sum_wer += r.wer
    click.echo(f"Total QA records: {total}")
    click.echo(f"Mean WER: {sum_wer / total:.3f}")
    click.echo("By verdict:")
    for k, v in sorted(by_verdict.items()):
        click.echo(f"  {k}: {v}")
    click.echo("By primary_reason:")
    for k, v in sorted(by_reason.items()):
        click.echo(f"  {k}: {v}")


# ---------------------------------------------------------------- review / export


@main.command("review")
@click.option("--port", default=None, type=int, help="Port for Streamlit")
@click.pass_context
def review_cmd(ctx: click.Context, port: int | None) -> None:
    """Launch the Streamlit review UI."""
    import subprocess
    import sys as _sys

    cfg = ctx.obj["cfg"]
    p = port or cfg.review.port
    app_path = Path(__file__).resolve().parent / "review" / "app.py"
    cmd = [
        _sys.executable, "-m", "streamlit", "run", str(app_path),
        "--server.port", str(p), "--",
    ]
    click.echo(f"Launching review UI on port {p}…")
    subprocess.run(cmd)


@main.command("export")
@click.pass_context
def export_cmd(ctx: click.Context) -> None:
    """Export the final accepted dataset (JSONL + LJSpeech + HF datasets)."""
    from ssdp.export.exporter import export

    cfg = ctx.obj["cfg"]
    summary = export(cfg)

    console = Console()
    console.rule("[bold]Export summary")
    console.print(f"Exported: [bold green]{summary['exported']}[/bold green] clips")
    console.print(f"Output dir: {summary.get('out_dir', '?')}")
    if summary.get("by_category"):
        table = Table(title="By category")
        table.add_column("Category", style="cyan")
        table.add_column("Count", justify="right", style="green")
        for cat, n in sorted(summary["by_category"].items()):
            table.add_row(cat, str(n))
        console.print(table)


if __name__ == "__main__":
    main()
