"""
Corpus tools: read/write JSONL manifests, compute stats, gap analysis.

The corpus manifest is the durable agent memory. All stages read/write here.
Idempotent: re-running a stage is safe; existing IDs are skipped.
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Iterator

from pydantic import BaseModel, Field


class PromptRecord(BaseModel):
    """A single accepted-or-rejected prompt in the corpus manifest."""

    id: str
    text: str
    category: str
    intended_length_class: str = "medium"
    char_count: int
    word_count: int
    # Critic verdict
    verdict: str = "pending"          # pending | accept | reject | borderline
    verdict_reasons: list[str] = Field(default_factory=list)
    verdict_evidence: str = ""
    fix_suggestion: str = ""
    # Provenance
    generator_model: str = ""
    batch_id: str = ""
    created_at: str = ""


def stable_id(text: str, category: str) -> str:
    """Content-hash ID. Same (text, category) -> same id -> idempotent."""
    h = hashlib.sha256(f"{category}::{text}".encode("utf-8")).hexdigest()
    return f"p_{h[:16]}"


def read_manifest(path: Path) -> list[PromptRecord]:
    if not path.exists():
        return []
    records: list[PromptRecord] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            records.append(PromptRecord.model_validate_json(line))
    return records


def append_manifest(path: Path, records: Iterable[PromptRecord]) -> int:
    """Append new records, skipping IDs that already exist. Returns count written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    existing = {r.id for r in read_manifest(path)}
    n_written = 0
    with path.open("a", encoding="utf-8") as f:
        for r in records:
            if r.id in existing:
                continue
            f.write(r.model_dump_json() + "\n")
            existing.add(r.id)
            n_written += 1
    return n_written


def rewrite_manifest(path: Path, records: Iterable[PromptRecord]) -> None:
    """Overwrite manifest with the given records (used when verdicts update)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(r.model_dump_json() + "\n")
    tmp.replace(path)


# ------------------------------------------------------------ stats / gaps


def count_by_category(records: list[PromptRecord], *, only_accepted: bool = True) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for r in records:
        if only_accepted and r.verdict != "accept":
            continue
        counts[r.category] += 1
    return dict(counts)


def length_bucket(char_count: int) -> str:
    if char_count < 40:
        return "short"
    if char_count < 120:
        return "medium"
    return "long"


def length_distribution(
    records: list[PromptRecord], *, only_accepted: bool = True
) -> dict[str, dict[str, int]]:
    """Per-category length-bucket counts."""
    dist: dict[str, Counter[str]] = defaultdict(Counter)
    for r in records:
        if only_accepted and r.verdict != "accept":
            continue
        dist[r.category][length_bucket(r.char_count)] += 1
    return {k: dict(v) for k, v in dist.items()}


_TOKEN_RE = re.compile(r"[؀-ۿ]+|[A-Za-z]+|\d+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text)


def top_trigrams(
    records: list[PromptRecord], *, top_k: int = 20, only_accepted: bool = True
) -> list[tuple[str, int]]:
    counter: Counter[str] = Counter()
    for r in records:
        if only_accepted and r.verdict != "accept":
            continue
        toks = tokenize(r.text)
        for i in range(len(toks) - 2):
            counter[" ".join(toks[i : i + 3])] += 1
    return counter.most_common(top_k)


def sample_per_category(
    records: list[PromptRecord], *, k: int = 5, only_accepted: bool = True
) -> dict[str, list[str]]:
    """Return up to k example prompt strings per category (deterministic by order)."""
    out: dict[str, list[str]] = defaultdict(list)
    for r in records:
        if only_accepted and r.verdict != "accept":
            continue
        if len(out[r.category]) < k:
            out[r.category].append(r.text)
    return dict(out)


def compute_gaps(
    targets: dict[str, int], current_counts: dict[str, int]
) -> dict[str, int]:
    return {cat: max(0, t - current_counts.get(cat, 0)) for cat, t in targets.items()}
