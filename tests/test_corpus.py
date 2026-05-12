from __future__ import annotations

from pathlib import Path

from ssdp.tools.corpus import (
    PromptRecord,
    append_manifest,
    count_by_category,
    length_bucket,
    read_manifest,
    stable_id,
    tokenize,
    top_trigrams,
)


def _rec(text: str, category: str, verdict: str = "accept") -> PromptRecord:
    pid = stable_id(text, category)
    return PromptRecord(
        id=pid,
        text=text,
        category=category,
        char_count=len(text),
        word_count=len(tokenize(text)),
        verdict=verdict,
    )


def test_stable_id_deterministic():
    a = stable_id("hi", "x")
    b = stable_id("hi", "x")
    c = stable_id("hi", "y")
    assert a == b
    assert a != c


def test_manifest_idempotent_append(tmp_path: Path):
    p = tmp_path / "m.jsonl"
    rs = [_rec("hello", "x"), _rec("world", "x")]
    n1 = append_manifest(p, rs)
    n2 = append_manifest(p, rs)  # re-append should write 0
    assert n1 == 2
    assert n2 == 0
    assert len(read_manifest(p)) == 2


def test_count_by_category_only_accepted():
    rs = [
        _rec("a", "x", "accept"),
        _rec("b", "x", "reject"),
        _rec("c", "y", "accept"),
    ]
    counts = count_by_category(rs, only_accepted=True)
    assert counts == {"x": 1, "y": 1}


def test_length_bucket_boundaries():
    assert length_bucket(10) == "short"
    assert length_bucket(80) == "medium"
    assert length_bucket(200) == "long"


def test_top_trigrams_uses_arabic_tokenizer():
    rs = [
        _rec("إيه يا كبير، أنا بتفرج", "x"),
        _rec("إيه يا كبير، أنا بشتغل", "x"),
    ]
    trigs = top_trigrams(rs, top_k=3)
    # First trigram across both prompts should appear twice
    counts = dict(trigs)
    assert any(c >= 2 for c in counts.values())
