from __future__ import annotations

from ssdp.tools.allocator import plan_batch


def test_no_gaps_returns_empty():
    assert plan_batch({"a": 0, "b": 0}, batch_size=10) == []


def test_sum_equals_batch_when_capacity():
    gaps = {"a": 10, "b": 10, "c": 10}
    allocs = plan_batch(gaps, batch_size=9)
    assert sum(a.count for a in allocs) == 9
    assert {a.category for a in allocs} <= {"a", "b", "c"}


def test_sum_capped_by_total_gap():
    gaps = {"a": 2, "b": 1}
    allocs = plan_batch(gaps, batch_size=10)
    assert sum(a.count for a in allocs) == 3


def test_floor_at_one():
    # Tiny gap should still get >=1 slot, not 0.
    gaps = {"a": 100, "b": 1}
    allocs = plan_batch(gaps, batch_size=10)
    by_cat = {a.category: a.count for a in allocs}
    assert by_cat.get("b", 0) >= 1


def test_diversity_cap():
    # One big-gap category should be clipped to <=60% of batch.
    gaps = {"a": 100, "b": 1, "c": 1, "d": 1}
    allocs = plan_batch(gaps, batch_size=10)
    by_cat = {a.category: a.count for a in allocs}
    assert by_cat["a"] <= 6  # 60% of 10
    assert sum(by_cat.values()) <= 10


def test_idempotent_signature():
    # Same inputs -> same outputs (deterministic).
    gaps = {"a": 5, "b": 3, "c": 7}
    a1 = plan_batch(gaps, batch_size=8)
    a2 = plan_batch(gaps, batch_size=8)
    assert [(a.category, a.count) for a in a1] == [(a.category, a.count) for a in a2]
