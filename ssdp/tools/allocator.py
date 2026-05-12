"""
Deterministic batch allocator.

Used by the orchestrator to plan the next batch from gaps. We deliberately
do NOT use an LLM here: it's arithmetic, the LLM is the wrong tool, and
deterministic code is faster, free, and testable.

Rules:
- Categories with non-zero gap get a proportional share of the batch.
- Each non-zero-gap category gets at least 1 slot (no starvation).
- No category gets more than 60% of the batch (diversity cap).
- Sum of allocations == batch_size (after rounding, we backfill / trim).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Allocation:
    category: str
    count: int
    rationale: str


def plan_batch(
    gaps: dict[str, int],
    batch_size: int,
    *,
    diversity_cap_pct: float = 0.60,
) -> list[Allocation]:
    """Return a list of (category, count) allocations summing to batch_size.

    If total gap < batch_size, allocates only what's needed (sum <= batch_size).
    """
    nonzero = {k: v for k, v in gaps.items() if v > 0}
    if not nonzero:
        return []

    total_gap = sum(nonzero.values())
    target_total = min(batch_size, total_gap)
    # Cap must not make allocation impossible: with k non-empty categories,
    # the lower bound for cap is ceil(target_total / k) — otherwise even an
    # even split would be over-capped.
    n_nonzero = len(nonzero)
    min_required_cap = -(-target_total // n_nonzero)  # ceil division
    cap = max(1, min_required_cap, int(target_total * diversity_cap_pct))

    # First pass: proportional, with floor=1 and cap.
    raw = {k: max(1, round(target_total * v / total_gap)) for k, v in nonzero.items()}
    raw = {k: min(v, cap, nonzero[k]) for k, v in raw.items()}

    # Reconcile sum
    diff = target_total - sum(raw.values())
    if diff > 0:
        # Distribute extra slots to categories with largest remaining gap (not at cap)
        for k in sorted(nonzero, key=lambda x: nonzero[x], reverse=True):
            if diff == 0:
                break
            room = min(nonzero[k] - raw[k], cap - raw[k])
            if room > 0:
                take = min(room, diff)
                raw[k] += take
                diff -= take
    elif diff < 0:
        # Trim from largest allocations
        for k in sorted(raw, key=lambda x: raw[x], reverse=True):
            if diff == 0:
                break
            take = min(raw[k] - 1, -diff)  # never reduce below 1
            if take > 0:
                raw[k] -= take
                diff += take
            if raw[k] == 0:
                raw.pop(k)

    return [
        Allocation(category=k, count=v, rationale=f"gap={nonzero[k]}, prop_alloc={v}")
        for k, v in raw.items()
        if v > 0
    ]
