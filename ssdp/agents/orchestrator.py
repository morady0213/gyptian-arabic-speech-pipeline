"""
Pipeline Orchestrator — the deep agent that runs the prompt-curation crew.

Default mode: plan-then-execute.
  1. Read manifest -> compute gaps.
  2. Planner -> produces allocations for this batch.
  3. For each allocation:
       Generator(category, count) -> candidates
       Critic(candidates) -> verdicts
       Append to manifest.
  4. Auditor -> corpus review, surface gaps for human.
  5. Optional: if `allow_replan` and auditor says should_replan, run one more
     planning round (bounded autonomy — never an infinite loop).

The orchestrator treats the JSONL manifest as durable memory. Re-runs are safe:
content-hash IDs make appends idempotent.
"""
from __future__ import annotations

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path

from rich.console import Console

from ssdp.agents.dialect_critic import (
    CriticInput,
    CriticItem,
    DialectCritic,
)
from ssdp.agents.diversity_auditor import (
    AuditorInput,
    CategoryStat,
    DiversityAuditor,
    TrigramStat,
)
from ssdp.agents.prompt_generator import (
    GeneratorInput,
    PromptGenerator,
)
from ssdp.config import Config
from ssdp.llm import get_client
from ssdp.tools.allocator import plan_batch
from ssdp.tools.corpus import (
    PromptRecord,
    append_manifest,
    compute_gaps,
    count_by_category,
    length_distribution,
    read_manifest,
    sample_per_category,
    stable_id,
    tokenize,
    top_trigrams,
)

log = logging.getLogger(__name__)


class PromptOrchestrator:
    def __init__(self, cfg: Config, *, allow_replan: bool = False):
        self.cfg = cfg
        self.allow_replan = allow_replan
        self.console = Console()
        self.llm = get_client(cfg.llm)
        # Note: allocator is deterministic (ssdp.tools.allocator) — LLM is the wrong
        # tool for arithmetic. Real agents are below (judgment-bound roles).
        self.generator = PromptGenerator(self.llm)
        self.critic = DialectCritic(self.llm)
        self.auditor = DiversityAuditor(self.llm)

    def close(self) -> None:
        self.llm.close()

    # ------------------------------------------------------- public

    def run(self, target_total: int | None = None) -> dict:
        """Run the prompt curation pipeline. Returns a summary dict."""
        manifest_path = self.cfg.data_dir / "prompts" / "manifest.jsonl"
        cat_map = {c.name: c for c in self.cfg.prompts.categories}

        # If a smaller target_total override is provided (e.g. smoke test),
        # scale per-category targets proportionally.
        if target_total is not None and target_total < self.cfg.prompts.final_target:
            scale = target_total / self.cfg.prompts.final_target
            scaled_targets = {n: max(1, int(c.target * scale)) for n, c in cat_map.items()}
        else:
            scaled_targets = {n: c.target for n, c in cat_map.items()}

        replans_remaining = 1 if self.allow_replan else 0
        batches_run = 0
        max_batches = 12  # hard safety cap

        while batches_run < max_batches:
            existing = read_manifest(manifest_path)
            current_counts = count_by_category(existing, only_accepted=True)
            gaps = compute_gaps(scaled_targets, current_counts)

            if sum(gaps.values()) == 0:
                self.console.print("[green]All category targets met.[/green]")
                break

            batch_size = min(self.cfg.prompts.batch_size, sum(gaps.values()))
            self.console.print(
                f"[bold]Batch {batches_run+1}[/bold] | gaps remaining: {sum(gaps.values())} | "
                f"allocator planning batch of {batch_size}"
            )
            allocations = plan_batch(gaps, batch_size)
            if not allocations:
                self.console.print("[green]Allocator: nothing left to do.[/green]")
                break

            self._execute_plan(allocations, manifest_path, cat_map, existing)
            batches_run += 1

        # Final audit
        audit = self._audit(manifest_path, scaled_targets, cat_map)
        if audit.should_replan and replans_remaining > 0 and batches_run < max_batches:
            self.console.print("[yellow]Auditor flagged gaps; running one bounded re-plan.[/yellow]")
            replans_remaining -= 1
            # Recursive single pass — the loop above also has max_batches as hard cap.
            self.run(target_total=target_total)
            audit = self._audit(manifest_path, scaled_targets, cat_map)

        final_records = read_manifest(manifest_path)
        final_counts = count_by_category(final_records, only_accepted=True)
        return {
            "batches_run": batches_run,
            "accepted_total": sum(final_counts.values()),
            "counts_by_category": final_counts,
            "audit_gaps": [g.model_dump() for g in audit.gaps],
            "should_replan": audit.should_replan,
        }

    # ------------------------------------------------------- internals

    def _execute_plan(self, allocations, manifest_path: Path, cat_map: dict, existing: list[PromptRecord]) -> None:
        # Build an overlap-sample map once
        samples = sample_per_category(existing, k=8, only_accepted=False)

        for alloc in allocations:
            cat = alloc.category
            if cat not in cat_map:
                log.warning("Planner produced unknown category: %s", cat)
                continue

            self.console.print(f"  -> Generating {alloc.count} for [cyan]{cat}[/cyan] ({alloc.rationale})")
            gen_out = self.generator.run(
                GeneratorInput(
                    category=cat,
                    category_description=cat_map[cat].description,
                    count=alloc.count,
                    min_chars=self.cfg.prompts.min_chars_per_prompt,
                    max_chars=self.cfg.prompts.max_chars_per_prompt,
                    avoid_overlap_samples=samples.get(cat, []),
                )
            )
            # Dedupe within batch and against existing by content hash.
            # Also clip to requested count — generators sometimes over-produce.
            existing_ids = {r.id for r in read_manifest(manifest_path)}
            seen_in_batch: set[str] = set()
            candidates: list[PromptRecord] = []
            batch_id = uuid.uuid4().hex[:8]
            now = datetime.now(timezone.utc).isoformat()
            for p in gen_out.prompts[: alloc.count]:
                if p.category != cat:
                    # Generator drifted; keep but tag the actual category from plan
                    p.category = cat
                pid = stable_id(p.text, cat)
                if pid in existing_ids or pid in seen_in_batch:
                    continue
                seen_in_batch.add(pid)
                candidates.append(
                    PromptRecord(
                        id=pid,
                        text=p.text.strip(),
                        category=cat,
                        intended_length_class=p.intended_length_class,
                        char_count=len(p.text.strip()),
                        word_count=len(tokenize(p.text)),
                        generator_model=self.cfg.llm.model,
                        batch_id=batch_id,
                        created_at=now,
                    )
                )

            if not candidates:
                self.console.print("    [yellow]no new candidates after dedupe[/yellow]")
                continue

            # Critic pass
            self.console.print(f"    Critic judging {len(candidates)}…")
            crit_out = self.critic.run(
                CriticInput(
                    min_chars=self.cfg.prompts.min_chars_per_prompt,
                    max_chars=self.cfg.prompts.max_chars_per_prompt,
                    items=[
                        CriticItem(id=r.id, text=r.text, category=r.category, char_count=r.char_count)
                        for r in candidates
                    ],
                )
            )
            verdict_by_id = {v.id: v for v in crit_out.verdicts}
            for r in candidates:
                v = verdict_by_id.get(r.id)
                if v is None:
                    r.verdict = "borderline"
                    r.verdict_reasons = ["critic_no_verdict"]
                else:
                    r.verdict = v.verdict
                    r.verdict_reasons = v.reasons
                    r.verdict_evidence = v.evidence
                    r.fix_suggestion = v.fix_suggestion

            accepted = sum(1 for r in candidates if r.verdict == "accept")
            rejected = sum(1 for r in candidates if r.verdict == "reject")
            borderline = sum(1 for r in candidates if r.verdict == "borderline")
            n_written = append_manifest(manifest_path, candidates)
            self.console.print(
                f"    [green]accept={accepted}[/green] / [red]reject={rejected}[/red] / "
                f"[yellow]borderline={borderline}[/yellow] | wrote {n_written} new"
            )

    def _audit(self, manifest_path: Path, targets: dict[str, int], cat_map: dict):
        records = read_manifest(manifest_path)
        counts = count_by_category(records, only_accepted=True)
        ld = length_distribution(records, only_accepted=True)
        trigs = top_trigrams(records, top_k=20, only_accepted=True)
        samples = sample_per_category(records, k=5, only_accepted=True)

        cat_stats = [
            CategoryStat(
                name=name,
                accepted=counts.get(name, 0),
                target=targets[name],
                length_dist=ld.get(name, {}),
            )
            for name in targets
        ]
        return self.auditor.run(
            AuditorInput(
                categories=cat_stats,
                top_trigrams=[TrigramStat(trigram=t, count=c) for t, c in trigs],
                samples_per_category=samples,
            )
        )
