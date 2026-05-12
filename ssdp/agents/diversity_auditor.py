from __future__ import annotations

from pydantic import BaseModel, Field

from ssdp.agents.base import Agent


class CategoryStat(BaseModel):
    name: str
    accepted: int
    target: int
    length_dist: dict[str, int] = Field(default_factory=dict)  # short/medium/long counts


class TrigramStat(BaseModel):
    trigram: str
    count: int


class AuditorInput(BaseModel):
    categories: list[CategoryStat]
    top_trigrams: list[TrigramStat]
    samples_per_category: dict[str, list[str]] = Field(default_factory=dict)


class Gap(BaseModel):
    category: str
    kind: str  # count | length | repetition | register | topic
    severity: str  # low | med | high
    note: str


class AuditorOutput(BaseModel):
    gaps: list[Gap] = Field(default_factory=list)
    should_replan: bool = False
    recommended_focus: list[str] = Field(default_factory=list)


class DiversityAuditor(Agent[AuditorInput, AuditorOutput]):
    prompt_name = "diversity_auditor"
    input_schema = AuditorInput
    output_schema = AuditorOutput
    temperature = 0.2

    def render_user(self, inp: AuditorInput) -> str:
        lines = ["Corpus summary:", "", "Categories (accepted / target, length distribution):"]
        for c in inp.categories:
            ld = ", ".join(f"{k}={v}" for k, v in c.length_dist.items()) or "—"
            lines.append(f"- {c.name}: {c.accepted}/{c.target} | lengths: {ld}")
        lines.append("")
        lines.append("Top 20 trigrams (repetition risk if any exceed 15% of any category):")
        for tg in inp.top_trigrams:
            lines.append(f"- ({tg.count}) {tg.trigram}")
        lines.append("")
        lines.append("Samples per category (for flavor only, do not re-judge dialect quality):")
        for cat, samples in inp.samples_per_category.items():
            lines.append(f"  [{cat}]")
            for s in samples:
                lines.append(f"    - {s}")
        lines.append("")
        lines.append("Return JSON with gaps, should_replan, recommended_focus.")
        return "\n".join(lines)
