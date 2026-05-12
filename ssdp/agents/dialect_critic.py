from __future__ import annotations

from pydantic import BaseModel, Field

from ssdp.agents.base import Agent


class CriticItem(BaseModel):
    id: str
    text: str
    category: str
    char_count: int


class CriticInput(BaseModel):
    min_chars: int
    max_chars: int
    items: list[CriticItem]


class CriticVerdict(BaseModel):
    id: str
    verdict: str  # accept | reject | borderline
    reasons: list[str] = Field(default_factory=list)
    evidence: str = ""
    fix_suggestion: str = ""


class CriticOutput(BaseModel):
    verdicts: list[CriticVerdict]


class DialectCritic(Agent[CriticInput, CriticOutput]):
    prompt_name = "dialect_critic"
    input_schema = CriticInput
    output_schema = CriticOutput
    temperature = 0.1  # critic must be consistent

    def render_user(self, inp: CriticInput) -> str:
        lines = [
            f"Length bounds: min={inp.min_chars}, max={inp.max_chars} chars.",
            "",
            "Judge each prompt below. Return one verdict per item, same order.",
            "",
        ]
        for item in inp.items:
            lines.append(f"id={item.id} | category={item.category} | chars={item.char_count}")
            lines.append(f"  text: {item.text}")
        lines.append("")
        lines.append('Return JSON: {verdicts: [{id, verdict, reasons, evidence, fix_suggestion}, ...]}.')
        return "\n".join(lines)
