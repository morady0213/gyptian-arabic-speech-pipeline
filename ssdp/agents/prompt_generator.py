from __future__ import annotations

from pydantic import BaseModel, Field

from ssdp.agents.base import Agent


class GeneratorInput(BaseModel):
    category: str
    category_description: str
    count: int
    min_chars: int
    max_chars: int
    avoid_overlap_samples: list[str] = Field(default_factory=list)


class GeneratedPrompt(BaseModel):
    text: str
    category: str
    intended_length_class: str  # short | medium | long


class GeneratorOutput(BaseModel):
    prompts: list[GeneratedPrompt]


class PromptGenerator(Agent[GeneratorInput, GeneratorOutput]):
    prompt_name = "generator"
    input_schema = GeneratorInput
    output_schema = GeneratorOutput
    temperature = 0.85  # diversity matters more than consistency here

    def render_user(self, inp: GeneratorInput) -> str:
        parts = [
            f"Category: {inp.category}",
            f"Category description: {inp.category_description}",
            f"Generate {inp.count} distinct Egyptian Arabic prompts in this category.",
            f"Length: between {inp.min_chars} and {inp.max_chars} characters.",
            "Mix short and medium lengths within this batch.",
        ]
        if inp.avoid_overlap_samples:
            parts.append("")
            parts.append("Avoid duplicating or mirroring these existing prompts:")
            for s in inp.avoid_overlap_samples[:10]:
                parts.append(f"- {s}")
        parts.append("")
        parts.append("Return JSON: {prompts: [{text, category, intended_length_class}, ...]}.")
        return "\n".join(parts)
