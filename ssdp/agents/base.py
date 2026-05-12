"""
Agent primitives.

Design intent (context engineering):
- Each agent is a small object with a *scoped* system prompt loaded from
  markdown, a typed input schema, and a typed output schema.
- Agents do NOT see each other's raw outputs. They receive curated summaries
  prepared by the Orchestrator (manifest stats, not raw corpora).
- Tools (in ssdp.tools) are plain Python functions an agent's runner can call.
  We deliberately do not implement open-ended tool-calling here — for SSDP,
  agents have well-defined I/O. Open-ended ReAct loops are reserved for the
  Orchestrator (see ssdp.agents.orchestrator).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Generic, TypeVar

from pydantic import BaseModel

from ssdp.llm.base import LLMClient

I = TypeVar("I", bound=BaseModel)
O = TypeVar("O", bound=BaseModel)

PROMPTS_DIR = Path(__file__).parent / "prompts"


def load_prompt(name: str) -> str:
    """Load a system prompt from ssdp/agents/prompts/<name>.md."""
    path = PROMPTS_DIR / f"{name}.md"
    if not path.exists():
        raise FileNotFoundError(f"Agent prompt not found: {path}")
    return path.read_text(encoding="utf-8")


class Agent(ABC, Generic[I, O]):
    """Base agent. Subclasses set prompt_name, input_schema, output_schema."""

    prompt_name: str
    input_schema: type[I]
    output_schema: type[O]
    temperature: float | None = None

    def __init__(self, llm: LLMClient):
        self.llm = llm
        self._system_prompt = load_prompt(self.prompt_name)

    @abstractmethod
    def render_user(self, inp: I) -> str:
        """Produce the user-message body for this call.

        Keep it tight — only the context the agent needs. This is where context
        engineering pays off: don't dump the world, hand-pick the signal.
        """

    def run(self, inp: I) -> O:
        user = self.render_user(inp)
        return self.llm.structured(
            system=self._system_prompt,
            user=user,
            schema=self.output_schema,
            temperature=self.temperature,
        )
