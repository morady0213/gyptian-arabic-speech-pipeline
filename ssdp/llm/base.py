"""LLM client Protocol — agents depend on this, not concrete impls."""
from __future__ import annotations

from typing import Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMClient(Protocol):
    def chat(self, system: str, user: str, *, temperature: float | None = None) -> str: ...

    def structured(
        self,
        system: str,
        user: str,
        schema: type[T],
        *,
        temperature: float | None = None,
    ) -> T: ...

    def close(self) -> None: ...
