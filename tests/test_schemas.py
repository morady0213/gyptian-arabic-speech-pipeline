"""Schemas should accept realistic agent output shapes."""
from __future__ import annotations

from ssdp.agents.dialect_critic import CriticOutput, CriticVerdict
from ssdp.agents.diversity_auditor import AuditorOutput, Gap
from ssdp.agents.prompt_generator import GeneratedPrompt, GeneratorOutput
from ssdp.agents.qa_judge import QaJudgeOutput


def test_generator_output_minimal():
    out = GeneratorOutput(prompts=[])
    assert out.prompts == []


def test_generator_output_typical():
    out = GeneratorOutput(prompts=[
        GeneratedPrompt(text="إيه أخبارك", category="daily_casual", intended_length_class="short"),
    ])
    assert out.prompts[0].category == "daily_casual"


def test_critic_output_full_verdict():
    out = CriticOutput(verdicts=[
        CriticVerdict(id="p_abc", verdict="reject", reasons=["msa_function_word"], evidence="لماذا"),
    ])
    assert out.verdicts[0].verdict == "reject"


def test_auditor_output_defaults():
    """{} should validate — agent may genuinely report no gaps."""
    import json
    out = AuditorOutput.model_validate_json("{}")
    assert out.gaps == []
    assert out.should_replan is False
    assert out.recommended_focus == []


def test_qa_judge_output():
    out = QaJudgeOutput(verdict="accept", confidence=0.9, primary_reason="clean_match")
    assert out.confidence == 0.9


def test_qa_judge_confidence_bounds():
    import pytest
    from pydantic import ValidationError
    with pytest.raises(ValidationError):
        QaJudgeOutput(verdict="accept", confidence=1.5, primary_reason="x")
