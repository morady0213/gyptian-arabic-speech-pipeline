"""The export acceptance rule is small but load-bearing — pin it."""
from __future__ import annotations

from ssdp.export.exporter import _accept_final


def test_judge_accept_no_human():
    assert _accept_final("accept", "") is True


def test_judge_reject_no_human():
    assert _accept_final("reject", "") is False


def test_human_overrides_judge_reject():
    assert _accept_final("reject", "accept") is True


def test_human_reject_overrides_judge_accept():
    assert _accept_final("accept", "reject") is False


def test_borderline_no_human_falls_through():
    # Treated as not-accepted unless human explicitly accepts.
    assert _accept_final("borderline", "") is False
    assert _accept_final("borderline", "accept") is True
    assert _accept_final("borderline", "reject") is False
