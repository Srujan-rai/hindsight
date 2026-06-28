"""
Unit tests for _infer_temporal_date temporal pattern matching.

Covers the tonight regex fix: old pattern r"\btonigh?t\b" made 'h' optional,
matching the non-word "tonigt" while failing on nothing useful. Fixed to
r"\btonight\b" (exact match).
"""

from __future__ import annotations

from datetime import datetime

import pytest

from hindsight_api.engine.retain.fact_extraction import _infer_temporal_date

EVENT_DATE = datetime(2024, 6, 15, 14, 30, 0)


def test_tonight_matches():
    result = _infer_temporal_date("Going to the gym tonight", EVENT_DATE)
    assert result is not None
    assert result.startswith("2024-06-15")


def test_tonight_in_sentence():
    result = _infer_temporal_date("I have a meeting tonight at 9pm", EVENT_DATE)
    assert result is not None
    assert result.startswith("2024-06-15")


def test_tonigt_typo_does_not_match():
    """Old regex matched non-word 'tonigt' — should not produce a date."""
    result = _infer_temporal_date("Going tonigt to the gym", EVENT_DATE)
    assert result is None


def test_tonight_not_substring_matched():
    """'tonight' inside another word must not match (word boundary)."""
    result = _infer_temporal_date("fortnight", EVENT_DATE)
    assert result is None


def test_yesterday_unaffected():
    result = _infer_temporal_date("I went for a run yesterday", EVENT_DATE)
    assert result is not None
    assert result.startswith("2024-06-14")


def test_no_temporal_expression_returns_none():
    result = _infer_temporal_date("The sky is blue", EVENT_DATE)
    assert result is None
