"""
Unit tests for CrossEncoderReranker.rerank() score normalization logic.

Covers:
1. Passthrough normalization for external (non-local) rerankers with calibrated [0, 1] scores.
2. Sigmoid normalization for local provider regardless of score range.
3. Empty candidates returning an empty list without calling predict().
4. Low-confidence scores from external rerankers are preserved (not inflated).
5. Local provider with scores that happen to fall in [0, 1] still gets sigmoid (the key bug fix).
"""

from __future__ import annotations

import math
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from hindsight_api.engine.search.reranking import CrossEncoderReranker
from hindsight_api.engine.search.types import MergedCandidate, RetrievalResult


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_candidates(n: int) -> list[MergedCandidate]:
    """Create *n* minimal MergedCandidate objects."""
    candidates = []
    for i in range(n):
        retrieval = RetrievalResult(
            id=str(uuid4()),
            text=f"Document {i}",
            fact_type="world",
            occurred_start=None,
            occurred_end=None,
        )
        candidates.append(MergedCandidate(retrieval=retrieval, rrf_score=1.0 / (i + 1)))
    return candidates


def _make_cross_encoder(predict_return: list[float], provider_name: str = "local"):
    """Return a fake cross-encoder whose `predict` is an AsyncMock."""
    ce = AsyncMock()
    ce.predict = AsyncMock(return_value=predict_return)
    ce.provider_name = provider_name
    ce.initialize = AsyncMock()
    return ce


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_passthrough_for_external_reranker():
    """External rerankers (non-local) return calibrated [0,1] scores — pass through as-is."""
    raw_scores = [0.1, 0.5, 0.9]
    ce = _make_cross_encoder(raw_scores, provider_name="cohere")
    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True

    candidates = _make_candidates(3)
    results = await reranker.rerank("test query", candidates)

    assert len(results) == 3
    assert results[0].cross_encoder_score == pytest.approx(0.9)
    assert results[0].cross_encoder_score_normalized == pytest.approx(0.9)
    assert results[1].cross_encoder_score == pytest.approx(0.5)
    assert results[1].cross_encoder_score_normalized == pytest.approx(0.5)
    assert results[2].cross_encoder_score == pytest.approx(0.1)
    assert results[2].cross_encoder_score_normalized == pytest.approx(0.1)
    ce.predict.assert_awaited_once()


@pytest.mark.asyncio
async def test_local_provider_in_range_still_gets_sigmoid():
    """Local model logits that happen to fall in [0,1] must still be sigmoid-mapped.

    This is the key regression: the old range heuristic skipped sigmoid when
    all scores were in [0,1], treating weak local logits as calibrated probabilities.
    Logit 0.3 != probability 0.3 — sigmoid(0.3) ≈ 0.574.
    """
    raw_scores = [0.3, 0.1, 0.05]
    ce = _make_cross_encoder(raw_scores, provider_name="local")
    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True

    candidates = _make_candidates(3)
    results = await reranker.rerank("test query", candidates)

    expected_sigmoid = sorted([1 / (1 + math.exp(-s)) for s in raw_scores], reverse=True)
    for result, expected in zip(results, expected_sigmoid):
        assert result.cross_encoder_score_normalized == pytest.approx(expected, rel=1e-6)

    # sigmoid(0.3) ≈ 0.574, not 0.3 — confirms passthrough was NOT used
    assert results[0].cross_encoder_score_normalized == pytest.approx(
        1 / (1 + math.exp(-0.3)), rel=1e-6
    )


@pytest.mark.asyncio
async def test_low_confidence_scores_preserved_external():
    """External reranker low scores stay low — not inflated to 1.0."""
    raw_scores = [0.0077, 0.0033, 0.0021, 0.0003]
    ce = _make_cross_encoder(raw_scores, provider_name="jina")
    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True

    candidates = _make_candidates(4)
    results = await reranker.rerank("test query", candidates)

    for result in results:
        assert result.cross_encoder_score_normalized < 0.01
    assert results[0].cross_encoder_score_normalized == pytest.approx(0.0077)


@pytest.mark.asyncio
async def test_sigmoid_normalization_for_local_logits():
    """Local provider scores outside [0,1] get sigmoid normalization."""
    raw_scores = [2.0, -1.0, 0.0]
    ce = _make_cross_encoder(raw_scores, provider_name="local")
    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True

    candidates = _make_candidates(3)
    results = await reranker.rerank("test query", candidates)

    assert len(results) == 3
    expected_sigmoid = [1 / (1 + math.exp(-s)) for s in raw_scores]
    expected_sorted = sorted(expected_sigmoid, reverse=True)

    for result, expected in zip(results, expected_sorted):
        assert result.cross_encoder_score_normalized == pytest.approx(expected, rel=1e-6)

    assert results[0].cross_encoder_score == pytest.approx(2.0)
    assert results[0].cross_encoder_score_normalized > 0.5


@pytest.mark.asyncio
async def test_empty_candidates_returns_empty_without_predict():
    """When candidates are empty, rerank must return [] without calling predict()."""
    ce = _make_cross_encoder([])
    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True

    results = await reranker.rerank("test query", [])

    assert results == []
    ce.predict.assert_not_awaited()


@pytest.mark.asyncio
async def test_boundary_scores_passthrough_external():
    """External reranker boundary values 0.0 and 1.0 pass through unchanged."""
    raw_scores = [0.0, 1.0, 0.5]
    ce = _make_cross_encoder(raw_scores, provider_name="cohere")
    reranker = CrossEncoderReranker(cross_encoder=ce)
    reranker._initialized = True

    candidates = _make_candidates(3)
    results = await reranker.rerank("test query", candidates)

    by_score = {r.cross_encoder_score: r.cross_encoder_score_normalized for r in results}
    assert by_score[1.0] == pytest.approx(1.0)
    assert by_score[0.5] == pytest.approx(0.5)
    assert by_score[0.0] == pytest.approx(0.0)
