"""Tests for sentrysearch.search."""

import math

import pytest

from sentrysearch.search import (
    _match_source,
    _merge_results,
    fuse_scores,
    search_footage,
)


def _make_embedding(seed: float, dim: int = 768) -> list[float]:
    vec = [math.sin(seed + i * 0.1) for i in range(dim)]
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


# ---------------------------------------------------------------------------
# search_footage (upstream tests)
# ---------------------------------------------------------------------------

class TestSearchFootage:
    def test_empty_store(self, tmp_store, mock_embed_query):
        results = search_footage("a red car", tmp_store)
        assert results == []

    def test_returns_results(self, tmp_store, mock_embed_query):
        tmp_store.add_chunk("c1", mock_embed_query, {
            "source_file": "video.mp4",
            "start_time": 0.0,
            "end_time": 30.0,
        })
        results = search_footage("anything", tmp_store, n_results=5)
        assert len(results) == 1
        assert results[0]["source_file"] == "video.mp4"
        assert results[0]["similarity_score"] > 0.99

    def test_sorted_by_score(self, tmp_store, mock_embed_query):
        tmp_store.add_chunk("match", mock_embed_query, {
            "source_file": "match.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        tmp_store.add_chunk("diff", _make_embedding(seed=999.0), {
            "source_file": "diff.mp4", "start_time": 0.0, "end_time": 30.0,
        })
        results = search_footage("query", tmp_store, n_results=5)
        assert len(results) == 2
        assert results[0]["source_file"] == "match.mp4"
        assert results[0]["similarity_score"] > results[1]["similarity_score"]

    def test_n_results_limits_output(self, tmp_store, mock_embed_query):
        for i in range(10):
            tmp_store.add_chunk(f"c{i}", _make_embedding(seed=float(i)), {
                "source_file": f"v{i}.mp4",
                "start_time": 0.0,
                "end_time": 30.0,
            })
        results = search_footage("q", tmp_store, n_results=3)
        assert len(results) == 3


# ---------------------------------------------------------------------------
# Score fusion (audio+visual fused search)
# ---------------------------------------------------------------------------

class TestFuseScores:
    """Tests for fuse_scores()."""

    def test_weighted_average_when_both_below_threshold(self):
        score = fuse_scores(0.5, 0.3)
        assert score == pytest.approx(0.4)

    def test_max_fallback_when_visual_high(self):
        score = fuse_scores(0.8, 0.2)
        assert score == pytest.approx(0.8)

    def test_max_fallback_when_text_high(self):
        score = fuse_scores(0.3, 0.75)
        assert score == pytest.approx(0.75)

    def test_max_fallback_when_both_high(self):
        score = fuse_scores(0.8, 0.9)
        assert score == pytest.approx(0.9)

    def test_custom_weights(self):
        score = fuse_scores(0.6, 0.4, visual_weight=0.7, text_weight=0.3)
        assert score == pytest.approx(0.6 * 0.7 + 0.4 * 0.3)

    def test_custom_high_confidence(self):
        score = fuse_scores(0.6, 0.3, high_confidence=0.5)
        assert score == pytest.approx(0.6)


class TestMatchSource:
    """Tests for _match_source()."""

    def test_visual_dominant(self):
        assert _match_source(0.8, 0.3) == "visual"

    def test_text_dominant(self):
        assert _match_source(0.3, 0.8) == "audio"

    def test_both_close(self):
        assert _match_source(0.5, 0.5) == "both"

    def test_both_within_threshold(self):
        assert _match_source(0.6, 0.55) == "both"


class TestMergeResults:
    """Tests for _merge_results()."""

    def test_merges_visual_and_text_hits(self):
        visual_hits = [
            {"source_file": "/v.mp4", "start_time": 0.0, "end_time": 30.0, "score": 0.6},
        ]
        text_hits = [
            {"source_file": "/v.mp4", "start_time": 0.0, "end_time": 30.0, "score": 0.8,
             "transcript": "hello"},
        ]

        merged = _merge_results(visual_hits, text_hits)
        assert len(merged) == 1
        assert merged[0]["fused_score"] == pytest.approx(0.8)
        assert merged[0]["match_source"] == "audio"

    def test_visual_only_chunks(self):
        visual_hits = [
            {"source_file": "/v.mp4", "start_time": 0.0, "end_time": 30.0, "score": 0.5},
        ]
        text_hits = []

        merged = _merge_results(visual_hits, text_hits)
        assert len(merged) == 1
        assert merged[0]["fused_score"] == pytest.approx(0.5)
        assert merged[0]["match_source"] == "visual"

    def test_sorted_by_fused_score_descending(self):
        visual_hits = [
            {"source_file": "/v.mp4", "start_time": 0.0, "end_time": 30.0, "score": 0.3},
            {"source_file": "/v.mp4", "start_time": 30.0, "end_time": 60.0, "score": 0.8},
        ]
        text_hits = [
            {"source_file": "/v.mp4", "start_time": 0.0, "end_time": 30.0, "score": 0.9,
             "transcript": "important"},
        ]

        merged = _merge_results(visual_hits, text_hits)
        assert merged[0]["start_time"] == 0.0
        assert merged[1]["start_time"] == 30.0
