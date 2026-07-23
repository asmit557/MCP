"""BM25 scoring correctness (M3 RAG)."""

from __future__ import annotations

import pytest

from nexus.rag.bm25 import BM25, tokenize


class TestTokenize:
    def test_lowercases_and_splits_on_word_boundaries(self) -> None:
        assert tokenize("The Quick BROWN fox") == ["the", "quick", "brown", "fox"]

    def test_drops_punctuation(self) -> None:
        assert tokenize("hello, world!") == ["hello", "world"]

    def test_keeps_underscores_and_digits_as_word_chars(self) -> None:
        # \w in Python includes underscore + digits.
        assert tokenize("py_3.11 is cool") == ["py_3", "11", "is", "cool"]

    def test_empty_string_returns_empty_list(self) -> None:
        assert tokenize("") == []
        assert tokenize(None) == []  # type: ignore[arg-type]


class TestBM25:
    @pytest.fixture
    def corpus(self) -> list[list[str]]:
        return [
            tokenize("the quick brown fox jumps over the lazy dog"),
            tokenize("quick foxes are hard to catch and elusive"),
            tokenize("dogs and cats are common household pets"),
        ]

    def test_empty_corpus_is_valid_state(self) -> None:
        bm = BM25([])
        assert bm.N == 0
        assert bm.avgdl == 0.0
        assert bm.top_k(tokenize("anything")) == []

    def test_top_k_ranks_most_relevant_first(self, corpus: list[list[str]]) -> None:
        bm = BM25(corpus)
        results = bm.top_k(tokenize("quick fox"), k=3)
        # Doc 0 mentions both quick + fox; doc 1 mentions quick + foxes.
        assert results[0][0] == 0

    def test_empty_query_returns_empty(self, corpus: list[list[str]]) -> None:
        bm = BM25(corpus)
        assert bm.top_k([]) == []

    def test_out_of_range_score_is_zero(self, corpus: list[list[str]]) -> None:
        bm = BM25(corpus)
        assert bm.score(tokenize("fox"), 999) == 0.0
        assert bm.score(tokenize("fox"), -1) == 0.0

    def test_zero_score_docs_are_excluded_from_top_k(self, corpus: list[list[str]]) -> None:
        bm = BM25(corpus)
        # "aardvark" appears in none of the docs.
        assert bm.top_k(tokenize("aardvark")) == []

    def test_idf_penalises_common_terms(self) -> None:
        # BM25 IDF: rare terms carry more weight than common ones.  With
        # ``+1`` smoothing a term present in every doc still has some
        # weight; a term in one doc has strictly more.
        corpus = [
            tokenize("alpha beta"),
            tokenize("alpha gamma"),
            tokenize("alpha delta"),
        ]
        bm = BM25(corpus)
        assert bm.idf["beta"] > bm.idf["alpha"]
        assert bm.idf["gamma"] > bm.idf["alpha"]
