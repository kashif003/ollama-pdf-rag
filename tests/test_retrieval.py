import pytest

pytest.importorskip("ollama")

from pdf_rag import retrieval


class FakeIndex:
    def search(self, vector, k):
        return None, [[1, 0, -1][:k]]


def test_retrieve_orders_by_match_and_ignores_padding(monkeypatch):
    monkeypatch.setattr(retrieval, "embed_query", lambda query: None)
    assert retrieval.retrieve("q", FakeIndex(), ["a", "b"], k=3) == ["b", "a"]
