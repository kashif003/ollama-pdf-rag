import pytest

pytest.importorskip("nltk")

from pdf_rag import ingestion


@pytest.fixture(autouse=True)
def simple_tokenizers(monkeypatch):
    """Avoid downloading NLTK data during tests."""
    monkeypatch.setattr(ingestion, "word_tokenize", str.split)
    monkeypatch.setattr(ingestion, "sent_tokenize", lambda text: [text] if text else [])


def test_clean_text_keeps_words_and_full_stops():
    assert ingestion.clean_text("Hello,  world! -- Done.") == "Hello world Done."


def test_empty_pages_are_skipped_but_numbering_is_kept():
    assert ingestion.chunk_pages(["One.", "", "Three."]) == [
        {"sentences": ["One."], "page_number": 1},
        {"sentences": ["Three."], "page_number": 3},
    ]
