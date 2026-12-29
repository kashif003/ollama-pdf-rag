import faiss
import numpy as np
import pytest

from pdf_rag import config, library

CHUNKS = [{"sentences": ["Café costs 3.5%."], "page_number": 1}]


@pytest.fixture(autouse=True)
def temporary_library(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "LIBRARY_DIR", tmp_path / "library")


def save(pdf_bytes=b"pdf", name="menu.pdf"):
    index = faiss.IndexFlatL2(2)
    index.add(np.array([[1, 2]], dtype="float32"))
    key = library.document_key(pdf_bytes)
    library.save_document(key, name, index, CHUNKS)
    return key


def test_saved_document_can_be_listed_loaded_and_deleted():
    assert library.list_documents() == {}
    key = save()
    save()  # saving the same PDF twice is harmless

    assert [d["name"] for d in library.list_documents().values()] == ["menu.pdf"]
    index, chunks = library.load_document(key)
    assert index.ntotal == 1
    assert chunks == CHUNKS

    library.delete_document(key)
    assert not library.is_saved(key)
    assert library.list_documents() == {}


def test_documents_from_another_embedding_model_are_not_offered(monkeypatch):
    key = save()
    monkeypatch.setattr(config, "EMBED_MODEL", "another-model")
    assert library.list_documents() == {}
    assert library.document_key(b"pdf") != key
