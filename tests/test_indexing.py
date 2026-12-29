import numpy as np

from pdf_rag import indexing


def test_create_index_embeds_every_chunk_and_reports_progress(monkeypatch):
    chunks = [{"sentences": [str(i)], "page_number": 1} for i in range(20)]
    monkeypatch.setattr(indexing, "load_chunks", lambda pdf: chunks)
    monkeypatch.setattr(
        indexing,
        "embed_documents",
        lambda texts: np.array([[float(text)] for text in texts], dtype="float32"),
    )
    progress = []

    index, _ = indexing.create_index("any.pdf", progress.append)

    assert [index.reconstruct(i)[0] for i in range(20)] == list(range(20))
    assert progress == [0, 0.4, 0.8, 1]
