"""Find the chunks most relevant to a question."""

from pdf_rag import config
from pdf_rag.embeddings import embed_query


def retrieve(query: str, index, chunks: list[dict], k: int = config.TOP_K) -> list[dict]:
    """Return the k chunks closest to the query."""
    _, indices = index.search(embed_query(query), k=k)
    # FAISS pads with -1 when it finds fewer than k results.
    return [chunks[i] for i in indices[0] if i >= 0]
